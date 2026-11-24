"""
The Qdrant index behind episodic and semantic memory.

Two stores, one truth: data/karen.db holds the records (episodes, facts); a
Qdrant collection holds one vector per record that recall may return (point
id = row id, payload: speaker_id). The index is derived: each builder run
first brings it in line with the table (VectorIndex.sync), so a failed Qdrant
write or a wiped server heals on the next run.

The memory worker embeds with MiniLM on the CPU (cpu_embed), so it never takes
GPU memory from the LLM; Karen embeds queries with the same model.
"""
from functools import lru_cache

from utils.logger import get_logger

logger = get_logger(__name__)

EPISODES = "karen_episodes"
FACTS = "karen_facts"


@lru_cache(maxsize=1)
def cpu_embed():
    """MiniLM on the CPU, for the memory worker (one per process)."""
    from langchain_huggingface import HuggingFaceEmbeddings
    from settings import MINILM_CONFIG
    return HuggingFaceEmbeddings(model_name=MINILM_CONFIG["model_path"],
                                 model_kwargs={"device": "cpu"}).embed_query


class VectorIndex:
    """One Qdrant collection of memory records' vectors, created if missing."""

    def __init__(self, client, collection: str, embed):
        from qdrant_client.models import Distance, VectorParams
        from settings import MINILM_CONFIG

        self._client = client
        self._collection = collection
        self._embed = embed
        if not client.collection_exists(collection):
            client.create_collection(collection, vectors_config=VectorParams(
                size=MINILM_CONFIG["embedding_dim"], distance=Distance.COSINE))
            logger.info("Created Qdrant collection '%s'", collection)

    def search(self, text: str, limit: int, threshold: float,
               exclude: list[int] = ()) -> list[tuple[int, float]]:
        """(id, cosine) of the records most like `text`, best first, leaving out `exclude`."""
        from qdrant_client.models import Filter, HasIdCondition

        where = Filter(must_not=[HasIdCondition(has_id=list(exclude))]) if exclude else None
        points = self._client.query_points(self._collection, query=self._embed(text), limit=limit,
                                           query_filter=where, score_threshold=threshold).points
        return [(p.id, p.score) for p in points]

    def add(self, records: list[tuple[int, str, str | None]]) -> None:
        """Index records given as (id, text, speaker_id)."""
        from qdrant_client.models import PointStruct
        if records:
            self._client.upsert(self._collection, points=[
                PointStruct(id=i, vector=self._embed(text), payload={"speaker_id": speaker})
                for i, text, speaker in records])

    def remove(self, ids: list[int]) -> None:
        if ids:
            self._client.delete(self._collection, points_selector=ids)

    def sync(self, current: list[tuple[int, str, str | None]]) -> None:
        """Make the index hold exactly these records, given as (id, text, speaker_id)."""
        indexed, offset = set(), None
        while True:
            points, offset = self._client.scroll(self._collection, limit=1000, offset=offset,
                                                 with_payload=False, with_vectors=False)
            indexed.update(p.id for p in points)
            if offset is None:
                break
        ids = {r[0] for r in current}
        missing = [r for r in current if r[0] not in indexed]
        extra = [i for i in indexed if i not in ids]
        if missing or extra:
            logger.info("Index '%s': adding %d, removing %d", self._collection, len(missing), len(extra))
        self.add(missing)
        self.remove(extra)
