"""
Hybrid retriever over the document index (document_services/indexer.py):
dense (embedding) and BM25 (sparse, built by the Qdrant server) searches of
the same collection, fused with Reciprocal Rank Fusion (RRF), then reranked.

RRF formula: score(d) = Σ weight / (k + rank(d))
where k=60 is a smoothing constant that reduces the impact of high ranks.
"""

from langchain_core.documents import Document
from qdrant_client import models

from document_services.indexer import BM25_MODEL, DENSE, SPARSE
from utils.logger import get_logger

logger = get_logger(__name__)

_RRF_K = 60


class HybridRetriever:
    def __init__(
        self,
        qdrant_client,
        embed_fn,
        collection: str,
        k: int = 5,
        retrieval_k: int = 20,
        bm25_weight: float = 0.4,
        semantic_weight: float = 0.6,
        reranker=None,
    ):
        """
        Args:
            qdrant_client:     Shared QdrantClient instance.
            embed_fn:          Callable(text) → list[float], the model the index was built with.
            collection:        The document index collection.
            k:                 Final number of docs returned to the caller.
            retrieval_k:       Candidates fetched before fusion/reranking (should be > k).
            bm25_weight:       Weight applied to BM25 ranks in RRF.
            semantic_weight:   Weight applied to semantic ranks in RRF.
            reranker:          Optional reranker instance (LocalReranker).
        """
        self.client           = qdrant_client
        self.embed_fn         = embed_fn
        self.collection       = collection
        self.k                = k
        self.retrieval_k      = retrieval_k
        self.bm25_weight      = bm25_weight
        self.semantic_weight  = semantic_weight
        self.reranker         = reranker

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(self, query: str):
        """
        Run hybrid search and return:
            hybrid_docs  — List[Document] ranked by RRF score (then the reranker)
            score_info   — List[(cosine_score, text)] from the semantic leg,
                           used by the caller as a relevance quality gate.
        """
        semantic = self.client.query_points(
            self.collection, query=self.embed_fn(query), using=DENSE, limit=self.retrieval_k,
        ).points
        keyword = self.client.query_points(
            self.collection, query=models.Document(text=query, model=BM25_MODEL), using=SPARSE,
            limit=self.retrieval_k,
        ).points

        # score_info uses cosine scores — used by the quality gate, not for ordering
        score_info = [(p.score, p.payload["text"]) for p in semantic]
        hybrid_docs = self._rrf(semantic, keyword)

        # Re-rank if available, then trim to final k
        if self.reranker:
            hybrid_docs = self.reranker.rerank(query, hybrid_docs, top_n=self.k)
        else:
            hybrid_docs = hybrid_docs[: self.k]

        logger.debug(
            "Hybrid search — semantic: %d, bm25: %d, returned: %d (query='%s')",
            len(semantic), len(keyword), len(hybrid_docs), query[:60],
        )
        return hybrid_docs, score_info

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _rrf(self, semantic, keyword):
        """Reciprocal Rank Fusion with per-source weights, over Qdrant points (keyed by id)."""
        scores = {}
        points = {}

        for weight, ranked in ((self.semantic_weight, semantic), (self.bm25_weight, keyword)):
            for rank, p in enumerate(ranked):
                scores[p.id] = scores.get(p.id, 0.0) + weight / (_RRF_K + rank + 1)
                points[p.id] = p

        best = sorted(scores, key=scores.get, reverse=True)[: self.retrieval_k]
        return [self._document(points[pid]) for pid in best]

    @staticmethod
    def _document(point) -> Document:
        payload = point.payload
        return Document(
            page_content=payload["text"],
            metadata={"id": point.id, "source": payload["path"],
                      "heading_path": payload.get("heading_path", ""), "access": payload.get("access")},
        )
