"""
Hybrid retriever over the document index (document_services/indexer.py).

One Qdrant query: a dense (embedding) and a BM25 (sparse, built by the Qdrant
server) search of the same collection, both limited to the access levels the
caller may see, fused server-side with weighted Reciprocal Rank Fusion, then
reranked by the cross-encoder.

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

    def search(self, query: str, access: tuple[str, ...]) -> list[Document]:
        """
        The best chunks for `query` among those whose access level is in
        `access` (indexer.visible_access). Best first. With a reranker, each
        doc's metadata["score"] is its cross-encoder score.
        """
        visible = models.Filter(must=[models.FieldCondition(key="access", match=models.MatchAny(any=list(access)))])
        points = self.client.query_points(
            self.collection,
            prefetch=[
                models.Prefetch(query=self.embed_fn(query), using=DENSE, limit=self.retrieval_k, filter=visible),
                models.Prefetch(query=models.Document(text=query, model=BM25_MODEL), using=SPARSE,
                                limit=self.retrieval_k, filter=visible),
            ],
            query=models.RrfQuery(rrf=models.Rrf(k=_RRF_K, weights=[self.semantic_weight, self.bm25_weight])),
            limit=self.retrieval_k,
        ).points
        docs = [self._document(p) for p in points]

        if self.reranker:
            docs = self.reranker.rerank(query, docs, top_n=self.k)
        else:
            docs = docs[: self.k]

        logger.debug("Hybrid search — %d candidates, returned %d (access=%s, query='%s')",
                     len(points), len(docs), access, query[:60])
        return docs

    @staticmethod
    def _document(point) -> Document:
        payload = point.payload
        return Document(
            page_content=payload["text"],
            metadata={"id": point.id, "source": payload["path"],
                      "heading_path": payload.get("heading_path", ""), "access": payload.get("access")},
        )
