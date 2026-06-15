"""
Hybrid retriever: combines BM25 (keyword) and Qdrant (semantic) search
using Reciprocal Rank Fusion (RRF) to produce a single ranked result list.

RRF formula: score(d) = Σ weight / (k + rank(d))
where k=60 is a smoothing constant that reduces the impact of high ranks.
Weights let you favour semantic or keyword results independently.
"""

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from utils.logger import get_logger

logger = get_logger(__name__)

_RRF_K = 60  # standard RRF smoothing constant


class HybridRetriever:
    def __init__(self, qdrant_client, embed_fn, docs, collection_name: str = "documents",
                 k: int = 5, bm25_weight: float = 0.4, semantic_weight: float = 0.6):
        """
        Args:
            qdrant_client:    Shared QdrantClient instance.
            embed_fn:         Callable(text) → list[float] — embedding function.
            docs:             Split documents — used to build the in-memory BM25 index.
            collection_name:  Qdrant collection holding document chunks.
            k:                Candidates fetched from each retriever before fusion.
            bm25_weight:      Weight applied to BM25 ranks in RRF.
            semantic_weight:  Weight applied to semantic ranks in RRF.
        """
        self.client          = qdrant_client
        self.embed_fn        = embed_fn
        self.collection_name = collection_name
        self.k               = k
        self.bm25_weight     = bm25_weight
        self.semantic_weight = semantic_weight

        logger.info(
            "Building BM25 index over %d chunks (bm25=%.1f, semantic=%.1f)",
            len(docs), bm25_weight, semantic_weight,
        )
        self.bm25 = BM25Retriever.from_documents(docs, k=k)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(self, query: str):
        """
        Run hybrid search and return:
            hybrid_docs  — List[Document] ranked by RRF score
            score_info   — List[(cosine_score, text)] from semantic leg,
                           used by the caller as a relevance quality gate.
        """
        query_vector = self.embed_fn(query)

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=self.k,
        ).points

        score_info = [(r.score, r.payload["page_content"]) for r in results]
        semantic_docs = [
            Document(
                page_content=r.payload["page_content"],
                metadata=r.payload.get("metadata", {}),
            )
            for r in results
        ]

        bm25_docs   = self.bm25.invoke(query)
        hybrid_docs = self._rrf(semantic_docs, bm25_docs)

        logger.debug(
            "Hybrid search — semantic: %d, bm25: %d, fused: %d (query='%s')",
            len(semantic_docs), len(bm25_docs), len(hybrid_docs), query[:60],
        )
        return hybrid_docs, score_info

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _rrf(self, semantic_docs, bm25_docs):
        """Reciprocal Rank Fusion with per-source weights."""
        scores  = {}
        doc_map = {}

        for rank, doc in enumerate(semantic_docs):
            key = self._key(doc)
            scores[key]  = scores.get(key, 0.0) + self.semantic_weight / (_RRF_K + rank + 1)
            doc_map[key] = doc

        for rank, doc in enumerate(bm25_docs):
            key = self._key(doc)
            scores[key]  = scores.get(key, 0.0) + self.bm25_weight / (_RRF_K + rank + 1)
            doc_map[key] = doc

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [doc_map[key] for key, _ in ranked[: self.k]]

    @staticmethod
    def _key(doc) -> str:
        """Stable identity key for deduplication across both result sets."""
        return doc.page_content[:120]
