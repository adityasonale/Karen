"""
Hybrid retriever: combines BM25 (keyword) and Qdrant (semantic) search
using Reciprocal Rank Fusion (RRF) to produce a single ranked result list.

RRF formula: score(d) = Σ weight / (k + rank(d))
where k=60 is a smoothing constant that reduces the impact of high ranks.

Queries all Qdrant collections and merges results before fusion.
"""

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from utils.logger import get_logger

logger = get_logger(__name__)

_RRF_K = 60


class HybridRetriever:
    def __init__(
        self,
        qdrant_client,
        embed_fn,
        docs,
        collection_names: list,
        k: int = 5,
        retrieval_k: int = 20,
        bm25_weight: float = 0.4,
        semantic_weight: float = 0.6,
        reranker=None,
    ):
        """
        Args:
            qdrant_client:     Shared QdrantClient instance.
            embed_fn:          Callable(text) → list[float].
            docs:              All split documents across all folders — used for BM25.
            collection_names:  List of Qdrant collection names to query.
            k:                 Final number of docs returned to the caller.
            retrieval_k:       Candidates fetched before fusion/reranking (should be > k).
            bm25_weight:       Weight applied to BM25 ranks in RRF.
            semantic_weight:   Weight applied to semantic ranks in RRF.
            reranker:          Optional reranker instance (LocalReranker or CohereReranker).
        """
        self.client           = qdrant_client
        self.embed_fn         = embed_fn
        self.collection_names = collection_names
        self.k                = k
        self.retrieval_k      = retrieval_k
        self.bm25_weight      = bm25_weight
        self.semantic_weight  = semantic_weight
        self.reranker         = reranker

        logger.info(
            "Building BM25 index over %d chunks across %d collection(s)",
            len(docs), len(collection_names),
        )
        self.bm25 = BM25Retriever.from_documents(docs, k=retrieval_k)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(self, query: str):
        """
        Run hybrid search across all collections and return:
            hybrid_docs  — List[Document] ranked by RRF score
            score_info   — List[(cosine_score, text)] from the semantic leg,
                           used by the caller as a relevance quality gate.
        """
        query_vector = self.embed_fn(query)

        # Query every collection, pool results, sort by score
        all_results = []
        for collection_name in self.collection_names:
            results = self.client.query_points(
                collection_name=collection_name,
                query=query_vector,
                limit=self.retrieval_k,
            ).points
            all_results.extend(results)

        # Keep the top retrieval_k highest scoring across all collections
        all_results.sort(key=lambda r: r.score, reverse=True)
        top_results = all_results[: self.retrieval_k]

        # score_info uses Qdrant cosine scores — used by quality gate, not for ordering
        score_info = [(r.score, r.payload["page_content"]) for r in top_results]
        semantic_docs = [
            Document(
                page_content=r.payload["page_content"],
                metadata=r.payload.get("metadata", {}),
            )
            for r in top_results
        ]

        bm25_docs = self.bm25.invoke(query)
        hybrid_docs = self._rrf(semantic_docs, bm25_docs)

        # Re-rank if available, then trim to final k
        if self.reranker:
            hybrid_docs = self.reranker.rerank(query, hybrid_docs, top_n=self.k)
        else:
            hybrid_docs = hybrid_docs[: self.k]

        logger.debug(
            "Hybrid search — semantic: %d, bm25: %d, fused: %d, returned: %d (query='%s')",
            len(top_results), len(bm25_docs), len(hybrid_docs) + (self.retrieval_k - self.k),
            len(hybrid_docs), query[:60],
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
        return doc.page_content[:120]
