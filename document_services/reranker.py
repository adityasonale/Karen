import os
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document
from utils.logger import get_logger

logger = get_logger(__name__)


class LocalReranker:

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        # If model_name is an absolute local path that doesn't exist (e.g. on GCP),
        # fall back to downloading the model from HuggingFace by its canonical name.
        if os.path.isabs(model_name) and not os.path.exists(model_name):
            logger.warning(
                "Local model path not found: %s — falling back to HuggingFace download.", model_name
            )
            model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"

        logger.info("Loading cross-encoder reranker: %s", model_name)
        self.model = CrossEncoder(model_name)
        logger.info("Reranker loaded.")

    def rerank(self, query: str, docs: list[Document], top_n: int = 5) -> list[Document]:
        """
        Score each (query, chunk) pair with the cross-encoder and return
        the top_n highest-scoring documents, each with metadata["score"] set.
        """
        if not docs:
            return docs

        pairs  = [(query, doc.page_content) for doc in docs]
        scores = self.model.predict(pairs)
        for doc, score in zip(docs, scores):
            doc.metadata["score"] = float(score)

        ranked  = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        top = [doc for doc, _ in ranked[:top_n]]
        best_score = ranked[0][1] if ranked else 0

        logger.debug(
            "Reranker: %d candidates → top %d (best score: %.4f)",
            len(docs), len(top), best_score,
        )
        return top
