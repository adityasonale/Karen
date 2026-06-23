"""
RAGAS evaluation pipeline for Karen's RAG system.

Runs each question in dataset.yaml through the hybrid retriever,
generates an answer using Groq, then evaluates with RAGAS metrics:
  - Context Precision  : are retrieved chunks relevant to the question?
  - Context Recall     : did we retrieve all chunks needed to answer?
  - Faithfulness       : is the answer grounded in the context (no hallucination)?
  - Response Relevancy : does the answer actually address the question?
"""

import os
import sys
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qdrant_client import QdrantClient
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.metrics import LLMContextPrecisionWithReference, LLMContextRecall, Faithfulness, ResponseRelevancy
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

from embedding_engine.services import EmbeddingServices
from document_services.document_loader import DocumentLoader
from document_services.hybrid_retriever import HybridRetriever
from document_services.reranker import LocalReranker
from settings import GROQ_API_KEY, GROQ_MODEL, MINILM_CONFIG
from utils.logger import get_logger

logger = get_logger(__name__)

DATASET_PATH = os.path.join(os.path.dirname(__file__), "dataset.yaml")


def load_samples() -> list[dict]:
    with open(DATASET_PATH, "r") as f:
        return yaml.safe_load(f)["samples"]


def build_retriever(config: dict) -> HybridRetriever:
    base_dir = config["document_paths"]["base"]
    qdrant_client = QdrantClient(path="data/qdrant_db")
    embedding_service = EmbeddingServices()
    embed_fn = embedding_service.get_embeddings

    loader = DocumentLoader(directory_path=base_dir)
    docs = loader.sync_all_collections(qdrant_client, embed_fn)

    collection_names = [
        f for f in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, f))
    ]

    hs_cfg = config.get("hybrid_search", {})
    rr_cfg = config.get("reranker", {})

    reranker = None
    if rr_cfg.get("enabled", False):
        reranker = LocalReranker(
            model_name=rr_cfg.get("model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        )

    return HybridRetriever(
        qdrant_client=qdrant_client,
        embed_fn=embed_fn,
        docs=docs,
        collection_names=collection_names,
        k=hs_cfg.get("k", 5),
        retrieval_k=hs_cfg.get("retrieval_k", 20),
        bm25_weight=hs_cfg.get("bm25_weight", 0.4),
        semantic_weight=hs_cfg.get("semantic_weight", 0.6),
        reranker=reranker,
    )


def generate_answer(llm: ChatGroq, question: str, contexts: list[str]) -> str:
    context_text = "\n\n".join(contexts)
    messages = [
        SystemMessage(
            content=(
                "You are a helpful assistant. Answer the question using only the "
                "provided context. Be concise and factual. If the context does not "
                "contain enough information, say so."
            )
        ),
        HumanMessage(content=f"Context:\n{context_text}\n\nQuestion: {question}"),
    ]
    return llm.invoke(messages).content


def run_evaluation(config: dict) -> dict:
    samples = load_samples()
    retriever = build_retriever(config)

    llm = ChatGroq(api_key=GROQ_API_KEY, model=GROQ_MODEL)

    # RAGAS uses its own LLM wrapper for judging metrics
    ragas_llm = LangchainLLMWrapper(llm)

    # RAGAS ResponseRelevancy metric also needs an embedding model
    ragas_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name=MINILM_CONFIG["model_path"])
    )

    logger.info("Running retrieval + generation for %d questions...", len(samples))

    eval_samples = []
    for i, sample in enumerate(samples, 1):
        question    = sample["question"]
        ground_truth = sample["ground_truth"]

        hybrid_docs, _ = retriever.search(question)
        retrieved_contexts = [doc.page_content for doc in hybrid_docs]
        answer = generate_answer(llm, question, retrieved_contexts)

        logger.info("[%d/%d] Q: %s", i, len(samples), question[:70])
        logger.info("       A: %s", answer[:120])

        eval_samples.append(
            SingleTurnSample(
                user_input=question,
                response=answer,
                retrieved_contexts=retrieved_contexts,
                reference=ground_truth,
            )
        )

    eval_dataset = EvaluationDataset(samples=eval_samples)

    metrics = [
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
        Faithfulness(),
        ResponseRelevancy(),
    ]

    logger.info("Running RAGAS evaluation...")
    result = evaluate(
        dataset=eval_dataset,
        metrics=metrics,
        llm=ragas_llm,
        embeddings=ragas_embeddings,
    )

    return result
