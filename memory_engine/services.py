from collections import deque
from datetime import datetime
from pathlib import Path

from settings import SHORT_TERM_MEM

from .storage import QdrantVectorStore
from embedding_engine.services import EmbeddingServices
from qdrant_client import QdrantClient

class MemoryEngine:
    """Single unified interface"""
    valid_memory_types = ["episodic", "semantic", "all"]

    def __init__(self, embedding_dim, data_dir="data"):

        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)

        self.client = QdrantClient(path=str(self.data_dir / "qdrant_db"))
        self.episodic_store = QdrantVectorStore(self.client, embedding_dim, "episodic", data_dir)
        self.semantic_store = QdrantVectorStore(self.client, embedding_dim, "semantic", data_dir)
        self.embedding_service = EmbeddingServices()

        self.short_term_memory = deque(maxlen=SHORT_TERM_MEM['short_term_mem_context_size'])
    
    def get_context(self, query_embedding, short_k=3, long_k=5, memory_type="all"):
        return {
            "short_term": self.query_short_term(k=short_k),
            "long_term": self.query_long_term(query_embedding, k=long_k, memory_type=memory_type),
        }
    
    # ── Short-term ──────────────────────────────────────────────────────────
    
    def add_to_short_term_memory(self, user_query, assistant_response):
        self.short_term_memory.append({
            "user_query": user_query,
            "assistant_response": assistant_response,
            "timestamp": datetime.now(),
        })
    
    def query_short_term_memory(self, k=3):
        return list(self.short_term_memory)[-k:]
    
    def clear_short_term_memory(self):
        self.short_term_memory.clear()

    # ── Long-term ───────────────────────────────────────────────────────────

    def add_to_semantic_memory(self, facts):
        for fact in facts:
            facts_embedding = self.embedding_service.get_embeddings(fact)
            self.retrieval.add_to_long_term(
                text=fact,
                embedding=facts_embedding,
                memory_type="semantic",
                metadata={
                    "fact": fact,
                    "timestamp": datetime.now().isoformat(),
                }
            )

    def add_to_episodic_memory(self, user_query, assistant_response):
        try:
            conversation_text = f"User: {user_query}\nAssistant: {assistant_response}"
            conversation_embedding = self.embedding_service.get_embeddings(conversation_text)
            self.retrieval.add_to_long_term(
                text=conversation_text,
                embedding=conversation_embedding,
                memory_type="episodic",
                metadata={
                    "timestamp": datetime.now().isoformat(),
                    "source_query": user_query,
                }
            )

            return {"success": True, "message": "Conversation added to episodic memory."}
        
        except Exception as e:
            print(f"Error adding to episodic memory: {e}")
            return {"success": False, "message": f"Error: {str(e)}"}