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

    def __init__(self, embedding_dim, data_dir="data", qdrant_client=None, embedding_service=None):

        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)

        self.client = qdrant_client or QdrantClient(path=str(self.data_dir / "qdrant_db"))
        self.episodic_store = QdrantVectorStore(self.client, embedding_dim, "episodic", data_dir)
        self.semantic_store = QdrantVectorStore(self.client, embedding_dim, "semantic", data_dir)
        self.embedding_service = embedding_service or EmbeddingServices()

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

    def query_long_term(self, query_text, k=5, memory_type="all"):
        try:
            embedding = self.embedding_service.get_embeddings(query_text)
            results = []
            if memory_type in ("episodic", "all"):
                results.extend(self.episodic_store.search(embedding, k=k))
            if memory_type in ("semantic", "all"):
                results.extend(self.semantic_store.search(embedding, k=k))
            results.sort(key=lambda x: x['score'], reverse=True)
            return results[:k]
        except Exception as e:
            print(f"[MemoryEngine] Error querying long-term memory: {e}")
            return []

    def add_to_semantic_memory(self, facts):
        for fact in facts:
            facts_embedding = self.embedding_service.get_embeddings(fact)
            self.semantic_store.add(
                vector=facts_embedding,
                metadata={
                    "fact": fact,
                    "timestamp": datetime.now().isoformat(),
                }
            )

    def add_to_episodic_memory(self, user_query, assistant_response):
        try:
            conversation_text = f"User: {user_query}\nAssistant: {assistant_response}"
            conversation_embedding = self.embedding_service.get_embeddings(conversation_text)
            self.episodic_store.add(
                vector=conversation_embedding,
                metadata={
                    "text": conversation_text,
                    "timestamp": datetime.now().isoformat(),
                    "source_query": user_query,
                }
            )

            return {"success": True, "message": "Conversation added to episodic memory."}
        
        except Exception as e:
            print(f"Error adding to episodic memory: {e}")
            return {"success": False, "message": f"Error: {str(e)}"}