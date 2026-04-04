from .storage import FaissVectorStore
from .retrieval import MemoryRetrieval

class MemoryEngine:
    """Single unified interface"""
    def __init__(self, embedding_dim, data_dir="data"):
        self.vector_store = FaissVectorStore(embedding_dim, data_dir)
        self.retrieval = MemoryRetrieval(self.vector_store)
    
    def add_conversation(self, user_query, assistant_response, embedding):
        self.retrieval.add_to_short_term(user_query, assistant_response, embedding)
        return self.vector_store.add_conversation(user_query, assistant_response, embedding)
    
    def get_context(self, query_embedding, short_k=3, long_k=3):
        return self.retrieval.get_combined_context(query_embedding, short_k, long_k)
    
    def add_to_short_term_memory(self, user_query, assistant_response, embedding):
        self.retrieval.add_to_short_term(user_query=user_query, assistant_response=assistant_response, embedding=embedding)

    def retrieve_short_term_memory(self, k=3, use_similarity=False, query_embedding=None):
        return self.retrieval.query_short_term(query_embedding=query_embedding, k=k, use_similarity=use_similarity)