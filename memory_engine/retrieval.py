import numpy as np
from datetime import datetime
from utils import cosine_similarity
from collections import deque
from settings import SHORT_TERM_MEM

class MemoryRetrieval:
    """Handle short-term and long-term memory retrieval"""
    
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.short_term_memory = deque(maxlen=SHORT_TERM_MEM['short_term_mem_context_size'])  # In-memory session buffer
    
    def add_to_short_term(self, user_query, assistant_response, embedding=None):
        """Add to current session memory"""
        self.short_term_memory.append({
            "user_query": user_query,
            "assistant_response": assistant_response,
            "embedding": embedding,
            "timestamp": datetime.now()
        })
    
    def query_long_term(self, query_embedding, k=3):
        """
        Query FAISS index for similar past conversations.
        Uses your original query_vdb() logic.
        """
        distances, indices = self.vector_store.query_index(query_embedding, k)
        
        # Get metadata for results
        results = self.vector_store.get_metadata(indices)
        
        return [
            {
                "distance": float(distances[i]),
                "similarity": 1 / (1 + distances[i]),  # Convert L2 distance to similarity
                **results[i]
            }
            for i in range(len(results))
        ]
    
    def query_short_term(self, query_embedding=None, k=3, threshold=0.0, use_similarity=False):
        """
        Retrieve the most similar messages from short-term memory based on cosine similarity.
        This is your original retrieve_msg_short_term() logic adapted.
        
        Args:
            query_embedding: Query embedding to compare against
            k: Number of top similar messages to retrieve (default: 3)
            threshold: Minimum similarity threshold (default: 0.0)
        
        Returns:
            List of messages including top-k similar ones plus the latest message
        """
        # Handle edge cases
        if not self.short_term_memory:
            return []

        if use_similarity:
            if query_embedding is None:
                raise ValueError("query_embedding must be provided when use_similarity=True")
        
            if len(self.short_term_memory) == 1:
                return [self.short_term_memory[0]]
            
            # Calculate similarity scores for all messages except the last one
            similarity_scores = []
            for idx, mem in enumerate(self.short_term_memory):
                score = cosine_similarity(mem["embedding"], query_embedding)
                # Only include messages above threshold
                if score >= threshold:
                    similarity_scores.append((score, idx))
            
            # Sort by similarity score (descending) and take top-k
            similarity_scores.sort(key=lambda x: x[0], reverse=True)
            top_k_indices = [idx for _, idx in similarity_scores[:k]]
            
            # Retrieve corresponding messages
            top_k_messages = [self.short_term_memory[idx] for idx in top_k_indices]
            
            # Always include the latest message (avoid duplicates)
            latest_idx = len(self.short_term_memory) - 1
            if latest_idx not in top_k_indices:
                top_k_messages.append(self.short_term_memory[latest_idx])
            
            return top_k_messages

        return list(self.short_term_memory)[-k:]
    
    def get_combined_context(self, query_embedding, short_k=3, long_k=3, threshold=0.0):
        """Get both short-term and long-term context"""
        return {
            "short_term": self.query_short_term(query_embedding, k=short_k, threshold=threshold),
            "long_term": self.query_long_term(query_embedding, k=long_k)
        }
    
    def clear_short_term(self):
        """Start new session"""
        self.short_term_memory.clear()