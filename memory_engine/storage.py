import faiss
import numpy as np
import pickle
from pathlib import Path
from datetime import datetime

class VectorStore:
    """Manages FAISS vector database for conversations"""
    
    def __init__(self, embedding_dim, data_dir="data"):
        self.embedding_dim = embedding_dim
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # FAISS index
        self.index = self._load_or_create_index()
        
        # Metadata store (parallel to FAISS)
        self.metadata = self._load_metadata()
    
    def _load_or_create_index(self):
        """Load existing index or create new one"""
        index_path = self.data_dir / "faiss_index.bin"
        if index_path.exists():
            return faiss.read_index(str(index_path))
        # Your create_vdb_empty() logic
        return faiss.IndexFlatL2(self.embedding_dim)
    
    def _load_metadata(self):
        """Load metadata for stored vectors"""
        metadata_path = self.data_dir / "metadata.pkl"
        if metadata_path.exists():
            with open(metadata_path, 'rb') as f:
                return pickle.load(f)
        return []
    
    def save(self):
        """Persist index and metadata to disk"""
        faiss.write_index(self.index, str(self.data_dir / "faiss_index.bin"))
        with open(self.data_dir / "metadata.pkl", 'wb') as f:
            pickle.dump(self.metadata, f)
    
    def add_conversation(self, user_query, assistant_response, embedding):
        """
        Add conversation turn to vector store.
        This combines your add_to_vdb() logic with metadata storage.
        """
        vec = np.array([embedding]).astype("float32")
        old_count = self.index.ntotal
        
        # Add to FAISS (your original add_to_vdb logic)
        self.index.add(vec)
        
        # Store metadata
        self.metadata.append({
            "id": old_count,
            "user_query": user_query,
            "assistant_response": assistant_response,
            "timestamp": datetime.now().isoformat(),
            "embedding": embedding
        })
        
        self.save()
        return old_count
    
    def query_index(self, query_embedding, k=3):
        """
        Query the FAISS index with a given embedding.
        This is your original query_vdb() logic.
        Returns distances and indices of top-k nearest neighbors.
        """
        query_vec = np.array([query_embedding]).astype("float32")
        distances, indices = self.index.search(query_vec, k)
        return distances[0], indices[0]
    
    def get_metadata(self, indices):
        """Get metadata for given indices"""
        return [self.metadata[i] for i in indices if i < len(self.metadata)]