import faiss
import numpy as np
import pickle
from pathlib import Path
from datetime import datetime
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple
# from qdrant_client import QdrantClient
# from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, Range

class VectorStore(ABC):
    """Abstract base class for vector storage backends"""
    
    @abstractmethod
    def add(self, id: str, vector: np.ndarray, metadata: Dict[str, Any]) -> bool:
        """Add a vector with metadata"""
        pass
    
    @abstractmethod
    def search(self, query_vector: np.ndarray, k: int = 5, filters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Search for similar vectors"""
        pass
    
    @abstractmethod
    def delete(self, ids: List[str]) -> int:
        """Delete vectors by IDs. Returns number deleted."""
        pass
    
    @abstractmethod
    def count(self) -> int:
        """Get total number of vectors"""
        pass
    
    @abstractmethod
    def get_by_id(self, id: str) -> Dict[str, Any]:
        """Retrieve vector and metadata by ID"""
        pass
    
    @abstractmethod
    def update_metadata(self, id: str, metadata: Dict[str, Any]) -> bool:
        """Update metadata for a vector"""
        pass
    
    @abstractmethod
    def clear(self) -> bool:
        """Clear all vectors"""
        pass


class QdrantVectorStore(VectorStore):
    """Qdrant implementation of VectorStore"""
    
    def __init__(self, embedding_dim: int, collection_name: str = "conversations", data_dir: str = "data"):
        self.embedding_dim = embedding_dim
        self.collection_name = collection_name
        
        # Initialize Qdrant client (local persistent storage)
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        self.client = QdrantClient(path=str(self.data_dir / "qdrant_db"))
        self._initialize_collection()
    
    def _initialize_collection(self):
        """Create collection if it doesn't exist"""
        collections = self.client.get_collections().collections
        collection_names = [c.name for c in collections]
        
        if self.collection_name not in collection_names:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedding_dim,
                    distance=Distance.COSINE
                )
            )
    
    def add(self, id: str, vector: np.ndarray, metadata: Dict[str, Any]) -> bool:
        """Add vector with metadata to Qdrant"""
        try:
            point = PointStruct(
                id=id,
                vector=vector.tolist() if isinstance(vector, np.ndarray) else vector,
                payload=metadata
            )
            
            self.client.upsert(
                collection_name=self.collection_name,
                points=[point]
            )
            return True
        except Exception as e:
            print(f"Error adding to Qdrant: {e}")
            return False
    
    def search(self, query_vector: np.ndarray, k: int = 5, filters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Search for similar vectors with optional filters"""
        search_filter = None
        
        if filters:
            conditions = []
            for key, value in filters.items():
                if isinstance(value, dict) and 'gte' in value:
                    # Range filter
                    conditions.append(
                        FieldCondition(key=key, range=Range(gte=value['gte']))
                    )
                elif isinstance(value, dict) and 'lte' in value:
                    conditions.append(
                        FieldCondition(key=key, range=Range(lte=value['lte']))
                    )
                else:
                    # Exact match
                    conditions.append(
                        FieldCondition(key=key, match={"value": value})
                    )
            
            if conditions:
                search_filter = Filter(must=conditions)
        
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector.tolist() if isinstance(query_vector, np.ndarray) else query_vector,
            limit=k,
            query_filter=search_filter
        )
        
        return [
            {
                "id": str(r.id),
                "score": r.score,
                "metadata": r.payload
            }
            for r in results
        ]
    
    def delete(self, ids: List[str]) -> int:
        """Delete vectors by IDs"""
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=ids
            )
            return len(ids)
        except Exception as e:
            print(f"Error deleting from Qdrant: {e}")
            return 0
    
    def count(self) -> int:
        """Get total number of vectors"""
        return self.client.count(collection_name=self.collection_name).count
    
    def get_by_id(self, id: str) -> Dict[str, Any]:
        """Retrieve vector and metadata by ID"""
        results = self.client.retrieve(
            collection_name=self.collection_name,
            ids=[id],
            with_payload=True,
            with_vectors=True
        )
        
        if not results:
            return None
        
        point = results[0]
        return {
            "id": str(point.id),
            "vector": point.vector,
            "metadata": point.payload
        }
    
    def update_metadata(self, id: str, metadata: Dict[str, Any]) -> bool:
        """Update metadata for a vector"""
        try:
            self.client.set_payload(
                collection_name=self.collection_name,
                payload=metadata,
                points=[id]
            )
            return True
        except Exception as e:
            print(f"Error updating metadata: {e}")
            return False
    
    def clear(self) -> bool:
        """Clear all vectors"""
        try:
            self.client.delete_collection(collection_name=self.collection_name)
            self._initialize_collection()
            return True
        except Exception as e:
            print(f"Error clearing collection: {e}")
            return False
    
    def get_all(self, limit: int = 1000) -> List[Dict[str, Any]]:
        """Get all vectors (useful for cleanup operations)"""
        results, _ = self.client.scroll(
            collection_name=self.collection_name,
            limit=limit,
            with_payload=True,
            with_vectors=False
        )
        
        return [
            {
                "id": str(r.id),
                "metadata": r.payload
            }
            for r in results
        ]

class FaissVectorStore(VectorStore):
    """FAISS implementation of VectorStore"""
    
    def __init__(self, embedding_dim: int, data_dir: str = "data"):
        self.embedding_dim = embedding_dim
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # FAISS index
        self.index = self._load_or_create_index()
        
        # Metadata store (FAISS doesn't store metadata)
        self.metadata_store = self._load_metadata()
        
        # ID mapping (FAISS uses integer IDs)
        self.id_to_index = {}
        self.index_to_id = {}
        self.next_index = 0
    
    def _load_or_create_index(self):
        """Load or create FAISS index"""
        index_path = self.data_dir / "faiss_index.bin"
        if index_path.exists():
            return faiss.read_index(str(index_path))
        return faiss.IndexFlatL2(self.embedding_dim)
    
    def _load_metadata(self):
        """Load metadata store"""
        metadata_path = self.data_dir / "metadata.pkl"
        if metadata_path.exists():
            with open(metadata_path, 'rb') as f:
                return pickle.load(f)
        return {}
    
    def _save(self):
        """Save index and metadata"""
        faiss.write_index(self.index, str(self.data_dir / "faiss_index.bin"))
        with open(self.data_dir / "metadata.pkl", 'wb') as f:
            pickle.dump(self.metadata_store, f)
        with open(self.data_dir / "id_mapping.pkl", 'wb') as f:
            pickle.dump({
                'id_to_index': self.id_to_index,
                'index_to_id': self.index_to_id,
                'next_index': self.next_index
            }, f)
    
    def add(self, id: str, vector: np.ndarray, metadata: Dict[str, Any]) -> bool:
        """Add vector to FAISS"""
        try:
            vec = np.array([vector]).astype("float32")
            
            # Map string ID to integer index
            faiss_index = self.next_index
            self.id_to_index[id] = faiss_index
            self.index_to_id[faiss_index] = id
            
            # Add to FAISS
            self.index.add(vec)
            
            # Store metadata
            self.metadata_store[id] = metadata
            
            self.next_index += 1
            self._save()
            return True
        except Exception as e:
            print(f"Error adding to FAISS: {e}")
            return False
    
    def search(self, query_vector: np.ndarray, k: int = 5, filters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Search FAISS index"""
        if self.index.ntotal == 0:
            return []
        
        query_vec = np.array([query_vector]).astype("float32")
        distances, indices = self.index.search(query_vec, min(k, self.index.ntotal))
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:  # FAISS returns -1 for empty results
                continue
            
            if idx not in self.index_to_id:
                continue
            
            string_id = self.index_to_id[idx]
            metadata = self.metadata_store.get(string_id, {})
            
            # Apply filters if provided
            if filters:
                if not self._matches_filters(metadata, filters):
                    continue
            
            # Convert L2 distance to similarity score
            similarity = 1 / (1 + dist)
            
            results.append({
                "id": string_id,
                "score": float(similarity),
                "metadata": metadata
            })
        
        return results[:k]
    
    def _matches_filters(self, metadata: Dict[str, Any], filters: Dict[str, Any]) -> bool:
        """Check if metadata matches filters"""
        for key, value in filters.items():
            if key not in metadata:
                return False
            
            if isinstance(value, dict) and 'gte' in value:
                if metadata[key] < value['gte']:
                    return False
            elif isinstance(value, dict) and 'lte' in value:
                if metadata[key] > value['lte']:
                    return False
            elif metadata[key] != value:
                return False
        
        return True
    
    def delete(self, ids: List[str]) -> int:
        """
        Delete vectors (requires rebuilding index in FAISS)
        This is expensive - Qdrant is better for deletions
        """
        # Remove from metadata
        deleted_count = 0
        for id in ids:
            if id in self.metadata_store:
                del self.metadata_store[id]
                deleted_count += 1
        
        # Rebuild index without deleted items
        self._rebuild_index()
        self._save()
        
        return deleted_count
    
    def _rebuild_index(self):
        """Rebuild FAISS index (needed for deletions)"""
        # Create new index
        new_index = faiss.IndexFlatL2(self.embedding_dim)
        new_id_to_index = {}
        new_index_to_id = {}
        
        # Re-add all remaining vectors
        current_index = 0
        for old_index, string_id in self.index_to_id.items():
            if string_id in self.metadata_store:
                # Get original vector (this is tricky with FAISS)
                # We need to store vectors separately
                metadata = self.metadata_store[string_id]
                if 'vector' in metadata:
                    vec = np.array([metadata['vector']]).astype("float32")
                    new_index.add(vec)
                    new_id_to_index[string_id] = current_index
                    new_index_to_id[current_index] = string_id
                    current_index += 1
        
        self.index = new_index
        self.id_to_index = new_id_to_index
        self.index_to_id = new_index_to_id
        self.next_index = current_index
    
    def count(self) -> int:
        """Get number of vectors"""
        return self.index.ntotal
    
    def get_by_id(self, id: str) -> Dict[str, Any]:
        """Get vector and metadata by ID"""
        if id not in self.metadata_store:
            return None
        
        return {
            "id": id,
            "metadata": self.metadata_store[id]
        }
    
    def update_metadata(self, id: str, metadata: Dict[str, Any]) -> bool:
        """Update metadata"""
        if id not in self.metadata_store:
            return False
        
        self.metadata_store[id].update(metadata)
        self._save()
        return True
    
    def clear(self) -> bool:
        """Clear all vectors"""
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.metadata_store = {}
        self.id_to_index = {}
        self.index_to_id = {}
        self.next_index = 0
        self._save()
        return True
    
    def get_all(self, limit: int = 1000) -> List[Dict[str, Any]]:
        """Get all metadata"""
        return [
            {"id": id, "metadata": metadata}
            for id, metadata in list(self.metadata_store.items())[:limit]
        ]