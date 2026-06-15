import uuid

import numpy as np
from pathlib import Path
from abc import ABC, abstractmethod
from typing import List, Dict, Any
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, Range


class VectorStore(ABC):
    """Abstract base class for vector storage backends"""

    @abstractmethod
    def add(self, id: str, vector: np.ndarray, metadata: Dict[str, Any]) -> bool:
        pass

    @abstractmethod
    def search(self, query_vector: np.ndarray, k: int = 5, filters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        pass

    @abstractmethod
    def delete(self, ids: List[str]) -> int:
        pass

    @abstractmethod
    def count(self) -> int:
        pass

    @abstractmethod
    def get_by_id(self, id: str) -> Dict[str, Any]:
        pass

    @abstractmethod
    def update_metadata(self, id: str, metadata: Dict[str, Any]) -> bool:
        pass

    @abstractmethod
    def clear(self) -> bool:
        pass


class QdrantVectorStore(VectorStore):
    """Qdrant implementation of VectorStore"""

    def __init__(self, client, embedding_dim: int, collection_name: str = "conversations", data_dir: str = "data"):
        self.embedding_dim = embedding_dim
        self.collection_name = collection_name
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        self.client = client
        self._initialize_collection()

    def _initialize_collection(self):
        collections = self.client.get_collections().collections
        if self.collection_name not in [c.name for c in collections]:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.embedding_dim, distance=Distance.COSINE),
            )

    def add(self, vector: np.ndarray, metadata: Dict[str, Any]) -> bool:
        try:
            point = PointStruct(
                id=str(uuid.uuid4()),
                vector=vector.tolist() if isinstance(vector, np.ndarray) else vector,
                payload=metadata,
            )
            self.client.upsert(collection_name=self.collection_name, points=[point])
            return True
        except Exception as e:
            print(f"Error adding to Qdrant: {e}")
            return False

    def search(self, query_vector: np.ndarray, k: int = 5, filters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        search_filter = None
        if filters:
            conditions = []
            for key, value in filters.items():
                if isinstance(value, dict) and 'gte' in value:
                    conditions.append(FieldCondition(key=key, range=Range(gte=value['gte'])))
                elif isinstance(value, dict) and 'lte' in value:
                    conditions.append(FieldCondition(key=key, range=Range(lte=value['lte'])))
                else:
                    conditions.append(FieldCondition(key=key, match={"value": value}))
            if conditions:
                search_filter = Filter(must=conditions)

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector.tolist() if isinstance(query_vector, np.ndarray) else query_vector,
            limit=k,
            query_filter=search_filter,
        ).points

        return [{"id": str(r.id), "score": r.score, "metadata": r.payload} for r in results]

    def delete(self, ids: List[str]) -> int:
        try:
            self.client.delete(collection_name=self.collection_name, points_selector=ids)
            return len(ids)
        except Exception as e:
            print(f"Error deleting from Qdrant: {e}")
            return 0

    def count(self) -> int:
        return self.client.count(collection_name=self.collection_name).count

    def get_by_id(self, id: str) -> Dict[str, Any]:
        results = self.client.retrieve(
            collection_name=self.collection_name,
            ids=[id],
            with_payload=True,
            with_vectors=True,
        )
        if not results:
            return None
        point = results[0]
        return {"id": str(point.id), "vector": point.vector, "metadata": point.payload}

    def update_metadata(self, id: str, metadata: Dict[str, Any]) -> bool:
        try:
            self.client.set_payload(
                collection_name=self.collection_name,
                payload=metadata,
                points=[id],
            )
            return True
        except Exception as e:
            print(f"Error updating metadata: {e}")
            return False

    def clear(self) -> bool:
        try:
            self.client.delete_collection(collection_name=self.collection_name)
            self._initialize_collection()
            return True
        except Exception as e:
            print(f"Error clearing collection: {e}")
            return False

    def get_all(self, limit: int = 1000) -> List[Dict[str, Any]]:
        results, _ = self.client.scroll(
            collection_name=self.collection_name,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return [{"id": str(r.id), "metadata": r.payload} for r in results]
