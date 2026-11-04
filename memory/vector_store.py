"""
Vector storage behind the long-term memory stores.

VectorStore is the interface the stores depend on; QdrantVectorStore is the
implementation. Nothing outside memory/ should import either: callers go
through Memory (memory/memory.py).
"""
import uuid
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from qdrant_client.models import Distance, FieldCondition, Filter, PointStruct, Range, VectorParams

from utils.logger import get_logger

logger = get_logger(__name__)


def _as_list(vector) -> list[float]:
    return vector.tolist() if isinstance(vector, np.ndarray) else list(vector)


class VectorStore(ABC):
    """One collection of vectors, each with a metadata payload."""

    @abstractmethod
    def add(self, vector, metadata: dict[str, Any]) -> bool: ...

    @abstractmethod
    def search(self, query_vector, k: int = 5, filters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """[{"id", "score", "metadata"}, ...], best first."""

    @abstractmethod
    def delete(self, ids: list[str]) -> int: ...

    @abstractmethod
    def count(self) -> int: ...

    @abstractmethod
    def get_by_id(self, id: str) -> dict[str, Any] | None: ...

    @abstractmethod
    def update_metadata(self, id: str, metadata: dict[str, Any]) -> bool: ...

    @abstractmethod
    def clear(self) -> bool: ...


class QdrantVectorStore(VectorStore):
    """A Qdrant collection (cosine distance), created on first use."""

    def __init__(self, client, embedding_dim: int, collection_name: str):
        self.client = client
        self.embedding_dim = embedding_dim
        self.collection_name = collection_name
        self._initialize_collection()

    def _initialize_collection(self) -> None:
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.embedding_dim, distance=Distance.COSINE),
            )

    def add(self, vector, metadata: dict[str, Any]) -> bool:
        try:
            point = PointStruct(id=str(uuid.uuid4()), vector=_as_list(vector), payload=metadata)
            self.client.upsert(collection_name=self.collection_name, points=[point])
            return True
        except Exception as e:
            logger.error("Qdrant add to '%s' failed: %s", self.collection_name, e)
            return False

    def search(self, query_vector, k: int = 5, filters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        search_filter = None
        if filters:
            conditions = []
            for key, value in filters.items():
                if isinstance(value, dict) and "gte" in value:
                    conditions.append(FieldCondition(key=key, range=Range(gte=value["gte"])))
                elif isinstance(value, dict) and "lte" in value:
                    conditions.append(FieldCondition(key=key, range=Range(lte=value["lte"])))
                else:
                    conditions.append(FieldCondition(key=key, match={"value": value}))
            if conditions:
                search_filter = Filter(must=conditions)

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=_as_list(query_vector),
            limit=k,
            query_filter=search_filter,
        ).points
        return [{"id": str(r.id), "score": r.score, "metadata": r.payload} for r in results]

    def delete(self, ids: list[str]) -> int:
        try:
            self.client.delete(collection_name=self.collection_name, points_selector=ids)
            return len(ids)
        except Exception as e:
            logger.error("Qdrant delete from '%s' failed: %s", self.collection_name, e)
            return 0

    def count(self) -> int:
        return self.client.count(collection_name=self.collection_name).count

    def get_by_id(self, id: str) -> dict[str, Any] | None:
        results = self.client.retrieve(
            collection_name=self.collection_name, ids=[id], with_payload=True, with_vectors=True,
        )
        if not results:
            return None
        point = results[0]
        return {"id": str(point.id), "vector": point.vector, "metadata": point.payload}

    def update_metadata(self, id: str, metadata: dict[str, Any]) -> bool:
        try:
            self.client.set_payload(collection_name=self.collection_name, payload=metadata, points=[id])
            return True
        except Exception as e:
            logger.error("Qdrant metadata update in '%s' failed: %s", self.collection_name, e)
            return False

    def clear(self) -> bool:
        try:
            self.client.delete_collection(collection_name=self.collection_name)
            self._initialize_collection()
            return True
        except Exception as e:
            logger.error("Qdrant clear of '%s' failed: %s", self.collection_name, e)
            return False

    def get_all(self, limit: int = 1000) -> list[dict[str, Any]]:
        results, _ = self.client.scroll(
            collection_name=self.collection_name, limit=limit, with_payload=True, with_vectors=False,
        )
        return [{"id": str(r.id), "metadata": r.payload} for r in results]
