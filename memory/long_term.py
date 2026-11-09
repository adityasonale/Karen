"""
The two long-term stores. The payload layout of each Qdrant collection is
known only here; everything above works with Recalled.

- episodic: past exchanges, as "User: …\\nAssistant: …" text
- semantic: durable facts about the user, one short string each
"""
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Literal

from .vector_store import VectorStore

Embed = Callable[[str], list[float]]


@dataclass(frozen=True)
class Recalled:
    source: Literal["semantic", "episodic"]
    text: str
    score: float
    timestamp: str | None = None   # ISO time it was stored


class EpisodicStore:
    def __init__(self, store: VectorStore, embed: Embed):
        self._store = store
        self._embed = embed

    def add(self, query: str, response: str) -> bool:
        text = f"User: {query}\nAssistant: {response}"
        return self._store.add(
            vector=self._embed(text),
            metadata={"text": text, "timestamp": datetime.now().isoformat(), "source_query": query},
        )

    def search(self, query_vector, k: int) -> list[Recalled]:
        return [
            Recalled("episodic", hit["metadata"]["text"], hit["score"], hit["metadata"].get("timestamp"))
            for hit in self._store.search(query_vector, k=k)
            if hit["metadata"].get("text")
        ]


class SemanticStore:
    def __init__(self, store: VectorStore, embed: Embed):
        self._store = store
        self._embed = embed

    def add(self, facts: list[str]) -> None:
        for fact in facts:
            self._store.add(
                vector=self._embed(fact),
                metadata={"fact": fact, "timestamp": datetime.now().isoformat()},
            )

    def search(self, query_vector, k: int) -> list[Recalled]:
        return [
            Recalled("semantic", hit["metadata"]["fact"], hit["score"])
            for hit in self._store.search(query_vector, k=k)
            if hit["metadata"].get("fact")
        ]
