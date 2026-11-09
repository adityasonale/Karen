"""
Memory: the one object the rest of Karen uses to remember and recall.

Agents call four methods and never see the deque, Qdrant, payload layouts or
the extraction prompt:

    memory.recent(k)                         -> str   router (k=1), supervisor (k=3)
    memory.recall(query)                     -> str   conversation's memory section
    memory.remember(query, response, route)          end of every turn
    memory.clear_session()

Write path: remember() appends to short-term memory at once, then hands the
long-term work (embed + store the exchange, extract + store facts) to the
executor, so the reply is never held up by it.
"""
from datetime import datetime
from typing import Protocol

from .extraction import FactExtractor
from .formatting import recall_block, recent_for_routing
from .long_term import Embed, EpisodicStore, Recalled, SemanticStore
from .short_term import ShortTermMemory
from .vector_store import QdrantVectorStore
from utils.logger import get_logger

logger = get_logger(__name__)


def _stored_at_or_after(timestamp: str | None, start: datetime) -> bool:
    if not timestamp:
        return False
    try:
        return datetime.fromisoformat(timestamp) >= start
    except ValueError:
        return False


class Executor(Protocol):
    def dispatch(self, fn, *args, **kwargs): ...


class Memory:

    def __init__(
        self,
        embed: Embed,
        embedding_dim: int,
        qdrant_client,
        executor: Executor,
        extractor: FactExtractor | None = None,
        *,
        short_term_size: int = 3,
        semantic_k: int = 5,
        episodic_k: int = 5,
        min_score: float = 0.35,
        min_query_words: int = 4,
    ):
        """
        - embed: text -> vector (shared with document retrieval)
        - executor: runs long-term writes off the hot path (ThreadWorker)
        - min_score: relevance floor; weaker long-term hits are dropped as noise
        - min_query_words: conversation turns shorter than this ("hi",
          "thanks") are not stored long-term; action turns always are
        """
        self._embed = embed
        self._executor = executor
        self._extractor = extractor or FactExtractor()

        self._short_term = ShortTermMemory(short_term_size)
        self._episodic = EpisodicStore(QdrantVectorStore(qdrant_client, embedding_dim, "episodic"), embed)
        self._semantic = SemanticStore(QdrantVectorStore(qdrant_client, embedding_dim, "semantic"), embed)

        self._short_term_size = short_term_size
        self._semantic_k = semantic_k
        self._episodic_k = episodic_k
        self._min_score = min_score
        self._min_query_words = min_query_words

    # ── read ────────────────────────────────────────────────────────────

    def recent(self, k: int) -> str:
        """The last k exchanges as routing-prompt text ("" if none)."""
        return recent_for_routing(self._short_term.last(k))

    def recall(self, query: str) -> str:
        """Recent exchanges plus relevant long-term memory, as the conversation prompt's memory section."""
        recent = self._short_term.last(self._short_term_size)
        recalled = self._search_long_term(query)
        if recent:
            # Episodes stored since the oldest exchange in the window are already
            # in "Recent conversation"; recalling them again only duplicates
            # them (or brings back a wrong answer the user is now correcting).
            window_start = recent[0].timestamp
            recalled = [r for r in recalled if not (r.source == "episodic" and _stored_at_or_after(r.timestamp, window_start))]
        return recall_block(recent, recalled)

    def _search_long_term(self, query: str) -> list[Recalled]:
        try:
            vector = self._embed(query)
            hits = self._semantic.search(vector, self._semantic_k) + self._episodic.search(vector, self._episodic_k)
        except Exception as e:
            # Memory is an enhancement: a failed lookup must not fail the turn.
            logger.warning("Long-term memory lookup failed: %s", e)
            return []
        return [hit for hit in hits if hit.score >= self._min_score]

    # ── write ───────────────────────────────────────────────────────────

    def remember(self, query: str, response: str, route: str = "conversation") -> None:
        if not response:
            return

        self._short_term.add(query, response)

        if route == "conversation" and len(query.split()) < self._min_query_words:
            logger.debug("Skipping long-term memory for trivial exchange: %r", query)
            return

        self._executor.dispatch(self._store_long_term, query, response)

    def _store_long_term(self, query: str, response: str) -> None:
        """Runs on the executor."""
        try:
            self._episodic.add(query, response)
        except Exception as e:
            logger.error("Episodic memory save failed: %s", e, exc_info=True)

        facts = self._extractor.extract(query, response)
        if facts:
            try:
                self._semantic.add(facts)
            except Exception as e:
                logger.error("Semantic memory save failed: %s", e, exc_info=True)

    def clear_session(self) -> None:
        self._short_term.clear()
