"""
Memory: the one object the rest of Karen uses to remember and recall.

Agents call these methods and never see the deque, the turn log or how
episodes are built:

    memory.recent(k)                         -> str   router (k=1), supervisor (k=3)
    memory.recall(query)                     -> str   conversation's memory section
    memory.step(...)                         -> dict  supervisor, after each action step
    memory.remember(query, response, ...)            end of every turn (store_memory)
    memory.clear_session()

Write path: step() captures an action step as plain data, which the
supervisor keeps in graph state. remember() appends the exchange to
short-term memory and hands the turn, with its steps, to the executor for the
turn log (memory/turns.py), so the reply is never held up by the write.
Episodes are built from the turn log later (memory/episodic.py).

Read path: recall() shows the latest episodes plus older ones similar to the
query, then the action steps of turns not built into an episode yet (so what
Karen just did is never missing), then the session's recent exchanges.
"""
from typing import Protocol

from .episodic import EpisodeLog
from .formatting import recall_block, recent_for_routing
from .short_term import ShortTermMemory
from .turns import TurnLog, step
from utils.logger import get_logger

logger = get_logger(__name__)


class Executor(Protocol):
    def dispatch(self, fn, *args, **kwargs): ...


class Memory:

    def __init__(
        self,
        executor: Executor,
        turns: TurnLog | None = None,
        episodes: EpisodeLog | None = None,
        *,
        embed=None,
        short_term_size: int = 3,
        recent_episodes: int = 3,
        similar_episodes: int = 3,
        similarity_threshold: float = 0.3,
        recent_steps: int = 5,
    ):
        """
        - executor: runs turn-log writes off the hot path (ThreadWorker)
        - embed(text) -> vector: the embedding model, to match episodes to the
          query (without it, recall is by recency only)
        - recent_episodes: how many of the latest episodes the conversation prompt sees
        - similar_episodes, similarity_threshold: up to this many older episodes
          like the query, at or above this cosine similarity
        - recent_steps: how many action steps of not-yet-built turns it sees
        """
        self._executor = executor
        self._turns = turns or TurnLog()
        self._episodes = episodes or EpisodeLog(embed=embed)
        self._short_term = ShortTermMemory(short_term_size)
        self._short_term_size = short_term_size
        self._recent_episodes = recent_episodes
        self._similar_episodes = similar_episodes
        self._similarity_threshold = similarity_threshold
        self._recent_steps = recent_steps

    # ── read ────────────────────────────────────────────────────────────

    def recent(self, k: int) -> str:
        """The last k exchanges as routing-prompt text ("" if none)."""
        return recent_for_routing(self._short_term.last(k))

    def recall(self, query: str) -> str:
        """Recent and related episodes, actions not in an episode yet, and recent exchanges: the conversation prompt's memory section."""
        try:
            episodes = self._episodes.recall(query, self._recent_episodes, self._similar_episodes,
                                             self._similarity_threshold)
            steps = self._turns.recent_steps(self._recent_steps, unprocessed_only=True)
        except Exception as e:
            # Memory is an enhancement: a failed lookup must not fail the turn.
            logger.warning("Episodic memory lookup failed: %s", e)
            episodes, steps = [], []
        return recall_block(self._short_term.last(self._short_term_size), episodes, steps)

    # ── write ───────────────────────────────────────────────────────────

    def step(self, agent: str, task: str | None, messages: list, response: str | None) -> dict:
        """One finished action step as plain data (agent = the route that ran it); goes into remember()."""
        return step(agent, task, messages, response)

    def remember(self, query: str, response: str, route: str = "conversation", steps: list[dict] = (),
                 speaker_id: str | None = None, thread_id: str | None = None) -> None:
        if not response:
            return
        self._short_term.add(query, response)
        self._executor.dispatch(
            self._store_turn,
            route=route, query=query, response=response, steps=list(steps),
            speaker_id=speaker_id, thread_id=thread_id,
        )

    def _store_turn(self, **turn) -> None:
        """Runs on the executor."""
        try:
            self._turns.add(**turn)
        except Exception as e:
            # Memory is an enhancement: a failed write must not fail the turn.
            logger.error("Turn log save failed: %s", e, exc_info=True)

    def clear_session(self) -> None:
        self._short_term.clear()
