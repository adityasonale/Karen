"""
Memory: the one object the rest of Karen uses to remember and recall.

Agents call these methods and never see the deque, the episodes table or how
events are built:

    memory.recent(k)                         -> str   router (k=1), supervisor (k=3)
    memory.recall(query)                     -> str   conversation's memory section
    memory.remember(query, response, route)          end of every turn
    memory.record_step(...)                          supervisor, after each action step
    memory.clear_session()

Write path: remember() appends to short-term memory. record_step() turns an
action step into an episode (memory/episodic.py) and hands the write to the
executor, so the reply is never held up by it.
"""
from typing import Protocol

from .episodic import EpisodicStore, outcome, tool_calls_from_messages
from .formatting import recall_block, recent_for_routing
from .short_term import ShortTermMemory
from utils.logger import get_logger

logger = get_logger(__name__)


class Executor(Protocol):
    def dispatch(self, fn, *args, **kwargs): ...


class Memory:

    def __init__(
        self,
        executor: Executor,
        episodic: EpisodicStore | None = None,
        *,
        short_term_size: int = 3,
        recent_episodes: int = 5,
    ):
        """
        - executor: runs episode writes off the hot path (ThreadWorker)
        - recent_episodes: how many of the latest episodes the conversation prompt sees
        """
        self._executor = executor
        self._episodic = episodic or EpisodicStore()
        self._short_term = ShortTermMemory(short_term_size)
        self._short_term_size = short_term_size
        self._recent_episodes = recent_episodes

    # ── read ────────────────────────────────────────────────────────────

    def recent(self, k: int) -> str:
        """The last k exchanges as routing-prompt text ("" if none)."""
        return recent_for_routing(self._short_term.last(k))

    def recall(self, query: str) -> str:
        """Recent actions (episodes) and recent exchanges, as the conversation prompt's memory section."""
        try:
            episodes = self._episodic.recent(self._recent_episodes)
        except Exception as e:
            # Memory is an enhancement: a failed lookup must not fail the turn.
            logger.warning("Episodic memory lookup failed: %s", e)
            episodes = []
        return recall_block(self._short_term.last(self._short_term_size), episodes)

    # ── write ───────────────────────────────────────────────────────────

    def remember(self, query: str, response: str, route: str = "conversation") -> None:
        if not response:
            return
        self._short_term.add(query, response)

    def record_step(self, agent: str, task: str, messages: list, response: str,
                    speaker_id: str | None, thread_id: str | None) -> None:
        """Log one finished action step as an episode (agent = the route that ran it)."""
        tool_calls = tool_calls_from_messages(messages)
        self._executor.dispatch(
            self._store_episode,
            agent=agent, request=task, response=response, outcome=outcome(tool_calls),
            tool_calls=tool_calls, speaker_id=speaker_id, thread_id=thread_id,
        )

    def _store_episode(self, **episode) -> None:
        """Runs on the executor."""
        try:
            self._episodic.add(**episode)
        except Exception as e:
            # Memory is an enhancement: a failed write must not fail the turn.
            logger.error("Episodic memory save failed: %s", e, exc_info=True)

    def clear_session(self) -> None:
        self._short_term.clear()
