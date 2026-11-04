"""The last few exchanges of the session, in process."""
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class Exchange:
    query: str
    response: str
    timestamp: datetime = field(default_factory=datetime.now)


class ShortTermMemory:
    """
    A sliding window of the most recent exchanges.

    One window per process: Karen has one user and one session at a time.
    Making it per thread_id would only change this class.
    """

    def __init__(self, size: int):
        self._exchanges: deque[Exchange] = deque(maxlen=size)

    def add(self, query: str, response: str) -> None:
        self._exchanges.append(Exchange(query, response))

    def last(self, k: int) -> list[Exchange]:
        """Up to k most recent exchanges, oldest first."""
        if k <= 0:
            return []
        return list(self._exchanges)[-k:]

    def clear(self) -> None:
        self._exchanges.clear()

    def __len__(self) -> int:
        return len(self._exchanges)
