"""
Karen's memory layer. Use Memory; the other modules are its internals.

    memory/
      memory.py        Memory: recall() · step() · remember() · clear_session()
      short_term.py    the session's last few exchanges (in process)
      turns.py         the turn log: every exchange, its action steps and their tool calls
      episodic.py      episodes (events) built from the turn log by the episode builder
      semantic.py      facts about the user, extracted from the turn log
      vectors.py       the Qdrant index of episodes and facts (SQLite holds the records)
      formatting.py    the only code that turns memory into prompt text
"""
from .memory import Memory

__all__ = ["Memory"]
