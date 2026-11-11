"""
Karen's memory layer. Use Memory; the other modules are its internals.

    memory/
      memory.py        Memory: recent() · recall() · remember() · record_step() · clear_session()
      short_term.py    the session's last few exchanges (in process)
      episodic.py      what Karen did: one episode per action step + its tool calls (two tables)
      formatting.py    the only code that turns memory into prompt text
"""
from .memory import Memory

__all__ = ["Memory"]
