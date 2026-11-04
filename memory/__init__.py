"""
Karen's memory layer. Use Memory; the other modules are its internals.

    memory/
      memory.py        Memory: recent() · recall() · remember() · clear_session()
      short_term.py    the session's last few exchanges (in process)
      long_term.py     episodic + semantic stores; the only code that knows their payloads
      extraction.py    FactExtractor: exchange -> durable facts (LLM call)
      formatting.py    the only code that turns memory into prompt text
      vector_store.py  VectorStore interface + Qdrant implementation
"""
from .memory import Memory

__all__ = ["Memory"]
