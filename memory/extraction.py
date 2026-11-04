"""Turning an exchange into durable facts about the user (an LLM call)."""
import json
from typing import Callable

from utils import strip_code_fences
from utils.logger import get_logger

logger = get_logger(__name__)

# (query, response) -> raw model text, expected to be a JSON array of strings
Complete = Callable[[str, str], str]


class FactExtractor:
    def __init__(self, complete: Complete | None = None):
        if complete is None:
            # The default goes through llm-server (llm/completions.py). Imported
            # here, not at module level, so memory/ loads without an LLM client.
            from llm.completions import extract_memories
            complete = extract_memories
        self._complete = complete

    def extract(self, query: str, response: str) -> list[str]:
        """The facts worth keeping, or [] if none (or the model's output is unusable)."""
        try:
            raw = self._complete(query, response)
            parsed = json.loads(strip_code_fences(raw))
        except Exception as e:
            logger.error("Fact extraction failed: %s", e, exc_info=True)
            return []

        if not isinstance(parsed, list):
            logger.warning("Fact extraction returned %s, not a list; ignoring", type(parsed).__name__)
            return []
        return [fact.strip() for fact in parsed if isinstance(fact, str) and fact.strip()]
