"""
The plain text-in/text-out LLM calls: the episode builder and the fact extractor. It builds its
messages from KarenPrompts and runs on a chat model configured for that role
(see create_chat_model). The agent loop calls its model directly.

Replaces the old get_llm_response(request_type, request_name, ...) string
dispatch through Karen's own HTTP LLM server.
"""
from functools import lru_cache

from llm.client import PROFILE, create_chat_model
from llm.prompts import KarenPrompts

_prompts = KarenPrompts()


@lru_cache(maxsize=None)
def _model(role: str):
    # One client per role, created on first use and reused (thread-safe:
    # memory extraction runs on ThreadWorker threads).
    return create_chat_model(role)


def _complete(role: str, system: str, user: str) -> str:
    # The prompt profile places the messages for this model (e.g. a reminder
    # line after the query); the system message itself is left unchanged.
    response = _model(role).invoke(PROFILE.messages(role, system, user))
    return response.content or ""


def build_episodes(turns: str, earlier: str) -> str:
    """Episode builder: the raw JSON text ({"episodes": [...], "skip": [...]}); memory/episodic.py parses it."""
    return _complete("episodes", *_prompts.episodes(turns, earlier))


def extract_facts(turns: str, known: str) -> str:
    """Fact extractor: the raw JSON text ({"facts": [...]}); memory/semantic.py parses it."""
    return _complete("facts", *_prompts.facts(turns, known))
