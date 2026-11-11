"""
The plain text-in/text-out LLM calls: router, supervisor, conversation and
the episode builder. Each builds its messages from KarenPrompts and runs on a
chat model configured for that role (see create_chat_model).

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


def classify_route(query: str, memory: str = "", capabilities: str = "") -> str:
    """
    Router: 'conversation' or 'action' (raw model text; the caller validates).
    `capabilities` is CapabilityCatalog.action_capabilities().
    """
    return _complete("router", *_prompts.router(query, memory, capabilities))


def plan_actions(query: str, agents: str, memory: str = "") -> str:
    """Supervisor: the raw plan text (JSON array of {agent, task}); the caller parses it."""
    return _complete("supervisor", *_prompts.supervisor(query, agents, memory))


def build_episodes(turns: str, earlier: str) -> str:
    """Episode builder: the raw JSON text ({"episodes": [...], "skip": [...]}); memory/episodic.py parses it."""
    return _complete("episodes", *_prompts.episodes(turns, earlier))


def converse(
    query: str, memory: str = "", content: str | None = None, known_systems: str = "", speaker: dict | None = None
) -> str:
    """
    Conversation reply, grounded in retrieved `content` when there is any.
    `known_systems` is CapabilityCatalog.known_systems(); `speaker` is
    state["speaker"] (core/identity.py), rendered into the system prompt.
    """
    identity = _prompts.identity(speaker)
    if content:
        return _complete(
            "conversation", *_prompts.conversation_with_content(query, memory, content, known_systems, identity)
        )
    return _complete("conversation", *_prompts.conversation(query, memory, known_systems, identity))
