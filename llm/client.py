"""
Karen's single path to an LLM: llm-server's OpenAI-compatible
/v1/chat/completions, through LangChain's ChatOpenAI.

Every call — the agent loop, research, and the episode builder — goes
through create_chat_model(). Which
model serves it is llm-server's concern; Karen only names it (e.g.
"qwen3.5-9b") in config.yaml.

Each request carries gateway metadata for traces (Argus): the call's role as
its name and tag, and the conversation it belongs to as session_id (set by
llm_session()). The gateway's key adds the project tag.
"""
from contextlib import contextmanager
from contextvars import ContextVar

from langchain_openai import ChatOpenAI

from llm.prompts.profiles import get_profile
from settings import LLM_CONFIG, LLM_SERVER_API_KEY

# How the configured model wants its prompts (config.yaml llm.prompt_profile).
PROFILE = get_profile(LLM_CONFIG.get("prompt_profile"))

# The conversation the current calls belong to; None outside one (background tasks).
_SESSION: ContextVar[str | None] = ContextVar("llm_session", default=None)


@contextmanager
def llm_session(session_id: str):
    """Tag every LLM call made inside this block with session_id."""
    token = _SESSION.set(session_id)
    try:
        yield
    finally:
        _SESSION.reset(token)


class _GatewayChatModel(ChatOpenAI):
    role: str = "agent"

    def _get_request_payload(self, input_, *, stop=None, **kwargs) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        metadata = {"generation_name": self.role, "tags": [f"role:{self.role}"]}
        if session := _SESSION.get():
            metadata["session_id"] = session
        payload["metadata"] = metadata
        return payload


def create_chat_model(role: str = "agent", **overrides) -> ChatOpenAI:
    """
    Build a chat model for one kind of call.

    `role` selects whether that call thinks, from config.yaml (llm.thinking;
    unlisted roles use llm.thinking.default). How thinking is switched is the
    model's business, so the prompt profile supplies the request fields
    (qwen3: chat_template_kwargs.enable_thinking, which llama-server applies
    to the chat template). Off is the difference between a few seconds and a
    long think per call, so only roles that need to reason turn it on.
    """
    if not LLM_SERVER_API_KEY:
        raise RuntimeError(
            "LLM_SERVER_API_KEY is not set — add Karen's gateway key to Karen's .env."
        )

    kwargs = {
        "base_url": LLM_CONFIG["base_url"],
        "api_key": LLM_SERVER_API_KEY,
        "model": LLM_CONFIG["model"],
        "temperature": LLM_CONFIG.get("temperature", 0),
        "timeout": LLM_CONFIG.get("timeout", 300),
        # ChatOpenAI retries connection errors, 429 and 5xx with backoff —
        # including llm-server's 503 when the local model is busy.
        "max_retries": LLM_CONFIG.get("max_retries", 2),
    }

    thinking = LLM_CONFIG.get("thinking") or {}
    enable_thinking = bool(thinking.get(role, thinking.get("default", False)))
    extras = PROFILE.request_extras(role, enable_thinking)
    if extras:
        kwargs["extra_body"] = extras

    kwargs.update(overrides)
    return _GatewayChatModel(role=role, **kwargs)
