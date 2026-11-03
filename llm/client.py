"""
Karen's single path to an LLM: llm-server's OpenAI-compatible
/v1/chat/completions, through LangChain's ChatOpenAI.

Every call — the router, supervisor, conversation, memory extraction, and the
ReAct agents' tool-calling loops — goes through create_chat_model(). Which
model serves it is llm-server's concern; Karen only names it (e.g.
"llamacpp/bonsai-27b") in config.yaml.
"""
from langchain_openai import ChatOpenAI

from settings import LLM_CONFIG, LLM_SERVER_API_KEY


def create_chat_model(role: str = "agent", **overrides) -> ChatOpenAI:
    """
    Build a chat model for one kind of call.

    `role` selects that call's reasoning effort from config.yaml
    (llm.reasoning_effort). Quick classification calls run with thinking off
    ("none"); on a local reasoning model that is the difference between ~2s and
    tens of seconds per call. A role with no entry uses the model's default.
    """
    if not LLM_SERVER_API_KEY:
        raise RuntimeError(
            "LLM_SERVER_API_KEY is not set — add one of llm-server's API_KEYS to Karen's .env."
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

    reasoning_effort = (LLM_CONFIG.get("reasoning_effort") or {}).get(role)
    if reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort

    kwargs.update(overrides)
    return ChatOpenAI(**kwargs)
