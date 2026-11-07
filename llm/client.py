"""
Karen's single path to an LLM: llm-server's OpenAI-compatible
/v1/chat/completions, through LangChain's ChatOpenAI.

Every call — the router, supervisor, conversation, memory extraction, and the
ReAct agents' tool-calling loops — goes through create_chat_model(). Which
model serves it is llm-server's concern; Karen only names it (e.g.
"qwen3.5-9b") in config.yaml.
"""
from langchain_openai import ChatOpenAI

from settings import LLM_CONFIG, LLM_SERVER_API_KEY


def create_chat_model(role: str = "agent", **overrides) -> ChatOpenAI:
    """
    Build a chat model for one kind of call.

    `role` selects whether that call thinks, from config.yaml (llm.thinking;
    unlisted roles use llm.thinking.default). One hybrid model serves both
    modes: thinking is switched per request through the chat template's
    `enable_thinking` flag, which llama-server reads from
    `chat_template_kwargs`. Off is the difference between a few seconds and a
    long think per call, so only roles that need to reason turn it on.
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

    # Always sent explicitly: llama-server's default for a hybrid model is to think.
    thinking = LLM_CONFIG.get("thinking") or {}
    enable_thinking = bool(thinking.get(role, thinking.get("default", False)))
    kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}

    kwargs.update(overrides)
    return ChatOpenAI(**kwargs)
