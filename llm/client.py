"""
Karen's single path to an LLM: llm-server's OpenAI-compatible
/v1/chat/completions, through LangChain's ChatOpenAI.

Every call — the router, supervisor, conversation, memory extraction, and the
ReAct agents' tool-calling loops — goes through create_chat_model(). Which
model serves it is llm-server's concern; Karen only names it (e.g.
"qwen3.5-9b") in config.yaml.
"""
from langchain_openai import ChatOpenAI

from llm.prompts.profiles import get_profile
from settings import LLM_CONFIG, LLM_SERVER_API_KEY

# How the configured model wants its prompts (config.yaml llm.prompt_profile).
PROFILE = get_profile(LLM_CONFIG.get("prompt_profile"))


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

    thinking = LLM_CONFIG.get("thinking") or {}
    enable_thinking = bool(thinking.get(role, thinking.get("default", False)))
    extras = PROFILE.request_extras(role, enable_thinking)
    if extras:
        kwargs["extra_body"] = extras

    kwargs.update(overrides)
    return ChatOpenAI(**kwargs)
