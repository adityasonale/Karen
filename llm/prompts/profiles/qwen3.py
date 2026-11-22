"""Qwen3 / Qwen3.5 (hybrid thinking models), served by llama-server."""
from .base import PromptProfile


class Qwen3Profile(PromptProfile):
    name = "qwen3"

    # On Qwen3.5-9B, instructions only in the system message were followed
    # loosely (the old router once answered "play" instead of "action"), so
    # plain calls repeat the output format after the query.
    reminders = {
        "episodes": "Return only the JSON object.",
        "facts": "Return only the JSON object.",
    }

    def request_extras(self, role: str, thinking: bool) -> dict:
        # Qwen's chat template reads enable_thinking; llama-server takes it from
        # chat_template_kwargs. Always sent: the template's default is to think.
        return {"chat_template_kwargs": {"enable_thinking": thinking}}
