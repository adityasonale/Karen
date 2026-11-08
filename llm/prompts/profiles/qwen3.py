"""Qwen3 / Qwen3.5 (hybrid thinking models), served by llama-server."""
from .base import PromptProfile


class Qwen3Profile(PromptProfile):
    name = "qwen3"

    # Measured with evaluation/bench_routing.py on Qwen3.5-9B: with the
    # instructions only in the system message, the router once answered "play"
    # instead of "action", and conversation replies doubled in length and
    # volunteered things nobody asked for (an invented battery level).
    reminders = {
        "router": "Answer with one word: conversation or action.",
        "supervisor": "Return only the JSON array.",
        "conversation": "Answer the query directly and briefly. No extra commentary.",
        "memory_extraction": "Return only a JSON array.",
    }

    def request_extras(self, role: str, thinking: bool) -> dict:
        # Qwen's chat template reads enable_thinking; llama-server takes it from
        # chat_template_kwargs. Always sent: the template's default is to think.
        return {"chat_template_kwargs": {"enable_thinking": thinking}}
