from settings import ACTIVE_PERSONALITY
from . import _karen, _friday, _eve
from ._shared import (
    karenMemoryExtractionSystem,
    karenMemoryExtractionUser,
    karenRouterSystem,
    karenRouter,
    karenSupervisorSystem,
    karenSupervisor,
)

# (system_prompt, user_conversation_template, user_context_template)
PERSONALITY_TEMPLATES: dict = {
    "karen":  (_karen.system,  _karen.user_conversation,  _karen.user_context),
    "friday": (_friday.system, _friday.user_conversation, _friday.user_context),
    "eve":    (_eve.system,    _eve.user_conversation,    _eve.user_context),
}


class KarenPrompts:
    """
    Builds the (system, user) message pair for every non-agent LLM call:
    router, supervisor, conversation and memory extraction. ReAct agents keep
    their own system prompts in _shared.py.

    Prompts live here, in Karen — llm-server is prompt-agnostic and only sees
    the finished messages. What Karen can do (`known_systems`, `capabilities`)
    is passed in per call from core.capabilities.CapabilityCatalog, so it always
    matches the live MCP tools.
    """

    def __init__(self):
        self._persona, self._conv_template, self._context_template = PERSONALITY_TEMPLATES.get(
            ACTIVE_PERSONALITY, PERSONALITY_TEMPLATES["karen"]
        )

    def conversation(self, query: str, memory: str, known_systems: str) -> tuple[str, str]:
        return self._persona + "\n" + known_systems, self._conv_template.format(query=query, memory=memory)

    def conversation_with_content(self, query: str, memory: str, content: str, known_systems: str) -> tuple[str, str]:
        return (
            self._persona + "\n" + known_systems,
            self._context_template.format(query=query, memory=memory, content=content),
        )

    def router(self, query: str, memory: str, capabilities: str) -> tuple[str, str]:
        return karenRouterSystem, karenRouter.format(query=query, memory=memory, capabilities=capabilities or "none")

    def supervisor(self, query: str, agents: str, memory: str = "") -> tuple[str, str]:
        return karenSupervisorSystem, karenSupervisor.format(query=query, agents=agents, memory=memory)

    def memory_extraction(self, query: str, response: str) -> tuple[str, str]:
        return karenMemoryExtractionSystem, karenMemoryExtractionUser.format(query=query, response=response)
