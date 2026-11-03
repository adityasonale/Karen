from settings import ACTIVE_PERSONALITY, INTERNAL_CAPABILITIES, EXTERNAL_SYSTEMS
from . import _karen, _friday, _eve
from ._shared import (
    karenMemoryExtractionSystem,
    karenMemoryExtractionUser,
    karenRouterSystem,
    karenRouter,
    karenSupervisorSystem,
    karenSupervisor,
    karenKnownSystems,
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
    the finished messages.
    """

    def __init__(self):
        system, self._conv_template, self._context_template = PERSONALITY_TEMPLATES.get(
            ACTIVE_PERSONALITY, PERSONALITY_TEMPLATES["karen"]
        )

        # Format the capability registry (settings.py) into the shared templates once
        known_systems = karenKnownSystems.format(
            internal="; ".join(INTERNAL_CAPABILITIES),
            external="\n".join(
                f"- {name}: {info['description']}. Provides: {'; '.join(info['capabilities'])}"
                for name, info in EXTERNAL_SYSTEMS.items()
            ),
        )
        self._system = system + "\n" + known_systems

        # Flattened capability list for the router's "this is an action" rule
        self._capabilities = "; ".join(
            cap for info in EXTERNAL_SYSTEMS.values() for cap in info["capabilities"]
        )

    def conversation(self, query: str, memory: str) -> tuple[str, str]:
        return self._system, self._conv_template.format(query=query, memory=memory)

    def conversation_with_content(self, query: str, memory: str, content: str) -> tuple[str, str]:
        return self._system, self._context_template.format(query=query, memory=memory, content=content)

    def router(self, query: str, memory: str) -> tuple[str, str]:
        return karenRouterSystem, karenRouter.format(query=query, memory=memory, capabilities=self._capabilities)

    def supervisor(self, query: str, agents: str, memory: str = "") -> tuple[str, str]:
        return karenSupervisorSystem, karenSupervisor.format(query=query, agents=agents, memory=memory)

    def memory_extraction(self, query: str, response: str) -> tuple[str, str]:
        return karenMemoryExtractionSystem, karenMemoryExtractionUser.format(query=query, response=response)
