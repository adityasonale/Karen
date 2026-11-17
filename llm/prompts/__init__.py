from settings import ACTIVE_PERSONALITY
from . import _karen, _friday, _eve
from ._shared import (
    karenIdentity,
    karenIdentityUnnamed,
    karenIdentityWho,
    karenRouterSystem,
    karenRouter,
    karenSupervisorSystem,
    karenSupervisor,
    karenEpisodesSystem,
    karenEpisodes,
    karenLoopRules,
    karenLoop,
)

# (system_prompt, reply_rules, user_conversation_template, user_context_template, address_rules, term_of_address)
PERSONALITY_TEMPLATES: dict = {
    "karen":  (_karen.system,  _karen.rules,  _karen.user_conversation,  _karen.user_context,  _karen.address,  _karen.term_of_address),
    "friday": (_friday.system, _friday.rules, _friday.user_conversation, _friday.user_context, _friday.address, _friday.term_of_address),
    "eve":    (_eve.system,    _eve.rules,    _eve.user_conversation,    _eve.user_context,    _eve.address,    _eve.term_of_address),
}


class KarenPrompts:
    """
    Builds the (system, user) message pair for every non-agent LLM call:
    router, supervisor, conversation and the episode builder. ReAct agents keep
    their own system prompts in _shared.py.

    Prompts live here, in Karen — llm-server is prompt-agnostic and only sees
    the finished messages. What Karen can do (`known_systems`, `capabilities`)
    is passed in per call from core.capabilities.CapabilityCatalog, so it always
    matches the live MCP tools.

    Layout, the standard system/user split: the system message is who the
    model is and how it behaves (persona, rules, output format, capabilities,
    agent list, who it's talking to); the user message is this turn's data
    (memory, content), with the query last. A side benefit: the system message
    stays the same from turn to turn, so llama-server reuses it from its cache.
    """

    def __init__(self):
        (self._persona, self._rules, self._conv_template, self._context_template,
         self._address, self._term_of_address) = PERSONALITY_TEMPLATES.get(
            ACTIVE_PERSONALITY, PERSONALITY_TEMPLATES["karen"]
        )

    def identity(self, speaker: dict | None) -> str:
        """
        The "who you are talking to" block for a speaker (core.identity.Profile.as_state()),
        in this persona's way of addressing them. "" when no speaker is known.
        """
        if not speaker:
            return ""
        relationship = speaker.get("relationship", "guest")
        if relationship not in karenIdentityWho:
            relationship = "guest"
        name = speaker.get("name") or karenIdentityUnnamed[relationship]
        return karenIdentity.format(
            who=karenIdentityWho[relationship].format(name=name),
            address=self._address[relationship],
        )

    def term_of_address(self, speaker: dict | None) -> str:
        """How this persona addresses the speaker in a fixed reply ("Boss", "love", or "")."""
        if not speaker:
            return ""
        return self._term_of_address.get(speaker.get("relationship", "guest"), "")

    def _persona_system(self, identity: str, known_systems: str) -> str:
        # Most stable first: persona and rules never change, known systems only
        # when Veronica connects or disconnects, identity when the speaker changes.
        return "\n".join(part for part in (self._persona, self._rules, known_systems, identity) if part)

    def conversation(self, query: str, memory: str, known_systems: str, identity: str = "") -> tuple[str, str]:
        return self._persona_system(identity, known_systems), self._conv_template.format(query=query, memory=memory)

    def conversation_with_content(
        self, query: str, memory: str, content: str, known_systems: str, identity: str = ""
    ) -> tuple[str, str]:
        return (
            self._persona_system(identity, known_systems),
            self._context_template.format(query=query, memory=memory, content=content),
        )

    def router(self, query: str, memory: str, capabilities: str) -> tuple[str, str]:
        return karenRouterSystem.format(capabilities=capabilities or "none"), karenRouter.format(query=query, memory=memory)

    def supervisor(self, query: str, agents: str, memory: str = "") -> tuple[str, str]:
        return karenSupervisorSystem.format(agents=agents), karenSupervisor.format(query=query, memory=memory)

    def loop(self, query: str, memory: str, today: str, roots: str, known_systems: str,
             identity: str = "") -> tuple[str, str]:
        """The single agent loop: persona + reply rules + tool rules; today, memory and the query as the user turn."""
        system = "\n".join(part for part in (self._persona, self._rules, karenLoopRules.format(roots=roots),
                                             known_systems, identity) if part)
        memory = f"Memory:\n{memory}\n\n" if memory else ""
        return system, karenLoop.format(today=today, memory=memory, query=query)

    def episodes(self, turns: str, earlier: str) -> tuple[str, str]:
        return karenEpisodesSystem.format(), karenEpisodes.format(turns=turns, earlier=earlier)


_default_prompts = KarenPrompts()


def with_identity(system_prompt: str, speaker: dict | None) -> str:
    """An agent's system prompt with the speaker's identity block appended (unchanged if no speaker)."""
    identity = _default_prompts.identity(speaker)
    return f"{system_prompt}\n{identity}" if identity else system_prompt


def addressed(text: str, speaker: dict | None, **fields) -> str:
    """
    A fixed (non-LLM) reply addressed to the speaker. `text` marks the spot
    with {addr}: "Email tools are unavailable{addr}." becomes "..., Boss." for
    the owner and "...unavailable." for a guest. Other {fields} are filled too.
    """
    term = _default_prompts.term_of_address(speaker)
    return text.format(addr=f", {term}" if term else "", **fields)
