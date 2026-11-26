from settings import ACTIVE_PERSONALITY
from . import _karen, _friday, _eve
from ._shared import (
    karenIdentity,
    karenIdentityUnnamed,
    karenIdentityWho,
    karenEpisodesSystem,
    karenEpisodes,
    karenFactsSystem,
    karenFacts,
    karenLoopRules,
    karenLoop,
)

# (system_prompt, reply_rules, address_rules, term_of_address)
PERSONALITY_TEMPLATES: dict = {
    "karen":  (_karen.system,  _karen.rules,  _karen.address,  _karen.term_of_address),
    "friday": (_friday.system, _friday.rules, _friday.address, _friday.term_of_address),
    "eve":    (_eve.system,    _eve.rules,    _eve.address,    _eve.term_of_address),
}


class KarenPrompts:
    """
    Builds the (system, user) message pair for the single agent loop and the
    episode builder. The research agent keeps its own prompts in _shared.py.

    Prompts live here, in Karen — llm-server is prompt-agnostic and only sees
    the finished messages. What Karen can do (`known_systems`, `capabilities`)
    is passed in per call from core.capabilities.CapabilityCatalog, so it always
    matches the live MCP tools.

    Layout, the standard system/user split: the system message is who the
    model is and how it behaves (persona, rules, tool rules, capabilities,
    who it's talking to); the user message is this turn's data (today,
    memory), with the query last. A side benefit: the system message
    stays the same from turn to turn, so llama-server reuses it from its cache.
    """

    def __init__(self):
        (self._persona, self._rules, self._address, self._term_of_address) = PERSONALITY_TEMPLATES.get(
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

    def loop(self, query: str, memory: str, now: str, roots: str, known_systems: str,
             identity: str = "") -> tuple[str, str]:
        """The single agent loop: persona + reply rules + tool rules; the date and time, memory and the query as the user turn."""
        system = "\n".join(part for part in (self._persona, self._rules, karenLoopRules.format(roots=roots),
                                             known_systems, identity) if part)
        memory = f"Memory:\n{memory}\n\n" if memory else ""
        return system, karenLoop.format(now=now, memory=memory, query=query)

    def episodes(self, turns: str, earlier: str) -> tuple[str, str]:
        return karenEpisodesSystem.format(), karenEpisodes.format(turns=turns, earlier=earlier)

    def facts(self, turns: str, known: str) -> tuple[str, str]:
        return karenFactsSystem.format(), karenFacts.format(turns=turns, known=known)


_default_prompts = KarenPrompts()


def addressed(text: str, speaker: dict | None, **fields) -> str:
    """
    A fixed (non-LLM) reply addressed to the speaker. `text` marks the spot
    with {addr}: "Email tools are unavailable{addr}." becomes "..., Boss." for
    the owner and "...unavailable." for a guest. Other {fields} are filled too.
    """
    term = _default_prompts.term_of_address(speaker)
    return text.format(addr=f", {term}" if term else "", **fields)
