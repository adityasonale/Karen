"""
The one place memory becomes prompt text.

Two renderings of recent exchanges exist on purpose, because the prompts were
tuned with them: routing calls (router, supervisor) see "Karen:", the
conversation prompt sees "Assistant:".
"""
from .long_term import Recalled
from .short_term import Exchange


def recent_for_routing(exchanges: list[Exchange]) -> str:
    return "\n".join(f"User: {e.query}\nKaren: {e.response}" for e in exchanges)


def recent_for_conversation(exchanges: list[Exchange]) -> str:
    return "\n".join(f"User: {e.query}\nAssistant: {e.response}" for e in exchanges)


def recall_block(recent: list[Exchange], recalled: list[Recalled]) -> str:
    """
    The memory section of the conversation prompt. Facts (what is true about
    the user) and past exchanges (what was said once) are labelled separately
    so the model can tell them apart. Empty parts are left out.
    """
    parts = []

    short_term = recent_for_conversation(recent)
    if short_term:
        parts.append(f"Recent conversation:\n{short_term}")

    facts = [r.text for r in recalled if r.source == "semantic"]
    if facts:
        parts.append("Known facts about the user:\n" + "\n".join(facts))

    past = [r.text for r in recalled if r.source == "episodic"]
    if past:
        parts.append("Relevant past conversation:\n" + "\n".join(past))

    return "\n\n".join(parts)
