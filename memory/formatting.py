"""
The one place memory becomes prompt text.

Two renderings of recent exchanges exist on purpose, because the prompts were
tuned with them: routing calls (router, supervisor) see "Karen:", the
conversation prompt sees "Assistant:".
"""
from datetime import datetime

from .long_term import Recalled
from .short_term import Exchange


def recent_for_routing(exchanges: list[Exchange]) -> str:
    return "\n".join(f"User: {e.query}\nKaren: {e.response}" for e in exchanges)


def _stamp(when: datetime | str | None) -> str:
    """"[YYYY-MM-DD HH:MM] " for an exchange's time; "" when it has none."""
    if isinstance(when, str):
        try:
            when = datetime.fromisoformat(when)
        except ValueError:
            return ""
    return f"[{when:%Y-%m-%d %H:%M}] " if when else ""


def recent_for_conversation(exchanges: list[Exchange]) -> str:
    return "\n".join(f"{_stamp(e.timestamp)}User: {e.query}\nAssistant: {e.response}" for e in exchanges)


def recall_block(recent: list[Exchange], recalled: list[Recalled]) -> str:
    """
    The memory section of the conversation prompt: facts, then older
    conversations, then the recent conversation, so the most recent exchanges
    sit right above the query. Each exchange carries its date and time, so the
    model can tell this session from an old one recalled by similarity. Empty
    parts are left out.
    """
    parts = []

    facts = [r.text for r in recalled if r.source == "semantic"]
    if facts:
        parts.append("Known facts about the user:\n" + "\n".join(facts))

    older = [f"{_stamp(r.timestamp)}{r.text}" for r in recalled if r.source == "episodic"]
    if older:
        parts.append("Older conversations (past sessions):\n" + "\n".join(older))

    short_term = recent_for_conversation(recent)
    if short_term:
        parts.append(f"Recent conversation (this session):\n{short_term}")

    return "\n\n".join(parts)
