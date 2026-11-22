"""
The one place memory becomes prompt text.
"""
from datetime import datetime

from .episodic import RecalledEpisode
from .semantic import RecalledFact
from .turns import RecalledStep
from .short_term import Exchange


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


def _one_line(text: str, limit: int) -> str:
    line = " ".join(text.split())
    return line if len(line) <= limit else line[: limit - 1] + "…"


def _episode_line(e: RecalledStep) -> str:
    """One action as a line: when, which agent, the task, the outcome, the tools it used."""
    what = _one_line(e.request or e.response or "", 160)
    line = f"{_stamp(e.ts)}{e.agent}: {what} — {e.outcome}"
    if e.outcome == "failed":
        failed = next((c for c in e.tool_calls if c["status"] in ("error", "refused")), None)
        if failed and failed["result"]:
            line += f" ({_one_line(failed['result'], 120)})"
    tools = list(dict.fromkeys(c["tool_name"].split("__")[-1] for c in e.tool_calls))
    if tools:
        line += f" [tools: {', '.join(tools)}]"
    return line


def recent_actions(episodes: list[RecalledStep]) -> str:
    return "\n".join(_episode_line(e) for e in episodes)


def _event(e: RecalledEpisode) -> str:
    """One episode as a line: when, how it ended, what was wanted, what Karen did, the outcome."""
    return (f"[{e.started_at:%Y-%m-%d %H:%M} to {e.ended_at:%H:%M}] ({e.status}) {_one_line(e.observation, 300)} "
            f"What you did: {_one_line(e.action, 600)} Outcome: {_one_line(e.outcome, 200)}")


def recall_block(recent: list[Exchange], episodes: list[RecalledEpisode] = (),
                 steps: list[RecalledStep] = (), facts: list[RecalledFact] = ()) -> str:
    """
    The memory section of the conversation prompt. First the known facts related
    to the message (each with the date it was said), then, oldest to newest: events
    (the latest episodes plus older ones related to the query, across sessions), then the actions not in an episode yet
    (turns the episode builder hasn't reached), then the recent conversation,
    so the latest exchanges sit right above the query. Every line carries its
    date and time. Empty parts are left out.
    """
    parts = []
    if facts:
        known = "\n".join(f"[{f.said_at:%Y-%m-%d}] {f.text}" for f in facts)
        parts.append(f"What you know about the user and their world, related to this message (date it was said):\n{known}")
    if episodes:
        events = "\n".join(_event(e) for e in episodes)
        parts.append(f"Events you were part of: the latest, and earlier ones related to this message (oldest first):\n{events}")
    actions = recent_actions(list(steps))
    if actions:
        heading = "Actions you carried out since then" if episodes else "Actions you recently carried out for the user"
        parts.append(f"{heading} (oldest first):\n{actions}")
    short_term = recent_for_conversation(recent)
    if short_term:
        parts.append(f"Recent conversation (this session):\n{short_term}")
    return "\n\n".join(parts)
