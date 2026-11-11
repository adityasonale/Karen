"""
Episodic memory: events, built from the turn log (memory/turns.py).

An episode is one thing the user wanted and everything that happened around
it, across as many turns as it took (the email that failed on auth, "try
again", sent), in Observation -> Action -> Outcome form (the `episodes` table,
database/models.py).

The builder reads turns not processed yet, asks the LLM to group them into
episodes and write the text fields, and saves them. What the log already
knows is never left to the LLM: the status comes from the steps' outcomes,
agents and tools from the steps, times and speaker from the turns.

Run by hand for now: `python scripts.py build-episodes [--dry-run]`.
"""
import json
from datetime import datetime

from utils import strip_code_fences
from utils.logger import get_logger

logger = get_logger(__name__)

# Turns per LLM call: enough for a conversation, small enough for a 9B model's attention.
_BATCH = 30
# Earlier episodes shown to the LLM, so a retry can name the episode it continues.
_EARLIER = 5


def _one_line(text: str | None, limit: int) -> str:
    line = " ".join((text or "").split())
    return line if len(line) <= limit else line[: limit - 1] + "…"


def _tool(name: str) -> str:
    """MCP tools are named "<server>__<tool>"; the episode keeps the tool."""
    return name.split("__")[-1]


def render_turn(turn) -> str:
    """One turn as the builder prompt shows it, with its actions and their real results."""
    lines = [f"Turn {turn.id} · {turn.ts:%Y-%m-%d %H:%M} · speaker {turn.speaker_id or 'unknown'}"]
    lines.append(f"User: {_one_line(turn.query, 600)}" if turn.query else "User: (nothing; Karen acted on her own)")
    lines.append(f"Karen: {_one_line(turn.response, 600)}")
    for s in turn.steps:
        lines.append(f"Karen's action: {s.agent}, task \"{_one_line(s.task, 200)}\" -> {s.outcome}")
        for c in s.tool_calls:
            lines.append(f"  tool {_tool(c.tool_name)}({_one_line(json.dumps(c.args), 200)}) "
                         f"-> {c.status}: {_one_line(c.result, 200)}")
    return "\n".join(lines)


def render_earlier(episode) -> str:
    return (f"Episode {episode.id} · {episode.started_at:%Y-%m-%d %H:%M} · {episode.status}: "
            f"{_one_line(episode.observation, 200)} -> {_one_line(episode.outcome, 200)}")


def status(turns: list) -> str:
    """
    From the steps, never the LLM: the outcome of the last turn that ran an
    action (a failure that was retried and then worked is a success), partial
    if that turn's steps disagree, no_action if no turn ran one.
    """
    acted = [t for t in turns if t.steps]
    if not acted:
        return "no_action"
    outcomes = {s.outcome for s in acted[-1].steps}
    return outcomes.pop() if len(outcomes) == 1 else "partial"


def _strings(value) -> list[str]:
    return [str(v).strip() for v in value if str(v).strip()] if isinstance(value, list) else []


def _importance(value) -> float:
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return 0.5


def parse(raw: str, turns: list, earlier_ids: set[int]) -> tuple[list[dict], set[int]]:
    """
    The LLM's JSON as (episodes, skipped turn ids), checked against the batch:
    unknown turn ids are dropped, a turn goes to the first episode that claims
    it, an episode missing its text is dropped (its turns stay unprocessed and
    come back next run). Turns the LLM leaves out also stay unprocessed.
    """
    try:
        data = json.loads(strip_code_fences(raw))
    except (json.JSONDecodeError, ValueError):
        logger.warning("Episode builder returned no JSON: %r", raw[:300])
        return [], set()
    if isinstance(data, list):
        data = {"episodes": data}
    if not isinstance(data, dict):
        return [], set()

    by_id = {t.id: t for t in turns}
    claimed: set[int] = set()
    episodes = []
    for item in data.get("episodes") or []:
        if not isinstance(item, dict):
            continue
        ids = [i for i in item.get("turns") or [] if isinstance(i, int) and i in by_id and i not in claimed]
        text = {k: str(item.get(k) or "").strip() for k in ("observation", "action", "outcome")}
        if not ids or not all(text.values()):
            continue
        claimed.update(ids)
        its_turns = sorted((by_id[i] for i in ids), key=lambda t: t.id)
        steps = [s for t in its_turns for s in t.steps]
        speakers = {t.speaker_id for t in its_turns}
        continues = item.get("continues")
        episodes.append({
            "turn_ids": [t.id for t in its_turns],
            "started_at": its_turns[0].ts,
            "ended_at": its_turns[-1].ts,
            "speaker_id": speakers.pop() if len(speakers) == 1 else None,
            **text,
            "status": status(its_turns),
            "context": {
                "agents": list(dict.fromkeys(s.agent for s in steps)),
                "tools": list(dict.fromkeys(_tool(c.tool_name) for s in steps for c in s.tool_calls)),
                "people": _strings(item.get("people")),
            },
            "tags": _strings(item.get("tags"))[:5],
            "importance_score": _importance(item.get("importance")),
            "parent_episode_id": continues if isinstance(continues, int) and continues in earlier_ids else None,
        })

    skipped = {i for i in data.get("skip") or [] if isinstance(i, int) and i in by_id} - claimed
    return episodes, skipped


class EpisodeBuilder:
    """Turns unprocessed turns into episodes (data/karen.db)."""

    def __init__(self, session_factory=None, complete=None):
        """
        - complete(turns_text, earlier_text) -> raw LLM text; defaults to
          llm.completions.build_episodes (a stub in offline tests)
        """
        if session_factory is None:
            from database.database import SessionLocal
            session_factory = SessionLocal
        if complete is None:
            from llm.completions import build_episodes
            complete = build_episodes
        self._session_factory = session_factory
        self._complete = complete

    def run(self, dry_run: bool = False) -> list[dict]:
        """
        Build episodes from every unprocessed turn, a batch at a time. Returns
        the episodes made. A dry run does one batch and saves nothing.
        """
        made = []
        while True:
            episodes, done = self._batch(save=not dry_run)
            made.extend(episodes)
            if dry_run or not done:
                return made

    def _batch(self, save: bool) -> tuple[list[dict], int]:
        """One LLM call over the oldest unprocessed turns. Returns (episodes, turns processed)."""
        from database.models import Episode, Turn

        db = self._session_factory()
        try:
            turns = (db.query(Turn).filter(Turn.processed.is_(False))
                     .order_by(Turn.id).limit(_BATCH).all())
            if not turns:
                return [], 0
            earlier = db.query(Episode).order_by(Episode.id.desc()).limit(_EARLIER).all()

            raw = self._complete(
                "\n\n".join(render_turn(t) for t in turns),
                "\n".join(render_earlier(e) for e in reversed(earlier)) or "(none)",
            )
            episodes, skipped = parse(raw, turns, {e.id for e in earlier})
            left = [t.id for t in turns if t.id not in skipped
                    and not any(t.id in e["turn_ids"] for e in episodes)]
            if left:
                logger.warning("Episode builder left turns %s unprocessed", left)
            if not save:
                return episodes, 0

            by_id = {t.id: t for t in turns}
            for e in episodes:
                fields = {k: v for k, v in e.items() if k != "turn_ids"}
                row = Episode(**fields, created_at=datetime.now())
                db.add(row)
                db.flush()                      # assigns row.id
                e["id"] = row.id
                for i in e["turn_ids"]:
                    by_id[i].processed = True
                    by_id[i].episode_id = row.id
            for i in skipped:
                by_id[i].processed = True
            db.commit()
            return episodes, sum(len(e["turn_ids"]) for e in episodes) + len(skipped)
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
