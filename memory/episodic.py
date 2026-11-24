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

Each episode's observation, action and outcome are embedded (MiniLM on the
worker's CPU) into the Qdrant collection `karen_episodes`; recall searches it
for older episodes like the query (memory/vectors.py: two stores, one truth,
re-synced at the start of every builder run).

Run in the background by Celery beat (background_worker/tasks.py: build_episodes),
one batch per tick, cut at a pause so an event isn't split while it's going on
(settled()); by hand: `python scripts.py build-episodes [--dry-run]`.
"""
import json
from dataclasses import dataclass
from datetime import datetime, timedelta

from utils import strip_code_fences
from utils.logger import get_logger

from .vectors import VectorIndex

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
    if that turn's steps disagree, no_action if no turn ran one. A step that
    made no tool call (the agent only replied) is not an action.
    """
    def acted(turn) -> set[str]:
        return {s.outcome for s in turn.steps if s.outcome != "no_action"}

    last = next((acted(t) for t in reversed(turns) if acted(t)), None)
    if not last:
        return "no_action"
    return last.pop() if len(last) == 1 else "partial"


def settled(turns: list, next_ts: datetime | None, now: datetime, gap: timedelta, full: bool) -> list:
    """
    The batch cut at its last pause: the turns up to the last one followed by at
    least `gap` of quiet (until the next turn, or until now for the newest), so a
    stretch of back-and-forth, maybe still going on, is never split. A full batch
    with no pause is taken whole; its event carries on in the next batch.
    """
    after = [t.ts for t in turns[1:]] + [next_ts or now]
    end = max((i + 1 for i, (t, a) in enumerate(zip(turns, after)) if a - t.ts >= gap), default=0)
    return turns if end == 0 and full else turns[:end]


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
        speakers = {t.speaker_id for t in its_turns if t.speaker_id}   # Karen's own turns have none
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


@dataclass(frozen=True)
class RecalledEpisode:
    """An episode as the read path sees it (plain data, no database session)."""
    started_at: datetime
    ended_at: datetime
    observation: str
    action: str
    outcome: str
    status: str


def _embedding_text(e) -> str:
    return f"{e.observation} {e.action} {e.outcome}"


class EpisodeLog:
    """Recalls episodes: the latest from data/karen.db, older similar ones through the Qdrant index."""

    def __init__(self, index: VectorIndex | None = None, session_factory=None):
        """- index: the karen_episodes index; without it (no Qdrant), recall is by recency only."""
        if session_factory is None:
            from database.database import SessionLocal
            session_factory = SessionLocal
        self._index = index
        self._session_factory = session_factory

    def recall(self, query: str, recent: int, similar: int, threshold: float) -> list[RecalledEpisode]:
        """
        The `recent` latest episodes (by when they ended), which answer "what
        did I ask last?" and "and then?", plus up to `similar` older ones most
        like the query (cosine >= threshold). Oldest first.
        """
        from database.models import Episode

        db = self._session_factory()
        try:
            chosen = (db.query(Episode).order_by(Episode.ended_at.desc(), Episode.id.desc())
                      .limit(recent).all())
            if self._index and similar and query.strip():
                try:
                    ids = [i for i, _ in self._index.search(query, similar, threshold,
                                                            exclude=[e.id for e in chosen])]
                except Exception as e:
                    # The latest episodes still answer "what did I ask last?".
                    logger.warning("Episode index search failed: %s", e)
                    ids = []
                if ids:
                    chosen += db.query(Episode).filter(Episode.id.in_(ids)).all()
            chosen.sort(key=lambda e: (e.ended_at, e.id))
            return [RecalledEpisode(e.started_at, e.ended_at, e.observation, e.action, e.outcome, e.status)
                    for e in chosen]
        finally:
            db.close()


class EpisodeBuilder:
    """Turns unprocessed turns into episodes (data/karen.db)."""

    def __init__(self, index: VectorIndex, session_factory=None, complete=None):
        """
        - index: the karen_episodes index (with cpu_embed in the worker)
        - complete(turns_text, earlier_text) -> raw LLM text; defaults to
          llm.completions.build_episodes (a stub in offline tests)
        """
        if session_factory is None:
            from database.database import SessionLocal
            session_factory = SessionLocal
        if complete is None:
            from llm.completions import build_episodes
            complete = build_episodes
        self._index = index
        self._session_factory = session_factory
        self._complete = complete

    def run(self, dry_run: bool = False, gap: timedelta | None = None,
            max_batches: int | None = None) -> list[dict]:
        """
        Build episodes from unprocessed turns, a batch at a time. Returns the
        episodes made. A dry run does one batch and saves nothing.

        - gap: cut each batch at its last pause at least this long (settled()),
          so an event still going on isn't split; None takes every turn
        - max_batches: stop after this many LLM calls (None: until none are left)
        """
        if not dry_run:
            self._sync()
        made = []
        batches = 0
        while True:
            episodes, done = self._batch(save=not dry_run, gap=gap)
            made.extend(episodes)
            batches += 1
            if dry_run or not done or batches == max_batches:
                return made

    def _sync(self) -> None:
        from database.models import Episode

        db = self._session_factory()
        try:
            rows = db.query(Episode.id, Episode.observation, Episode.action, Episode.outcome,
                            Episode.speaker_id).all()
            self._index.sync([(r.id, _embedding_text(r), r.speaker_id) for r in rows])
        finally:
            db.close()

    def _batch(self, save: bool, gap: timedelta | None = None) -> tuple[list[dict], int]:
        """One LLM call over the oldest unprocessed turns. Returns (episodes, turns processed)."""
        from database.models import Episode, Turn

        db = self._session_factory()
        try:
            turns = (db.query(Turn).filter(Turn.processed.is_(False))
                     .order_by(Turn.id).limit(_BATCH).all())
            if turns and gap is not None:
                after = db.query(Turn.ts).filter(Turn.id > turns[-1].id).order_by(Turn.id).first()
                turns = settled(turns, after[0] if after else None, datetime.now(), gap, len(turns) == _BATCH)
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

            # Claim the turns first: if another run (the background task, or the
            # script) processed any of them meanwhile, save nothing.
            claim = [i for e in episodes for i in e["turn_ids"]] + list(skipped)
            taken = (db.query(Turn).filter(Turn.id.in_(claim), Turn.processed.is_(False))
                     .update({Turn.processed: True}, synchronize_session=False))
            if taken != len(claim):
                db.rollback()
                logger.warning("Episode builder: turns %s were processed by another run; batch dropped", claim)
                return [], 0

            by_id = {t.id: t for t in turns}
            new = []
            for e in episodes:
                fields = {k: v for k, v in e.items() if k != "turn_ids"}
                row = Episode(**fields, created_at=datetime.now())
                db.add(row)
                db.flush()                      # assigns row.id
                e["id"] = row.id
                new.append((row.id, _embedding_text(row), row.speaker_id))
                for i in e["turn_ids"]:
                    by_id[i].processed = True
                    by_id[i].episode_id = row.id
            for i in skipped:
                by_id[i].processed = True
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

        # The table is committed; now the index. If this fails, the next run's sync repairs it.
        try:
            self._index.add(new)
        except Exception as e:
            logger.warning("Episode index update failed (the next run re-syncs it): %s", e)
        return episodes, sum(len(e["turn_ids"]) for e in episodes) + len(skipped)
