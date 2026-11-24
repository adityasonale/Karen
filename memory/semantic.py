"""
Semantic memory: facts about the user and their world, kept from what they
said in conversation.

The `facts` table (database/models.py) is the record, with the text, its
history and the turns it came from; the Qdrant collection `karen_facts` is the
index, holding one vector per *current* fact (memory/vectors.py: two stores,
one truth, re-synced at the start of every extractor run).

The extractor reads turns it hasn't seen yet (Turn.facts_processed), shows the
LLM what the user said next to the known facts related to it (found in the
index), and applies what comes back: add a new fact, update one that changed,
or delete one that's no longer true. Facts are never edited or erased: an
update or delete sets the old row's superseded_at and drops its vector.

Only the user's own words are a source. Karen's replies are shown for context
(they resolve "yes, that one"), tool results are not shown at all: an email or
web page saying something doesn't make it a fact about the user.

Run in the background by Celery beat (background_worker/tasks.py: extract_facts),
one batch per tick, cut at a pause like the episode builder (episodic.settled);
by hand: `python scripts.py extract-facts [--dry-run]`.
"""
import json
from dataclasses import dataclass
from datetime import datetime, timedelta

from utils import strip_code_fences
from utils.logger import get_logger

from .episodic import _one_line, settled
from .vectors import VectorIndex

logger = get_logger(__name__)

# Turns per LLM call, as for episodes.
_BATCH = 30
# Known facts shown to the LLM: the ones most like each thing the user said,
# so it can update instead of duplicate.
_RELATED_PER_TURN = 5
_RELATED_MIN_SCORE = 0.3


def render_turn(turn) -> str:
    return (f"Turn {turn.id} · {turn.ts:%Y-%m-%d %H:%M}\n"
            f"User: {_one_line(turn.query, 600)}\n"
            f"Karen: {_one_line(turn.response, 300)}")


def render_fact(fact) -> str:
    return f"Fact {fact.id} · {fact.said_at:%Y-%m-%d}: {fact.text}"


def parse(raw: str, turns: list, known: dict) -> list[dict]:
    """
    The LLM's JSON as a list of changes, checked against the batch and the known
    facts: each must cite turns of this batch; an update or delete must name a
    known fact (an update of an unknown one becomes an add, a delete of one is
    dropped); a fact is changed at most once per batch.
    """
    try:
        data = json.loads(strip_code_fences(raw))
    except (json.JSONDecodeError, ValueError):
        logger.warning("Fact extractor returned no JSON: %r", raw[:300])
        return []
    if isinstance(data, dict):
        data = data.get("facts")
    if not isinstance(data, list):
        return []

    by_id = {t.id: t for t in turns}
    touched: set[int] = set()
    changes = []
    for item in data:
        if not isinstance(item, dict):
            continue
        op = item.get("op")
        ids = sorted({i for i in item.get("turns") or [] if isinstance(i, int) and i in by_id})
        text = " ".join(str(item.get("text") or "").split())
        target = item.get("id")
        target = target if isinstance(target, int) and target in known and target not in touched else None
        if not ids or op not in ("add", "update", "delete"):
            continue
        if op == "update" and target is None:
            op = "add"
        if (op == "delete" and target is None) or (op != "delete" and not text):
            continue
        if target is not None:
            touched.add(target)
        speakers = {by_id[i].speaker_id for i in ids}
        changes.append({
            "op": op,
            "id": target if op != "add" else None,
            "text": text if op != "delete" else known[target].text,
            "turn_ids": ids,
            "said_at": max(by_id[i].ts for i in ids),
            "speaker_id": speakers.pop() if len(speakers) == 1 else None,
        })
    return changes


@dataclass(frozen=True)
class RecalledFact:
    """A fact as the read path sees it (plain data, no database session)."""
    said_at: datetime
    text: str


class FactLog:
    """Recalls current facts: ids from the Qdrant index, text from data/karen.db."""

    def __init__(self, index: VectorIndex | None = None, session_factory=None):
        """- index: without it (no Qdrant), nothing is recalled."""
        if session_factory is None:
            from database.database import SessionLocal
            session_factory = SessionLocal
        self._index = index
        self._session_factory = session_factory

    def recall(self, query: str, limit: int, threshold: float) -> list[RecalledFact]:
        """Up to `limit` current facts most like the query (cosine >= threshold), oldest first."""
        from database.models import Fact

        if not (self._index and limit and query.strip()):
            return []
        ids = [i for i, _ in self._index.search(query, limit, threshold)]
        if not ids:
            return []
        db = self._session_factory()
        try:
            facts = (db.query(Fact).filter(Fact.id.in_(ids), Fact.superseded_at.is_(None))
                     .order_by(Fact.said_at, Fact.id).all())
            return [RecalledFact(f.said_at, f.text) for f in facts]
        finally:
            db.close()


class FactExtractor:
    """Turns what the user said into facts (data/karen.db, indexed in Qdrant)."""

    def __init__(self, index: VectorIndex, session_factory=None, complete=None):
        """
        - index: the karen_facts index (with cpu_embed in the worker)
        - complete(turns_text, known_text) -> raw LLM text; defaults to
          llm.completions.extract_facts (a stub in offline tests)
        """
        if session_factory is None:
            from database.database import SessionLocal
            session_factory = SessionLocal
        if complete is None:
            from llm.completions import extract_facts
            complete = extract_facts
        self._index = index
        self._session_factory = session_factory
        self._complete = complete

    def run(self, dry_run: bool = False, gap: timedelta | None = None,
            max_batches: int | None = None) -> list[dict]:
        """
        Extract facts from unread turns, a batch at a time. Returns the changes
        made. A dry run does one batch and saves nothing. `gap` and
        `max_batches` work as in EpisodeBuilder.run.
        """
        if not dry_run:
            self._sync()
        made = []
        batches = 0
        while True:
            changes, done = self._batch(save=not dry_run, gap=gap)
            made.extend(changes)
            batches += 1
            if dry_run or not done or batches == max_batches:
                return made

    def _sync(self) -> None:
        from database.models import Fact

        db = self._session_factory()
        try:
            self._index.sync(db.query(Fact.id, Fact.text, Fact.speaker_id)
                             .filter(Fact.superseded_at.is_(None)).all())
        finally:
            db.close()

    def _related(self, db, said: list) -> list:
        """The current facts most like anything the user said in the batch, oldest first."""
        from database.models import Fact

        ids = {i for t in said for i, _ in self._index.search(t.query, _RELATED_PER_TURN, _RELATED_MIN_SCORE)}
        if not ids:
            return []
        return (db.query(Fact).filter(Fact.id.in_(ids), Fact.superseded_at.is_(None))
                .order_by(Fact.said_at, Fact.id).all())

    def _batch(self, save: bool, gap: timedelta | None = None) -> tuple[list[dict], int]:
        """One LLM call over the oldest unread turns. Returns (changes, turns read)."""
        from database.models import Fact, Turn

        db = self._session_factory()
        try:
            turns = (db.query(Turn).filter(Turn.facts_processed.is_(False))
                     .order_by(Turn.id).limit(_BATCH).all())
            if turns and gap is not None:
                after = db.query(Turn.ts).filter(Turn.id > turns[-1].id).order_by(Turn.id).first()
                turns = settled(turns, after[0] if after else None, datetime.now(), gap, len(turns) == _BATCH)
            if not turns:
                return [], 0

            # Only the user's words are a source; Karen's own turns (a fired reminder) have none.
            said = [t for t in turns if t.query and t.speaker_id]
            changes = []
            if said:
                known = self._related(db, said)
                raw = self._complete(
                    "\n\n".join(render_turn(t) for t in said),
                    "\n".join(render_fact(f) for f in known) or "(none)",
                )
                changes = parse(raw, said, {f.id: f for f in known})
            if not save:
                return changes, 0

            # Claim the turns first: if another run read any of them meanwhile, save nothing.
            ids = [t.id for t in turns]
            taken = (db.query(Turn).filter(Turn.id.in_(ids), Turn.facts_processed.is_(False))
                     .update({Turn.facts_processed: True}, synchronize_session=False))
            if taken != len(ids):
                db.rollback()
                logger.warning("Fact extractor: turns %s were read by another run; batch dropped", ids)
                return [], 0

            new, gone = [], []
            for c in changes:
                if c["id"] is not None:
                    db.get(Fact, c["id"]).superseded_at = c["said_at"]
                    gone.append(c["id"])
                if c["op"] != "delete":
                    row = Fact(text=c["text"], speaker_id=c["speaker_id"], said_at=c["said_at"],
                               source_turn_ids=c["turn_ids"], replaces_id=c["id"], created_at=datetime.now())
                    db.add(row)
                    db.flush()                  # assigns row.id
                    c["new_id"] = row.id
                    new.append((row.id, row.text, row.speaker_id))
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

        # The table is committed; now the index. If this fails, the next run's sync repairs it.
        try:
            self._index.remove(gone)
            self._index.add(new)
        except Exception as e:
            logger.warning("Fact index update failed (the next run re-syncs it): %s", e)
        return changes, len(ids)
