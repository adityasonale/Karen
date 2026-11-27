"""
Test functions for inspecting Karen's internals.

Run from the project root. These read SQLite (data/karen.db) and are
safe to run while Karen is running:

    python scripts.py turns                     # print the turn log (every exchange)
    python scripts.py episodes                  # print episodic memory (events)
    python scripts.py build-episodes [--dry-run] # build episodes from new turns (calls the LLM; needs Qdrant)
    python scripts.py facts                     # print semantic memory (current and superseded facts)
    python scripts.py extract-facts [--dry-run] # extract facts from new turns (calls the LLM; needs Qdrant)
    python scripts.py reminders                 # print reminders from the database
    python scripts.py reindex [--rebuild]       # sync the document index (vault + data/documents); --rebuild starts over (needs Qdrant)
"""

import sys

from notifications.notification_services import NotificationService


def print_turns():
    """Print the turn log (memory/turns.py), oldest first."""
    from database.database import SessionLocal
    from database.models import Turn

    db = SessionLocal()
    try:
        turns = db.query(Turn).order_by(Turn.id).all()
        print("=" * 60)
        print(f"TURNS — {len(turns)} total")
        print("=" * 60)

        for t in turns:
            built = f"episode {t.episode_id}" if t.episode_id else ("skipped" if t.processed else "not processed")
            print(f"\n[{t.id}] {t.ts:%Y-%m-%d %H:%M:%S}  {t.route}  ({built})")
            print(f"    speaker: {t.speaker_id or '-'}   thread: {t.thread_id or '-'}")
            if t.query:
                print(f"    user:  {' '.join(t.query.split())[:200]}")
            for s in t.steps:
                print(f"    step:  {s.agent} — {s.task}  ({s.outcome})")
                for call in s.tool_calls:
                    result = " ".join((call.result or "").split())[:120]
                    print(f"           tool {call.tool_name}({call.args}) -> {call.status}: {result}")
            if t.response:
                print(f"    karen: {' '.join(t.response.split())[:200]}")
        print()
    finally:
        db.close()


def _print_episode(e: dict):
    parent = f"   continues episode {e['parent_episode_id']}" if e.get("parent_episode_id") else ""
    print(f"\n[{e.get('id', 'new')}] {e['started_at']:%Y-%m-%d %H:%M} → {e['ended_at']:%H:%M}  "
          f"({e['status']}, importance {e['importance_score']}){parent}")
    print(f"    speaker:     {e['speaker_id'] or '-'}   turns: {e['turn_ids']}")
    print(f"    observation: {e['observation']}")
    print(f"    action:      {e['action']}")
    print(f"    outcome:     {e['outcome']}")
    print(f"    context:     {e['context']}")
    print(f"    tags:        {e['tags']}")


def print_episodes():
    """Print every episode (memory/episodic.py), oldest first."""
    from database.database import SessionLocal
    from database.models import Episode

    db = SessionLocal()
    try:
        episodes = db.query(Episode).order_by(Episode.started_at, Episode.id).all()
        print("=" * 60)
        print(f"EPISODES — {len(episodes)} total")
        print("=" * 60)
        for e in episodes:
            _print_episode({c.name: getattr(e, c.name) for c in e.__table__.columns}
                           | {"turn_ids": [t.id for t in e.turns]})
        print()
    finally:
        db.close()


def build_episodes(dry_run: bool):
    """Build episodes from the turns not processed yet. A dry run shows one batch and saves nothing."""
    from qdrant_client import QdrantClient
    from database.database import init_db
    from memory.episodic import EpisodeBuilder
    from memory.vectors import EPISODES, VectorIndex, cpu_embed
    from settings import QDRANT_URL

    init_db()
    episodes = EpisodeBuilder(VectorIndex(QdrantClient(url=QDRANT_URL), EPISODES, cpu_embed())).run(dry_run=dry_run)
    print("=" * 60)
    print(f"{'DRY RUN — ' if dry_run else ''}{len(episodes)} episode(s) built")
    print("=" * 60)
    for e in episodes:
        _print_episode(e)
    print()


def print_facts():
    """Print every fact (memory/semantic.py), oldest first; superseded ones are marked."""
    from database.database import SessionLocal, init_db
    from database.models import Fact

    init_db()
    db = SessionLocal()
    try:
        facts = db.query(Fact).order_by(Fact.said_at, Fact.id).all()
        print("=" * 60)
        print(f"FACTS — {sum(f.superseded_at is None for f in facts)} current, {len(facts)} total")
        print("=" * 60)
        for f in facts:
            state = f"superseded {f.superseded_at:%Y-%m-%d %H:%M}" if f.superseded_at else "current"
            replaces = f", replaces {f.replaces_id}" if f.replaces_id else ""
            print(f"\n[{f.id}] {f.said_at:%Y-%m-%d %H:%M}  ({state}{replaces})  turns {f.source_turn_ids}")
            print(f"    {f.text}")
        print()
    finally:
        db.close()


def extract_facts(dry_run: bool):
    """Extract facts from the turns not read yet. A dry run shows one batch and saves nothing."""
    from qdrant_client import QdrantClient
    from database.database import init_db
    from memory.semantic import FactExtractor
    from memory.vectors import FACTS, VectorIndex, cpu_embed
    from settings import QDRANT_URL

    init_db()
    changes = FactExtractor(VectorIndex(QdrantClient(url=QDRANT_URL), FACTS, cpu_embed())).run(dry_run=dry_run)
    print("=" * 60)
    print(f"{'DRY RUN — ' if dry_run else ''}{len(changes)} fact change(s)")
    print("=" * 60)
    for c in changes:
        target = f" fact {c['id']}" if c["id"] else ""
        print(f"\n{c['op']}{target}  ({c['said_at']:%Y-%m-%d %H:%M}, turns {c['turn_ids']})")
        print(f"    {c['text']}")
    print()


def reindex(rebuild: bool):
    """Bring the document index in line with the files, or rebuild it from scratch."""
    from qdrant_client import QdrantClient
    from document_services.indexer import document_roots, index_from_config
    from memory.vectors import cpu_embed
    from settings import CONFIG, QDRANT_URL

    index = index_from_config(CONFIG, QdrantClient(url=QDRANT_URL), cpu_embed())
    roots = document_roots(CONFIG)
    report = index.rebuild(roots) if rebuild else index.sync(roots)
    print("=" * 60)
    print(f"DOCUMENT INDEX '{index.collection}' — {'rebuilt' if rebuild else 'synced'} from {roots}")
    print("=" * 60)
    for label, paths in (("added", report.added), ("updated", report.updated),
                         ("removed", report.removed), ("failed", report.failed)):
        for p in paths:
            print(f"  {label:8} {p}")
    print(f"\n{report.unchanged} unchanged, {report.chunks_embedded} chunks embedded")


def print_reminders():
    """Print every reminder in the database (SQLite), newest due first."""
    from datetime import timezone
    from dateutil.tz import tzlocal
    from database.database import SessionLocal
    from database.models import Reminder

    db = SessionLocal()
    try:
        reminders = db.query(Reminder).order_by(Reminder.due_at.desc()).all()
        print("=" * 60)
        print(f"REMINDERS — {len(reminders)} total")
        print("=" * 60)

        for r in reminders:
            if r.is_deleted:
                status = "deleted"
            elif r.is_done:
                status = "done"
            else:
                status = "pending"

            # due_at is stored as UTC; show it converted to local time too.
            local = ""
            if r.due_at is not None:
                aware = r.due_at.replace(tzinfo=timezone.utc) if r.due_at.tzinfo is None else r.due_at
                local = aware.astimezone(tzlocal()).strftime("%Y-%m-%d %I:%M %p")

            print(f"\n[{r.id}] {r.title}  ({status})")
            if r.description:
                print(f"    {r.description}")
            print(f"    due: {r.due_at} UTC  ->  {local} local")
        print()
    finally:
        db.close()


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "episodes"

    if target == "turns":
        print_turns()
    elif target == "episodes":
        print_episodes()
    elif target == "build-episodes":
        build_episodes(dry_run="--dry-run" in sys.argv)
    elif target == "facts":
        print_facts()
    elif target == "extract-facts":
        extract_facts(dry_run="--dry-run" in sys.argv)
    elif target == "reminders":
        print_reminders()
    elif target == "reindex":
        reindex(rebuild="--rebuild" in sys.argv)
    elif target == "notifications":
        NotificationService().notify(
            title="System Initialization",
            message="The system has been initialized successfully.",
            severity="info",
            channels=["email"]
        )
    else:
        print(__doc__)
