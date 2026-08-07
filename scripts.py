"""
Test functions for inspecting Karen's internals.

Run from the project root. The memory commands read the file-based Qdrant
store, so Karen must NOT be running for those (single-process). The reminders
command reads SQLite (data/karen.db) and is safe to run any time:

    python scripts.py episodic      # print episodic memory
    python scripts.py semantic      # print semantic memory
    python scripts.py memory        # print both memory stores
    python scripts.py reminders     # print reminders from the database
"""

import sys

from notifications.notification_services import NotificationService
from qdrant_client import QdrantClient

QDRANT_PATH = "data/qdrant_db"


def _get_client() -> QdrantClient:
    return QdrantClient(path=QDRANT_PATH)


def _scroll_all(client: QdrantClient, collection_name: str):
    """Yield every point in a collection."""
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=50,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        yield from points
        if offset is None:
            break


def print_episodic_memory(client: QdrantClient = None):
    """Print every conversation exchange stored in episodic memory."""
    client = client or _get_client()

    count = client.count(collection_name="episodic").count
    print("=" * 60)
    print(f"EPISODIC memory — {count} entries")
    print("=" * 60)

    for i, point in enumerate(_scroll_all(client, "episodic"), start=1):
        timestamp = point.payload.get("timestamp", "?")
        text = point.payload.get("text", str(point.payload))
        print(f"\n[{i}] ({timestamp})")
        for line in text.splitlines():
            print(f"    {line}")
    print()


def print_semantic_memory(client: QdrantClient = None):
    """Print every extracted fact stored in semantic memory."""
    client = client or _get_client()

    count = client.count(collection_name="semantic").count
    print("=" * 60)
    print(f"SEMANTIC memory — {count} entries")
    print("=" * 60)

    for i, point in enumerate(_scroll_all(client, "semantic"), start=1):
        timestamp = point.payload.get("timestamp", "?")
        fact = point.payload.get("fact", str(point.payload))
        print(f"\n[{i}] ({timestamp})")
        print(f"    {fact}")
    print()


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
    target = sys.argv[1] if len(sys.argv) > 1 else "memory"

    if target == "reminders":
        print_reminders()
    elif target == "notifications":
        NotificationService().notify(
            title="System Initialization",
            message="The system has been initialized successfully.",
            severity="info",
            channels=["email"]
        )
    else:
        client = _get_client()
        if target in ("episodic", "memory"):
            print_episodic_memory(client)
        if target in ("semantic", "memory"):
            print_semantic_memory(client)
