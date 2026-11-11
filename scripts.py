"""
Test functions for inspecting Karen's internals.

Run from the project root. Both commands read SQLite (data/karen.db) and are
safe to run while Karen is running:

    python scripts.py episodes      # print episodic memory (what Karen did)
    python scripts.py reminders     # print reminders from the database
"""

import sys

from notifications.notification_services import NotificationService


def print_episodes():
    """Print every episode (memory/episodic.py), oldest first."""
    from database.database import SessionLocal
    from database.models import Episode

    db = SessionLocal()
    try:
        episodes = db.query(Episode).order_by(Episode.ts).all()
        print("=" * 60)
        print(f"EPISODES — {len(episodes)} total")
        print("=" * 60)

        for e in episodes:
            print(f"\n[{e.id}] {e.ts:%Y-%m-%d %H:%M:%S}  {e.agent}  ({e.outcome})")
            print(f"    speaker: {e.speaker_id or '-'}   thread: {e.thread_id or '-'}")
            if e.request:
                print(f"    request:  {e.request}")
            for call in e.tool_calls:
                result = " ".join((call.result or "").split())[:120]
                print(f"    tool:     {call.tool_name}({call.args}) -> {call.status}: {result}")
            if e.response:
                print(f"    response: {' '.join(e.response.split())[:200]}")
        print()
    finally:
        db.close()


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

    if target == "episodes":
        print_episodes()
    elif target == "reminders":
        print_reminders()
    elif target == "notifications":
        NotificationService().notify(
            title="System Initialization",
            message="The system has been initialized successfully.",
            severity="info",
            channels=["email"]
        )
    else:
        print(__doc__)
