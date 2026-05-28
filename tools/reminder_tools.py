from datetime import datetime, timezone
from dateutil.tz import tzlocal
import dateparser
from langchain_core.tools import tool

from database.database import SessionLocal
from database.models import Reminder


def _parse_due_at(due_date: str, due_time: str) -> datetime:
    """
    Combine the LLM-supplied date and time strings into a UTC-aware datetime.
    Handles both absolute ("May 28, 2026 10:00 PM") and relative ("in 2 hours") expressions.
    Falls back to today's date if due_date is empty.
    Raises ValueError if the combined string cannot be parsed.
    """
    combined = f"{due_date} {due_time}".strip() if due_date else due_time.strip()

    local_dt = dateparser.parse(
        combined,
        settings={
            "PREFER_DAY_OF_MONTH": "first",
            "RETURN_AS_TIMEZONE_AWARE": True,
            "PREFER_LOCALE_DATE_ORDER": True,
        }
    )

    if local_dt is None:
        raise ValueError(f"Could not understand the date/time: '{combined}'")

    return local_dt.astimezone(timezone.utc)


@tool
def create_reminder(title: str, description: str, due_time: str, due_date: str = "") -> str:
    """
    Save a reminder to the database.
    Args:
        title: Short name for the reminder (3-6 words).
        description: Brief context or purpose.
        due_time: Time for the reminder. Can be absolute ("10:00 PM") or relative ("in 2 hours", "in 30 minutes").
        due_date: Date for the reminder, e.g. "May 17, 2026". Leave empty for relative times or if not mentioned.
    Only call this tool once you have title, description, and due_time.
    For relative times like "in an hour", pass the relative expression in due_time and leave due_date empty.
    """
    try:
        due_at = _parse_due_at(due_date, due_time)
    except (ValueError, OverflowError) as e:
        return f"Failed to save reminder: could not parse date/time — {e}"

    # Guardrail — reject reminders set in the past
    now = datetime.now(timezone.utc)
    if due_at <= now:
        local_due = due_at.astimezone(tzlocal())
        return f"Cannot set a reminder for {local_due.strftime('%B %d, %Y at %I:%M %p')} — that time has already passed."

    db = SessionLocal()
    try:
        reminder = Reminder(
            title=title,
            description=description,
            due_at=due_at,
        )
        db.add(reminder)
        db.commit()
        db.refresh(reminder)

        # Schedule Celery task to fire exactly at due_at
        from background_worker.tasks import fire_reminder
        fire_reminder.apply_async(args=[reminder.id], eta=due_at)

        local_due = due_at.astimezone(tzlocal())
        return f"Reminder '{title}' set for {local_due.strftime('%B %d, %Y at %I:%M %p')}."
    except Exception as e:
        db.rollback()
        return f"Failed to save reminder: {str(e)}"
    finally:
        db.close()
