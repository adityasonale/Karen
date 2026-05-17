from datetime import datetime
from dateutil import parser as dateutil_parser
from langchain_core.tools import tool

from database.database import SessionLocal
from database.models import Reminder


def _parse_due_at(due_date: str, due_time: str) -> datetime:
    """
    Combine the LLM-supplied date and time strings into a single datetime.
    Falls back to today's date if due_date is empty.
    Raises ValueError if the combined string cannot be parsed.
    """
    if not due_date:
        due_date = datetime.now().strftime("%B %d, %Y")
    combined = f"{due_date} {due_time}".strip()
    return dateutil_parser.parse(combined)


@tool
def create_reminder(title: str, description: str, due_time: str, due_date: str = "") -> str:
    """
    Save a reminder to the database.
    Args:
        title: Short name for the reminder (3-6 words).
        description: Brief context or purpose.
        due_time: Time for the reminder, e.g. "10:00 PM".
        due_date: Date for the reminder, e.g. "May 17, 2026". Defaults to today if not provided.
    Only call this tool once you have title, description, and due_time.
    If due_date is not mentioned by the user, leave it empty and today's date will be used.
    """
    try:
        due_at = _parse_due_at(due_date, due_time)
    except (ValueError, OverflowError) as e:
        return f"Failed to save reminder: could not parse date/time — {e}"

    db = SessionLocal()
    try:
        reminder = Reminder(
            title=title,
            description=description,
            due_at=due_at,
        )
        db.add(reminder)
        db.commit()
        return f"Reminder '{title}' set for {due_at.strftime('%B %d, %Y at %I:%M %p')}."
    except Exception as e:
        db.rollback()
        return f"Failed to save reminder: {str(e)}"
    finally:
        db.close()
