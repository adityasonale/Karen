from datetime import datetime, timezone, timedelta
from dateutil.tz import tzlocal
import dateparser
from langchain_core.tools import tool, ToolException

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
        raise ToolException(f"Failed to save reminder: could not parse date/time — {e}")

    # Guardrail — reject reminders set in the past
    now = datetime.now(timezone.utc)
    if due_at <= now:
        local_due = due_at.astimezone(tzlocal())
        raise ToolException(f"Cannot set a reminder for {local_due.strftime('%B %d, %Y at %I:%M %p')} — that time has already passed.")

    db = SessionLocal()
    try:
        reminder = Reminder(
            title=title,
            description=description,
            due_at=due_at,
        )
        db.add(reminder)
        db.flush() # Assign reminder id without committing.

        # Schedule Celery task to fire exactly at due_at
        from background_worker.tasks import fire_reminder
        result = fire_reminder.apply_async(args=[reminder.id], eta=due_at)
        reminder.celery_task_id = result.id
        
        db.commit()
        db.refresh(reminder)

        local_due = due_at.astimezone(tzlocal())
        return f"Reminder '{title}' set for {local_due.strftime('%B %d, %Y at %I:%M %p')}."
    except Exception as e:
        db.rollback()
        raise ToolException(f"Failed to save reminder: {str(e)}")
    finally:
        db.close()

@tool
def list_reminder(date_filter:str="") -> str:
    """
    List active reminders from the database.
    Args:
        date_filter: Optional date to filter reminders by. Can be:
                     - Empty string for all active reminders
                     - "today" for today's reminders
                     - "this week" for reminders in the next 7 days
                     - A specific date e.g. "May 17, 2026"
    Returns a formatted list of reminders or a message if none found.
    """

    db = SessionLocal()
    try:
        query = db.query(Reminder).filter(
            Reminder.is_deleted == False,
            Reminder.is_done == False,
        )

        if date_filter:
            now = datetime.now(timezone.utc)
            if date_filter == "today":
                start = now.replace(hour=0, minute=0, second=0, microsecond=0)
                end = now.replace(hour=23, minute=59, second=59, microsecond=999999)
                query = query.filter(Reminder.due_at.between(start, end))

            elif date_filter == "this week":
                start = now
                end = now + timedelta(days=7)
                query = query.filter(Reminder.due_at.between(start, end))
            
            else:
                try:
                    parsed = datetime.strptime(date_filter, "%B %d, %Y")
                    start  = parsed.replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=timezone.utc)
                    end    = parsed.replace(hour=23, minute=59, second=59, microsecond=999999, tzinfo=timezone.utc)
                    query  = query.filter(Reminder.due_at.between(start, end))
                except ValueError:
                    raise ToolException(f"Could not parse date filter: {date_filter!r}")
                
        reminders = query.order_by(Reminder.due_at.asc()).all()

        if not reminders:
            return "No active reminders found."
        
        lines = []
        for r in reminders:
            local_due = r.due_at.astimezone(tzlocal())
            lines.append(
                f"[{r.id}] {r.title} — {local_due.strftime('%B %d, %Y at %I:%M %p')}\n"
                f"      {r.description}"
            )
        return "\n".join(lines)

    except ToolException:
        raise
    except Exception as e:
        raise ToolException(f"Failed to list reminders: {str(e)}")
    finally:
        db.close()

@tool
def delete_reminder(reminder_id: int) -> str:
    """
    Soft delete a reminder by marking it as deleted.
    Args:
        reminder_id: The id of the reminder to delete.
    Only call this tool after calling list_reminders to confirm the reminder exists and get its id.
    """
    db = SessionLocal()
    try:
        reminder = db.query(Reminder).filter(
            Reminder.id == reminder_id,
            Reminder.is_deleted == False,
        ).first()

        if not reminder:
            raise ToolException(f"Reminder with id {reminder_id} not found or already deleted.")

        reminder.is_deleted = True
        db.commit()

        return f"Reminder '{reminder.title}' has been cancelled."
    except ToolException:
        raise
    except Exception as e:
        db.rollback()
        raise ToolException(f"Failed to delete reminder: {str(e)}")
    finally:
        db.close()

@tool
def update_reminder(
    reminder_id: int,
    title: str = "",
    description: str = "",
    due_time: str = "",
    due_date: str = "",
) -> str:
    """
    Partially update a reminder by id.
    Args:
        reminder_id: The id of the reminder to update.
        title: New title for the reminder. Leave empty to keep existing.
        description: New description. Leave empty to keep existing.
        due_time: New time for the reminder. Can be absolute ("10:00 PM") or relative ("in 2 hours"). Leave empty to keep existing.
        due_date: New date for the reminder e.g. "May 17, 2026". Leave empty to keep existing or for relative times.
    Only call this tool after calling list_reminders to confirm the reminder exists and get its id.
    At least one of title, description, or due_time must be provided.
    """
    db = SessionLocal()
    try:
        reminder = db.query(Reminder).filter(
            Reminder.id == reminder_id,
            Reminder.is_deleted == False,
        ).first()

        if not reminder:
            raise ToolException(f"Reminder with id {reminder_id} not found or already deleted.")

        if not any([title, description, due_time]):
            raise ToolException("No fields to update — provide at least one of title, description, or due_time.")

        if title:
            reminder.title = title
        if description:
            reminder.description = description
        if due_time:
            try:
                due_at = _parse_due_at(due_date, due_time)
                now    = datetime.now(timezone.utc)
                if due_at <= now:
                    local_due = due_at.astimezone(tzlocal())
                    raise ToolException(f"Cannot update reminder to {local_due.strftime('%B %d, %Y at %I:%M %p')} — that time has already passed.")
                
                if reminder.celery_task_id:
                    from background_worker.worker import celery
                    celery.control.revoke(reminder.celery_task_id, terminate=True)
                reminder.due_at = due_at

                # Schedule new celery task
                from background_worker.tasks import fire_reminder
                result = fire_reminder.apply_async(args=[reminder.id], eta=due_at)
                reminder.celery_task_id = result.id
                
            except (ValueError, OverflowError) as e:
                raise ToolException(f"Failed to update reminder: could not parse date/time — {e}")

        db.commit()
        db.refresh(reminder)

        local_due = reminder.due_at.astimezone(tzlocal())
        return f"Reminder '{reminder.title}' updated — due {local_due.strftime('%B %d, %Y at %I:%M %p')}."

    except ToolException:
        raise
    except Exception as e:
        db.rollback()
        raise ToolException(f"Failed to update reminder: {str(e)}")
    finally:
        db.close()