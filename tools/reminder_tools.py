from database.database import SessionLocal
from database.models import Reminder


def create_reminder(title: str, description: str, due_date: str, due_time: str) -> str:
    db = SessionLocal()
    try:
        reminder = Reminder(
            title=title,
            description=description,
            due_date=due_date,
            due_time=due_time,
        )
        db.add(reminder)
        db.commit()
        return f"Reminder '{title}' saved for {due_date} at {due_time}."
    except Exception as e:
        db.rollback()
        return f"Failed to save reminder: {str(e)}"
    finally:
        db.close()
