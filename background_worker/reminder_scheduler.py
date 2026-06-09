import threading
from datetime import datetime
from utils.logger import get_logger

logger = get_logger(__name__)


class ReminderScheduler:
    """
    Polls the DB every `poll_interval` seconds for due reminders and fires
    a notification (print + optional TTS). Runs as a daemon thread so it
    stops automatically when the main process exits.
    """

    def __init__(self, speaker=None, poll_interval: int = 60):
        self._speaker = speaker
        self._poll_interval = poll_interval
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True, name="reminder-scheduler")
        self._thread.start()
        logger.info("ReminderScheduler started — checking every %ds", self._poll_interval)

    def stop(self):
        self._stop_event.set()

    def _run(self):
        self._check_due_reminders()
        while not self._stop_event.wait(self._poll_interval):
            self._check_due_reminders()

    def _check_due_reminders(self):
        from database.database import SessionLocal
        from database.models import Reminder

        now = datetime.now()
        db = SessionLocal()
        try:
            due = (
                db.query(Reminder)
                .filter(Reminder.due_at <= now, Reminder.is_done == False)  # noqa: E712
                .all()
            )
            for reminder in due:
                self._notify(reminder)
                reminder.is_done = True
            if due:
                db.commit()
        except Exception as e:
            logger.error("Error checking reminders: %s", e, exc_info=True)
            db.rollback()
        finally:
            db.close()

    def _notify(self, reminder):
        parts = [f"Reminder: {reminder.title}"]
        if reminder.description:
            parts.append(reminder.description)
        message = ". ".join(parts)

        logger.info("🔔 %s", message)
        print(f"\n🔔 {message}\n")   # keep terminal print for immediate visibility

        if self._speaker:
            try:
                self._speaker.speak(message)
            except Exception as e:
                logger.error("TTS failed for reminder '%s': %s", reminder.title, e)
