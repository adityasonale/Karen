import json
import redis
from llm.llm_client import get_llm_response
from background_worker.worker import celery
from settings import CELERY_BROKER_URL


def extract_and_save_semantic_memory(memory_engine, query, response):
    try:
        raw = get_llm_response(
            request_type="memory-extraction",
            request_name="semantic-memory-extraction",
            query=query,
            content=response
        )

        facts = json.loads(raw)
        if facts:
            memory_engine.add_to_semantic_memory(facts)
    except Exception as e:
        print(f"[SemanticMemory] Extraction failed: {e}")


def _get_karen_mode() -> str:
    """Read current Karen mode from Redis."""
    try:
        r = redis.from_url(CELERY_BROKER_URL)
        mode = r.get("karen_mode")
        return mode.decode("utf-8") if mode else "online"
    except Exception:
        return "online"


@celery.task(bind=True, max_retries=3)
def fire_reminder(self, reminder_id: int):
    """
    Fires when a reminder is due.
    Reads current mode from Redis and notifies accordingly.
    """
    from database.database import SessionLocal
    from database.models import Reminder

    mode = _get_karen_mode()

    db = SessionLocal()
    try:
        reminder = db.query(Reminder).filter(Reminder.id == reminder_id).first()

        if not reminder:
            print(f"[ReminderChecker] Reminder {reminder_id} not found.")
            return

        if reminder.is_done:
            print(f"[ReminderChecker] Reminder {reminder_id} already done, skipping.")
            return

        print(f"\n🔔 Reminder: {reminder.title} — {reminder.description}")

        if mode == "online":
            try:
                from modules.response_module import Speaker
                speaker = Speaker()
                speaker.speak(f"Reminder: {reminder.title}. {reminder.description}")
            except Exception as e:
                print(f"[ReminderChecker] TTS failed: {e}")

        elif mode == "chat":
            try:
                import requests
                from settings import DISCORD_BOT_TOKEN
                r = redis.from_url(CELERY_BROKER_URL)
                channel_id = r.get("discord_channel_id")
                if channel_id:
                    channel_id = channel_id.decode("utf-8")
                    requests.post(
                        f"https://discord.com/api/v10/channels/{channel_id}/messages",
                        headers={"Authorization": f"Bot {DISCORD_BOT_TOKEN}"},
                        json={"content": f"🔔 **Reminder:** {reminder.title}\n{reminder.description}"}
                    )
            except Exception as e:
                print(f"[ReminderChecker] Discord notification failed: {e}")

        # Mark as done
        reminder.is_done = True
        db.commit()

    except Exception as e:
        db.rollback()
        print(f"[ReminderChecker] Error firing reminder {reminder_id}: {e}")
        raise self.retry(exc=e, countdown=60)
    finally:
        db.close()
