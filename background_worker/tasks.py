import json
import redis

from background_worker.worker import celery
from celery import shared_task
from llm.llm_client import get_llm_response
from settings import CELERY_BROKER_URL
from background_worker.system_monitoring import BatteryEvaluator, CPUHealthEvaluator, NetworkHealthEvaluator, MemoryHealthEvaluator, MonitoringService as monitoring_service
from utils.logger import get_logger


logger = get_logger(__name__)

def save_exchange_memory(memory_engine, query, response):
    """Persist one exchange to long-term memory. Runs on ThreadWorker."""
    try:
        memory_engine.add_to_episodic_memory(query, response)
    except Exception as e:
        logger.error("Episodic memory save failed: %s", e, exc_info=True)

    extract_and_save_semantic_memory(memory_engine, query, response)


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
        logger.error("Semantic memory extraction failed: %s", e, exc_info=True)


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
            logger.warning("Reminder %d not found.", reminder_id)
            return

        if reminder.is_done:
            logger.debug("Reminder %d already done, skipping.", reminder_id)
            return

        logger.info("Firing reminder: %s — %s", reminder.title, reminder.description)

        if mode == "online":
            try:
                from modules.response_module import Speaker
                from notifications.notification_services import NotificationService
                notification_service = NotificationService()
                notification_service.notify(
                    title=f"Reminder: {reminder.title}",
                    message=reminder.description,
                    severity="info",
                    channels=["discord"]
                )
                speaker = Speaker()
                speaker.speak(f"Reminder: {reminder.description}")
            except Exception as e:
                logger.error("TTS failed for reminder %d: %s", reminder_id, e)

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
                logger.error("Discord notification failed for reminder %d: %s", reminder_id, e)

        # Mark as done
        reminder.is_done = True
        db.commit()

    except Exception as e:
        db.rollback()
        logger.error("Error firing reminder %d: %s", reminder_id, e, exc_info=True)
        raise self.retry(exc=e, countdown=60)
    finally:
        db.close()

@shared_task
def collect_cpu_metrics():
    cpu_metric = monitoring_service().collect_cpu_metrics()
    evaluator = CPUHealthEvaluator()
    issue = evaluator.evaluate(cpu_metric)
    return issue

@shared_task
def collect_memory_metrics():
    memory_usage = monitoring_service().collect_memory_metrics()
    evaluator = MemoryHealthEvaluator()
    issue = evaluator.evaluate(memory_usage)
    return issue

@shared_task
def collect_network_metrics():
    network_usage = monitoring_service().collect_network_metrics()
    evaluator = NetworkHealthEvaluator()
    issue = evaluator.evaluate(network_usage)
    return issue

@shared_task
def collect_battery_metrics():
    battery_level = monitoring_service().collect_battery_metrics()
    evaluator = BatteryEvaluator()
    issue = evaluator.evaluate(battery_level)
    return issue

@shared_task
def collect_process_metrics():
    processes = monitoring_service().collect_process_metrics()
    return processes
