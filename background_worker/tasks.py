from background_worker.worker import celery
from celery import shared_task
from settings import EPISODES, FACTS, REMINDER_CHANNELS
from background_worker.system_monitoring import BatteryEvaluator, CPUHealthEvaluator, NetworkHealthEvaluator, MemoryHealthEvaluator, MonitoringService as monitoring_service
from utils.logger import get_logger


logger = get_logger(__name__)


@celery.task(bind=True, max_retries=3)
def fire_reminder(self, reminder_id: int):
    """
    Fires when a reminder is due and delivers it on every channel in
    config.yaml: reminders.channels (discord, speak, events).
    """
    from database.database import SessionLocal
    from database.models import Reminder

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

        # Each channel is independent: one failing doesn't stop the others.
        if "discord" in REMINDER_CHANNELS:
            try:
                from notifications.notification_services import NotificationService
                # The description often just repeats the title; send it only when it adds something.
                same = (reminder.description or "").strip().lower() == reminder.title.strip().lower()
                NotificationService().notify(
                    title=f"🔔 Reminder: {reminder.title}",
                    message="" if same else reminder.description,
                    severity="info",
                    channels=["discord"]
                )
            except Exception as e:
                logger.error("Discord notification failed for reminder %d: %s", reminder_id, e)

        if "speak" in REMINDER_CHANNELS:
            try:
                from modules.response_module import Speaker
                Speaker().speak(f"Reminder: {reminder.description}")
            except Exception as e:
                logger.error("TTS failed for reminder %d: %s", reminder_id, e)

        if "events" in REMINDER_CHANNELS:
            try:
                from datetime import timezone
                from notifications.events import publish_event
                # SQLite returns due_at as naive UTC; label it so clients can convert it.
                due_at = reminder.due_at.replace(tzinfo=timezone.utc).isoformat()
                publish_event("reminder", id=reminder.id, title=reminder.title,
                              description=reminder.description, due_at=due_at)
            except Exception as e:
                logger.error("Event publish failed for reminder %d: %s", reminder_id, e)

        # Mark as done
        reminder.is_done = True
        db.commit()

        # Turn log: Karen did this on its own, so no query, speaker or tool calls.
        try:
            from memory.turns import TurnLog
            said = f"Reminder '{reminder.title}' went off."
            TurnLog().add(
                route="reminder_scheduler", query=None, response=said,
                steps=[{"agent": "reminder_scheduler", "task": None, "response": said,
                        "outcome": "success", "tool_calls": []}],
                speaker_id=None, thread_id=None,
            )
        except Exception as e:
            logger.error("Turn log save failed for reminder %d: %s", reminder_id, e)

    except Exception as e:
        db.rollback()
        logger.error("Error firing reminder %d: %s", reminder_id, e, exc_info=True)
        raise self.retry(exc=e, countdown=60)
    finally:
        db.close()

@celery.task
def build_episodes():
    """
    Beat runs this every episodes.build_every_minutes: one LLM call over the
    oldest unprocessed turns, cut at a pause of episodes.gap_minutes (memory/episodic.py).
    Runs on the memory worker (queue `memory`), never the reminder worker; one
    batch per run keeps each run to one LLM call. Embeds with MiniLM on the CPU
    and writes the vectors to Qdrant (karen_episodes).
    """
    from datetime import timedelta
    from qdrant_client import QdrantClient
    from database.database import init_db
    from memory.episodic import EpisodeBuilder
    from memory.vectors import EPISODES as INDEX, VectorIndex, cpu_embed
    from settings import QDRANT_URL

    init_db()
    index = VectorIndex(QdrantClient(url=QDRANT_URL), INDEX, cpu_embed())
    episodes = EpisodeBuilder(index).run(gap=timedelta(minutes=EPISODES["gap_minutes"]), max_batches=1)
    if episodes:
        logger.info("Built %d episode(s) from turns %s", len(episodes),
                    [i for e in episodes for i in e["turn_ids"]])


@celery.task
def extract_facts():
    """
    Beat runs this every facts.extract_every_minutes: one LLM call over the
    oldest turns the fact extractor hasn't read, cut at a pause of
    facts.gap_minutes (memory/semantic.py). Memory worker only, like build_episodes.
    Embeds with MiniLM on the CPU and writes the vectors to Qdrant (karen_facts).
    """
    from datetime import timedelta
    from qdrant_client import QdrantClient
    from database.database import init_db
    from memory.semantic import FactExtractor
    from memory.vectors import FACTS as INDEX, VectorIndex, cpu_embed
    from settings import QDRANT_URL

    init_db()
    index = VectorIndex(QdrantClient(url=QDRANT_URL), INDEX, cpu_embed())
    changes = FactExtractor(index).run(gap=timedelta(minutes=FACTS["gap_minutes"]), max_batches=1)
    if changes:
        logger.info("Fact changes: %s", [(c["op"], c["id"], c.get("new_id")) for c in changes])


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
