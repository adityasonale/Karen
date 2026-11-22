import sys
import os

# Ensure project root is in path so all modules are importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from celery import Celery
from celery.schedules import crontab
from settings import CELERY_BACKEND_URL, CELERY_BROKER_URL, CELERY_TIMEZONE, EPISODES, FACTS

celery = Celery(
    "background_worker",
    broker=CELERY_BROKER_URL,
    backend=CELERY_BACKEND_URL,
    include=["background_worker.tasks"]
)

celery.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone=CELERY_TIMEZONE,
    enable_utc=True,
    task_acks_late=True,           # acknowledge after completion, not before
    worker_prefetch_multiplier=1,  # one task at a time per worker
    broker_connection_retry_on_startup=True,
)

celery.conf.beat_schedule_filename = str(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime", "beat","celerybeat-schedule"))
# The folder is gitignored, so a fresh checkout (the Docker build) doesn't have it.
os.makedirs(os.path.dirname(celery.conf.beat_schedule_filename), exist_ok=True)

# The episode builder and fact extractor have their own queue and worker, so reminders on the default
# queue never wait behind an LLM call. Exactly one beat may run: a celery-beat
# process on Windows (-B doesn't work there), -B on the memory worker in Docker. The system-monitoring tasks in tasks.py are
# not scheduled (see docs/backlog.md).
celery.conf.task_routes = {
    "background_worker.tasks.build_episodes": {"queue": "memory"},
    "background_worker.tasks.extract_facts": {"queue": "memory"},
}

celery.conf.beat_schedule = {
    "build-episodes": {
        "task": "background_worker.tasks.build_episodes",
        "schedule": EPISODES["build_every_minutes"] * 60.0,
    },
    "extract-facts": {
        "task": "background_worker.tasks.extract_facts",
        "schedule": FACTS["extract_every_minutes"] * 60.0,
    },
}
