import sys
import os

# Ensure project root is in path so all modules are importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from celery import Celery
from celery.schedules import crontab
from settings import CELERY_BACKEND_URL, CELERY_BROKER_URL, CELERY_TIMEZONE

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

celery.conf.beat_schedule = {
    "cpu-monitor": {
        "task": "background_worker.tasks.collect_cpu_metrics",
        "schedule": 10.0,
    },
    "memory-monitor": {
        "task": "background_worker.tasks.collect_memory_metrics",
        "schedule": 10.0,
    },
    "network-monitor": {
        "task": "background_worker.tasks.collect_network_metrics",
        "schedule": 10.0,
    },
    "process-monitor": {
        "task": "background_worker.tasks.collect_process_metrics",
        "schedule": 30.0,
    },
    "battery-monitor": {
        "task": "background_worker.tasks.collect_battery_metrics",
        "schedule": 60.0,
    },
}
