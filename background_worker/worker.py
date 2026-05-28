import sys
import os

# Ensure project root is in path so all modules are importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from celery import Celery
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