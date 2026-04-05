from celery import Celery
from settings import CELERY_BACKEND_URL, CELERY_BROKER_URL

celery = Celery(
    "background_worker",
    broker=CELERY_BROKER_URL,
    backend=CELERY_BACKEND_URL,
    include=["background_worker.tasks"]  # auto-discover tasks
)

celery.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone=data['celery']['timezone'],
    enable_utc=True,
    task_acks_late=True,           # acknowledge after completion, not before
    worker_prefetch_multiplier=1,  # one task at a time per worker
)