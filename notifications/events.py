"""
Karen's event stream: things clients (HUD, apps) should hear about as they happen.

Any process (the Celery worker, Karen) publishes to one Redis channel; the API's
GET /events forwards each event to every connected client as Server-Sent Events.
An event is JSON with a `type` (e.g. "reminder") plus that type's fields.
"""
import json

import redis

from settings import CELERY_BROKER_URL
from utils.logger import get_logger

logger = get_logger(__name__)

EVENTS_CHANNEL = "karen:events"


def publish_event(event_type: str, **data) -> None:
    payload = json.dumps({"type": event_type, **data}, default=str)
    receivers = redis.from_url(CELERY_BROKER_URL).publish(EVENTS_CHANNEL, payload)
    logger.info("Published %s event to %d client stream(s)", event_type, receivers)
