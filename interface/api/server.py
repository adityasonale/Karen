"""FastAPI interface"""
import asyncio
import json
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Request, Security
from fastapi.responses import StreamingResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel
import redis.asyncio as aioredis
import uvicorn

from notifications.events import EVENTS_CHANNEL
from settings import KAREN_API_ACCESS_KEY, CELERY_BROKER_URL
from utils.logger import get_logger

logger = get_logger(__name__)

api_key_header = APIKeyHeader(name="X-API-Key")

class ChatRequest(BaseModel):
    query: str
    thread_id: str = "default"

class ChatResponse(BaseModel):
    response: str
    thread_id: str
    pending: bool = False
    question: str | None = None

class ReminderOut(BaseModel):
    id: int
    title: str
    description: str | None
    due_at: datetime
    is_done: bool

# Idle streams get an SSE comment this often, so proxies keep them open and a
# client that went away is noticed.
_KEEPALIVE_SECONDS = 15


class APIInterface:
    def __init__(self, container):
        self.assistant = container.assistant
        self.app = self._create_app()

    def verify_api_key(self, api_key: str = Security(api_key_header)):
        if not KAREN_API_ACCESS_KEY:
            raise HTTPException(status_code=500, detail="Server misconfigured: API key not set.")
        if api_key != KAREN_API_ACCESS_KEY:
            raise HTTPException(status_code=403, detail="Invalid Key for Server access.")

    def _create_app(self) -> FastAPI:
        app = FastAPI(title="Karen API", version="1.0.0")

        @app.post("/chat", response_model=ChatResponse)
        async def chat(request: ChatRequest, api_key: str = Security(api_key_header)):
            self.verify_api_key(api_key)
            try:
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None,
                    lambda: self.assistant.run(request.query, thread_id=request.thread_id)
                )

                return ChatResponse(
                    response=result["response"],
                    thread_id=request.thread_id,
                    pending=result["pending"],
                    question=result["question"],
                )
            except Exception as e:
                logger.error("Error handling /chat request (thread_id=%s): %s", request.thread_id, e, exc_info=True)
                raise HTTPException(status_code=500, detail="Something went wrong processing your request.")

        @app.get("/events")
        async def events(request: Request, api_key: str = Security(api_key_header)):
            """
            Server-Sent Events: every event Karen publishes (notifications/events.py),
            e.g. `event: reminder` with the reminder as JSON in `data:`. Live only;
            what fired while a client was away comes from GET /reminders.
            """
            self.verify_api_key(api_key)
            return StreamingResponse(self._event_stream(request), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

        @app.get("/reminders", response_model=list[ReminderOut])
        def reminders(fired_since: datetime | None = None, api_key: str = Security(api_key_header)):
            """Pending reminders, plus ones that fired since `fired_since` (ISO 8601) if given."""
            self.verify_api_key(api_key)
            from database.database import SessionLocal
            from database.models import Reminder

            db = SessionLocal()
            try:
                wanted = Reminder.is_done == False  # noqa: E712
                if fired_since is not None:
                    # SQLite keeps due_at as naive UTC; compare in the same terms.
                    if fired_since.tzinfo is not None:
                        fired_since = fired_since.astimezone(timezone.utc).replace(tzinfo=None)
                    wanted = wanted | (Reminder.is_done & (Reminder.due_at >= fired_since))
                rows = (db.query(Reminder)
                        .filter(Reminder.is_deleted == False, wanted)  # noqa: E712
                        .order_by(Reminder.due_at.asc()).all())
                return [ReminderOut(id=r.id, title=r.title, description=r.description,
                                    due_at=r.due_at.replace(tzinfo=timezone.utc), is_done=r.is_done)
                        for r in rows]
            finally:
                db.close()

        @app.get("/health")
        async def health():
            return {"status": "healthy"}

        return app

    async def _event_stream(self, request: Request):
        r = aioredis.from_url(CELERY_BROKER_URL)
        pubsub = r.pubsub()
        await pubsub.subscribe(EVENTS_CHANNEL)
        logger.info("Event stream client connected")
        try:
            yield ": connected\n\n"
            while not await request.is_disconnected():
                message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=_KEEPALIVE_SECONDS)
                if message is None:
                    yield ": keepalive\n\n"
                    continue
                event = json.loads(message["data"])
                yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
        finally:
            await pubsub.unsubscribe(EVENTS_CHANNEL)
            await pubsub.aclose()
            await r.aclose()
            logger.info("Event stream client disconnected")

    def run(self, host: str = "0.0.0.0", port: int = 8000):
        logger.info("Starting Karen API on %s:%s", host, port)
        uvicorn.run(self.app, host=host, port=port)
