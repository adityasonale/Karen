# container.py
import redis
from database.database import init_db
from document_services.document_loader import DocumentLoader
from memory_engine.services import MemoryEngine
from modules.response_module import Speaker
from settings import MINILM_CONFIG, CELERY_BROKER_URL, USE_GCS, GCS_BUCKET_NAME
from background_worker.thread_worker import ThreadWorker
from utils.logger import get_logger

logger = get_logger(__name__)


class AppContainer:
    """
    Single source of truth for all shared, heavy resources.
    All instances are created once at startup and reused everywhere.
    """

    def __init__(self, config: dict, mode: str = 'online'):
        self.config = config
        self.mode = mode

        # --- Always needed ---
        init_db()  # ensure all tables exist before anything else runs

        # Update global mode in settings
        import settings
        settings.KAREN_MODE = mode

        # Store current mode in Redis so Celery worker can read it at fire time
        r = redis.from_url(CELERY_BROKER_URL)
        r.set("karen_mode", mode)

        self._reschedule_pending_reminders()

        self.thread_worker = ThreadWorker(max_workers=4)

        self.memory_engine = MemoryEngine(
            embedding_dim=MINILM_CONFIG['embedding_dim'],
            data_dir='data'
        )

        loader = DocumentLoader(
            directory_path=config['document_paths']['me'],
            index_path=config['document_paths']['vdb_dir']
        )

        if USE_GCS:
            if GCS_BUCKET_NAME:
                loader.sync_from_bucket(GCS_BUCKET_NAME)
            else:
                logger.warning("USE_GCS is true but GCS_BUCKET_NAME is not set — skipping sync")

        logger.info("Loading vector store...")
        self.vector_store = loader.create_or_load_vector_store()

        # --- Mode-dependent ---
        self.speaker = Speaker() if mode in ('online', 'voice') else None

        # --- Built last (depends on everything above) ---
        self.assistant = None  # call build() after init

    def _reschedule_pending_reminders(self):
        """
        On startup, reload any pending reminders from DB and reschedule
        their Celery tasks. Handles the case where Karen was shut down
        before a reminder fired.
        """
        from datetime import datetime, timezone
        from dateutil.tz import tzutc
        from database.database import SessionLocal
        from database.models import Reminder
        from background_worker.tasks import fire_reminder

        db = SessionLocal()
        try:
            now = datetime.now(timezone.utc).replace(tzinfo=tzutc())
            pending = db.query(Reminder).filter(
                Reminder.is_done == False,
                Reminder.due_at > now,
            ).all()

            for reminder in pending:
                fire_reminder.apply_async(args=[reminder.id], eta=reminder.due_at)
                logger.info("Rescheduled reminder '%s' for %s", reminder.title, reminder.due_at)

            if pending:
                logger.info("%d reminder(s) rescheduled on startup.", len(pending))

        except Exception as e:
            logger.error("Failed to reschedule reminders on startup: %s", e)
        finally:
            db.close()

    def build(self):
        """Call after __init__ to wire up the assistant."""
        from core.assistant import VirtualAssistant
        self.assistant = VirtualAssistant(self)
        return self