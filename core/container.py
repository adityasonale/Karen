# container.py
import os
import redis
from qdrant_client import QdrantClient
import threading

from database.database import init_db
from document_services.document_loader import DocumentLoader
from mcp_client import MCPClient, MCPServerConfig, MCPToolRegistry, build_langchain_tools
from memory import Memory
from core.identity import ProfileDirectory
from core.tools import ToolRegistry
from embedding_engine.services import EmbeddingServices
from modules.response_module import Speaker
from settings import MINILM_CONFIG, CELERY_BROKER_URL, USE_GCS, GCS_BUCKET_NAME, VERONICA_API_KEY, SHORT_TERM_MEM, LONG_TERM_MEM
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

        # Who Karen may be talking to (config: profiles, default_speaker)
        self.profiles = ProfileDirectory.from_config(config)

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

        # Single QdrantClient shared across memory engine and document store
        qdrant_client = QdrantClient(path="data/qdrant_db")

        # Single embedding model loaded once; shared across memory and document retrieval
        embedding_service = EmbeddingServices()
        embed_fn = embedding_service.get_embeddings

        # Karen's memory layer (memory/): agents only ever see this object
        self.memory = Memory(
            embed=embed_fn,
            embedding_dim=MINILM_CONFIG['embedding_dim'],
            qdrant_client=qdrant_client,
            executor=self.thread_worker,
            short_term_size=SHORT_TERM_MEM['short_term_mem_context_size'],
            semantic_k=LONG_TERM_MEM.get('semantic_k', 5),
            episodic_k=LONG_TERM_MEM.get('episodic_k', 5),
            min_score=LONG_TERM_MEM.get('min_score', 0.35),
        )

        base_dir = config['document_paths']['base']
        loader = DocumentLoader(directory_path=base_dir)

        if USE_GCS:
            if GCS_BUCKET_NAME:
                loader.sync_from_bucket(GCS_BUCKET_NAME)
            else:
                logger.warning("USE_GCS is true but GCS_BUCKET_NAME is not set — skipping sync")

        logger.info("Syncing document collections...")
        docs = loader.sync_all_collections(qdrant_client, embed_fn)

        collection_names = [
            f for f in os.listdir(base_dir)
            if os.path.isdir(os.path.join(base_dir, f))
        ]
        logger.info("Active collections: %s", collection_names)

        logger.info("Building hybrid retriever...")
        from document_services.hybrid_retriever import HybridRetriever
        from document_services.reranker import LocalReranker
        hs_cfg  = config.get("hybrid_search", {})
        rr_cfg  = config.get("reranker", {})

        reranker = None
        if rr_cfg.get("enabled", False):
            reranker = LocalReranker(model_name=rr_cfg.get("model", "cross-encoder/ms-marco-MiniLM-L-6-v2"))

        self.retriever = HybridRetriever(
            qdrant_client=qdrant_client,
            embed_fn=embed_fn,
            docs=docs,
            collection_names=collection_names,
            k=hs_cfg.get("k", 5),
            retrieval_k=hs_cfg.get("retrieval_k", 20),
            bm25_weight=hs_cfg.get("bm25_weight", 0.4),
            semantic_weight=hs_cfg.get("semantic_weight", 0.6),
            reranker=reranker,
        )

        # --- Mode-dependent ---
        self.speaker = Speaker() if mode in ('online', 'voice') else None

        # --- Built last (depends on everything above) ---
        self.assistant = None  # call build() after init

        self.mcp_client = None
        # Empty until init_mcp() fills it; the same object is updated in place
        # (here and on reconnect), so everything holding it sees the live tools.
        self.mcp_tool_registry = MCPToolRegistry([])

        # Every tool Karen can call — local + MCP — with its labels (core/tools.py)
        self.tools = ToolRegistry.from_config(config, self.mcp_tool_registry)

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
    
    def init_mcp(self) -> None:

        server_configs_raw = self.config.get("mcp_servers", [])
        if not server_configs_raw:
            logger.info("No MCP servers configured — skipping MCP init")
            return

        configs = [MCPServerConfig(**s) for s in server_configs_raw]
        for c in configs:
            if c.name == "veronica":
                if VERONICA_API_KEY:
                    c.api_key = VERONICA_API_KEY
                else:
                    logger.warning("VERONICA_API_KEY is not set — connecting to Veronica without auth")
        self.mcp_client = MCPClient(configs)
        self.mcp_client.connect_all_sync()
        mcp_tools = self.mcp_client.run_coro(build_langchain_tools(self.mcp_client))
        self.mcp_tool_registry.update(mcp_tools)

