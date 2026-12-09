# container.py
from qdrant_client import QdrantClient
import threading

from database.database import init_db
from document_services.document_loader import DocumentLoader
from document_services.indexer import document_roots, index_from_config
from mcp_client import MCPClient, MCPServerConfig, MCPToolRegistry, build_langchain_tools
from memory import Memory
from memory.episodic import EpisodeLog
from memory.semantic import FactLog
from memory.vectors import EPISODES as EPISODE_INDEX, FACTS as FACT_INDEX, VectorIndex
from core.identity import ProfileDirectory
from core.tools import ToolRegistry, ToolSpec
from embedding_engine.services import EmbeddingServices
from modules.response_module import Speaker
from document_services.vault import Vault
from tools.document_tools import make_search_documents
from tools.note_tools import make_note_tools
from settings import MINILM_CONFIG, USE_GCS, GCS_BUCKET_NAME, VERONICA_API_KEY, SHORT_TERM_MEM, QDRANT_URL, EPISODES, FACTS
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

        self._reschedule_pending_reminders()

        self.thread_worker = ThreadWorker(max_workers=4)

        # QdrantClient for the document store (the Qdrant server, see docker-compose.yml)
        qdrant_client = QdrantClient(url=QDRANT_URL)

        # Single embedding model loaded once, for document retrieval
        embedding_service = EmbeddingServices()
        embed_fn = embedding_service.get_embeddings

        # Karen's memory layer (memory/): agents only ever see this object.
        # Episodes and facts are matched to the query with the same embedding model,
        # through their Qdrant collections (karen_episodes, karen_facts).
        self.memory = Memory(
            executor=self.thread_worker,
            episodes=EpisodeLog(VectorIndex(qdrant_client, EPISODE_INDEX, embed_fn)),
            facts=FactLog(VectorIndex(qdrant_client, FACT_INDEX, embed_fn)),
            short_term_size=SHORT_TERM_MEM['short_term_mem_context_size'],
            recent_episodes=EPISODES["recall_recent"],
            similar_episodes=EPISODES["recall_similar"],
            similarity_threshold=EPISODES["similarity_threshold"],
            similar_facts=FACTS["recall_similar"],
            fact_threshold=FACTS["similarity_threshold"],
        )

        base_dir = config['document_paths']['base']
        loader = DocumentLoader(directory_path=base_dir)

        if USE_GCS:
            if GCS_BUCKET_NAME:
                loader.sync_from_bucket(GCS_BUCKET_NAME)
            else:
                logger.warning("USE_GCS is true but GCS_BUCKET_NAME is not set — skipping sync")

        # The vault + data/documents, chunked into one collection; only changed files are embedded
        self.document_index = index_from_config(config, qdrant_client, embed_fn)
        self.document_index.sync(document_roots(config))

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
            collection=self.document_index.collection,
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
        # The owner's documents: private, so medium (guests are refused). Text from files: untrusted.
        # Each search first syncs the index, so notes changed since startup are searched as they are now.
        roots = document_roots(config)
        refresh = lambda: self.document_index.sync(roots)
        self.tools.register(ToolSpec(
            make_search_documents(self.retriever, config["knowledge"]["min_rerank_score"], refresh),
            group="documents", risk="medium", untrusted_output=True,
            read_only=True, parallel_safe=True,
        ))
        # The owner's notes, readable and changeable (tools/note_tools.py), when a vault is configured.
        vault_path = (config.get("vault") or {}).get("path")
        if vault_path:
            for spec in make_note_tools(Vault(vault_path, on_change=refresh)):
                self.tools.register(spec)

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

