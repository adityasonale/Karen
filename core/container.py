# container.py
from document_services.document_loader import DocumentLoader
from llm.llm_service import LLMServices
from memory_engine.services import MemoryEngine
from modules.response_module import Speaker
from settings import MINILM_CONFIG


class AppContainer:
    """
    Single source of truth for all shared, heavy resources.
    All instances are created once at startup and reused everywhere.
    """

    def __init__(self, config: dict, mode: str = 'online'):
        self.config = config

        # --- Always needed ---
        self.llm = LLMServices()

        self.memory_engine = MemoryEngine(
            embedding_dim=MINILM_CONFIG['embedding_dim'],
            data_dir='data'
        )

        loader = DocumentLoader(
            directory_path=config['document_paths']['me'],
            index_path=config['document_paths']['vdb_dir']
        )
        print("📄 Loading vector store...")
        self.vector_store = loader.create_or_load_vector_store()
        self.embeddings = loader.embeddings

        # --- Mode-dependent ---
        self.speaker = Speaker() if mode in ('online', 'voice') else None

        # --- Built last (depends on everything above) ---
        self.assistant = None  # call build() after init

    def build(self):
        """Call after __init__ to wire up the assistant."""
        from core.assistant import VirtualAssistant
        self.assistant = VirtualAssistant(self)
        return self