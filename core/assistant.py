from document_services.document_loader import DocumentLoader
from langgraph_module.nodes import initialize_nodes

class VirtualAssistant:
    """core assistant engine"""

    def __init__(self, config:dict):
        self.config = config
        self.vector_store = None
        self.embeddings = None
        self._initialize()

    def _initialize(self):
        """Setup shared resources"""
        # Load documents and create vector store
        loader = DocumentLoader(
            directory_path=self.config['document_paths']['me'],
            index_path=self.config['document_paths']['vdb_dir']
        )
        self.vector_store = loader.create_or_load_vector_store()
        self.embeddings = loader.embeddings

        # Initialize nodes with shared resources
        # Nodes can now access vector store and embeddings
        initialize_nodes(
            vstore=self.vector_store,
            threshold=self.config['similarity_threshold'],
            embed_model=self.embeddings
        )