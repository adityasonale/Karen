from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from qdrant_client.models import Distance, VectorParams, PointStruct

from settings import MINILM_CONFIG
from utils.logger import get_logger
import os

logger = get_logger(__name__)


class DocumentLoader:
    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}

    def __init__(self, directory_path: str):
        self.directory_path = directory_path
        if not os.path.isdir(self.directory_path):
            raise ValueError(f"Invalid directory: {self.directory_path}")

    def _get_loader(self, file_path: str):
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            return PyPDFLoader(file_path)
        elif ext == ".txt":
            return TextLoader(file_path)
        elif ext in (".md", ".markdown"):
            return UnstructuredMarkdownLoader(file_path)
        else:
            raise ValueError(f"No loader for extension: {ext}")

    def _sanitize(self, docs):
        for d in docs:
            d.page_content = " ".join(d.page_content.split())
        return docs

    def _split(self, docs):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=75,
            separators=["\n\n", "\n", r"(?<=\. )", " "],
        )
        return splitter.split_documents(docs)

    def load_and_split_documents(self):
        """Load, sanitize, and split all documents. Used by both Qdrant and BM25."""
        all_docs = []
        for file in os.listdir(self.directory_path):
            full_path = os.path.join(self.directory_path, file)
            if not os.path.isfile(full_path):
                continue
            ext = os.path.splitext(full_path)[1].lower()
            if ext not in self.SUPPORTED_EXTENSIONS:
                continue
            try:
                loader = self._get_loader(full_path)
                docs = loader.load()
                all_docs.extend(docs)
                logger.debug("Loaded document: %s", file)
            except Exception as e:
                logger.warning("Skipping %s: %s", file, e)

        if not all_docs:
            raise ValueError("No documents were successfully loaded!")

        return self._split(self._sanitize(all_docs))

    def create_or_load_collection(self, client, embed_fn, docs, collection_name="documents"):
        """
        Populate the Qdrant collection with document chunks if not already indexed.
        Skips upsert on restart when the collection is already populated.
        """
        embedding_dim = MINILM_CONFIG["embedding_dim"]
        existing = [c.name for c in client.get_collections().collections]

        if collection_name in existing:
            count = client.count(collection_name).count
            if count > 0:
                logger.info(
                    "Qdrant '%s' collection already has %d chunks — skipping indexing.",
                    collection_name, count,
                )
                return
        else:
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=embedding_dim, distance=Distance.COSINE),
            )

        logger.info("Embedding %d chunks into Qdrant '%s'...", len(docs), collection_name)
        points = [
            PointStruct(
                id=i,
                vector=embed_fn(doc.page_content),
                payload={"page_content": doc.page_content, "metadata": doc.metadata},
            )
            for i, doc in enumerate(docs)
        ]
        client.upsert(collection_name=collection_name, points=points)
        logger.info("Indexed %d chunks into Qdrant '%s'.", len(docs), collection_name)

    def sync_from_bucket(self, bucket_name: str):
        from google.cloud import storage
        gcs_client = storage.Client()
        bucket = gcs_client.bucket(bucket_name)
        blobs = bucket.list_blobs()

        os.makedirs(self.directory_path, exist_ok=True)

        for blob in blobs:
            ext = os.path.splitext(blob.name)[1].lower()
            if ext not in self.SUPPORTED_EXTENSIONS:
                continue
            destination = os.path.join(self.directory_path, os.path.basename(blob.name))
            blob.download_to_filename(destination)
            logger.debug("Downloaded from GCS bucket: %s", blob.name)
