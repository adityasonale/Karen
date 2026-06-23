import os
import uuid

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client.models import Distance, VectorParams, PointStruct

from settings import MINILM_CONFIG
from utils.logger import get_logger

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
        """Load, sanitize, and split all documents in self.directory_path."""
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
            raise ValueError(f"No documents found in: {self.directory_path}")

        return self._split(self._sanitize(all_docs))

    # ------------------------------------------------------------------
    # Multi-collection sync
    # ------------------------------------------------------------------

    def sync_all_collections(self, client, embed_fn) -> list:
        """
        Walk self.directory_path, create one Qdrant collection per subfolder,
        and only index files not already present in each collection.

        Returns all docs across all folders so the caller can build a
        single BM25 index over everything.
        """
        embedding_dim = MINILM_CONFIG["embedding_dim"]
        existing_collections = {c.name for c in client.get_collections().collections}
        all_docs = []

        for folder_name in os.listdir(self.directory_path):
            folder_path = os.path.join(self.directory_path, folder_name)
            if not os.path.isdir(folder_path):
                continue

            # Ensure collection exists
            if folder_name not in existing_collections:
                client.create_collection(
                    collection_name=folder_name,
                    vectors_config=VectorParams(size=embedding_dim, distance=Distance.COSINE),
                )
                logger.info("Created Qdrant collection '%s'", folder_name)

            # Load all docs in this subfolder
            try:
                sub_loader = DocumentLoader(folder_path)
                docs = sub_loader.load_and_split_documents()
            except ValueError:
                logger.warning("No documents in '%s' — skipping.", folder_name)
                continue

            # Only index files not already in the collection
            indexed_sources = self._get_indexed_sources(client, folder_name)
            new_docs = [
                d for d in docs
                if d.metadata.get("source") not in indexed_sources
            ]

            if new_docs:
                logger.info(
                    "Indexing %d new chunks into '%s'...", len(new_docs), folder_name
                )
                points = [
                    PointStruct(
                        id=str(uuid.uuid4()),
                        vector=embed_fn(doc.page_content),
                        payload={
                            "page_content": doc.page_content,
                            "metadata":     doc.metadata,
                            "source":       doc.metadata.get("source", ""),
                            "category":     folder_name,
                        },
                    )
                    for doc in new_docs
                ]
                client.upsert(collection_name=folder_name, points=points)
                logger.info(
                    "Indexed %d chunks into '%s'.", len(new_docs), folder_name
                )
            else:
                logger.info("Collection '%s' is up to date.", folder_name)

            all_docs.extend(docs)

        return all_docs

    def _get_indexed_sources(self, client, collection_name: str) -> set:
        """Scroll through a collection and return all unique source filenames."""
        indexed = set()
        offset = None

        while True:
            points, next_offset = client.scroll(
                collection_name=collection_name,
                with_payload=True,
                limit=100,
                offset=offset,
            )
            for point in points:
                source = point.payload.get("source")
                if source:
                    indexed.add(source)
            if next_offset is None:
                break
            offset = next_offset

        return indexed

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
            # Preserve GCS folder structure locally so sync_all_collections
            # finds files in the right subfolder (e.g. me/resume.pdf → data/documents/me/resume.pdf)
            destination = os.path.join(self.directory_path, blob.name)
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            blob.download_to_filename(destination)
            logger.debug("Downloaded from GCS bucket: %s", blob.name)
