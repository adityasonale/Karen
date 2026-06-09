from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain.text_splitter import RecursiveCharacterTextSplitter

from typing import Optional
import faiss

from settings import MINILM_CONFIG
from utils.logger import get_logger

import os

logger = get_logger(__name__)

class DocumentLoader:
    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}

    def __init__(self, directory_path: str, index_path: Optional[str] = None):
        self.directory_path = directory_path
        self.index_path = index_path
        self.embeddings = HuggingFaceEmbeddings(
            model_name=MINILM_CONFIG["model_path"],
            encode_kwargs={"batch_size": 32}
        )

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

    def _build_db(self, docs):
        return FAISS.from_documents(
            docs,
            self.embeddings,
            distance_strategy=DistanceStrategy.COSINE,
            normalize_L2=True,
        )

    def create_or_load_vector_store(self):
        # Check if index exists and has the required files
        faiss_index_file = os.path.join(self.index_path, "index.faiss") if self.index_path else None
        faiss_pkl_file = os.path.join(self.index_path, "index.pkl") if self.index_path else None
        
        if (self.index_path and 
            os.path.exists(faiss_index_file) and 
            os.path.exists(faiss_pkl_file)):
            try:
                logger.info("Loading existing FAISS index from: %s", self.index_path)
                return FAISS.load_local(
                    self.index_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                    normalize_L2=True
                )
            except Exception as e:
                logger.warning("Failed to load existing FAISS index: %s — rebuilding.", e)

        # Create new index
        logger.info("Creating new FAISS index...")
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

        cleaned = self._sanitize(all_docs)
        split_docs = self._split(cleaned)
        db = self._build_db(split_docs)

        if self.index_path:
            # Create directory if it doesn't exist
            os.makedirs(self.index_path, exist_ok=True)
            db.save_local(self.index_path)
            logger.info("FAISS index saved to: %s", self.index_path)
        
        return db
    
    def sync_from_bucket(self, bucket_name: str):
        from google.cloud import storage
        client = storage.Client()
        bucket = client.bucket(bucket_name)
        blobs = bucket.list_blobs()

        os.makedirs(self.directory_path, exist_ok=True)

        for blob in blobs:
            ext = os.path.splitext(blob.name)[1].lower()
            if ext not in self.SUPPORTED_EXTENSIONS:
                continue
            destination = os.path.join(self.directory_path, os.path.basename(blob.name))
            blob.download_to_filename(destination)
            logger.debug("Downloaded from GCS bucket: %s", blob.name)