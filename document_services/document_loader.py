import os

from utils.logger import get_logger

logger = get_logger(__name__)


class DocumentLoader:
    """Downloads documents from a GCS bucket into data/documents (the VM's copy); the indexer reads them from there."""

    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}

    def __init__(self, directory_path: str):
        self.directory_path = directory_path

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
            # Preserve GCS folder structure locally so the indexer sees the same paths
            # (e.g. me/resume.pdf → data/documents/me/resume.pdf)
            destination = os.path.join(self.directory_path, blob.name)
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            blob.download_to_filename(destination)
            logger.debug("Downloaded from GCS bucket: %s", blob.name)
