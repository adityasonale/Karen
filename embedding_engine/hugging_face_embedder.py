from langchain_community.embeddings import HuggingFaceEmbeddings
from .base import BaseEmbedder
from settings import MINILM_CONFIG

class HuggingFaceEmbedder(BaseEmbedder):
    def __init__(self):
        self.model = HuggingFaceEmbedder(model_name=MINILM_CONFIG['model_path'])

    def embed(self, text) -> list[float]:
        return self.model.embd_query(text)