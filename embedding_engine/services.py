class EmbeddingServices:
    def __init__(self, embedding_service="huggingface"):
        self.embedding_service = embedding_service

    def get_embeddings(self, text):
        if self.embedding_service == "huggingface":
            from .hugging_face_embedder import HuggingFaceEmbedder
            self.embedder = HuggingFaceEmbedder()
            return self.embedder.embed(text)