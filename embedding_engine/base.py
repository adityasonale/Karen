from abc import ABC, abstractmethod

class BaseEmbedder(ABC):

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """Embed a single text string."""
        pass

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts. Override for optimized batch calls."""
        return [self.embed(t) for t in texts]