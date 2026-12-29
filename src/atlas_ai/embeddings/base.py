from abc import ABC, abstractmethod

from .models import EmbeddingSpace


class EmbeddingGenerator(ABC):

    @property
    @abstractmethod
    def embedding_space(self) -> EmbeddingSpace:
        """Return the embedding space used by this generator."""
        raise NotImplementedError

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for a collection of texts.

        The returned vectors must preserve the input ordering
        and conform to the declared embedding space.
        """
        raise NotImplementedError
