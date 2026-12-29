from abc import ABC, abstractmethod


class EmbeddingGenerator(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for a collection of texts.

        The returned vectors must preserve the input ordering.
        """
        raise NotImplementedError
