from collections.abc import ABC, abstractmethod

from atlas_ai.exercises.week_05.semantic_search.models import (
    DocumentChunk,
    SearchResult,
)


class VectorStore(ABC):

    @abstractmethod
    def add(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]]
    ) -> None:
        """Store document chunks and their corresponding embeddings."""
        raise NotImplementedError

    @abstractmethod
    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Return the most similar chunks, ranked by similarity."""
        raise NotImplementedError

    @abstractmethod
    def delete(self, chunk_ids: list[str]) -> None:
        """Delete chunks using their IDs."""
        raise NotImplementedError

    @abstractmethod
    def delete_document(self, document_id: str) -> None:
        """Delete all chunks belonging to a document."""
        raise NotImplementedError
