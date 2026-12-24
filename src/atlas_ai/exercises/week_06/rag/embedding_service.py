from atlas_ai.exercises.week_05.semantic_search.embeddings import (
    EmbeddingGenerator,
)
from atlas_ai.exercises.week_05.semantic_search.models import DocumentChunk


class ChunkEmbeddingService:
    """Generates embeddings for document chunks."""

    def __init__(self, embedding_generator: EmbeddingGenerator):
        if not isinstance(embedding_generator, EmbeddingGenerator):
            raise TypeError(
                "embedding_generator must implement EmbeddingGenerator"
            )
        self.embedding_generator = embedding_generator

    def embed_chunks(
        self,
        chunks: list[DocumentChunk],
    ) -> list[list[float]]:
        if not isinstance(chunks, list):
            raise TypeError("chunks must be a list")

        if not chunks:
            return []

        for chunk in chunks:
            if not isinstance(chunk, DocumentChunk):
                raise TypeError(
                    "every item must be a DocumentChunk instance"
                )

        embeddings = self.embedding_generator.embed(
            [chunk.content for chunk in chunks]
        )

        if not isinstance(embeddings, list):
            raise TypeError("embedding generator must return a list")

        if len(embeddings) != len(chunks):
            raise ValueError(
                "embedding count must match the number of chunks"
            )

        return embeddings
