from .embeddings import EmbeddingGenerator
from .models import Document, DocumentChunk, SearchResult
from .processor import DocumentProcessor
from .vector_store import VectorStore


class SemanticSearchEngine:
    def __init__(
        self,
        processor: DocumentProcessor,
        embedding_generator: EmbeddingGenerator,
        vector_store: VectorStore,
    ):
        self.processor = processor
        self.embedding_generator = embedding_generator
        self.vector_store = vector_store

    def ingest(self, document: Document) -> list[DocumentChunk]:
        chunks = self.processor.process(document)
        if not chunks:
            return []

        embeddings = self.embedding_generator.embed(
            [chunk.content for chunk in chunks]
        )

        self.vector_store.add(
            chunks,
            embeddings
        )
        return chunks

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[SearchResult]:
        query_embedding = self.embedding_generator.embed([query])

        if len(query_embedding) != 1:
            raise ValueError("Expected exactly one query embedding")

        return self.vector_store.search(
            query_embedding[0],
            top_k
        )
