from atlas_ai.exercises.week_05.chapter_05_chunking.chunker import chunk_text
from atlas_ai.exercises.week_05.semantic_search.models import (
    Document,
    DocumentChunk,
)


class DocumentProcessor:
    def __init__(self, chunk_size: int = 100, overlap: int = 20):
        self.chunk_size = chunk_size
        self.overlap = overlap

        # Validate the chunk_size and overlap
        chunk_text(
            "",
            chunk_size,
            overlap
        )

    def process(self, document: Document) -> list[DocumentChunk]:
        if not isinstance(document, Document):
            raise TypeError("document must be a Document instance")

        if not isinstance(document.id, str):
            raise TypeError("document.id must be a string")

        if not document.id.strip():
            raise ValueError("document.id must not be empty")

        if not isinstance(document.content, str):
            raise TypeError("document.content must be a string")

        if not isinstance(document.metadata, dict):
            raise TypeError("document.metadata must be a dictionary")

        chunks = chunk_text(
            document.content,
            self.chunk_size,
            self.overlap
        )

        processed_chunks = []

        for index, content in enumerate(chunks):
            chunk_id = f"{document.id}_chunk_{index:04d}"

            chunk_metadata = {
                **document.metadata,
                "chunk_index": index
            }

            processed_chunks.append(
                DocumentChunk(
                    id=chunk_id,
                    document_id=document.id,
                    content=content,
                    metadata=chunk_metadata
                )
            )

        return processed_chunks
