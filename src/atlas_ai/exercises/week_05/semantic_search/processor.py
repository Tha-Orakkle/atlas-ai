from itertools import pairwise

from atlas_ai.exercises.week_05.chapter_05_chunking.chunker import chunk_text
from atlas_ai.exercises.week_05.semantic_search.models import (
    Document,
    DocumentChunk,
)
from atlas_ai.exercises.week_06.rag.models import ExtractedPage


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

    def process_pages(
        self,
        document_id: str,
        pages: list[ExtractedPage],
        metadata: dict | None = None
    ) -> list[DocumentChunk]:
        if not isinstance(document_id, str):
            raise TypeError("document_id must be a string")

        if not document_id.strip():
            raise ValueError("document_id must not be empty")

        if not isinstance(pages, list):
            raise TypeError("pages must be a list")

        if not isinstance(metadata, (dict, type(None))):
            raise TypeError("metadata must be a dictionary or None")

        if not pages:
            return []

        for page in pages:
            if not isinstance(page, ExtractedPage):
                raise TypeError("every page must be an ExtractedPage instance")

            if not isinstance(page.page_number, int) or isinstance(
                page.page_number, bool
            ):
                raise TypeError("page_number must be an integer")

            if page.page_number <= 0:
                raise ValueError("page_number must be greater than zero")

            if not isinstance(page.content, str):
                raise TypeError("content must be a string")

        if any(
            current.page_number >= following.page_number
            for current, following in pairwise(pages)
            # for current, following in zip(pages, pages[1:])
        ):
            raise ValueError("pages must be in strictly increasing page order")

        words = []
        word_page_numbers = []

        for page in pages:
            page_words = page.content.split()
            words.extend(page_words)
            word_page_numbers.extend([page.page_number] * len(page_words))

        if not words:
            return []

        content = " ".join(words)
        chunks = chunk_text(
            content,
            self.chunk_size,
            self.overlap
        )

        processed_chunks = []
        step = self.chunk_size - self.overlap

        for index, chunk_content in enumerate(chunks):
            start = index * step
            end = min(start + self.chunk_size, len(words))

            contributing_pages = word_page_numbers[start:end]

            chunk_metadata = {
                **(metadata or {}),
                "chunk_index": index,
                "page_start": contributing_pages[0],
                "page_end": contributing_pages[-1],
            }

            processed_chunks.append(
                DocumentChunk(
                    id=f"{document_id}_chunk_{index:04d}",
                    document_id=document_id,
                    content=chunk_content,
                    metadata=chunk_metadata,
                )
            )

        return processed_chunks
