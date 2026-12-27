from enum import StrEnum

from atlas_ai.domain.documents import DocumentChunk

from .models import Document, ProcessedDocument

# from atlas_ai.exercises.week_05.semantic_search.models import Document as WFDocument
# class PageAwareDocumentProcessor(DocumentProcessor):

#     def process_pages(
#         self,
#         document_id: str,
#         pages: list[ExtractedPage],
#         metadata: dict | None = None
#     ) -> list[DocumentChunk]:
#         if not isinstance(document_id, str):
#             raise TypeError("document_id must be a string")

#         if not document_id.strip():
#             raise ValueError("document_id must not be empty")

#         if not isinstance(pages, list):
#             raise TypeError("pages must be a list")

#         if not isinstance(metadata, (dict, type(None))):
#             raise TypeError("metadata must be a dictionary or None")

#         if not pages:
#             return []

#         for page in pages:
#             if not isinstance(page, ExtractedPage):
#                 raise TypeError(
#                     "every page must be an ExtractedPage instance"
#                 )

#             if not isinstance(page.page_number, int) or isinstance(
#                 page.page_number, bool
#             ):
#                 raise TypeError("page_number must be an integer")

#             if page.page_number <= 0:
#                 raise ValueError("page_number must be greater than zero")

#             if not isinstance(page.content, str):
#                 raise TypeError("content must be a string")

#         if any(
#             current.page_number >= following.page_number
#             for current, following in pairwise(pages)
#         ):
#             raise ValueError(
#                 "pages must be in strictly increasing page order")

#         words = []
#         word_page_numbers = []

#         for page in pages:
#             page_words = page.content.split()
#             words.extend(page_words)
#             word_page_numbers.extend([page.page_number] * len(page_words))

#         if not words:
#             return []

#         document = WFDocument(
#             id=document_id,
#             content=" ".join(words),
#             metadata=metadata or {},
#         )

#         chunks = super().process(document)

#         processed_chunks = []
#         step = self.chunk_size - self.overlap

#         for index, chunk in enumerate(chunks):
#             start = index * step
#             end = min(start + self.chunk_size, len(words))

#             contributing_pages = word_page_numbers[start:end]

#             chunk_metadata = {
#                 **chunk.metadata,
#                 "page_start": contributing_pages[0],
#                 "page_end": contributing_pages[-1],
#             }

#             processed_chunks.append(
#                 DocumentChunk(
#                     id=chunk.id,
#                     document_id=chunk.document_id,
#                     content=chunk.content,
#                     metadata=chunk_metadata,
#                 )
#             )

#         return processed_chunks


class ChunkingStrategy(StrEnum):
    # FIXED_SIZE = "fixed_size"
    FIXED_SIZE_OVERLAP = "fixed_size_overlap"


class PageAwareDocumentProcessor:

    def __init__(self):
        self._strategies = {
            ChunkingStrategy.FIXED_SIZE_OVERLAP: self._fixed_size_overlap
        }

    def _fixed_size_overlap(
        self,
        document: Document,
        chunk_size: int,
        overlap: int,
    ) -> tuple[DocumentChunk, ...]:

        words = []
        word_page_numbers = []

        for page in document.pages:
            page_words = page.content.split()
            words.extend(page_words)
            word_page_numbers.extend([page.page_number] * len(page_words))

        if not words:
            return ()

        processed_chunks = []
        words_len = len(words)
        step = chunk_size - overlap

        for chunk_index, i in enumerate(range(0, words_len, step)):
            chunk_id = f"{document.id}_chunk_{chunk_index:04d}"
            end = min(words_len, i + chunk_size)

            contributing_pages = word_page_numbers[i:end]

            processed_chunks.append(
                DocumentChunk(
                    id=chunk_id,
                    document_id=document.id,
                    content=" ".join(words[i: end]),
                    metadata={
                        **document.metadata,
                        "chunk_index": chunk_index,
                        "page_start": contributing_pages[0],
                        "page_end": contributing_pages[-1],
                    }
                )
            )

            if end == words_len:
                break

        return tuple(processed_chunks)

    def _validate_strategy(self, strategy: ChunkingStrategy) -> None:
        if not isinstance(strategy, ChunkingStrategy):
            raise TypeError("strategy must be a ChunkingStrategy member")

        if not self._strategies.get(strategy):
            raise ValueError(f"{strategy} is not supported")

    def _validate_chunk_size_and_overlap(
        self,
        chunk_size: int,
        overlap: int,
    ) -> None:
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
            raise TypeError("chunk_size must be an integer")

        if not isinstance(overlap, int) or isinstance(overlap, bool):
            raise TypeError("overlap must be an integer")

        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")

        if overlap < 0:
            raise ValueError("overlap must not be a negative number")

        if overlap >= chunk_size:
            raise ValueError("overlap must be less than chunk_size")

    def process(
        self,
        document: Document,
        strategy: ChunkingStrategy,
        chunk_size: int = 100,
        overlap: int = 0
    ) -> ProcessedDocument:
        if not isinstance(document, Document):
            raise TypeError("document must a Document instance")

        self._validate_strategy(strategy)
        self._validate_chunk_size_and_overlap(chunk_size, overlap)

        chunker = self._strategies.get(strategy)
        chunks = chunker(document, chunk_size, overlap)

        return ProcessedDocument(document, chunks)
