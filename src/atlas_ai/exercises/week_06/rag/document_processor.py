from atlas_ai.domain.documents import DocumentChunk

from .models import Document, ProcessedDocument


class PageAwareDocumentProcessor:

    def __init__(
        self,
        chunk_size: int = 100,
        overlap: int = 20
    ):
        self._chunk_size = chunk_size
        self._overlap = overlap

        self._validate_chunk_size_and_overlap(
            chunk_size,
            overlap
        )

    def _fixed_size_overlap(
        self,
        document: Document,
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
        step = self._chunk_size - self._overlap

        for chunk_index, i in enumerate(range(0, words_len, step)):
            chunk_id = f"{document.id}_chunk_{chunk_index:04d}"
            end = min(words_len, i + self._chunk_size)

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
    ) -> ProcessedDocument:
        if not isinstance(document, Document):
            raise TypeError("document must be a Document instance")

        chunks = self._fixed_size_overlap(document)

        return ProcessedDocument(document, chunks)
