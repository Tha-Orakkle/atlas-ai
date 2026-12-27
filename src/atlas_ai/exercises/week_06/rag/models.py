from copy import deepcopy
from dataclasses import dataclass, field
from itertools import pairwise

from atlas_ai.domain.documents import DocumentChunk


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int
    content: str

    def __post_init__(self):
        if not isinstance(self.page_number, int) or isinstance(
            self.page_number, bool
        ):
            raise TypeError("page_number must be an integer")

        if self.page_number < 1:
            raise ValueError("page_number must be greater than zero")

        if not isinstance(self.content, str):
            raise TypeError("content must be a string")


@dataclass(frozen=True)
class Document:
    id: str
    filename: str
    pages: tuple[ExtractedPage, ...]
    metadata: dict = field(default_factory=dict)

    @property
    def content(self) -> str:
        return "\n".join(
            page.content for page in self.pages)

    def __post_init__(self):
        if not isinstance(self.id, str):
            raise TypeError("id must be a string")

        if not self.id.strip():
            raise ValueError("id must be a non-empty string")

        if not isinstance(self.filename, str):
            raise TypeError("filename must be a string")

        if not self.filename.strip():
            raise ValueError("filename must be a non-empty string")

        if not isinstance(self.pages, (list, tuple)):
            raise TypeError("pages must be a list or tuple")

        pages = tuple(self.pages)

        if not all(isinstance(page, ExtractedPage) for page in self.pages):
            raise TypeError("every page must be an ExtractedPage instance")

        for current, following in pairwise(self.pages):
            if current.page_number >= following.page_number:
                raise ValueError(
                    "pages must be in strictly increasing page order"
                )

        if not isinstance(self.metadata, (dict, type(None))):
            raise TypeError("metadata must be a dictionary or None")

        metadata = self.metadata or {}

        object.__setattr__(self, "pages", pages)
        object.__setattr__(self, "metadata", deepcopy(metadata))


@dataclass(frozen=True)
class ProcessedDocument:
    document: Document
    chunks: tuple[DocumentChunk, ...]

    def __post_init__(self):
        if not isinstance(self.document, Document):
            raise TypeError("document must be a Document instance")

        if not isinstance(self.chunks, (list, tuple)):
            raise TypeError("chunks must be a list or tuple")

        for chunk in self.chunks:
            if not isinstance(chunk, DocumentChunk):
                raise TypeError("every chunk must be a DocumentChunk instance")

            if chunk.document_id != self.document.id:
                raise ValueError(
                    f"chunk with document_id '{chunk.document_id}' "
                    f"does not belong to document '{self.document.id}'"
                )

        chunks = tuple(self.chunks)

        object.__setattr__(self, "chunks", chunks)
