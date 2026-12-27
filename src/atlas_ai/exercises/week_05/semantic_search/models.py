from dataclasses import dataclass, field

from atlas_ai.domain.documents import DocumentChunk


@dataclass(frozen=True)
class Document:
    id: str
    content: str
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class SearchResult:
    chunk: DocumentChunk
    score: float
