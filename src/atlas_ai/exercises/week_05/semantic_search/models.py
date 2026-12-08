from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    id: str
    content: str
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class DocumentChunk:
    id: str
    document_id: str
    content: str
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class SearchResult:
    chunk: DocumentChunk
    score: float
