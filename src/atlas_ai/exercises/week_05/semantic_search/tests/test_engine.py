import pytest

from atlas_ai.exercises.week_05.semantic_search.engine import (
    SemanticSearchEngine,
)
from atlas_ai.exercises.week_05.semantic_search.models import (
    Document,
    DocumentChunk,
)
from atlas_ai.exercises.week_05.semantic_search.processor import (
    DocumentProcessor,
)


class StubEmbeddingGenerator:
    def __init__(self, embeddings):
        self.embeddings = embeddings
        self.calls = []

    def embed(self, texts):
        self.calls.append(texts)
        return self.embeddings


class StubVectorStore:
    def __init__(self):
        self.add_calls = []
        self.search_calls = []
        self.search_results = []

    def add(self, chunks, embeddings):
        self.add_calls.append((chunks, embeddings))

    def search(self, query_embedding, top_k=5):
        self.search_calls.append((query_embedding, top_k))
        return self.search_results


@pytest.fixture
def document():
    return Document(
        id="doc_001",
        content="alpha beta gamma delta epsilon zeta",
        metadata={"source": "test.txt"},
    )


@pytest.fixture
def chunks():
    return [
        DocumentChunk(
            id="doc_001_chunk_0000",
            document_id="doc_001",
            content="alpha beta gamma delta",
            metadata={"source": "test.txt", "chunk_index": 0},
        ),
        DocumentChunk(
            id="doc_001_chunk_0001",
            document_id="doc_001",
            content="delta epsilon zeta",
            metadata={"source": "test.txt", "chunk_index": 1},
        ),
    ]


@pytest.fixture
def engine():
    processor = DocumentProcessor(chunk_size=4, overlap=1)
    embedding_generator = StubEmbeddingGenerator(
        embeddings=[[0.1, 0.2], [0.3, 0.4]]
    )
    vector_store = StubVectorStore()

    return SemanticSearchEngine(
        processor=processor,
        embedding_generator=embedding_generator,
        vector_store=vector_store,
    )


def test_ingest_processes_document_and_stores_matching_embeddings(
    document,
    chunks,
):
    processor = DocumentProcessor(chunk_size=4, overlap=1)
    embedding_generator = StubEmbeddingGenerator(
        embeddings=[[0.1, 0.2], [0.3, 0.4]]
    )
    vector_store = StubVectorStore()
    engine = SemanticSearchEngine(
        processor,
        embedding_generator,
        vector_store,
    )

    result = engine.ingest(document)

    assert result == chunks
    assert embedding_generator.calls == [
        ["alpha beta gamma delta", "delta epsilon zeta"]
    ]
    assert len(vector_store.add_calls) == 1
    stored_chunks, stored_embeddings = vector_store.add_calls[0]
    assert stored_chunks == chunks
    assert stored_embeddings == [[0.1, 0.2], [0.3, 0.4]]


def test_ingest_empty_document_skips_embedding_and_storage():
    processor = DocumentProcessor(chunk_size=4, overlap=1)
    embedding_generator = StubEmbeddingGenerator(embeddings=[])
    vector_store = StubVectorStore()
    engine = SemanticSearchEngine(
        processor,
        embedding_generator,
        vector_store,
    )
    empty_document = Document(id="empty_doc", content="   ")

    result = engine.ingest(empty_document)

    assert result == []
    assert embedding_generator.calls == []
    assert vector_store.add_calls == []


def test_ingest_propagates_document_processing_errors():
    processor = DocumentProcessor(chunk_size=4, overlap=1)
    embedding_generator = StubEmbeddingGenerator(embeddings=[])
    vector_store = StubVectorStore()
    engine = SemanticSearchEngine(
        processor,
        embedding_generator,
        vector_store,
    )

    with pytest.raises(TypeError):
        engine.ingest({"id": "doc_001", "content": "not a Document"})

    assert embedding_generator.calls == []
    assert vector_store.add_calls == []


def test_ingest_does_not_store_when_embedding_generation_fails(
    document,
):
    class FailingEmbeddingGenerator:
        def embed(self, texts):
            raise RuntimeError("embedding service unavailable")

    vector_store = StubVectorStore()
    engine = SemanticSearchEngine(
        DocumentProcessor(chunk_size=4, overlap=1),
        FailingEmbeddingGenerator(),
        vector_store,
    )

    with pytest.raises(RuntimeError, match="embedding service unavailable"):
        engine.ingest(document)

    assert vector_store.add_calls == []


def test_search_embeds_query_and_passes_single_vector_to_store():
    query_vector = [0.25, 0.75]
    embedding_generator = StubEmbeddingGenerator(
        embeddings=[query_vector]
    )
    vector_store = StubVectorStore()
    expected_results = [object()]
    vector_store.search_results = expected_results
    engine = SemanticSearchEngine(
        DocumentProcessor(chunk_size=4, overlap=1),
        embedding_generator,
        vector_store,
    )

    results = engine.search("find relevant information", top_k=3)

    assert embedding_generator.calls == [["find relevant information"]]
    assert vector_store.search_calls == [(query_vector, 3)]
    assert results is expected_results


@pytest.mark.parametrize("embeddings", [[], [[0.1, 0.2], [0.3, 0.4]]])
def test_search_rejects_unexpected_number_of_query_embeddings(embeddings):
    embedding_generator = StubEmbeddingGenerator(embeddings=embeddings)
    vector_store = StubVectorStore()
    engine = SemanticSearchEngine(
        DocumentProcessor(chunk_size=4, overlap=1),
        embedding_generator,
        vector_store,
    )

    with pytest.raises(
        ValueError,
        match="Expected exactly one query embedding",
    ):
        engine.search("some query")

    assert vector_store.search_calls == []


def test_search_propagates_embedding_generation_errors():
    class FailingEmbeddingGenerator:
        def embed(self, texts):
            raise RuntimeError("embedding service unavailable")

    vector_store = StubVectorStore()
    engine = SemanticSearchEngine(
        DocumentProcessor(chunk_size=4, overlap=1),
        FailingEmbeddingGenerator(),
        vector_store,
    )

    with pytest.raises(RuntimeError, match="embedding service unavailable"):
        engine.search("some query")

    assert vector_store.search_calls == []
