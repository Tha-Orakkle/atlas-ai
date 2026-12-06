
import pytest

from atlas_ai.exercises.week_05.semantic_search.models import (
    Document,
    DocumentChunk,
)
from atlas_ai.exercises.week_05.semantic_search.processor import (
    DocumentProcessor,
)


@pytest.fixture
def processor():
    return DocumentProcessor(chunk_size=5, overlap=1)


@pytest.fixture
def document():
    return Document(
        id="doc_001",
        content=(
            "Atlas is an AI engineering project "
            "focused on building reliable systems"
        ),
        metadata={
            "source": "atlas_overview.md",
            "document_type": "markdown",
        },
    )


def test_process_returns_document_chunks(processor, document):
    chunks = processor.process(document)

    assert all(isinstance(chunk, DocumentChunk) for chunk in chunks)


def test_process_preserves_document_id(processor, document):
    chunks = processor.process(document)

    assert all(chunk.document_id == document.id for chunk in chunks)


def test_process_generates_deterministic_chunk_ids(processor, document):
    first_result = processor.process(document)
    second_result = processor.process(document)

    first_ids = [chunk.id for chunk in first_result]
    second_ids = [chunk.id for chunk in second_result]

    assert first_ids == second_ids


def test_process_generates_sequential_chunk_ids(processor, document):
    chunks = processor.process(document)

    expected_ids = [
        f"{document.id}_chunk_{index:04d}"
        for index in range(len(chunks))
    ]

    assert [chunk.id for chunk in chunks] == expected_ids


def test_process_preserves_content(processor, document):
    chunks = processor.process(document)

    assert all(chunk.content.strip() for chunk in chunks)


def test_process_preserves_metadata(processor, document):
    chunks = processor.process(document)

    for index, chunk in enumerate(chunks):
        assert chunk.metadata["source"] == "atlas_overview.md"
        assert chunk.metadata["document_type"] == "markdown"
        assert chunk.metadata["chunk_index"] == index


def test_process_does_not_mutate_document_metadata(processor, document):
    original_metadata = document.metadata.copy()

    processor.process(document)

    assert document.metadata == original_metadata


def test_process_empty_document(processor):
    document = Document(
        id="doc_empty",
        content="",
    )

    assert processor.process(document) == []


def test_process_rejects_invalid_document_type(processor):
    with pytest.raises(TypeError):
        processor.process({"id": "doc_001", "content": "Some text"})


@pytest.mark.parametrize("document_id", [None, 123])
def test_process_rejects_invalid_document_id(processor, document_id):
    document = Document(
        id=document_id,
        content="Some content",
    )

    with pytest.raises(TypeError):
        processor.process(document)


@pytest.mark.parametrize("document_id", ["", "   "])
def test_process_rejects_empty_document_id(processor, document_id):
    document = Document(
        id=document_id,
        content="Some content"
    )

    with pytest.raises(ValueError):
        processor.process(document)


def test_process_rejects_invalid_metadata(processor):
    document = Document(
        id="doc_001",
        content="Some content",
        metadata="invalid",
    )

    with pytest.raises(TypeError):
        processor.process(document)


def test_multiple_documents_have_distinct_chunk_ids():
    processor = DocumentProcessor(chunk_size=5, overlap=1)

    document_a = Document(
        id="doc_a",
        content="This is document A",
    )

    document_b = Document(
        id="doc_b",
        content="This is document B",
    )

    chunks_a = processor.process(document_a)
    chunks_b = processor.process(document_b)

    ids_a = {chunk.id for chunk in chunks_a}
    ids_b = {chunk.id for chunk in chunks_b}

    assert ids_a.isdisjoint(ids_b)


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [
        (0, 0),
        (-1, 0),
        (5, 5),
        (5, -1),
        (True, 0),
        (5, False),
    ],
)
def test_processor_rejects_invalid_chunking_configuration(
    chunk_size,
    overlap,
):
    with pytest.raises((TypeError, ValueError)):
        DocumentProcessor(
            chunk_size=chunk_size,
            overlap=overlap,
        )
