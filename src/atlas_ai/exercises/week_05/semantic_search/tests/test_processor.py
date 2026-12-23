import pytest

from atlas_ai.exercises.week_05.semantic_search.models import (
    Document,
    DocumentChunk,
)
from atlas_ai.exercises.week_05.semantic_search.processor import (
    DocumentProcessor,
)
from atlas_ai.exercises.week_06.rag.models import ExtractedPage


@pytest.fixture
def processor():
    return DocumentProcessor(chunk_size=5, overlap=1)


@pytest.fixture
def page_processor():
    return DocumentProcessor(chunk_size=4, overlap=1)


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


# ================================
def test_process_pages_returns_document_chunks(page_processor):
    pages = [
        ExtractedPage(page_number=1, content="Atlas builds"),
        ExtractedPage(page_number=2, content="reliable AI systems"),
    ]

    chunks = page_processor.process_pages("doc_001", pages)

    assert chunks
    assert all(isinstance(chunk, DocumentChunk) for chunk in chunks)


def test_process_pages_preserves_document_id(page_processor):
    pages = [
        ExtractedPage(page_number=1, content="Atlas builds"),
        ExtractedPage(page_number=2, content="reliable systems"),
    ]

    chunks = page_processor.process_pages("doc_001", pages)

    assert all(chunk.document_id == "doc_001" for chunk in chunks)


def test_process_pages_generates_deterministic_chunk_ids(page_processor):
    pages = [
        ExtractedPage(page_number=1, content="one two three"),
        ExtractedPage(page_number=2, content="four five six"),
    ]

    first_result = page_processor.process_pages("doc_001", pages)
    second_result = page_processor.process_pages("doc_001", pages)

    assert [chunk.id for chunk in first_result] == [
        chunk.id for chunk in second_result
    ]


def test_process_pages_generates_sequential_chunk_ids(page_processor):
    pages = [
        ExtractedPage(page_number=1, content="one two three"),
        ExtractedPage(page_number=2, content="four five six"),
    ]

    chunks = page_processor.process_pages("doc_001", pages)

    expected_ids = [
        f"doc_001_chunk_{index:04d}"
        for index in range(len(chunks))
    ]

    assert [chunk.id for chunk in chunks] == expected_ids


def test_process_pages_preserves_supplied_metadata(page_processor):
    pages = [
        ExtractedPage(page_number=1, content="one two three"),
    ]
    metadata = {
        "filename": "atlas.pdf",
        "document_type": "pdf",
    }

    chunks = page_processor.process_pages(
        "doc_001",
        pages,
        metadata,
    )

    for chunk in chunks:
        assert chunk.metadata["filename"] == "atlas.pdf"
        assert chunk.metadata["document_type"] == "pdf"


def test_process_pages_adds_chunk_index_and_page_metadata(page_processor):
    pages = [
        ExtractedPage(page_number=1, content="one two"),
        ExtractedPage(page_number=2, content="three four"),
    ]

    chunks = page_processor.process_pages("doc_001", pages)

    for index, chunk in enumerate(chunks):
        assert chunk.metadata["chunk_index"] == index
        assert "page_start" in chunk.metadata
        assert "page_end" in chunk.metadata


def test_process_pages_attributes_chunk_to_single_page(page_processor):
    pages = [
        ExtractedPage(page_number=1, content="one two three four"),
    ]

    chunks = page_processor.process_pages("doc_001", pages)

    assert len(chunks) == 1
    assert chunks[0].metadata["page_start"] == 1
    assert chunks[0].metadata["page_end"] == 1


def test_process_pages_attributes_chunk_spanning_two_pages(page_processor):
    pages = [
        ExtractedPage(page_number=1, content="one two"),
        ExtractedPage(page_number=2, content="three four"),
    ]

    chunks = page_processor.process_pages("doc_001", pages)

    assert chunks[0].metadata["page_start"] == 1
    assert chunks[0].metadata["page_end"] == 2


def test_process_pages_attributes_chunk_spanning_three_pages():
    processor = DocumentProcessor(chunk_size=6, overlap=0)
    pages = [
        ExtractedPage(page_number=1, content="one two"),
        ExtractedPage(page_number=2, content="three four"),
        ExtractedPage(page_number=3, content="five six"),
    ]

    chunks = processor.process_pages("doc_001", pages)

    assert len(chunks) == 1
    assert chunks[0].metadata["page_start"] == 1
    assert chunks[0].metadata["page_end"] == 3


def test_process_pages_handles_empty_page_between_populated_pages():
    processor = DocumentProcessor(chunk_size=3, overlap=0)
    pages = [
        ExtractedPage(page_number=1, content="one two"),
        ExtractedPage(page_number=2, content=""),
        ExtractedPage(page_number=3, content="three four"),
    ]

    chunks = processor.process_pages("doc_001", pages)

    assert chunks[0].metadata["page_start"] == 1
    assert chunks[0].metadata["page_end"] == 3
    assert chunks[1].metadata["page_start"] == 3
    assert chunks[1].metadata["page_end"] == 3


def test_process_pages_accounts_for_overlap_in_page_attribution():
    processor = DocumentProcessor(chunk_size=3, overlap=1)
    pages = [
        ExtractedPage(page_number=1, content="one two"),
        ExtractedPage(page_number=2, content="three four five"),
    ]

    chunks = processor.process_pages("doc_001", pages)

    assert chunks[0].content == "one two three"
    assert chunks[0].metadata["page_start"] == 1
    assert chunks[0].metadata["page_end"] == 2

    assert chunks[1].content == "three four five"
    assert chunks[1].metadata["page_start"] == 2
    assert chunks[1].metadata["page_end"] == 2


def test_process_pages_does_not_mutate_supplied_metadata(page_processor):
    pages = [
        ExtractedPage(page_number=1, content="one two three"),
    ]
    metadata = {"filename": "atlas.pdf"}
    original_metadata = metadata.copy()

    page_processor.process_pages("doc_001", pages, metadata)

    assert metadata == original_metadata


def test_process_pages_returns_empty_list_for_empty_pages(page_processor):
    assert page_processor.process_pages("doc_001", []) == []


def test_process_pages_returns_empty_list_when_all_pages_are_empty(
    page_processor,
):
    pages = [
        ExtractedPage(page_number=1, content=""),
        ExtractedPage(page_number=2, content="   "),
    ]

    assert page_processor.process_pages("doc_001", pages) == []


@pytest.mark.parametrize("document_id", [None, 123])
def test_process_pages_rejects_invalid_document_id(
    page_processor,
    document_id,
):
    pages = [ExtractedPage(page_number=1, content="some text")]

    with pytest.raises(TypeError):
        page_processor.process_pages(document_id, pages)


@pytest.mark.parametrize("document_id", ["", "   "])
def test_process_pages_rejects_empty_document_id(
    page_processor,
    document_id,
):
    pages = [ExtractedPage(page_number=1, content="some text")]

    with pytest.raises(ValueError):
        page_processor.process_pages(document_id, pages)


@pytest.mark.parametrize("pages", [None, "invalid", 123, ()])
def test_process_pages_rejects_invalid_pages_argument(
    page_processor,
    pages,
):
    with pytest.raises(TypeError):
        page_processor.process_pages("doc_001", pages)


def test_process_pages_rejects_invalid_page_object(page_processor):
    pages = ["not an extracted page"]

    with pytest.raises(TypeError):
        page_processor.process_pages("doc_001", pages)


@pytest.mark.parametrize("page_number", [None, "1", 1.5, True])
def test_process_pages_rejects_invalid_page_number_type(
    page_processor,
    page_number,
):
    pages = [
        ExtractedPage(page_number=page_number, content="some text"),
    ]

    with pytest.raises(TypeError):
        page_processor.process_pages("doc_001", pages)


@pytest.mark.parametrize("page_number", [0, -1])
def test_process_pages_rejects_non_positive_page_number(
    page_processor,
    page_number,
):
    pages = [
        ExtractedPage(page_number=page_number, content="some text"),
    ]

    with pytest.raises(ValueError):
        page_processor.process_pages("doc_001", pages)


def test_process_pages_rejects_non_string_page_content(page_processor):
    pages = [
        ExtractedPage(page_number=1, content=123),
    ]

    with pytest.raises(TypeError):
        page_processor.process_pages("doc_001", pages)


@pytest.mark.parametrize(
    "pages",
    [
        [
            ExtractedPage(page_number=2, content="second"),
            ExtractedPage(page_number=1, content="first"),
        ],
        [
            ExtractedPage(page_number=1, content="first"),
            ExtractedPage(page_number=1, content="duplicate"),
        ],
    ],
)
def test_process_pages_rejects_pages_not_in_strictly_increasing_order(
    page_processor,
    pages,
):
    with pytest.raises(ValueError):
        page_processor.process_pages("doc_001", pages)


@pytest.mark.parametrize("metadata", ["invalid", 123, []])
def test_process_pages_rejects_invalid_metadata(
    page_processor,
    metadata,
):
    pages = [
        ExtractedPage(page_number=1, content="some text"),
    ]

    with pytest.raises(TypeError):
        page_processor.process_pages("doc_001", pages, metadata)


def test_process_pages_overwrites_reserved_metadata_fields(page_processor):
    pages = [
        ExtractedPage(page_number=2, content="one two three"),
    ]
    metadata = {
        "chunk_index": 99,
        "page_start": 99,
        "page_end": 99,
    }

    chunks = page_processor.process_pages("doc_001", pages, metadata)

    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[0].metadata["page_start"] == 2
    assert chunks[0].metadata["page_end"] == 2
