import pytest

from atlas_ai.domain.documents import DocumentChunk as DomainDocumentChunk
from atlas_ai.exercises.week_05.semantic_search.models import (
    DocumentChunk as WeekFiveDocumentChunk,
)
from atlas_ai.exercises.week_06.rag.models import (
    Document,
    ExtractedPage,
    ProcessedDocument,
)


class TestExtractedPage:
    def test_creates_valid_page(self):
        page = ExtractedPage(page_number=1, content="Page content")

        assert page.page_number == 1
        assert page.content == "Page content"

    @pytest.mark.parametrize("page_number", [None, "1", 1.5, True])
    def test_rejects_non_integer_page_number(self, page_number):
        with pytest.raises(TypeError, match="page_number"):
            ExtractedPage(page_number=page_number, content="Content")

    @pytest.mark.parametrize("page_number", [0, -1])
    def test_rejects_non_positive_page_number(self, page_number):
        with pytest.raises(ValueError, match="greater than zero"):
            ExtractedPage(page_number=page_number, content="Content")

    @pytest.mark.parametrize("content", [None, 123, [], b"bytes"])
    def test_rejects_non_string_content(self, content):
        with pytest.raises(TypeError, match="content"):
            ExtractedPage(page_number=1, content=content)


class TestDocument:
    @pytest.fixture
    def pages(self):
        return [
            ExtractedPage(page_number=1, content="First page."),
            ExtractedPage(page_number=2, content="Second page."),
        ]

    def test_creates_document_from_page_list(self, pages):
        document = Document(
            id="doc-001",
            filename="guide.pdf",
            pages=pages,
        )

        assert document.id == "doc-001"
        assert document.filename == "guide.pdf"
        assert document.pages == tuple(pages)
        assert isinstance(document.pages, tuple)

    def test_accepts_page_tuple(self, pages):
        document = Document(
            id="doc-001",
            filename="guide.pdf",
            pages=tuple(pages),
        )

        assert document.pages == tuple(pages)

    def test_content_is_derived_from_pages_in_order(self, pages):
        document = Document(
            id="doc-001",
            filename="guide.pdf",
            pages=pages,
        )

        assert document.content == "First page.\nSecond page."

    def test_content_preserves_empty_page_position(self):
        document = Document(
            id="doc-001",
            filename="guide.pdf",
            pages=[
                ExtractedPage(1, "First page."),
                ExtractedPage(2, ""),
                ExtractedPage(3, "Third page."),
            ],
        )

        assert document.content == "First page.\n\nThird page."

    def test_empty_pages_are_valid(self):
        document = Document(
            id="doc-001",
            filename="empty.pdf",
            pages=[],
        )

        assert document.pages == ()
        assert document.content == ""

    @pytest.mark.parametrize("document_id", [None, 123])
    def test_rejects_non_string_id(self, document_id, pages):
        with pytest.raises(TypeError, match="id must be a string"):
            Document(id=document_id, filename="guide.pdf", pages=pages)

    @pytest.mark.parametrize("document_id", ["", "   "])
    def test_rejects_empty_id(self, document_id, pages):
        with pytest.raises(ValueError, match="non-empty"):
            Document(id=document_id, filename="guide.pdf", pages=pages)

    @pytest.mark.parametrize("filename", [None, 123])
    def test_rejects_non_string_filename(self, filename, pages):
        with pytest.raises(TypeError, match="filename must be a string"):
            Document(id="doc-001", filename=filename, pages=pages)

    @pytest.mark.parametrize("filename", ["", "   "])
    def test_rejects_empty_filename(self, filename, pages):
        with pytest.raises(ValueError, match="non-empty"):
            Document(id="doc-001", filename=filename, pages=pages)

    @pytest.mark.parametrize("invalid_pages", [None, "pages", 123, {}])
    def test_rejects_invalid_pages_container(self, invalid_pages):
        with pytest.raises(TypeError, match="pages must be a list or tuple"):
            Document(
                id="doc-001",
                filename="guide.pdf",
                pages=invalid_pages,
            )

    def test_rejects_non_extracted_page_items(self):
        with pytest.raises(TypeError, match="ExtractedPage"):
            Document(
                id="doc-001",
                filename="guide.pdf",
                pages=[ExtractedPage(1, "Valid"), "invalid"],
            )

    @pytest.mark.parametrize(
        "pages",
        [
            [
                ExtractedPage(2, "Second"),
                ExtractedPage(1, "First"),
            ],
            [
                ExtractedPage(1, "First"),
                ExtractedPage(1, "Duplicate"),
            ],
        ],
    )
    def test_rejects_pages_not_in_strictly_increasing_order(self, pages):
        with pytest.raises(ValueError, match="strictly increasing"):
            Document(
                id="doc-001",
                filename="guide.pdf",
                pages=pages,
            )

    @pytest.mark.parametrize("metadata", ["invalid", 123, [], ()])
    def test_rejects_metadata_that_is_not_a_dictionary_or_none(
        self, metadata, pages
    ):
        with pytest.raises(TypeError, match="metadata"):
            Document(
                id="doc-001",
                filename="guide.pdf",
                pages=pages,
                metadata=metadata,
            )

    def test_defaults_metadata_to_an_empty_dictionary(self, pages):
        document = Document(
            id="doc-001",
            filename="guide.pdf",
            pages=pages,
        )

        assert document.metadata == {}

    def test_normalises_none_metadata_to_an_empty_dictionary(self, pages):
        document = Document(
            id="doc-001",
            filename="guide.pdf",
            pages=pages,
            metadata=None,
        )

        assert document.metadata == {}

    def test_defensively_copies_metadata(self, pages):
        original_metadata = {
            "source": "upload",
            "attributes": {"department": "engineering"},
        }

        document = Document(
            id="doc-001",
            filename="guide.pdf",
            pages=pages,
            metadata=original_metadata,
        )

        original_metadata["source"] = "changed"
        original_metadata["attributes"]["department"] = "changed"

        assert document.metadata == {
            "source": "upload",
            "attributes": {"department": "engineering"},
        }

    def test_document_metadata_is_a_separate_object(self, pages):
        metadata = {"source": "upload"}

        document = Document(
            id="doc-001",
            filename="guide.pdf",
            pages=pages,
            metadata=metadata,
        )

        assert document.metadata is not metadata

    def test_pages_are_not_affected_by_later_mutation_of_input_list(self):
        pages = [ExtractedPage(1, "First page.")]
        document = Document(
            id="doc-001",
            filename="guide.pdf",
            pages=pages,
        )

        pages.append(ExtractedPage(2, "Second page."))

        assert len(document.pages) == 1
        assert document.content == "First page."


class TestProcessedDocument:
    @pytest.fixture
    def document(self):
        return Document(
            id="doc-001",
            filename="guide.pdf",
            pages=[ExtractedPage(1, "Document content.")],
        )

    @pytest.fixture
    def chunks(self):
        return [
            DomainDocumentChunk(
                id="doc-001_chunk_0000",
                document_id="doc-001",
                content="Document",
                metadata={"chunk_index": 0},
            ),
            DomainDocumentChunk(
                id="doc-001_chunk_0001",
                document_id="doc-001",
                content="content.",
                metadata={"chunk_index": 1},
            ),
        ]

    def test_creates_processed_document(self, document, chunks):
        processed = ProcessedDocument(document=document, chunks=chunks)

        assert processed.document is document
        assert processed.chunks == tuple(chunks)
        assert isinstance(processed.chunks, tuple)

    def test_accepts_chunk_tuple(self, document, chunks):
        processed = ProcessedDocument(
            document=document,
            chunks=tuple(chunks),
        )

        assert processed.chunks == tuple(chunks)

    def test_allows_empty_chunks(self, document):
        processed = ProcessedDocument(document=document, chunks=[])

        assert processed.chunks == ()

    def test_converts_input_chunk_list_to_tuple_without_aliasing(
        self, document, chunks
    ):
        processed = ProcessedDocument(document=document, chunks=chunks)

        chunks.clear()

        assert len(processed.chunks) == 2

    @pytest.mark.parametrize("invalid_document", [None, "document", 123])
    def test_rejects_non_document_source(self, invalid_document, chunks):
        with pytest.raises(TypeError, match="document"):
            ProcessedDocument(document=invalid_document, chunks=chunks)

    @pytest.mark.parametrize("invalid_chunks", [None, "chunks", 123, {}])
    def test_rejects_invalid_chunks_container(self, document, invalid_chunks):
        with pytest.raises(TypeError, match="chunks"):
            ProcessedDocument(
                document=document,
                chunks=invalid_chunks,
            )

    def test_rejects_non_document_chunk_items(self, document):
        with pytest.raises(TypeError, match="DocumentChunk"):
            ProcessedDocument(
                document=document,
                chunks=["not a chunk"],
            )

    def test_rejects_chunk_belonging_to_another_document(
        self, document, chunks
    ):
        foreign_chunk = DomainDocumentChunk(
            id="other_doc_chunk_0000",
            document_id="other-doc",
            content="Foreign content",
        )

        with pytest.raises(ValueError, match="does not belong"):
            ProcessedDocument(
                document=document,
                chunks=[*chunks, foreign_chunk],
            )

    def test_accepts_chunks_from_shared_domain_model(self, document):
        chunk = DomainDocumentChunk(
            id="doc-001_chunk_0000",
            document_id="doc-001",
            content="Document",
        )

        processed = ProcessedDocument(document=document, chunks=[chunk])

        assert processed.chunks == (chunk,)


def test_week_five_and_domain_imports_reference_the_same_chunk_class():
    assert WeekFiveDocumentChunk is DomainDocumentChunk


def test_shared_document_chunk_has_independent_default_metadata():
    first = DomainDocumentChunk(
        id="doc-001_chunk_0000",
        document_id="doc-001",
        content="First",
    )
    second = DomainDocumentChunk(
        id="doc-001_chunk_0001",
        document_id="doc-001",
        content="Second",
    )

    first.metadata["source"] = "first"

    assert first.metadata == {"source": "first"}
    assert second.metadata == {}
