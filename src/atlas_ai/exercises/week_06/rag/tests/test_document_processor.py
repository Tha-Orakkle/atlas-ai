import pytest

from atlas_ai.domain.documents import DocumentChunk
from atlas_ai.exercises.week_06.rag.document_processor import (
    PageAwareDocumentProcessor,
)
from atlas_ai.exercises.week_06.rag.models import (
    Document,
    ExtractedPage,
    ProcessedDocument,
)


def make_document(pages, *, document_id="doc-123", metadata=None):
    return Document(
        id=document_id,
        filename="source.pdf",
        pages=tuple(ExtractedPage(page_number=n, content=t) for n, t in pages),
        metadata={} if metadata is None else metadata,
    )


class TestConfiguration:
    @pytest.mark.parametrize("size", [0, -1])
    def test_invalid_size(self, size):
        with pytest.raises(ValueError, match="chunk_size"):
            PageAwareDocumentProcessor(chunk_size=size)

    @pytest.mark.parametrize("size", [True, False, 1.5, "5", None])
    def test_invalid_size_type(self, size):
        with pytest.raises(TypeError, match="chunk_size"):
            PageAwareDocumentProcessor(chunk_size=size)

    @pytest.mark.parametrize("overlap", [-1, 5, 6])
    def test_invalid_overlap(self, overlap):
        with pytest.raises(ValueError, match="overlap"):
            PageAwareDocumentProcessor(chunk_size=5, overlap=overlap)

    @pytest.mark.parametrize("overlap", [True, False, 1.5, "1", None])
    def test_invalid_overlap_type(self, overlap):
        with pytest.raises(TypeError, match="overlap"):
            PageAwareDocumentProcessor(chunk_size=5, overlap=overlap)

    def test_default_configuration(self):
        words = [str(i) for i in range(101)]
        result = PageAwareDocumentProcessor().process(
            make_document([(1, " ".join(words))])
        )
        assert [c.content.split() for c in result.chunks] == [
            words[:100], words[80:]
        ]


class TestProcessing:
    def test_return_contract(self):
        document = make_document([(1, "one two three")])
        result = PageAwareDocumentProcessor(2, 0).process(document)
        assert isinstance(result, ProcessedDocument)
        assert result.document is document
        assert isinstance(result.chunks, tuple)
        assert len(result.chunks) == 2
        assert all(isinstance(c, DocumentChunk) for c in result.chunks)
        assert all(c.document_id == document.id for c in result.chunks)

    @pytest.mark.parametrize("value", [None, "document", object(), [], {}])
    def test_invalid_document(self, value):
        with pytest.raises(TypeError, match="document"):
            PageAwareDocumentProcessor().process(value)

    @pytest.mark.parametrize("pages", [
        [], [(1, "")], [(1, "  \n\t ")],
        [(1, ""), (2, " "), (3, "")],
    ])
    def test_empty_document(self, pages):
        document = make_document(pages)
        result = PageAwareDocumentProcessor(3, 1).process(document)
        assert result.document is document
        assert result.chunks == ()

    @pytest.mark.parametrize("pages,size,overlap,expected", [
        ([(1, "a b c d e")], 3, 0, [("a b c", 1, 1), ("d e", 1, 1)]),
        ([(1, "a b c d")], 4, 1, [("a b c d", 1, 1)]),
        ([(1, "a b")], 4, 1, [("a b", 1, 1)]),
        ([(1, "a b"), (2, "c d"), (3, "e f")], 3, 0,
         [("a b c", 1, 2), ("d e f", 2, 3)]),
        ([(1, "a"), (2, "b"), (3, "c")], 3, 0, [("a b c", 1, 3)]),
        ([(1, "a b"), (2, ""), (3, "c d")], 4, 0, [("a b c d", 1, 3)]),
        ([(1, ""), (2, "a b"), (3, "")], 4, 0, [("a b", 2, 2)]),
        ([(2, "a"), (7, "b")], 2, 0, [("a b", 2, 7)]),
        ([(1, "a b c"), (2, "d e f")], 4, 2,
         [("a b c d", 1, 2), ("c d e f", 1, 2)]),
        ([(1, "a b"), (2, "c d e f")], 3, 1,
         [("a b c", 1, 2), ("c d e", 2, 2), ("e f", 2, 2)]),
        ([(1, "a b c d e f")], 4, 2,
         [("a b c d", 1, 1), ("c d e f", 1, 1)]),
        ([(1, "a b c d")], 3, 2,
         [("a b c", 1, 1), ("b c d", 1, 1)]),
        ([(1, "a b")], 1, 0, [("a", 1, 1), ("b", 1, 1)]),
        ([(1, " a\t b\n c ")], 3, 0, [("a b c", 1, 1)]),
    ])
    def test_chunk_content_and_page_attribution(
        self, pages, size, overlap, expected
    ):
        result = PageAwareDocumentProcessor(
            size, overlap
        ).process(make_document(pages))
        assert [
            (c.content, c.metadata["page_start"], c.metadata["page_end"])
            for c in result.chunks
        ] == expected

    def test_deterministic_ids_and_indexes(self):
        document = make_document([(1, "a b c d e f g")], document_id="manual")
        processor = PageAwareDocumentProcessor(3, 0)
        first = processor.process(document)
        second = processor.process(document)
        assert first == second
        assert [c.id for c in first.chunks] == [
            "manual_chunk_0000", "manual_chunk_0001", "manual_chunk_0002"
        ]
        assert [c.metadata["chunk_index"] for c in first.chunks] == [0, 1, 2]

    def test_metadata_precedence(self):
        metadata = {
            "source": "policy.pdf", "chunk_index": 99,
            "page_start": 90, "page_end": 91,
        }
        document = make_document([(1, "a b"), (2, "c d e")], metadata=metadata)
        result = PageAwareDocumentProcessor(3, 0).process(document)
        assert [c.metadata for c in result.chunks] == [
            {
                "source": "policy.pdf", "chunk_index": 0,
                "page_start": 1, "page_end": 2
            },
            {
                "source": "policy.pdf", "chunk_index": 1,
                "page_start": 2, "page_end": 2
            },
        ]
        assert document.metadata == metadata

    def test_source_not_mutated(self):
        metadata = {"department": "legal", "tags": ["policy"]}
        document = make_document([(1, "a b"), (2, "c d")], metadata=metadata)
        pages = document.pages
        PageAwareDocumentProcessor(2, 0).process(document)
        assert document.pages is pages
        assert [p.content for p in document.pages] == ["a b", "c d"]
        assert document.metadata == metadata == {
            "department": "legal", "tags": ["policy"]
        }

    def test_processor_reuse_does_not_leak_state(self):
        processor = PageAwareDocumentProcessor(2, 0)
        processor.process(make_document([(1, "a b c")], document_id="first"))
        result = processor.process(
            make_document([(5, "x y")], document_id="second")
        )
        assert len(result.chunks) == 1
        chunk = result.chunks[0]
        assert chunk.id == "second_chunk_0000"
        assert chunk.document_id == "second"
        assert chunk.content == "x y"
        assert chunk.metadata == {
            "chunk_index": 0,
            "page_start": 5,
            "page_end": 5
        }
