"""Integration tests for the Week 6 PDF processing pipeline."""

import pytest
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen import canvas

from atlas_ai.domain.documents import DocumentChunk
from atlas_ai.exercises.week_06.rag.document_processor import (
    PageAwareDocumentProcessor,
)
from atlas_ai.exercises.week_06.rag.errors import (
    EncryptedPDFError,
    PDFExtractionError,
)
from atlas_ai.exercises.week_06.rag.models import Document, ProcessedDocument
from atlas_ai.exercises.week_06.rag.pdf_extractor import PDFExtractor


@pytest.fixture
def make_pdf(tmp_path):
    def create(pages, filename="source.pdf"):
        path = tmp_path / filename
        pdf = canvas.Canvas(str(path))
        for content in pages:
            if content:
                pdf.drawString(72, 720, content)
            pdf.showPage()
        pdf.save()
        return path
    return create


def process_pdf(path, *, size=3, overlap=0, document_id="policy-001",
                metadata=None):
    document = PDFExtractor().extract(
        path, document_id=document_id, metadata=metadata
    )
    return PageAwareDocumentProcessor(
        chunk_size=size, overlap=overlap
    ).process(document)


def chunk_details(result):
    return [
        (
            chunk.content,
            chunk.metadata["page_start"], chunk.metadata["page_end"]
        )
        for chunk in result.chunks
    ]


def test_single_page_pipeline(make_pdf):
    path = make_pdf(["one two three four five"])
    result = process_pdf(path)
    assert isinstance(result, ProcessedDocument)
    assert isinstance(result.document, Document)
    assert result.document.filename == path.name
    assert len(result.document.pages) == 1
    assert result.document.pages[0].page_number == 1
    assert result.document.pages[0].content.split() == [
        "one", "two", "three", "four", "five"
    ]
    assert isinstance(result.chunks, tuple)
    assert all(isinstance(chunk, DocumentChunk) for chunk in result.chunks)
    assert chunk_details(result) == [
        ("one two three", 1, 1), ("four five", 1, 1)
    ]


def test_multi_page_pipeline(make_pdf):
    path = make_pdf(["one two", "three four", "five six"])
    result = process_pdf(path)
    assert [page.page_number for page in result.document.pages] == [1, 2, 3]
    assert chunk_details(result) == [
        ("one two three", 1, 2), ("four five six", 2, 3)
    ]


def test_cross_page_overlap(make_pdf):
    path = make_pdf(["one two", "three four five six"])
    result = process_pdf(path, size=3, overlap=1)
    assert chunk_details(result) == [
        ("one two three", 1, 2),
        ("three four five", 2, 2),
        ("five six", 2, 2),
    ]


def test_empty_pages_preserve_physical_page_numbers(make_pdf):
    path = make_pdf(["", "one two", "", "three four", ""])
    result = process_pdf(path, size=4)
    assert [page.page_number for page in result.document.pages] == [
        1, 2, 3, 4, 5
    ]
    assert [page.content.strip() for page in result.document.pages] == [
        "", "one two", "", "three four", ""
    ]
    assert chunk_details(result) == [("one two three four", 2, 4)]


@pytest.mark.parametrize("pages", [[""], ["", "", ""]])
def test_blank_pdf_produces_no_chunks(make_pdf, pages):
    result = process_pdf(make_pdf(pages))
    assert len(result.document.pages) == len(pages)
    assert result.chunks == ()


def test_zero_page_pdf(tmp_path):
    path = tmp_path / "zero-pages.pdf"
    PdfWriter().write(path)
    result = process_pdf(path)
    assert result.document.pages == ()
    assert result.chunks == ()


def test_identity_and_metadata_propagation(make_pdf):
    path = make_pdf(["one two", "three four"], "policy.pdf")
    metadata = {"department": "legal", "tags": ["internal"]}
    result = process_pdf(path, size=2, document_id="manual", metadata=metadata)
    assert result.document.id == "manual"
    assert result.document.filename == "policy.pdf"
    assert result.document.metadata == metadata
    assert [chunk.id for chunk in result.chunks] == [
        "manual_chunk_0000", "manual_chunk_0001"
    ]
    assert all(chunk.document_id == "manual" for chunk in result.chunks)
    assert [chunk.metadata for chunk in result.chunks] == [
        {**metadata, "chunk_index": 0, "page_start": 1, "page_end": 1},
        {**metadata, "chunk_index": 1, "page_start": 2, "page_end": 2},
    ]
    assert metadata == {"department": "legal", "tags": ["internal"]}


def test_reserved_metadata_precedence(make_pdf):
    metadata = {"chunk_index": 99, "page_start": 90, "page_end": 91}
    result = process_pdf(
        make_pdf(["one two", "three"]), metadata=metadata
    )
    assert result.document.metadata == metadata
    assert result.chunks[0].metadata == {
        "chunk_index": 0, "page_start": 1, "page_end": 2
    }
    assert metadata == {"chunk_index": 99, "page_start": 90, "page_end": 91}


def test_repeated_pipeline_execution_is_deterministic(make_pdf):
    path = make_pdf(["one two three", "four five six"])
    first = process_pdf(path, size=4, overlap=2)
    second = process_pdf(path, size=4, overlap=2)
    assert first == second


def test_encrypted_pdf_failure(make_pdf, tmp_path):
    source = make_pdf(["restricted content"])
    writer = PdfWriter()
    writer.append(PdfReader(source))
    writer.encrypt("secret")
    encrypted = tmp_path / "encrypted.pdf"
    writer.write(encrypted)
    with pytest.raises(EncryptedPDFError):
        process_pdf(encrypted)


def test_malformed_pdf_failure(tmp_path):
    path = tmp_path / "malformed.pdf"
    path.write_bytes(b"This is not a valid PDF.")
    with pytest.raises(PDFExtractionError):
        process_pdf(path)


def test_missing_pdf_failure(tmp_path):
    with pytest.raises(FileNotFoundError):
        process_pdf(tmp_path / "missing.pdf")
