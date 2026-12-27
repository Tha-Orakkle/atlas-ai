from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image
from pypdf import PdfWriter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from ..errors import EncryptedPDFError, PDFExtractionError
from ..models import Document, ExtractedPage
from ..pdf_extractor import PDFExtractor


def create_pdf(path: Path, pages: list[str | None]) -> None:
    """Create a PDF; a None entry represents a blank page."""
    pdf = canvas.Canvas(str(path))
    for text in pages:
        if text is not None:
            pdf.drawString(72, 720, text)
        pdf.showPage()
    pdf.save()


class TestPDFExtractor:
    def setup_method(self):
        self.extractor = PDFExtractor()

    def test_extracts_single_page_into_document(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "single_page.pdf"
        create_pdf(pdf_path, ["Atlas PDF extraction"])

        result = self.extractor.extract(pdf_path, document_id="doc-001")

        assert isinstance(result, Document)
        assert result.id == "doc-001"
        assert result.filename == "single_page.pdf"
        assert result.pages == (
            ExtractedPage(page_number=1, content="Atlas PDF extraction"),
        )
        assert result.content == "Atlas PDF extraction"
        assert result.metadata == {}

    def test_extracts_all_pages_and_preserves_page_numbers(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "multiple_pages.pdf"
        create_pdf(pdf_path, ["First page", "Second page", "Third page"])

        result = self.extractor.extract(pdf_path, document_id="doc-002")

        assert result.pages == (
            ExtractedPage(page_number=1, content="First page"),
            ExtractedPage(page_number=2, content="Second page"),
            ExtractedPage(page_number=3, content="Third page"),
        )
        assert [page.page_number for page in result.pages] == [1, 2, 3]
        assert "First page" in result.pages[0].content
        assert "Second page" in result.pages[1].content
        assert "Third page" in result.pages[2].content
        assert result.content == "First page\nSecond page\nThird page"

    def test_preserves_empty_pages(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "empty_page.pdf"
        create_pdf(pdf_path, ["First page", None, "Third page"])

        result = self.extractor.extract(pdf_path, document_id="doc-003")

        assert len(result.pages) == 3
        assert result.pages[0].page_number == 1
        assert "First page" in result.pages[0].content
        assert result.pages[1] == ExtractedPage(page_number=2, content="")
        assert result.pages[2].page_number == 3
        assert "Third page" in result.pages[2].content

    def test_returns_document_with_empty_pages_for_zero_page_pdf(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "zero_pages.pdf"
        writer = PdfWriter()
        with pdf_path.open("wb") as pdf_file:
            writer.write(pdf_file)

        result = self.extractor.extract(pdf_path, document_id="doc-empty")

        assert isinstance(result, Document)
        assert result.id == "doc-empty"
        assert result.filename == "zero_pages.pdf"
        assert result.pages == ()
        assert result.content == ""

    def test_preserves_caller_metadata(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "metadata.pdf"
        create_pdf(pdf_path, ["Document content"])
        metadata = {"source": "upload", "owner": {"team": "research"}}

        result = self.extractor.extract(
            pdf_path, document_id="doc-metadata", metadata=metadata
        )

        assert result.metadata == metadata
        assert result.metadata is not metadata
        assert result.metadata["owner"] is not metadata["owner"]

    def test_accepts_string_file_path(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "string_path.pdf"
        create_pdf(pdf_path, ["String path"])

        result = self.extractor.extract(
            str(pdf_path), document_id="doc-string-path"
        )

        assert result.filename == "string_path.pdf"
        assert result.pages[0].content == "String path"

    def test_raises_encrypted_pdf_error_for_encrypted_pdf(
        self, tmp_path: Path
    ) -> None:
        source_path = tmp_path / "source.pdf"
        encrypted_path = tmp_path / "encrypted.pdf"
        create_pdf(source_path, ["Confidential content"])
        writer = PdfWriter(clone_from=str(source_path))
        writer.encrypt("test-password")
        with encrypted_path.open("wb") as pdf_file:
            writer.write(pdf_file)

        with pytest.raises(EncryptedPDFError):
            self.extractor.extract(
                encrypted_path, document_id="doc-encrypted"
            )

    def test_raises_pdf_extraction_error_for_malformed_pdf(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "malformed.pdf"
        pdf_path.write_bytes(b"This is not a valid PDF document.")

        with pytest.raises(PDFExtractionError):
            self.extractor.extract(
                pdf_path, document_id="doc-malformed"
            )

    def test_preserves_file_not_found_error(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "missing.pdf"

        with pytest.raises(FileNotFoundError):
            self.extractor.extract(pdf_path, document_id="doc-missing")

    def test_preserves_permission_error(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        pdf_path = tmp_path / "unreadable.pdf"
        pdf_path.write_bytes(b"%PDF-1.7")

        def raise_permission_error(*args, **kwargs):
            raise PermissionError("Permission denied")

        monkeypatch.setattr(
            "atlas_ai.exercises.week_06.rag.pdf_extractor.PdfReader",
            raise_permission_error,
        )

        with pytest.raises(PermissionError, match="Permission denied"):
            self.extractor.extract(
                pdf_path, document_id="doc-permission"
            )

    def test_preserves_image_only_page_without_inventing_text(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "image_only.pdf"
        image_buffer = BytesIO()
        image = Image.new("RGB", (200, 100), color="white")
        image.save(image_buffer, format="PNG")
        image_buffer.seek(0)

        pdf = canvas.Canvas(str(pdf_path))
        pdf.drawImage(
            ImageReader(image_buffer), 72, 720, width=200, height=100
        )
        pdf.showPage()
        pdf.save()

        result = self.extractor.extract(
            pdf_path, document_id="doc-image-only"
        )

        assert len(result.pages) == 1
        assert result.pages[0] == ExtractedPage(page_number=1, content="")
        assert result.content == ""

    def test_document_model_rejects_invalid_document_id(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "invalid_id.pdf"
        create_pdf(pdf_path, ["Content"])

        with pytest.raises(ValueError, match="id"):
            self.extractor.extract(pdf_path, document_id=" ")

    def test_document_model_rejects_invalid_metadata(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "invalid_metadata.pdf"
        create_pdf(pdf_path, ["Content"])

        with pytest.raises(TypeError, match="metadata"):
            self.extractor.extract(
                pdf_path,
                document_id="doc-invalid-metadata",
                metadata=["not", "a", "dictionary"],
            )
