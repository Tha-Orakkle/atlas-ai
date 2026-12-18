from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image
from pypdf import PdfWriter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from ..errors import EncryptedPDFError, PDFExtractionError
from ..models import ExtractedPage
from ..pdf_extractor import PDFExtractor


def create_pdf(path: Path, pages: list[str | None]) -> None:
    """
    Create a PDF whose pages contain the supplied text.

    A None entry creates a blank page.
    """
    pdf = canvas.Canvas(str(path))

    for text in pages:
        if text is not None:
            pdf.drawString(72, 720, text)
        pdf.showPage()

    pdf.save()


class TestPDFExtractor:
    def setup_method(self):
        self.extractor = PDFExtractor()

    def test_extracts_text_from_single_page_pdf(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "single_page.pdf"
        create_pdf(pdf_path, ["Atlas PDF extraction"])

        result = self.extractor.extract(pdf_path)

        assert result == [
            ExtractedPage(
                page_number=1,
                content="Atlas PDF extraction"
            )
        ]

    def test_extracts_all_pages_and_preserves_page_numbers(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "multiple_pages.pdf"
        create_pdf(pdf_path, ["First page", "Second page", "Third page"])

        result = self.extractor.extract(pdf_path)

        assert result == [
            ExtractedPage(page_number=1, content="First page"),
            ExtractedPage(page_number=2, content="Second page"),
            ExtractedPage(page_number=3, content="Third page"),
        ]

        assert [page.page_number for page in result] == [1, 2, 3]
        assert ["First page" in page.content for page in result] == [
            True,
            False,
            False
        ]

        assert ["Second page" in page.content for page in result] == [
            False,
            True,
            False
        ]

        assert ["Third page" in page.content for page in result] == [
            False,
            False,
            True
        ]

    def test_preserves_empty_pages(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "empty_page.pdf"
        create_pdf(pdf_path, ["First page", None, "Third page"])

        result = self.extractor.extract(pdf_path)

        assert len(result) == 3
        assert result[0].page_number == 1
        assert "First page" in result[0].content

        assert result[1] == ExtractedPage(page_number=2, content="")

        assert result[2].page_number == 3
        assert "Third page" in result[2].content

    def test_returns_empty_list_for_pdf_with_no_pages(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "zero_pages.pdf"
        writer = PdfWriter()

        with pdf_path.open("wb") as pdf_file:
            writer.write(pdf_file)

        assert self.extractor.extract(pdf_path) == []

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
            self.extractor.extract(encrypted_path)

    def test_raises_pdf_extraction_error_for_malformed_pdf(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "malformed.pdf"
        pdf_path.write_bytes(b"This is not a valid PDF document.")

        with pytest.raises(PDFExtractionError):
            self.extractor.extract(pdf_path)

    def test_preserves_file_not_found_error(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "missing.pdf"

        with pytest.raises(FileNotFoundError):
            self.extractor.extract(pdf_path)

    def test_preserves_permission_error(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        pdf_path = tmp_path / "unreadable.pdf"
        pdf_path.write_bytes(b"%PDF-1.7")

        def raise_permission_error(*args, **kwargs):
            raise PermissionError("Permission denied")

        monkeypatch.setattr(
            "atlas_ai.exercises.week_06.rag.pdf_extractor.PdfReader",
            raise_permission_error
        )

        with pytest.raises(PermissionError, match="Permission denied"):
            self.extractor.extract(pdf_path)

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

        result = self.extractor.extract(pdf_path)

        assert len(result) == 1
        assert result[0] == ExtractedPage(page_number=1, content="")
