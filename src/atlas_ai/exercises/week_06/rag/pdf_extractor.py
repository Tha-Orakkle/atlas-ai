from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

# from atlas_ai.exercises.week_06.rag.models import ExtractedPage
from .errors import (
    EncryptedPDFError,
    PDFExtractionError,
)
from .models import ExtractedPage


class PDFExtractor:
    """Extracts text from PDF documents while preserving page numbers."""

    def extract(self, file_path: str | Path) -> list[ExtractedPage]:
        try:
            reader = PdfReader(file_path)

            if reader.is_encrypted():
                raise EncryptedPDFError(
                    f"PDF is encrypted and requires a password: {file_path}"
                )

            extracted_pages = []
            for page_number, page in enumerate(reader.pages, start=1):
                content = page.extract_text() or ""

                extracted_pages.append(
                    ExtractedPage(
                        page_number=page_number,
                        content=content,
                    )
                )

            return extracted_pages

        except EncryptedPDFError:
            raise

        except PdfReadError as exc:
            raise PDFExtractionError(
                f"Could not read PDF: {file_path}"
            ) from exc
