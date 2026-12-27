from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from .errors import (
    EncryptedPDFError,
    PDFExtractionError,
)
from .models import Document, ExtractedPage


class PDFExtractor:
    """Extracts text from PDF documents while preserving page numbers."""

    def old_extract(self, file_path: str | Path) -> list[ExtractedPage]:
        try:
            reader = PdfReader(file_path)

            if reader.is_encrypted:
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

    def get_filename(self, file_path: str | Path) -> str:
        return Path(file_path).name

    def extract(
        self,
        file_path: str | Path,
        document_id: str,
        metadata: dict | None = None
    ) -> Document:
        try:
            reader = PdfReader(file_path)

            if reader.is_encrypted:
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

            return Document(
                id=document_id,
                filename=self.get_filename(file_path),
                pages=tuple(extracted_pages),
                metadata=metadata
            )

        except EncryptedPDFError:
            raise

        except PdfReadError as exc:
            raise PDFExtractionError(
                f"Could not read PDF: {file_path}"
            ) from exc
