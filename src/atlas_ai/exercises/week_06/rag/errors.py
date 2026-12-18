class PDFExtractionError(Exception):
    """Raised when a PDF cannot be read or extracted."""


class EncryptedPDFError(PDFExtractionError):
    """Raised when a PDF is encrypted and requires a password."""
