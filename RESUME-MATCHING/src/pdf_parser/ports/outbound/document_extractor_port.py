"""Outbound port for bounded PDF and DOCX text extraction."""

from abc import ABC, abstractmethod

from pdf_parser.domain.entities.document import DocumentText


class IDocumentExtractorPort(ABC):
    """Outbound port abstracting document text extraction."""

    @abstractmethod
    def extract(
        self,
        file_bytes: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> DocumentText:
        """Validate and extract raw text from a PDF or DOCX byte payload."""
