"""Outbound port for Markdown and HTML JD extraction."""

from abc import ABC, abstractmethod

from jd_parser.domain.entities.jd_document import JDDocumentText, JDInputFormat


class IJDDocumentExtractorPort(ABC):
    """Outbound port abstracting bounded Markdown/HTML JD text extraction."""

    @abstractmethod
    def extract(
        self,
        file_bytes: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> JDDocumentText:
        """Extract normalized text from Markdown or HTML bytes."""

    @abstractmethod
    def extract_content(
        self,
        content: str,
        *,
        content_format: JDInputFormat = "auto",
        filename: str | None = None,
    ) -> JDDocumentText:
        """Extract normalized text from a direct Markdown or HTML string."""
