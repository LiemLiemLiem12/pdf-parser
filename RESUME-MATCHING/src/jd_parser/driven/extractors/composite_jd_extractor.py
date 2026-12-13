"""Composite JD document extractor supporting Markdown, HTML, TXT, PDF, and DOCX."""

from __future__ import annotations

from pathlib import Path

from jd_parser.domain.entities.jd_document import JDDocumentText, JDInputFormat
from jd_parser.domain.exceptions import (
    DocumentLimitError,
    FileTooLargeError,
    InvalidDocumentError,
    NoExtractableTextError,
    UnsupportedDocumentTypeError,
)
from jd_parser.domain.processing.text_processor import TextProcessor
from jd_parser.driven.extractors.markdown_html_extractor import MarkdownHtmlExtractor
from jd_parser.driven.logging.null_logger_adapter import NullLoggerAdapter
from jd_parser.ports.outbound.document_extractor_port import IJDDocumentExtractorPort
from jd_parser.ports.outbound.logger_port import ILoggerPort

_TXT_EXTENSIONS = {".txt"}
_PDF_EXTENSIONS = {".pdf"}
_DOCX_EXTENSIONS = {".docx"}
_TXT_CONTENT_TYPES = {"text/plain"}
_PDF_CONTENT_TYPES = {"application/pdf"}
_DOCX_CONTENT_TYPES = {
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
}


class CompositeJDDocumentExtractor(IJDDocumentExtractorPort):
    """Extract JD text from Markdown, HTML, plain text, PDF, and DOCX files."""

    def __init__(
        self,
        *,
        max_file_size_bytes: int = 5 * 1024 * 1024,
        max_text_chars: int = 50_000,
        max_pdf_pages: int = 30,
        max_decompressed_size_bytes: int = 50 * 1024 * 1024,
        text_processor: TextProcessor | None = None,
        logger: ILoggerPort | None = None,
    ) -> None:
        self._max_file_size_bytes = max_file_size_bytes
        self._max_text_chars = max_text_chars
        self._max_pdf_pages = max_pdf_pages
        self._max_decompressed_size_bytes = max_decompressed_size_bytes
        self._text_processor = text_processor or TextProcessor()
        self._logger = logger or NullLoggerAdapter()
        self._md_html = MarkdownHtmlExtractor(
            max_file_size_bytes=max_file_size_bytes,
            max_text_chars=max_text_chars,
            text_processor=self._text_processor,
            logger=self._logger,
        )

    def extract(
        self,
        file_bytes: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> JDDocumentText:
        if not file_bytes:
            raise InvalidDocumentError("Uploaded JD file is empty")
        if len(file_bytes) > self._max_file_size_bytes:
            raise FileTooLargeError(
                f"JD file exceeds the maximum allowed size ({self._max_file_size_bytes} bytes)"
            )

        ext = Path(filename).suffix.lower() if filename else ""
        ctype = (content_type or "").split(";")[0].strip().lower()

        if ext in _TXT_EXTENSIONS or (not ext and ctype in _TXT_CONTENT_TYPES):
            return self._extract_txt(file_bytes)

        if ext in _PDF_EXTENSIONS or ctype in _PDF_CONTENT_TYPES:
            return self._extract_binary_office_or_pdf(
                file_bytes,
                filename=filename or "jd.pdf",
                content_type="application/pdf",
                fmt="pdf",
            )

        if ext in _DOCX_EXTENSIONS or ctype in _DOCX_CONTENT_TYPES:
            return self._extract_binary_office_or_pdf(
                file_bytes,
                filename=filename or "jd.docx",
                content_type=(
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                ),
                fmt="docx",
            )

        try:
            return self._md_html.extract(
                file_bytes,
                filename=filename,
                content_type=content_type,
            )
        except UnsupportedDocumentTypeError as exc:
            raise UnsupportedDocumentTypeError(
                "Only Markdown (.md), HTML (.html), TXT (.txt), PDF (.pdf), "
                "and DOCX (.docx) JD documents are supported"
            ) from exc

    def extract_content(
        self,
        content: str,
        *,
        content_format: JDInputFormat = "auto",
        filename: str | None = None,
    ) -> JDDocumentText:
        return self._md_html.extract_content(
            content,
            content_format=content_format,
            filename=filename,
        )

    def _extract_txt(self, file_bytes: bytes) -> JDDocumentText:
        if b"\x00" in file_bytes:
            raise InvalidDocumentError("Plain text JD contains binary null bytes")
        try:
            decoded = file_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            decoded = file_bytes.decode("latin-1")

        normalized = self._text_processor.normalize(decoded)
        if not normalized.strip():
            raise NoExtractableTextError("The TXT JD document contains no extractable text")

        warnings: list[str] = []
        if len(normalized) > self._max_text_chars:
            normalized = normalized[: self._max_text_chars]
            warnings.append(f"truncated_to_{self._max_text_chars}_chars")

        return JDDocumentText(text=normalized, format="txt", warnings=tuple(warnings))

    def _extract_binary_office_or_pdf(
        self,
        file_bytes: bytes,
        *,
        filename: str,
        content_type: str,
        fmt: str,
    ) -> JDDocumentText:
        from pdf_parser.domain.exceptions import (
            DocumentLimitError as PdfLimitError,
        )
        from pdf_parser.domain.exceptions import (
            FileTooLargeError as PdfTooLargeError,
        )
        from pdf_parser.domain.exceptions import (
            InvalidDocumentError as PdfInvalidDocError,
        )
        from pdf_parser.domain.exceptions import (
            NoExtractableTextError as PdfNoTextError,
        )
        from pdf_parser.domain.exceptions import (
            ParserError,
        )
        from pdf_parser.domain.exceptions import (
            UnsupportedDocumentTypeError as PdfUnsupportedError,
        )
        from pdf_parser.driven.extractors.pymupdf_docx_extractor import PyMuPdfDocxExtractor

        extractor = PyMuPdfDocxExtractor(
            max_file_size_bytes=self._max_file_size_bytes,
            max_pdf_pages=self._max_pdf_pages,
            max_decompressed_size_bytes=self._max_decompressed_size_bytes,
            max_text_chars=self._max_text_chars,
        )
        try:
            extracted = extractor.extract(
                file_bytes,
                filename=filename,
                content_type=content_type,
            )
        except PdfTooLargeError as exc:
            raise FileTooLargeError(str(exc)) from exc
        except PdfLimitError as exc:
            raise DocumentLimitError(str(exc)) from exc
        except PdfNoTextError as exc:
            raise NoExtractableTextError(str(exc)) from exc
        except PdfUnsupportedError as exc:
            raise UnsupportedDocumentTypeError(str(exc)) from exc
        except PdfInvalidDocError as exc:
            raise InvalidDocumentError(str(exc)) from exc
        except ParserError as exc:
            raise InvalidDocumentError(str(exc)) from exc

        normalized = self._text_processor.normalize(extracted.text)
        if not normalized.strip():
            raise NoExtractableTextError(f"The {fmt.upper()} JD document contains no extractable text")

        return JDDocumentText(
            text=normalized,
            format=fmt,  # type: ignore[arg-type]
            warnings=extracted.warnings,
        )
