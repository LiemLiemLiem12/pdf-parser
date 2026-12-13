"""Bounded PDF and DOCX text extraction adapter using PyMuPDF and python-docx."""

from __future__ import annotations

import re
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile, is_zipfile

from pdf_parser.domain.entities.document import DocumentFormat, DocumentText
from pdf_parser.domain.exceptions import (
    DocumentExtractorUnavailableError,
    DocumentLimitError,
    FileTooLargeError,
    InvalidDocumentError,
    NoExtractableTextError,
    UnsupportedDocumentTypeError,
)
from pdf_parser.domain.processing.text_processor import TextProcessor
from pdf_parser.driven.logging.null_logger_adapter import NullLoggerAdapter
from pdf_parser.ports.outbound.document_extractor_port import IDocumentExtractorPort
from pdf_parser.ports.outbound.logger_port import ILoggerPort

_DOCX_REQUIRED_MEMBERS = {"[Content_Types].xml", "word/document.xml"}
_PDF_CONTENT_TYPES = {"application/pdf"}
_DOCX_CONTENT_TYPES = {
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
}
_MULTI_SPACE_RE = re.compile(r" {2,}")


def _clean_spaced_line(line: str) -> str:
    """Collapse artificial per-character spacing introduced by PDF kerning."""

    stripped = line.strip()
    if not stripped:
        return ""

    tokens = [token for token in stripped.split(" ") if token]
    if len(tokens) < 4:
        return stripped

    single_char_count = sum(1 for token in tokens if len(token) == 1)
    if single_char_count / len(tokens) <= 0.55:
        return stripped

    groups = _MULTI_SPACE_RE.split(stripped)
    collapsed_groups = [group.replace(" ", "") for group in groups if group.strip()]
    return " ".join(collapsed_groups)


def _clean_spaced_text(text: str) -> str:
    """Normalize kerning-spaced lines across a text block."""

    return "\n".join(_clean_spaced_line(line) for line in text.splitlines() if line.strip())


class PyMuPdfDocxExtractor(IDocumentExtractorPort):
    """Bounded PDF/DOCX extractor using PyMuPDF (`fitz`) and `python-docx`."""

    def __init__(
        self,
        *,
        max_file_size_bytes: int = 10 * 1024 * 1024,
        max_pdf_pages: int = 30,
        max_decompressed_size_bytes: int = 50 * 1024 * 1024,
        max_text_chars: int = 50_000,
        text_processor: TextProcessor | None = None,
        logger: ILoggerPort | None = None,
    ) -> None:
        self._max_file_size_bytes = max_file_size_bytes
        self._max_pdf_pages = max_pdf_pages
        self._max_decompressed_size_bytes = max_decompressed_size_bytes
        self._max_text_chars = max_text_chars
        self._text_processor = text_processor or TextProcessor()
        self._logger = logger or NullLoggerAdapter()

    def extract(
        self,
        file_bytes: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> DocumentText:
        self._logger.debug(
            "document_extraction_started",
            filename=filename,
            file_size_bytes=len(file_bytes),
        )
        try:
            if not file_bytes:
                raise InvalidDocumentError("The uploaded file is empty")
            if len(file_bytes) > self._max_file_size_bytes:
                raise FileTooLargeError()

            document_format = self._detect_format(file_bytes, filename, content_type)
            if document_format == "pdf":
                result = self._extract_pdf(file_bytes)
            else:
                result = self._extract_docx(file_bytes)

            normalized = self._text_processor.normalize(result.text)
            if not normalized:
                raise NoExtractableTextError()
            if len(normalized) > self._max_text_chars:
                raise DocumentLimitError("Extracted text exceeds the configured input limit")
        except Exception as exc:
            self._logger.warning(
                "document_extraction_failed",
                filename=filename,
                error_code=getattr(exc, "code", type(exc).__name__),
            )
            raise

        self._logger.info(
            "document_extraction_completed",
            filename=filename,
            format=result.format,
            page_count=result.page_count,
            char_count=len(normalized),
            warnings_count=len(result.warnings),
        )
        return DocumentText(
            text=normalized,
            format=result.format,
            page_count=result.page_count,
            warnings=result.warnings,
        )

    def _detect_format(
        self,
        file_bytes: bytes,
        filename: str | None,
        content_type: str | None,
    ) -> DocumentFormat:
        suffix = Path(filename or "").suffix.lower()
        media_type = (content_type or "").split(";", maxsplit=1)[0].strip().lower()

        if file_bytes.lstrip(b" \t\r\n\x00").startswith(b"%PDF-"):
            if suffix and suffix != ".pdf":
                raise InvalidDocumentError("The filename does not match the PDF content")
            if media_type and media_type not in _PDF_CONTENT_TYPES | {"application/octet-stream"}:
                raise InvalidDocumentError("The content type does not match the PDF content")
            return "pdf"

        if is_zipfile(BytesIO(file_bytes)):
            try:
                with ZipFile(BytesIO(file_bytes)) as archive:
                    members = set(archive.namelist())
            except BadZipFile as exc:
                raise InvalidDocumentError() from exc
            if _DOCX_REQUIRED_MEMBERS.issubset(members):
                if suffix and suffix != ".docx":
                    raise InvalidDocumentError("The filename does not match the DOCX content")
                if media_type and media_type not in _DOCX_CONTENT_TYPES | {
                    "application/octet-stream"
                }:
                    raise InvalidDocumentError("The content type does not match the DOCX content")
                return "docx"

        if suffix not in {".pdf", ".docx"} and media_type not in (
            _PDF_CONTENT_TYPES | _DOCX_CONTENT_TYPES
        ):
            raise UnsupportedDocumentTypeError()
        raise InvalidDocumentError("The file signature does not match a valid PDF or DOCX document")

    def _extract_pdf(self, file_bytes: bytes) -> DocumentText:
        try:
            import pymupdf
        except ModuleNotFoundError as exc:
            raise DocumentExtractorUnavailableError() from exc

        try:
            with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
                if doc.needs_pass or getattr(doc, "is_encrypted", False):
                    raise InvalidDocumentError("Encrypted PDF documents are not supported")
                page_count = doc.page_count
                if page_count > self._max_pdf_pages:
                    raise DocumentLimitError(
                        f"PDF exceeds the configured limit of {self._max_pdf_pages} pages"
                    )
                flags = (
                    (pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES)
                    | pymupdf.TEXT_MEDIABOX_CLIP
                    | pymupdf.TEXT_DEHYPHENATE
                )
                pages: list[str] = []
                for page in doc:
                    blocks = page.get_text("blocks", sort=True, flags=flags)
                    text_blocks = [
                        _clean_spaced_text(str(block[4]))
                        for block in blocks
                        if len(block) >= 7 and block[6] == 0 and str(block[4]).strip()
                    ]
                    pages.append("\n".join(item for item in text_blocks if item))
        except (InvalidDocumentError, DocumentLimitError):
            raise
        except (pymupdf.FileDataError, RuntimeError, ValueError, TypeError, OSError) as exc:
            raise InvalidDocumentError("The PDF document is invalid or corrupt") from exc

        warnings: list[str] = []
        empty_pages = sum(not page for page in pages)
        if empty_pages and empty_pages < page_count:
            warnings.append(f"{empty_pages} PDF page(s) contained no extractable text")
        return DocumentText(
            text="\n\n\f\n\n".join(pages),
            format="pdf",
            page_count=page_count,
            warnings=tuple(warnings),
        )

    def _extract_docx(self, file_bytes: bytes) -> DocumentText:
        self._validate_docx_archive(file_bytes)
        try:
            from docx import Document
            from docx.opc.exceptions import PackageNotFoundError

            document = Document(BytesIO(file_bytes))
            blocks = list(self._iter_docx_blocks(document))
        except ModuleNotFoundError as exc:
            raise DocumentExtractorUnavailableError() from exc
        except (BadZipFile, KeyError, ValueError, OSError, PackageNotFoundError) as exc:
            raise InvalidDocumentError("The DOCX document is invalid or corrupt") from exc

        return DocumentText(
            text="\n".join(block for block in blocks if block.strip()),
            format="docx",
            page_count=None,
            warnings=(
                "DOCX headers, footers, text boxes and nested content may not preserve document order",
            ),
        )

    def _validate_docx_archive(self, file_bytes: bytes) -> None:
        try:
            with ZipFile(BytesIO(file_bytes)) as archive:
                infos = archive.infolist()
                names = {info.filename for info in infos}
                if not _DOCX_REQUIRED_MEMBERS.issubset(names):
                    raise InvalidDocumentError("The DOCX container is missing required content")
                expanded_size = sum(info.file_size for info in infos)
                if expanded_size > self._max_decompressed_size_bytes:
                    raise DocumentLimitError("DOCX expanded content exceeds the configured limit")
        except (InvalidDocumentError, DocumentLimitError):
            raise
        except BadZipFile as exc:
            raise InvalidDocumentError("The DOCX document is invalid or corrupt") from exc

    @staticmethod
    def _iter_docx_blocks(document: Any) -> Iterator[str]:
        from docx.oxml.table import CT_Tbl
        from docx.oxml.text.paragraph import CT_P
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        for child in document.element.body.iterchildren():
            if isinstance(child, CT_P):
                yield Paragraph(child, document).text
            elif isinstance(child, CT_Tbl):
                table = Table(child, document)
                for row in table.rows:
                    yield "\t".join(cell.text for cell in row.cells)
