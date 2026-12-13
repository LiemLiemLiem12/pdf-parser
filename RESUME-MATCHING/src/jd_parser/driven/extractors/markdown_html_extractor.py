"""Bounded Markdown and HTML JD text extraction adapter using Python stdlib."""

from __future__ import annotations

import html
import re
from html.parser import HTMLParser
from pathlib import Path

from jd_parser.domain.entities.jd_document import (
    JDDocumentFormat,
    JDDocumentText,
    JDInputFormat,
)
from jd_parser.domain.exceptions import (
    DocumentLimitError,
    FileTooLargeError,
    InvalidDocumentError,
    InvalidInputError,
    NoExtractableTextError,
    UnsupportedDocumentTypeError,
)
from jd_parser.domain.processing.text_processor import TextProcessor
from jd_parser.driven.logging.null_logger_adapter import NullLoggerAdapter
from jd_parser.ports.outbound.document_extractor_port import IJDDocumentExtractorPort
from jd_parser.ports.outbound.logger_port import ILoggerPort

_MD_EXTENSIONS = {".md", ".markdown"}
_HTML_EXTENSIONS = {".html", ".htm"}
_MD_CONTENT_TYPES = {"text/markdown", "text/x-markdown"}
_HTML_CONTENT_TYPES = {"text/html", "application/xhtml+xml"}

_IGNORED_HTML_TAGS = {
    "script",
    "style",
    "noscript",
    "svg",
    "head",
    "nav",
    "footer",
    "template",
}
_BLOCK_HTML_TAGS = {
    "p",
    "div",
    "section",
    "article",
    "main",
    "header",
    "aside",
    "blockquote",
    "pre",
    "tr",
    "hr",
}
_HEADING_LEVELS = {f"h{i}": i for i in range(1, 7)}

_HTML_DETECT_RE = re.compile(
    r"^\s*(?:<!doctype\s+html|<html\b|<head\b|<body\b|<div\b|<section\b|"
    r"<article\b|<main\b|<h[1-6]\b|<p\b|<ul\b|<ol\b|<table\b)",
    re.IGNORECASE,
)
_HTML_TAG_COUNT_RE = re.compile(
    r"</?(?:div|p|span|ul|ol|li|h[1-6]|table|tr|td|th|section|article|br|strong|em)\b[^>]*>",
    re.IGNORECASE,
)
_SCRIPT_STYLE_RE = re.compile(
    r"<(script|style)\b[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
_DATA_IMAGE_RE = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+")
_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")
_TRAILING_SPACES_RE = re.compile(r"[ \t]+\n")


class _StructuredHTMLToTextParser(HTMLParser):
    """Convert HTML JD pages into clean, structured text preserving headings and lists."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._chunks: list[str] = []
        self._ignore_depth = 0
        self._in_cell = False
        self._row_has_cell = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        lower = tag.lower()
        if lower in _IGNORED_HTML_TAGS:
            self._ignore_depth += 1
            return
        if self._ignore_depth > 0:
            return

        if lower in _HEADING_LEVELS:
            self._ensure_newline()
            self._chunks.append("#" * _HEADING_LEVELS[lower] + " ")
        elif lower == "li":
            self._ensure_newline()
            self._chunks.append("- ")
        elif lower == "br":
            self._chunks.append("\n")
        elif lower == "tr":
            self._ensure_newline()
            self._row_has_cell = False
        elif lower in {"td", "th"}:
            if self._row_has_cell:
                self._chunks.append("\t")
            self._row_has_cell = True
            self._in_cell = True
        elif lower in _BLOCK_HTML_TAGS:
            self._ensure_newline()

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in _IGNORED_HTML_TAGS:
            if self._ignore_depth > 0:
                self._ignore_depth -= 1
            return
        if self._ignore_depth > 0:
            return

        if lower in _HEADING_LEVELS or lower == "li" or lower in _BLOCK_HTML_TAGS:
            self._ensure_newline()
        elif lower in {"td", "th"}:
            self._in_cell = False

    def handle_data(self, data: str) -> None:
        if self._ignore_depth > 0:
            return
        collapsed = re.sub(r"[ \t\r\n]+", " ", data)
        if not collapsed:
            return
        if collapsed == " " and (not self._chunks or self._chunks[-1].endswith(("\n", " ", "\t"))):
            return
        self._chunks.append(collapsed)

    def handle_entityref(self, name: str) -> None:
        if self._ignore_depth == 0:
            self._chunks.append(html.unescape(f"&{name};"))

    def handle_charref(self, name: str) -> None:
        if self._ignore_depth == 0:
            self._chunks.append(html.unescape(f"&#{name};"))

    def _ensure_newline(self) -> None:
        if self._chunks and not self._chunks[-1].endswith("\n"):
            self._chunks.append("\n")

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        raw = _TRAILING_SPACES_RE.sub("\n", raw)
        raw = _MULTI_BLANK_LINES_RE.sub("\n\n", raw)
        return raw.strip()


class MarkdownHtmlExtractor(IJDDocumentExtractorPort):
    """Bounded Markdown and HTML JD extractor using Python stdlib."""

    def __init__(
        self,
        *,
        max_file_size_bytes: int = 5 * 1024 * 1024,
        max_text_chars: int = 50_000,
        text_processor: TextProcessor | None = None,
        logger: ILoggerPort | None = None,
    ) -> None:
        self._max_file_size_bytes = max_file_size_bytes
        self._max_text_chars = max_text_chars
        self._text_processor = text_processor or TextProcessor()
        self._logger = logger or NullLoggerAdapter()

    def extract(
        self,
        file_bytes: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> JDDocumentText:
        self._logger.debug(
            "jd_document_extraction_started",
            filename=filename,
            file_size_bytes=len(file_bytes),
        )
        try:
            if not file_bytes:
                raise InvalidDocumentError("The uploaded JD file is empty")
            if len(file_bytes) > self._max_file_size_bytes:
                raise FileTooLargeError()
            if self._looks_binary(file_bytes):
                raise UnsupportedDocumentTypeError(
                    "Binary files are not supported; expected UTF-8 Markdown (.md) or HTML (.html)"
                )

            try:
                decoded = file_bytes.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise InvalidDocumentError("The JD file is not valid UTF-8 text") from exc

            doc_format = self._detect_format_from_metadata(
                decoded,
                filename=filename,
                content_type=content_type,
            )
            result = self._extract_by_format(decoded, doc_format)
        except Exception as exc:
            self._logger.warning(
                "jd_document_extraction_failed",
                filename=filename,
                error_code=getattr(exc, "code", type(exc).__name__),
            )
            raise

        self._logger.info(
            "jd_document_extraction_completed",
            filename=filename,
            format=result.format,
            char_count=len(result.text),
            warnings_count=len(result.warnings),
        )
        return result

    def extract_content(
        self,
        content: str,
        *,
        content_format: JDInputFormat = "auto",
        filename: str | None = None,
    ) -> JDDocumentText:
        if not content or not content.strip():
            raise InvalidInputError("JD content must not be empty")
        if len(content.encode("utf-8")) > self._max_file_size_bytes:
            raise DocumentLimitError("JD content exceeds the configured byte limit")

        if content_format == "auto":
            doc_format = self._detect_format_from_metadata(content, filename=filename)
        elif content_format in ("md", "html"):
            doc_format = content_format
        else:
            raise InvalidInputError(f"Unsupported JD content_format: {content_format!r}")

        return self._extract_by_format(content, doc_format)

    def _extract_by_format(
        self,
        raw_text: str,
        doc_format: JDDocumentFormat,
    ) -> JDDocumentText:
        warnings: list[str] = []
        if doc_format == "html":
            parser = _StructuredHTMLToTextParser()
            parser.feed(raw_text)
            parser.close()
            extracted = parser.get_text()
        else:
            cleaned_md = _SCRIPT_STYLE_RE.sub("", raw_text)
            if _DATA_IMAGE_RE.search(cleaned_md):
                cleaned_md = _DATA_IMAGE_RE.sub("[embedded-image]", cleaned_md)
                warnings.append("Embedded base64 image data was stripped from Markdown JD")
            extracted = _MULTI_BLANK_LINES_RE.sub("\n\n", cleaned_md)

        normalized = self._text_processor.normalize(extracted)
        if not normalized:
            raise NoExtractableTextError()
        if len(normalized) > self._max_text_chars:
            raise DocumentLimitError("Extracted JD text exceeds the configured input limit")

        return JDDocumentText(
            text=normalized,
            format=doc_format,
            warnings=tuple(warnings),
        )

    @staticmethod
    def _looks_binary(file_bytes: bytes) -> bool:
        head = file_bytes.lstrip(b" \t\r\n")
        if head.startswith((b"%PDF-", b"PK\x03\x04", b"\x89PNG\r\n\x1a\n")):
            return True
        return b"\x00" in file_bytes[:4096]

    @staticmethod
    def _detect_format_from_metadata(
        text: str,
        *,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> JDDocumentFormat:
        suffix = Path(filename or "").suffix.lower()
        media_type = (content_type or "").split(";", maxsplit=1)[0].strip().lower()

        if suffix:
            if suffix in _MD_EXTENSIONS:
                if media_type and media_type not in _MD_CONTENT_TYPES | {"text/plain", "application/octet-stream"}:
                    raise InvalidDocumentError("The content type does not match the Markdown extension")
                return "md"
            if suffix in _HTML_EXTENSIONS:
                if media_type and media_type not in _HTML_CONTENT_TYPES | {"text/plain", "application/octet-stream"}:
                    raise InvalidDocumentError("The content type does not match the HTML extension")
                return "html"
            raise UnsupportedDocumentTypeError()

        if media_type:
            if media_type in _MD_CONTENT_TYPES:
                return "md"
            if media_type in _HTML_CONTENT_TYPES:
                return "html"
            if media_type != "text/plain":
                raise UnsupportedDocumentTypeError()

        if _HTML_DETECT_RE.search(text) or len(_HTML_TAG_COUNT_RE.findall(text)) >= 2:
            return "html"
        return "md"
