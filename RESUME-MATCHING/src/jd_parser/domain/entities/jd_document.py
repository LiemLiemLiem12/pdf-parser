"""Contracts returned by Markdown/HTML JD extraction."""

from dataclasses import dataclass
from typing import Literal

JDDocumentFormat = Literal["md", "html", "txt", "pdf", "docx"]
JDInputFormat = Literal["auto", "md", "html"]


@dataclass(frozen=True, slots=True)
class JDDocumentText:
    """Extracted text and metadata from a Markdown or HTML JD document."""

    text: str
    format: JDDocumentFormat
    warnings: tuple[str, ...] = ()
