"""Unit tests for CompositeJDDocumentExtractor (.md, .html, .txt, .pdf, .docx)."""

from __future__ import annotations

from io import BytesIO

import pytest

from jd_parser.domain.exceptions import (
    FileTooLargeError,
    InvalidDocumentError,
    UnsupportedDocumentTypeError,
)
from jd_parser.driven.extractors.composite_jd_extractor import CompositeJDDocumentExtractor


def _make_pdf_bytes(text: str) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(paragraphs: list[str]) -> bytes:
    from docx import Document

    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_composite_extractor_supports_md_html_txt_pdf_docx() -> None:
    extractor = CompositeJDDocumentExtractor()

    md_res = extractor.extract(b"# Backend Intern\n- Python\n- FastAPI", filename="jd.md")
    assert md_res.format == "md"
    assert "Backend Intern" in md_res.text

    html_res = extractor.extract(
        b"<html><body><h1>Backend Intern</h1><ul><li>Python</li></ul></body></html>",
        filename="jd.html",
    )
    assert html_res.format == "html"
    assert "Backend Intern" in html_res.text

    txt_res = extractor.extract(b"Backend Intern\nSkills: Python, SQL", filename="jd.txt")
    assert txt_res.format == "txt"
    assert "Python, SQL" in txt_res.text

    pdf_res = extractor.extract(
        _make_pdf_bytes("Backend Intern - Python FastAPI Docker"),
        filename="jd.pdf",
    )
    assert pdf_res.format == "pdf"
    assert "Backend Intern" in pdf_res.text

    docx_res = extractor.extract(
        _make_docx_bytes(["Backend Intern", "Must have: Python, PostgreSQL"]),
        filename="jd.docx",
    )
    assert docx_res.format == "docx"
    assert "PostgreSQL" in docx_res.text


def test_composite_extractor_rejects_unsupported_and_oversized() -> None:
    extractor = CompositeJDDocumentExtractor(max_file_size_bytes=20)

    with pytest.raises(FileTooLargeError):
        extractor.extract(b"x" * 21, filename="jd.txt")

    with pytest.raises(InvalidDocumentError):
        extractor.extract(b"abc\x00def", filename="jd.txt")

    with pytest.raises(UnsupportedDocumentTypeError):
        extractor.extract(b"123", filename="jd.exe")
