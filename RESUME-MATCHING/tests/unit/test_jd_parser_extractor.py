"""Unit tests for MarkdownHtmlExtractor."""

import pytest

from jd_parser.domain.exceptions import (
    DocumentLimitError,
    FileTooLargeError,
    InvalidDocumentError,
    InvalidInputError,
    NoExtractableTextError,
    UnsupportedDocumentTypeError,
)
from jd_parser.driven.extractors.markdown_html_extractor import MarkdownHtmlExtractor


def test_extract_html_strips_noise_and_preserves_structure() -> None:
    html_doc = """<!doctype html>
    <html>
      <head>
        <title>Job</title>
        <style>.hidden { display: none; }</style>
        <script>console.log("ignore me");</script>
      </head>
      <body>
        <nav>Home | Careers</nav>
        <main>
          <h1>Senior Backend Engineer</h1>
          <p>Build scalable APIs &amp; services.</p>
          <h2>Requirements</h2>
          <ul>
            <li>3+ years of Python</li>
            <li>PostgreSQL &amp; Docker</li>
          </ul>
          <table>
            <tr><th>Level</th><th>Type</th></tr>
            <tr><td>Senior</td><td>Full-time</td></tr>
          </table>
        </main>
        <footer>Copyright 2026</footer>
      </body>
    </html>
    """
    extractor = MarkdownHtmlExtractor()
    doc = extractor.extract(html_doc.encode("utf-8"), filename="backend.html")

    assert doc.format == "html"
    assert "ignore me" not in doc.text
    assert "Home | Careers" not in doc.text
    assert "Copyright 2026" not in doc.text
    assert "# Senior Backend Engineer" in doc.text
    assert "## Requirements" in doc.text
    assert "- 3+ years of Python" in doc.text
    assert "APIs & services." in doc.text
    assert "Senior\tFull-time" in doc.text


def test_extract_markdown_strips_scripts_and_base64_images() -> None:
    md_doc = (
        "# Data Engineer\n\n"
        "<script>alert(1)</script>\n"
        "![logo](data:image/png;base64,AAAA1111BBBB2222)\n"
        "- Python\n- SQL\n"
    )
    extractor = MarkdownHtmlExtractor()
    doc = extractor.extract(md_doc.encode("utf-8"), filename="data.md")

    assert doc.format == "md"
    assert "alert(1)" not in doc.text
    assert "AAAA1111BBBB2222" not in doc.text
    assert "[embedded-image]" in doc.text
    assert "- Python" in doc.text
    assert len(doc.warnings) == 1


def test_extract_content_auto_detects_html_and_markdown() -> None:
    extractor = MarkdownHtmlExtractor()

    md_res = extractor.extract_content("# Backend Developer\n- Python\n- Docker")
    assert md_res.format == "md"
    assert "# Backend Developer" in md_res.text

    html_res = extractor.extract_content("<div><h1>Frontend Dev</h1><ul><li>React</li></ul></div>")
    assert html_res.format == "html"
    assert "# Frontend Dev" in html_res.text
    assert "- React" in html_res.text


def test_extract_rejects_invalid_and_oversized_inputs() -> None:
    extractor = MarkdownHtmlExtractor(max_file_size_bytes=64, max_text_chars=40)

    with pytest.raises(InvalidDocumentError):
        extractor.extract(b"", filename="empty.md")

    with pytest.raises(FileTooLargeError):
        extractor.extract(b"a" * 65, filename="big.md")

    with pytest.raises(UnsupportedDocumentTypeError):
        extractor.extract(b"%PDF-1.4\n...", filename="jd.pdf")

    with pytest.raises(UnsupportedDocumentTypeError):
        extractor.extract(b"hello", filename="jd.txt")

    with pytest.raises(NoExtractableTextError):
        extractor.extract(b"<html><script>x</script></html>", filename="only_script.html")

    with pytest.raises(DocumentLimitError):
        extractor.extract_content("x" * 41, content_format="md")

    with pytest.raises(InvalidInputError):
        extractor.extract_content("   ")
