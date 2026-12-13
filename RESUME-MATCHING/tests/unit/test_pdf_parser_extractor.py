"""Unit tests for PyMuPdfDocxExtractor and token context limit reporting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pymupdf
import pytest

from pdf_parser.container import ParserSettings
from pdf_parser.domain.exceptions import (
    ContextLimitExceededError,
    DocumentLimitError,
    InvalidDocumentError,
)
from pdf_parser.driven.extractors.pymupdf_docx_extractor import (
    PyMuPdfDocxExtractor,
    _clean_spaced_line,
)
from pdf_parser.driven.llm.transformers_llm_adapter import TransformersLLMAdapter
from pdf_parser.driven.storage.file_prompt_repository import FilePromptRepository
from pdf_parser.ports.inbound.parsing_service import CVParsingService
from pdf_parser.ports.outbound.llm_generator_port import ChatMessage, MessageRole
from tests.fakes.fake_parser_adapters import FakeDocumentExtractor


def _make_pdf_bytes(*pages_text: str) -> bytes:
    with pymupdf.open() as doc:
        for text in pages_text:
            page = doc.new_page()
            page.insert_text((72, 72), text)
        return doc.tobytes()


def test_clean_spaced_line_collapses_kerning_and_preserves_normal_text() -> None:
    assert _clean_spaced_line("T R A N  T H A N H  L I E M") == "TRAN THANH LIEM"
    assert (
        _clean_spaced_line("S o f t w a r e  E n g i n e e r  I n t e r n")
        == "Software Engineer Intern"
    )
    normal = "Built a scalable microservices backend using NestJS and RabbitMQ."
    assert _clean_spaced_line(normal) == normal


def test_pymupdf_extractor_extracts_pdf_and_cleans_spaced_heading() -> None:
    pdf_bytes = _make_pdf_bytes("T R A N  T H A N H  L I E M\nBackend Developer - Python")
    extractor = PyMuPdfDocxExtractor()
    doc = extractor.extract(pdf_bytes, filename="cv.pdf")

    assert doc.format == "pdf"
    assert doc.page_count == 1
    assert "TRAN THANH LIEM" in doc.text
    assert "Backend Developer - Python" in doc.text


def test_pymupdf_extractor_rejects_corrupt_and_over_page_limit_pdfs() -> None:
    extractor = PyMuPdfDocxExtractor(max_pdf_pages=1)

    with pytest.raises(InvalidDocumentError):
        extractor.extract(b"%PDF-1.4\nnot-a-valid-pdf", filename="broken.pdf")

    two_pages = _make_pdf_bytes("Page 1", "Page 2")
    with pytest.raises(DocumentLimitError):
        extractor.extract(two_pages, filename="two_pages.pdf")

    leading_newline_pdf = b"\n" + _make_pdf_bytes("TopCV Resume")
    extracted_newline = extractor.extract(leading_newline_pdf, filename="topcv.pdf")
    assert extracted_newline.format == "pdf"
    assert "TopCV Resume" in extracted_newline.text


def test_parser_settings_from_toml_uses_expanded_context_defaults(tmp_path) -> None:
    cfg = tmp_path / "parser.toml"
    cfg.write_text("", encoding="utf-8")
    settings = ParserSettings.from_toml(cfg)
    assert settings.context_window_tokens == 16_384
    assert settings.max_new_tokens == 2_048


class _FakeTensor:
    def __init__(self, length: int) -> None:
        self.shape = (1, length)


class _FakeTokenizer:
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        return "\n".join(m["content"] for m in messages)

    def __call__(self, prompt: str, *, return_tensors: str, add_special_tokens: bool) -> dict[str, Any]:
        return {"input_ids": _FakeTensor(3_000)}


@dataclass
class _FakeManager:
    model: Any
    tokenizer: Any


def test_transformers_adapter_and_service_report_token_counts_on_context_limit() -> None:
    adapter = TransformersLLMAdapter(
        _FakeManager(model=object(), tokenizer=_FakeTokenizer()),  # type: ignore[arg-type]
        context_window_tokens=4_096,
        max_new_tokens=1_536,
        torch_module=object(),
    )
    result = adapter.generate(
        [ChatMessage(role=MessageRole.USER, content="Long resume")]
    )
    assert result.error_code == "CONTEXT_LIMIT_EXCEEDED"
    assert result.input_tokens == 3_000
    assert "input_tokens=3000" in (result.error_message or "")
    assert "max_new_tokens=1536" in (result.error_message or "")
    assert "context_window_tokens=4096" in (result.error_message or "")

    service = CVParsingService(
        generator=adapter,
        document_extractor=FakeDocumentExtractor(),
        prompt_repository=FilePromptRepository(),
    )
    with pytest.raises(ContextLimitExceededError) as exc_info:
        service.parse_text("Long resume")
    assert "input_tokens=3000" in str(exc_info.value)
