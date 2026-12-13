"""Deterministic fakes for jd_parser outbound ports."""

from collections.abc import Sequence

from jd_parser.domain.entities.jd_document import JDDocumentText, JDInputFormat
from jd_parser.ports.outbound.document_extractor_port import IJDDocumentExtractorPort
from jd_parser.ports.outbound.llm_generator_port import (
    ChatMessage,
    CompletionStatus,
    GenerationResult,
    ILLMGeneratorPort,
)


class FakeJDDocumentExtractor(IJDDocumentExtractorPort):
    """In-memory JD extractor returning preconfigured JDDocumentText."""

    def __init__(self, text: str = "# Backend Engineer\n- Python\n- FastAPI") -> None:
        self._text = text
        self.calls = 0

    def extract(
        self,
        file_bytes: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> JDDocumentText:
        del file_bytes, content_type
        self.calls += 1
        fmt = "html" if (filename or "").lower().endswith((".html", ".htm")) else "md"
        return JDDocumentText(text=self._text, format=fmt, warnings=())

    def extract_content(
        self,
        content: str,
        *,
        content_format: JDInputFormat = "auto",
        filename: str | None = None,
    ) -> JDDocumentText:
        del content, filename
        self.calls += 1
        fmt = "html" if content_format == "html" else "md"
        return JDDocumentText(text=self._text, format=fmt, warnings=())


class SequenceJDLLMGenerator(ILLMGeneratorPort):
    """Returns a scripted sequence of GenerationResults (great for retry tests)."""

    def __init__(self, results: Sequence[GenerationResult]) -> None:
        self._results = list(results)
        self.calls: list[tuple[ChatMessage, ...]] = []

    def generate(self, messages: Sequence[ChatMessage]) -> GenerationResult:
        self.calls.append(tuple(messages))
        if not self._results:
            return GenerationResult(
                raw_text="",
                completion_status=CompletionStatus.FAILED,
                error_code="EMPTY_SCRIPT",
            )
        return self._results.pop(0)
