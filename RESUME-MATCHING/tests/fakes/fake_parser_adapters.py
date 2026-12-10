"""Deterministic fakes for pdf_parser outbound ports."""

from collections.abc import Sequence

from pdf_parser.domain.entities.document import DocumentText
from pdf_parser.ports.outbound.document_extractor_port import IDocumentExtractorPort
from pdf_parser.ports.outbound.llm_generator_port import (
    ChatMessage,
    CompletionStatus,
    GenerationResult,
    ILLMGeneratorPort,
)


class FakeDocumentExtractor(IDocumentExtractorPort):
    """In-memory document extractor returning preconfigured DocumentText."""

    def __init__(self, text: str = "Python Backend Developer with 3 years experience") -> None:
        self._text = text
        self.calls = 0

    def extract(
        self,
        file_bytes: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> DocumentText:
        self.calls += 1
        fmt = "docx" if (filename or "").lower().endswith(".docx") else "pdf"
        return DocumentText(text=self._text, format=fmt, page_count=1, warnings=())


class SequenceLLMGenerator(ILLMGeneratorPort):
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
