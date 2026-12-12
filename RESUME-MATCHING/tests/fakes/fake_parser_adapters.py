"""Deterministic fakes for pdf_parser outbound ports."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pdf_parser.domain.entities.document import DocumentText
from pdf_parser.ports.outbound.document_extractor_port import IDocumentExtractorPort
from pdf_parser.ports.outbound.llm_generator_port import (
    ChatMessage,
    CompletionStatus,
    GenerationResult,
    ILLMGeneratorPort,
)
from pdf_parser.ports.outbound.logger_port import ILoggerPort, LogLevel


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


@dataclass(frozen=True, slots=True)
class RecordedLog:
    level: LogLevel
    event: str
    context: dict[str, Any]
    exc: BaseException | None = None


class SpyLoggerAdapter(ILoggerPort):
    """In-memory ILoggerPort fake recording all emitted events for assertions."""

    def __init__(
        self,
        *,
        records: list[RecordedLog] | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.records: list[RecordedLog] = records if records is not None else []
        self._context: dict[str, Any] = dict(context or {})

    def log(
        self,
        level: LogLevel,
        event: str,
        *,
        context: Mapping[str, Any] | None = None,
        exc: BaseException | None = None,
    ) -> None:
        merged = dict(self._context)
        if context:
            merged.update({k: v for k, v in context.items() if v is not None})
        self.records.append(RecordedLog(level=level, event=event, context=merged, exc=exc))

    def with_context(self, **context: Any) -> ILoggerPort:
        merged = dict(self._context)
        merged.update({k: v for k, v in context.items() if v is not None})
        return SpyLoggerAdapter(records=self.records, context=merged)
