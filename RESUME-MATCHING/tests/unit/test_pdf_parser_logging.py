"""Unit tests for pdf_parser outbound logger port, driven adapters, and pipeline logs."""

from __future__ import annotations

import io
import json
from pathlib import Path

from pdf_parser.container import ParserContainer, ParserSettings
from pdf_parser.domain.processing.prompt_builder import PromptBuilder
from pdf_parser.driven.llm.mock_llm_adapter import _VALID_PROFILE_V2
from pdf_parser.driven.logging.null_logger_adapter import NullLoggerAdapter
from pdf_parser.driven.logging.stdlib_logger_adapter import StdlibLoggerAdapter
from pdf_parser.ports.inbound.parsing_service import CVParsingService
from pdf_parser.ports.outbound.llm_generator_port import CompletionStatus, GenerationResult
from pdf_parser.ports.outbound.logger_port import LogLevel
from tests.fakes.fake_parser_adapters import (
    FakeDocumentExtractor,
    SequenceLLMGenerator,
    SpyLoggerAdapter,
)

_VALID_PROFILE_JSON = json.dumps(_VALID_PROFILE_V2)


def test_stdlib_logger_adapter_text_and_context_isolation() -> None:
    stream = io.StringIO()
    root = StdlibLoggerAdapter(
        logger_name="test.pdf_parser.text",
        level="INFO",
        fmt="text",
        stream=stream,
    )
    child = root.with_context(component="parsing_service", cv_id="cv-1")

    root.debug("ignored_debug", step=1)
    child.info("cv_parse_started", text_chars=120)
    root.info("root_event")

    lines = stream.getvalue().strip().splitlines()
    assert len(lines) == 2
    assert "[INFO] cv_parse_started | component=parsing_service cv_id=cv-1 text_chars=120" in lines[0]
    assert "cv_id=" not in lines[1]


def test_stdlib_logger_adapter_json_format_and_error() -> None:
    stream = io.StringIO()
    logger = StdlibLoggerAdapter(
        logger_name="test.pdf_parser.json",
        level="DEBUG",
        fmt="json",
        stream=stream,
    ).with_context(component="extractor")

    try:
        raise ValueError("bad file")
    except ValueError as exc:
        logger.error("document_extraction_failed", exc=exc, filename="bad.pdf")

    payload = json.loads(stream.getvalue().strip())
    assert payload["level"] == "ERROR"
    assert payload["event"] == "document_extraction_failed"
    assert payload["context"] == {"component": "extractor", "filename": "bad.pdf"}
    assert payload["exception_type"] == "ValueError"
    assert payload["exception_message"] == "bad file"


def test_null_logger_adapter_is_noop() -> None:
    logger = NullLoggerAdapter()
    bound = logger.with_context(cv_id="cv-1")
    assert bound is logger
    bound.info("anything", count=1)


def test_container_provides_default_logger_and_accepts_external_logger() -> None:
    default_container = ParserContainer(settings=ParserSettings(inference_mode="mock"))
    assert isinstance(default_container.logger, StdlibLoggerAdapter)

    spy = SpyLoggerAdapter()
    custom_container = ParserContainer(
        settings=ParserSettings(inference_mode="mock"),
        logger=spy,
    )
    assert custom_container.logger is spy
    custom_container.parsing_service.parse_text("Python engineer with 3 years experience", cv_id="cv-9")

    events = [rec.event for rec in spy.records]
    assert "cv_parse_started" in events
    assert "cv_parse_completed" in events
    started = next(rec for rec in spy.records if rec.event == "cv_parse_started")
    assert started.context["component"] == "parsing_service"
    assert started.context["cv_id"] == "cv-9"


def test_parsing_service_logs_retry_and_completion() -> None:
    spy = SpyLoggerAdapter()
    generator = SequenceLLMGenerator(
        [
            GenerationResult(
                raw_text="not json",
                completion_status=CompletionStatus.COMPLETED,
                input_tokens=100,
                output_tokens=10,
                generation_ms=12.5,
            ),
            GenerationResult(
                raw_text=_VALID_PROFILE_JSON,
                completion_status=CompletionStatus.COMPLETED,
                input_tokens=120,
                output_tokens=80,
                generation_ms=25.0,
            ),
        ]
    )
    service = CVParsingService(
        generator=generator,
        document_extractor=FakeDocumentExtractor(),
        prompt_builder=PromptBuilder("Extract CV", version="v3"),
        logger=spy.with_context(component="parsing_service"),
    )

    result = service.parse_text("Python backend developer", cv_id="cv-42", source_name="cv.pdf")
    assert result.metadata.attempt_count == 2

    retry_logs = [r for r in spy.records if r.event == "llm_output_retry_triggered"]
    assert len(retry_logs) == 1
    assert retry_logs[0].level is LogLevel.WARNING
    assert retry_logs[0].context["cv_id"] == "cv-42"
    assert retry_logs[0].context["source_name"] == "cv.pdf"
    assert retry_logs[0].context["can_retry"] is True

    completed = next(r for r in spy.records if r.event == "cv_parse_completed")
    assert completed.context["attempt_count"] == 2
    assert completed.context["first_attempt_status"] == "invalid_json"


def test_parsing_service_logs_batch_phases(tmp_path: Path) -> None:
    f1 = tmp_path / "a.pdf"
    f2 = tmp_path / "b.pdf"
    f1.write_bytes(b"%PDF-1.4")
    f2.write_bytes(b"%PDF-1.4")

    spy = SpyLoggerAdapter()
    generator = SequenceLLMGenerator(
        [
            GenerationResult(raw_text=_VALID_PROFILE_JSON, completion_status=CompletionStatus.COMPLETED),
            GenerationResult(raw_text=_VALID_PROFILE_JSON, completion_status=CompletionStatus.COMPLETED),
        ]
    )
    service = CVParsingService(
        generator=generator,
        document_extractor=FakeDocumentExtractor(),
        prompt_builder=PromptBuilder("Extract CV", version="v3"),
        logger=spy,
    )

    results = service.parse_batch([f1, f2], k=2)
    assert len(results) == 2

    events = [r.event for r in spy.records]
    assert events == [
        "batch_parse_started",
        "batch_phase1_completed",
        "batch_phase2_completed",
        "batch_parse_completed",
    ]
