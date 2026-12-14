"""Unit tests for JDExtractionService."""

import json
from pathlib import Path

import pytest

from jd_parser.domain.exceptions import InvalidModelOutputError
from jd_parser.domain.processing.prompt_builder import PromptBuilder
from jd_parser.driven.llm.mock_llm_adapter import _VALID_JD_PROFILE_V1
from jd_parser.ports.inbound.extraction_service import JDExtractionService
from jd_parser.ports.outbound.llm_generator_port import CompletionStatus, GenerationResult
from tests.fakes.fake_jd_adapters import FakeJDDocumentExtractor, SequenceJDLLMGenerator


def _make_service(results: list[GenerationResult], *, retry_cap: int = 1) -> JDExtractionService:
    return JDExtractionService(
        generator=SequenceJDLLMGenerator(results),
        document_extractor=FakeJDDocumentExtractor(),
        prompt_builder=PromptBuilder("Extract JD into JSON.", version="v1"),
        retry_cap=retry_cap,
    )


def test_extract_content_retries_once_on_invalid_json_then_succeeds() -> None:
    valid_json = json.dumps(_VALID_JD_PROFILE_V1)
    service = _make_service(
        [
            GenerationResult(raw_text="{bad json", completion_status=CompletionStatus.COMPLETED),
            GenerationResult(raw_text=valid_json, completion_status=CompletionStatus.COMPLETED),
        ],
        retry_cap=1,
    )
    result = service.extract_content("# Backend Engineer\n- Python", jd_id="JD_RETRY_1")

    assert result.matching_jd.jd_id == "JD_RETRY_1"
    assert result.metadata.attempt_count == 2
    assert result.metadata.first_attempt_status == "invalid_json"


def test_extract_content_raises_when_retry_exhausted() -> None:
    service = _make_service(
        [
            GenerationResult(raw_text="{bad", completion_status=CompletionStatus.COMPLETED),
            GenerationResult(raw_text="{still bad", completion_status=CompletionStatus.COMPLETED),
        ],
        retry_cap=1,
    )
    with pytest.raises(InvalidModelOutputError):
        service.extract_content("# Backend Engineer\n- Python")


def test_extract_batch_parallel_with_skip_errors(tmp_path: Path) -> None:
    good_file = tmp_path / "good.md"
    good_file.write_text("# Engineer\n- Python", encoding="utf-8")
    missing_file = tmp_path / "missing.md"

    valid_json = json.dumps(_VALID_JD_PROFILE_V1)
    service = _make_service(
        [GenerationResult(raw_text=valid_json, completion_status=CompletionStatus.COMPLETED)]
    )
    errors = []
    results = service.extract_batch(
        [good_file, missing_file],
        k=2,
        on_error="skip",
        error_sink=errors,
    )
    assert len(results) == 1
    assert len(errors) == 1
    assert errors[0].file_path == missing_file


def test_extract_content_includes_schema_errors_in_retry_prompt() -> None:
    bad_schema = dict(_VALID_JD_PROFILE_V1)
    bad_schema["extra_salary"] = "Negotiation"
    valid_json = json.dumps(_VALID_JD_PROFILE_V1)

    generator = SequenceJDLLMGenerator(
        [
            GenerationResult(
                raw_text=json.dumps(bad_schema),
                completion_status=CompletionStatus.COMPLETED,
            ),
            GenerationResult(
                raw_text=valid_json,
                completion_status=CompletionStatus.COMPLETED,
            ),
        ]
    )
    service = JDExtractionService(
        generator=generator,
        document_extractor=FakeJDDocumentExtractor(),
        prompt_builder=PromptBuilder("Extract JD into JSON.", version="v1"),
        retry_cap=1,
    )
    result = service.extract_content("# Backend Engineer\n- Python", jd_id="JD_RETRY_SCHEMA")

    assert result.metadata.attempt_count == 2
    assert result.metadata.first_attempt_status == "invalid_schema"
    retry_prompt = generator.calls[1][-1].content
    assert "extra_salary" in retry_prompt
