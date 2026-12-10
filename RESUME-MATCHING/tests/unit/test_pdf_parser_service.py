"""Unit tests for CVParsingService and driven adapters (CPU-only)."""

import json

import pytest

from pdf_parser.domain.exceptions import (
    GenerationFailedError,
    InvalidInputError,
    ResumeSchemaValidationError,
)
from pdf_parser.driven.llm.mock_llm_adapter import (
    _VALID_PROFILE_V2,
    MockLLMAdapter,
    MockScenario,
)
from pdf_parser.driven.storage.file_prompt_repository import FilePromptRepository
from pdf_parser.ports.inbound.parsing_service import CVParsingService
from pdf_parser.ports.outbound.llm_generator_port import CompletionStatus, GenerationResult
from tests.fakes.fake_parser_adapters import FakeDocumentExtractor, SequenceLLMGenerator


def test_parsing_service_happy_path_with_mock_adapter() -> None:
    service = CVParsingService(
        generator=MockLLMAdapter(MockScenario.VALID),
        document_extractor=FakeDocumentExtractor(),
        prompt_repository=FilePromptRepository(),
    )
    result = service.parse_text("Kinh nghiệm: 3 năm Python Backend", cv_id="CV_001")
    assert result.metadata.attempt_count == 1
    assert result.metadata.first_attempt_status == "valid"
    assert result.metadata.schema_version == "2.0"
    assert result.matching_profile.cv_id == "CV_001"
    assert result.matching_profile.education_level == "Bachelor"


def test_parsing_service_retries_once_and_succeeds() -> None:
    generator = SequenceLLMGenerator(
        [
            GenerationResult(
                raw_text='{"personal_info":',
                completion_status=CompletionStatus.COMPLETED,
            ),
            GenerationResult(
                raw_text=json.dumps(_VALID_PROFILE_V2),
                completion_status=CompletionStatus.COMPLETED,
            ),
        ]
    )
    service = CVParsingService(
        generator=generator,
        document_extractor=FakeDocumentExtractor(),
        prompt_repository=FilePromptRepository(),
        retry_cap=1,
    )
    result = service.parse_bytes(b"%PDF-1.4...", filename="candidate.pdf")
    assert result.metadata.attempt_count == 2
    assert result.metadata.first_attempt_status == "invalid_json"
    assert result.matching_profile.cv_id.startswith("CV_candidate_")


def test_parsing_service_fails_after_retry_exhausted() -> None:
    generator = SequenceLLMGenerator(
        [
            GenerationResult(
                raw_text='{"personal_info": {}}',
                completion_status=CompletionStatus.COMPLETED,
            ),
            GenerationResult(
                raw_text='{"personal_info": {}}',
                completion_status=CompletionStatus.COMPLETED,
            ),
        ]
    )
    service = CVParsingService(
        generator=generator,
        document_extractor=FakeDocumentExtractor(),
        prompt_repository=FilePromptRepository(),
        retry_cap=1,
    )
    with pytest.raises(ResumeSchemaValidationError) as exc_info:
        service.parse_text("Sample resume")
    assert exc_info.value.context["attempt_count"] == 2
    assert exc_info.value.context["first_attempt_status"] == "invalid_schema"


def test_parsing_service_rejects_empty_text_and_handles_truncation() -> None:
    service = CVParsingService(
        generator=MockLLMAdapter(MockScenario.TRUNCATED),
        document_extractor=FakeDocumentExtractor(),
        prompt_repository=FilePromptRepository(),
    )
    with pytest.raises(InvalidInputError):
        service.parse_text("   \n\t  ")

    with pytest.raises(GenerationFailedError) as exc_info:
        service.parse_text("Valid resume text")
    assert exc_info.value.code == "GENERATION_TRUNCATED"
