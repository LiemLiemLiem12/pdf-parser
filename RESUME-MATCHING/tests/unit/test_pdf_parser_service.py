"""Unit tests for CVParsingService and driven adapters (CPU-only)."""

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from pdf_parser.domain.entities.parse_result import BatchFileError
from pdf_parser.domain.exceptions import (
    GenerationFailedError,
    InvalidDocumentError,
    InvalidInputError,
    ResumeSchemaValidationError,
)
from pdf_parser.driven.llm.mock_llm_adapter import (
    _VALID_PROFILE_V2,
    MockLLMAdapter,
    MockScenario,
)
from pdf_parser.driven.storage.file_prompt_repository import FilePromptRepository
from pdf_parser.driven.storage.json_taxonomy_repository import JsonParserTaxonomyRepository
from pdf_parser.ports.inbound.parsing_service import CVParsingService
from pdf_parser.ports.outbound.llm_generator_port import (
    ChatMessage,
    CompletionStatus,
    GenerationResult,
    ILLMGeneratorPort,
)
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


class _BatchAwareStubGenerator(ILLMGeneratorPort):
    """Records generate_batch calls and supports scripted attempt-1 / retry responses."""

    def __init__(self, fail_once_markers: set[str] | None = None) -> None:
        self._fail_once_markers = set(fail_once_markers or ())
        self.batch_calls: list[tuple[int, int]] = []

    def generate(self, messages: Sequence[ChatMessage]) -> GenerationResult:
        return self.generate_batch([messages], max_concurrency=1)[0]

    def generate_batch(
        self,
        batch_messages: Sequence[Sequence[ChatMessage]],
        *,
        max_concurrency: int = 1,
    ) -> list[GenerationResult]:
        self.batch_calls.append((len(batch_messages), max_concurrency))
        outputs: list[GenerationResult] = []
        for messages in batch_messages:
            if len(messages) == 2:
                user_text = messages[1].content
                matched = next((m for m in self._fail_once_markers if m in user_text), None)
                if matched is not None:
                    self._fail_once_markers.remove(matched)
                    outputs.append(
                        GenerationResult(
                            raw_text='{"personal_info":',
                            completion_status=CompletionStatus.COMPLETED,
                        )
                    )
                    continue
            outputs.append(
                GenerationResult(
                    raw_text=json.dumps(_VALID_PROFILE_V2),
                    completion_status=CompletionStatus.COMPLETED,
                )
            )
        return outputs


class _FilenameEchoExtractor(FakeDocumentExtractor):
    def extract(
        self,
        file_bytes: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
    ):
        result = super().extract(file_bytes, filename=filename, content_type=content_type)
        return type(result)(
            text=f"{result.text} [{filename}]",
            format=result.format,
            page_count=result.page_count,
            warnings=result.warnings,
        )


def test_parse_batch_parallel_preserves_order_and_batches_retries(tmp_path: Path) -> None:
    files = [tmp_path / f"cv_{idx}.pdf" for idx in range(5)]
    for path in files:
        path.write_bytes(b"%PDF-1.4 dummy")

    stub_gen = _BatchAwareStubGenerator(fail_once_markers={"cv_1.pdf", "cv_3.pdf"})
    service = CVParsingService(
        generator=stub_gen,
        document_extractor=_FilenameEchoExtractor(),
        prompt_repository=FilePromptRepository(),
        retry_cap=1,
    )

    seq_results = service.parse_batch(files, k=1)
    # Reset stub with same fail markers for parallel run
    stub_gen_par = _BatchAwareStubGenerator(fail_once_markers={"cv_1.pdf", "cv_3.pdf"})
    service_par = CVParsingService(
        generator=stub_gen_par,
        document_extractor=_FilenameEchoExtractor(),
        prompt_repository=FilePromptRepository(),
        retry_cap=1,
    )
    par_results = service_par.parse_batch(files, k=3)

    assert [r.matching_profile.cv_id for r in par_results] == [
        r.matching_profile.cv_id for r in seq_results
    ]
    assert [r.metadata.attempt_count for r in par_results] == [1, 2, 1, 2, 1]
    assert [r.metadata.first_attempt_status for r in par_results] == [
        "valid",
        "invalid_json",
        "valid",
        "invalid_json",
        "valid",
    ]
    assert stub_gen_par.batch_calls == [(5, 3), (2, 3)]


def test_parse_batch_error_policies_raise_and_skip(tmp_path: Path) -> None:
    ok_1 = tmp_path / "cv_ok_1.pdf"
    bad_missing = tmp_path / "cv_missing.pdf"
    ok_2 = tmp_path / "cv_ok_2.pdf"
    ok_1.write_bytes(b"%PDF-1.4 ok1")
    ok_2.write_bytes(b"%PDF-1.4 ok2")

    service = CVParsingService(
        generator=MockLLMAdapter(MockScenario.VALID),
        document_extractor=FakeDocumentExtractor(),
        prompt_repository=FilePromptRepository(),
    )

    with pytest.raises(InvalidDocumentError, match="Resume file not found"):
        service.parse_batch([ok_1, bad_missing, ok_2], k=3, on_error="raise")

    errors: list[BatchFileError] = []
    results = service.parse_batch(
        [ok_1, bad_missing, ok_2],
        k=3,
        on_error="skip",
        error_sink=errors,
    )
    assert len(results) == 2
    assert len(errors) == 1
    assert errors[0].file_path == bad_missing
    assert errors[0].error_code == "INVALID_DOCUMENT"


def test_parse_batch_rejects_non_positive_k(tmp_path: Path) -> None:
    service = CVParsingService(
        generator=MockLLMAdapter(MockScenario.VALID),
        document_extractor=FakeDocumentExtractor(),
        prompt_repository=FilePromptRepository(),
    )
    with pytest.raises(ValueError, match="k must be >= 1"):
        service.parse_batch([], k=0)


def test_parsing_service_normalizes_known_vi_skills_and_university_without_retry() -> None:
    vi_known_payload = json.loads(json.dumps(_VALID_PROFILE_V2))
    vi_known_payload["skills"] = ["Kỹ năng giao tiếp", "Tin học văn phòng"]
    vi_known_payload["matching_profile"]["skills"] = ["Làm việc nhóm", "Python"]
    vi_known_payload["education"][0]["institution"] = "Trường Đại học Công nghệ Thông tin"

    generator = SequenceLLMGenerator(
        [
            GenerationResult(
                raw_text=json.dumps(vi_known_payload, ensure_ascii=False),
                completion_status=CompletionStatus.COMPLETED,
            )
        ]
    )
    service = CVParsingService(
        generator=generator,
        document_extractor=FakeDocumentExtractor(),
        prompt_repository=FilePromptRepository(),
        taxonomy_repository=JsonParserTaxonomyRepository(),
        retry_cap=1,
    )
    result = service.parse_text("CV Tiếng Việt", cv_id="CV_TAX_01")
    assert result.metadata.attempt_count == 1
    assert result.metadata.first_attempt_status == "valid"
    assert result.metadata.warnings == []
    assert result.data.skills == ["Communication", "Microsoft Office"]
    assert result.matching_profile.skills == ("Teamwork", "Python")
    assert result.data.education[0].institution == "University of Information Technology - VNUHCM"


def test_parsing_service_retries_on_non_english_and_warns_if_still_present() -> None:
    vi_payload = json.loads(json.dumps(_VALID_PROFILE_V2))
    vi_payload["skills"] = ["Python", "Quản trị rủi ro đặc thù"]
    vi_payload["matching_profile"]["skills"] = ["Python", "Quản trị rủi ro đặc thù"]

    # Case 1: attempt 1 has Vietnamese -> retry succeeds with English
    gen_retry_ok = SequenceLLMGenerator(
        [
            GenerationResult(
                raw_text=json.dumps(vi_payload, ensure_ascii=False),
                completion_status=CompletionStatus.COMPLETED,
            ),
            GenerationResult(
                raw_text=json.dumps(_VALID_PROFILE_V2, ensure_ascii=False),
                completion_status=CompletionStatus.COMPLETED,
            ),
        ]
    )
    service_ok = CVParsingService(
        generator=gen_retry_ok,
        document_extractor=FakeDocumentExtractor(),
        prompt_repository=FilePromptRepository(),
        retry_cap=1,
    )
    res_ok = service_ok.parse_text("CV Tiếng Việt", cv_id="CV_RETRY_OK")
    assert res_ok.metadata.attempt_count == 2
    assert res_ok.metadata.first_attempt_status == "non_english"
    assert res_ok.metadata.warnings == []

    # Case 2: attempt 1 & attempt 2 still have Vietnamese -> succeeds with metadata warning
    gen_still_vi = SequenceLLMGenerator(
        [
            GenerationResult(
                raw_text=json.dumps(vi_payload, ensure_ascii=False),
                completion_status=CompletionStatus.COMPLETED,
            ),
            GenerationResult(
                raw_text=json.dumps(vi_payload, ensure_ascii=False),
                completion_status=CompletionStatus.COMPLETED,
            ),
        ]
    )
    service_warn = CVParsingService(
        generator=gen_still_vi,
        document_extractor=FakeDocumentExtractor(),
        prompt_repository=FilePromptRepository(),
        retry_cap=1,
    )
    res_warn = service_warn.parse_text("CV Tiếng Việt", cv_id="CV_WARN")
    assert res_warn.metadata.attempt_count == 2
    assert res_warn.metadata.first_attempt_status == "non_english"
    assert any("non_english_detected:" in w for w in res_warn.metadata.warnings)
