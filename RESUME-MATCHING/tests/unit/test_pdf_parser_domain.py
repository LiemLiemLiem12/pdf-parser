"""Unit tests for pdf_parser domain layer (pure logic, CPU-only)."""

import json

import pytest

from pdf_parser.domain.entities.resume_profile import SCHEMA_VERSION, ResumeProfile
from pdf_parser.domain.exceptions import InvalidModelOutputError, ResumeSchemaValidationError
from pdf_parser.domain.mapping.cv_profile_mapper import CVProfileMapper, generate_cv_id
from pdf_parser.domain.processing.output_processor import OutputProcessor
from pdf_parser.domain.processing.profile_normalizer import ProfileNormalizer
from pdf_parser.domain.processing.prompt_builder import PromptBuilder
from pdf_parser.domain.processing.text_processor import TextProcessor
from pdf_parser.domain.validation.resume_validator import ResumeValidator
from pdf_parser.driven.llm.mock_llm_adapter import _VALID_PROFILE_V2
from pdf_parser.driven.storage.json_taxonomy_repository import JsonParserTaxonomyRepository


def test_text_processor_preserves_newlines_and_removes_unsafe_controls() -> None:
    processor = TextProcessor()
    raw = "  Python\x00Developer\r\nExperience\t3 years\x07  "
    assert processor.normalize(raw) == "PythonDeveloper\nExperience\t3 years"


def test_output_processor_handles_fences_and_rejects_duplicates() -> None:
    processor = OutputProcessor()
    fenced = '```json\n{"a": 1, "b": "ok"}\n```'
    assert processor.parse(fenced) == {"a": 1, "b": "ok"}

    with pytest.raises(InvalidModelOutputError) as exc_info:
        processor.parse('{"a": 1, "a": 2}')
    assert exc_info.value.code == "DUPLICATE_JSON_KEY"

    with pytest.raises(InvalidModelOutputError) as exc_info_nan:
        processor.parse('{"a": NaN}')
    assert exc_info_nan.value.code == "NON_STANDARD_JSON"


def test_prompt_builder_embeds_v2_schema_and_correction() -> None:
    builder = PromptBuilder("Extract in English.", version="v2")
    messages = builder.build("Nguyen Van A - Python")
    assert len(messages) == 2
    assert "matching_profile" in messages[0].content
    assert "RESUME_TEXT_BEGIN\nNguyen Van A - Python\nRESUME_TEXT_END" == messages[1].content

    corrected = builder.build_correction(messages, "{bad", "INVALID_JSON")
    assert len(corrected) == 4
    assert "INVALID_JSON" in corrected[3].content


def test_resume_validator_v2_accepts_int_experience_and_rejects_bad_education() -> None:
    validator = ResumeValidator()
    payload = json.loads(json.dumps(_VALID_PROFILE_V2))
    payload["matching_profile"]["experience_years"] = 3  # int must be accepted under strict=True
    result = validator.validate(payload)
    assert isinstance(result.profile, ResumeProfile)
    assert SCHEMA_VERSION == "2.0"

    bad_payload = json.loads(json.dumps(_VALID_PROFILE_V2))
    bad_payload["matching_profile"]["education_level"] = "Cử nhân"  # not in English enum
    with pytest.raises(ResumeSchemaValidationError):
        validator.validate(bad_payload)


def test_cv_profile_mapper_builds_matching_payload() -> None:
    profile = ResumeProfile.model_validate(_VALID_PROFILE_V2, strict=True)
    mapper = CVProfileMapper()
    payload = mapper.to_matching_payload(
        profile,
        source_name="nguyen_van_a.pdf",
        seed_text="sample text",
    )
    assert payload.cv_id.startswith("CV_nguyen_van_a_")
    assert payload.role_title == "Backend Developer"
    assert payload.skills == ("Python", "PostgreSQL", "Docker")
    assert payload.experience_years == 3.0
    assert payload.education_level == "Bachelor"
    assert "Backend Developer" in payload.experience_summary

    explicit = mapper.to_matching_payload(profile, cv_id="CV_CUSTOM_01")
    assert explicit.cv_id == "CV_CUSTOM_01"
    assert generate_cv_id(seed_text="abc") == generate_cv_id(seed_text="abc")


def test_profile_normalizer_skills_and_extensible_university_taxonomy(tmp_path) -> None:
    skill_file = tmp_path / "skills.json"
    skill_file.write_text(
        json.dumps(
            {
                "Communication": ["kỹ năng giao tiếp", "communication"],
                "Microsoft Excel": ["excel", "ms excel"],
                "Python": ["python"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    univ_file = tmp_path / "universities.json"
    univ_file.write_text(
        json.dumps(
            [
                {
                    "code": "UIT",
                    "name_en": "University of Information Technology - VNUHCM",
                    "name_vi": ["Trường Đại học Công nghệ Thông tin"],
                    "abbreviations": ["UIT"],
                    "region": "South",
                    "tier": 1,
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    repo = JsonParserTaxonomyRepository(
        skill_taxonomy_path=skill_file,
        university_taxonomy_path=univ_file,
    )
    normalizer = ProfileNormalizer(
        skill_taxonomy=repo.load_skill_taxonomy(),
        university_taxonomy=repo.load_university_taxonomy(),
    )

    payload = json.loads(json.dumps(_VALID_PROFILE_V2))
    payload["skills"] = ["Kỹ năng giao tiếp", "Thành thạo Excel", "Proficient in Python", "excel"]
    payload["matching_profile"]["skills"] = ["Kỹ năng giao tiếp, ms excel", "Python"]
    payload["education"][0]["institution"] = "Đại học Công nghệ Thông tin (UIT)"

    profile = ResumeProfile.model_validate(payload, strict=True)
    normalized = normalizer.normalize(profile)

    assert normalized.skills == ["Communication", "Microsoft Excel", "Python"]
    assert normalized.matching_profile.skills == ["Communication", "Microsoft Excel", "Python"]
    assert (
        normalized.education[0].institution
        == "University of Information Technology - VNUHCM"
    )


def test_resume_validator_flags_vietnamese_content_fields_but_ignores_proper_nouns() -> None:
    validator = ResumeValidator()
    payload = json.loads(json.dumps(_VALID_PROFILE_V2))
    payload["personal_info"]["full_name"] = "Nguyễn Văn An"
    payload["personal_info"]["location"] = "Thành phố Hồ Chí Minh"
    payload["work_experience"][0]["company"] = "Công ty TNHH Giải pháp Số"
    payload["skills"] = ["Python", "Phân tích dữ liệu"]
    payload["work_experience"][0]["job_title"] = "Kỹ sư Phần mềm"

    profile = ResumeProfile.model_validate(payload, strict=True)
    flagged = validator.find_non_english_fields(profile)

    assert "skills[1]" in flagged
    assert "work_experience[0].job_title" in flagged
    assert all("personal_info" not in item for item in flagged)
    assert all("company" not in item for item in flagged)
