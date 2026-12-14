"""Unit tests for jd_parser domain (validation, normalization, mapping, output processing)."""

import pytest

from jd_parser.domain.entities.jd_profile import JDProfile
from jd_parser.domain.exceptions import InvalidModelOutputError, JDSchemaValidationError
from jd_parser.domain.mapping.jd_mapper import JobDescriptionMapper
from jd_parser.domain.processing.jd_normalizer import JDNormalizer
from jd_parser.domain.processing.output_processor import OutputProcessor
from jd_parser.domain.validation.jd_validator import JDValidator
from matching_engine.domain.entities.job_description import JobDescription


def _sample_jd_payload() -> dict:
    return {
        "role_title": "Backend Engineer",
        "company_name": "Acme Corp",
        "location": "Ho Chi Minh City",
        "employment_type": "Full-time",
        "summary": "Build backend services.",
        "responsibilities": ["Develop REST APIs"],
        "must_have_skills": ["Thành thạo Python", "postgres", "Docker"],
        "nice_to_have_skills": ["Python", "Redis", "k8s"],
        "min_experience_years": 2.0,
        "education_level": "Bachelor",
        "benefits": ["Health insurance"],
        "matching_jd": {
            "role_title": "Backend Engineer",
            "must_have_skills": ["Thành thạo Python", "postgres", "Docker"],
            "nice_to_have_skills": ["Python", "Redis", "k8s"],
            "min_experience_years": 2.0,
            "education_level": "Bachelor",
            "experience_requirements": "Build REST APIs with Python, PostgreSQL, and Docker.",
        },
    }


def test_jd_normalizer_canonicalizes_and_dedups_across_must_and_nice() -> None:
    profile = JDProfile.model_validate(_sample_jd_payload(), strict=True)
    normalizer = JDNormalizer(
        skill_taxonomy={
            "Python": ["Thành thạo Python", "python3"],
            "PostgreSQL": ["postgres", "psql"],
            "Kubernetes": ["k8s"],
        }
    )
    normalized = normalizer.normalize(profile)

    assert normalized.matching_jd.must_have_skills == ["Python", "PostgreSQL", "Docker"]
    # "Python" is already in must_have_skills, so it must be excluded from nice_to_have_skills
    assert normalized.matching_jd.nice_to_have_skills == ["Redis", "Kubernetes"]


def test_jd_mapper_produces_valid_matching_engine_job_description() -> None:
    profile = JDProfile.model_validate(_sample_jd_payload(), strict=True)
    mapper = JobDescriptionMapper()
    payload = mapper.to_matching_payload(
        profile,
        source_name="backend_jd.md",
        seed_text="sample jd",
    )

    assert payload.jd_id.startswith("JD_backend_jd_")
    jd = JobDescription.from_dict(payload.to_dict())
    assert jd.role_title == "Backend Engineer"
    assert jd.must_have_skills == ("Thành thạo Python", "postgres", "Docker")
    assert jd.nice_to_have_skills == ("Python", "Redis", "k8s")
    assert jd.min_experience_years == 2.0
    assert jd.education_level == "Bachelor"


def test_jd_validator_rejects_extra_fields_and_flags_vietnamese() -> None:
    validator = JDValidator()
    bad = _sample_jd_payload()
    bad["unexpected"] = 123
    with pytest.raises(JDSchemaValidationError) as exc_info:
        validator.validate(bad)
    assert exc_info.value.context["validation_error_count"] == 1
    assert any("unexpected" in msg for msg in exc_info.value.context["validation_errors"])

    vi_payload = _sample_jd_payload()
    vi_payload["matching_jd"]["experience_requirements"] = "Phát triển hệ thống backend."
    validated = validator.validate(vi_payload)
    non_en = validator.find_non_english_fields(validated.profile)
    assert "matching_jd.experience_requirements" in non_en


def test_jd_validator_coerces_harmless_llm_quirks() -> None:
    validator = JDValidator()
    quirky = _sample_jd_payload()
    quirky["min_experience_years"] = "5+"
    quirky["education_level"] = "Not specified"
    quirky["benefits"] = None
    quirky.pop("summary")
    quirky["matching_jd"]["min_experience_years"] = None
    quirky["matching_jd"]["education_level"] = "Bachelor's degree"
    quirky["matching_jd"]["nice_to_have_skills"] = None
    quirky["matching_jd"]["role_title"] = ""

    validated = validator.validate(quirky)
    assert validated.profile.min_experience_years == 5.0
    assert validated.profile.education_level is None
    assert validated.profile.benefits == []
    assert validated.profile.summary is None
    assert validated.profile.matching_jd.min_experience_years == 5.0
    assert validated.profile.matching_jd.education_level == "Bachelor"
    assert validated.profile.matching_jd.nice_to_have_skills == []
    assert validated.profile.matching_jd.role_title == "Backend Engineer"


def test_output_processor_strict_json_parsing() -> None:
    processor = OutputProcessor()
    parsed = processor.parse('```json\n{"a": 1}\n```')
    assert parsed == {"a": 1}

    with pytest.raises(InvalidModelOutputError):
        processor.parse('{"a": 1, "a": 2}')

    with pytest.raises(InvalidModelOutputError):
        processor.parse('{"a": NaN}')
