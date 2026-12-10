"""Canonical Resume Profile schema, version 2.0 (English output + MatchingProfile)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "2.0"

EducationLevel = Literal["High School", "Associate", "Bachelor", "Master", "PhD"]


class StrictSchema(BaseModel):
    """Base contract: no coercion and no undeclared fields."""

    model_config = ConfigDict(extra="forbid", strict=True)


class PersonalInfo(StrictSchema):
    full_name: str | None
    email: str | None
    phone: str | None
    location: str | None


class WorkExperience(StrictSchema):
    company: str | None
    job_title: str | None
    start_date: str | None
    end_date: str | None
    description: list[str]


class Education(StrictSchema):
    institution: str | None
    degree: str | None
    major: str | None
    graduation_year: str | None


class MatchingProfile(StrictSchema):
    """Normalized English summary fields ready for matching_engine."""

    role_title: str
    skills: list[str]
    experience_years: int | float = Field(ge=0.0)
    education_level: EducationLevel | None
    experience_summary: str


class ResumeProfile(StrictSchema):
    personal_info: PersonalInfo
    summary: str | None
    work_experience: list[WorkExperience]
    education: list[Education]
    skills: list[str]
    certifications: list[str]
    languages: list[str]
    matching_profile: MatchingProfile


def resume_json_schema() -> dict[str, object]:
    """Generate the JSON Schema from the canonical ResumeProfile v2.0 model."""

    return ResumeProfile.model_json_schema()
