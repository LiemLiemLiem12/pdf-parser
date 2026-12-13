"""Canonical Job Description Profile schema, version 1.0 (English output + MatchingJDProfile)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "1.0"

EducationLevel = Literal["High School", "Associate", "Bachelor", "Master", "PhD"]


class StrictSchema(BaseModel):
    """Base contract: no coercion and no undeclared fields."""

    model_config = ConfigDict(extra="forbid", strict=True)


class MatchingJDProfile(StrictSchema):
    """Normalized English fields ready for matching_engine.JobDescription."""

    role_title: str
    must_have_skills: list[str]
    nice_to_have_skills: list[str]
    min_experience_years: int | float = Field(ge=0.0)
    education_level: EducationLevel | None
    experience_requirements: str


class JDProfile(StrictSchema):
    """Full structured Job Description extracted from Markdown/HTML."""

    role_title: str
    company_name: str | None
    location: str | None
    employment_type: str | None
    summary: str | None
    responsibilities: list[str]
    must_have_skills: list[str]
    nice_to_have_skills: list[str]
    min_experience_years: int | float = Field(ge=0.0)
    education_level: EducationLevel | None
    benefits: list[str]
    matching_jd: MatchingJDProfile


def jd_json_schema() -> dict[str, object]:
    """Generate the JSON Schema from the canonical JDProfile v1.0 model."""

    return JDProfile.model_json_schema()
