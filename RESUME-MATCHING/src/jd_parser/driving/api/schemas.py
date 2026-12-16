"""Pydantic HTTP DTOs for jd_parser Driving Adapter."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class JobDescriptionDTO(BaseModel):
    """Canonical JobDescription payload consumed by matching_engine."""

    jd_id: str
    role_title: str
    must_have_skills: list[str] = Field(default_factory=list)
    nice_to_have_skills: list[str] = Field(default_factory=list)
    min_experience_years: float = 0.0
    education_level: str | None = None
    experience_requirements: str = ""


class JDGenerationMetadataDTO(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    generation_ms: float | None = None
    completion_status: str = "completed"


class JDMetadataDTO(BaseModel):
    prompt_version: str
    schema_version: str
    warnings: list[str] = Field(default_factory=list)
    attempt_count: int = 1
    first_attempt_status: str = "valid"
    generation: JDGenerationMetadataDTO


class JDExtractRequest(BaseModel):
    """JSON body request for stateless JD extraction (no workspace persistence)."""

    content: str = Field(..., min_length=1)
    content_format: Literal["auto", "md", "html"] = "auto"
    jd_id: str | None = None
    include_vectors: bool = True


class JDParseContentRequest(BaseModel):
    """JSON body request for parsing JD content into a scoped workspace."""

    internship_batch_id: str = Field(..., min_length=1, max_length=128)
    position_id: str = Field(..., min_length=1, max_length=128)
    content: str = Field(..., min_length=1)
    content_format: Literal["auto", "md", "html"] = "auto"
    jd_id: str | None = None


class JDUpdateRequest(BaseModel):
    """Human-in-the-loop manual JD update payload (skips LLM re-extraction)."""

    jd_id: str | None = None
    role_title: str = Field(..., min_length=1)
    must_have_skills: list[str] = Field(default_factory=list)
    nice_to_have_skills: list[str] = Field(default_factory=list)
    min_experience_years: float = Field(default=0.0, ge=0.0)
    education_level: str | None = None
    experience_requirements: str = ""
    extra_profile_fields: dict[str, Any] | None = None
