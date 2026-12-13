"""Pydantic HTTP DTOs for pdf_parser Driving Adapter."""

from __future__ import annotations

from pydantic import BaseModel, Field


class CVProfileDTO(BaseModel):
    """Canonical CVProfile payload stored in FAISS and returned to clients."""

    cv_id: str
    role_title: str
    skills: list[str] = Field(default_factory=list)
    experience_years: float = 0.0
    education_level: str | None = None
    experience_summary: str = ""


class CVGenerationMetadataDTO(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    generation_ms: float | None = None
    completion_status: str = "completed"


class CVMetadataDTO(BaseModel):
    prompt_version: str
    schema_version: str
    warnings: list[str] = Field(default_factory=list)
    attempt_count: int = 1
    first_attempt_status: str = "valid"
    generation: CVGenerationMetadataDTO


class CVBatchFailedItemDTO(BaseModel):
    filename: str
    cv_id: str | None = None
    error_code: str
    message: str
