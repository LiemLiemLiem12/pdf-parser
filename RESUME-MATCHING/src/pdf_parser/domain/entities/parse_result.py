"""Parsing result contracts combining ResumeProfile, CVProfilePayload, and metadata."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pdf_parser.domain.entities.matching_bridge import CVProfilePayload
from pdf_parser.domain.entities.resume_profile import ResumeProfile, StrictSchema

FirstAttemptStatus = Literal[
    "valid",
    "invalid_json",
    "invalid_schema",
    "non_english",
    "generation_failed",
    "truncated",
]


class GenerationMetadata(StrictSchema):
    input_tokens: int | None
    output_tokens: int | None
    generation_ms: float | None
    peak_allocated_vram_bytes: int | None = None
    peak_reserved_vram_bytes: int | None = None
    completion_status: Literal["completed", "truncated", "failed"]


class ParseMetadata(StrictSchema):
    prompt_version: str
    schema_version: str
    warnings: list[str]
    attempt_count: int
    first_attempt_status: FirstAttemptStatus
    generation: GenerationMetadata


@dataclass(frozen=True, slots=True)
class ParseResult:
    """Complete output of CVParsingService: detailed profile, matching payload, and metadata."""

    data: ResumeProfile
    matching_profile: CVProfilePayload
    metadata: ParseMetadata

    def to_full_dict(self) -> dict[str, object]:
        return {
            "data": self.data.model_dump(mode="json"),
            "matching_profile": self.matching_profile.to_dict(),
            "metadata": self.metadata.model_dump(mode="json"),
        }


@dataclass(frozen=True, slots=True)
class BatchFileError:
    """Structured error record for a failed file during batch parsing."""

    file_path: Path
    error_code: str
    message: str
