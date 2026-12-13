"""Extraction result contracts combining JDProfile, JobDescriptionPayload, and metadata."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from jd_parser.domain.entities.jd_profile import JDProfile, StrictSchema
from jd_parser.domain.entities.matching_bridge import JobDescriptionPayload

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


class ExtractMetadata(StrictSchema):
    prompt_version: str
    schema_version: str
    warnings: list[str]
    attempt_count: int
    first_attempt_status: FirstAttemptStatus
    generation: GenerationMetadata


@dataclass(frozen=True, slots=True)
class JDExtractResult:
    """Complete output of JDExtractionService: detailed profile, matching payload, and metadata."""

    data: JDProfile
    matching_jd: JobDescriptionPayload
    metadata: ExtractMetadata

    def to_full_dict(self) -> dict[str, object]:
        return {
            "data": self.data.model_dump(mode="json"),
            "matching_jd": self.matching_jd.to_dict(),
            "metadata": self.metadata.model_dump(mode="json"),
        }


@dataclass(frozen=True, slots=True)
class BatchFileError:
    """Structured error record for a failed file during batch JD extraction."""

    file_path: Path
    error_code: str
    message: str
