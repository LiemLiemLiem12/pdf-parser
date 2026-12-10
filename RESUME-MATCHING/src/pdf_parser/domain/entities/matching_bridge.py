"""Bridge entity matching the input contract of matching_engine.CVProfile."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class CVProfilePayload:
    """Structured candidate profile formatted for matching_engine.CVProfile.from_dict()."""

    cv_id: str
    role_title: str
    skills: tuple[str, ...]
    experience_years: float = 0.0
    education_level: str | None = None
    experience_summary: str = ""

    def __post_init__(self) -> None:
        if not self.cv_id.strip():
            raise ValueError("cv_id must not be empty.")
        if self.experience_years < 0:
            raise ValueError("experience_years must be non-negative.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "cv_id": self.cv_id,
            "role_title": self.role_title,
            "skills": list(self.skills),
            "experience_years": self.experience_years,
            "education_level": self.education_level,
            "experience_summary": self.experience_summary,
        }
