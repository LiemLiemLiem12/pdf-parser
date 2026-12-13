"""Bridge entity matching the input contract of matching_engine.JobDescription."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class JobDescriptionPayload:
    """Structured JD payload formatted for matching_engine.JobDescription.from_dict()."""

    jd_id: str
    role_title: str
    must_have_skills: tuple[str, ...] = ()
    nice_to_have_skills: tuple[str, ...] = ()
    min_experience_years: float = 0.0
    education_level: str | None = None
    experience_requirements: str = ""

    def __post_init__(self) -> None:
        if not self.jd_id.strip():
            raise ValueError("jd_id must not be empty.")
        if self.min_experience_years < 0:
            raise ValueError("min_experience_years must be non-negative.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "jd_id": self.jd_id,
            "role_title": self.role_title,
            "must_have_skills": list(self.must_have_skills),
            "nice_to_have_skills": list(self.nice_to_have_skills),
            "min_experience_years": self.min_experience_years,
            "education_level": self.education_level,
            "experience_requirements": self.experience_requirements,
        }
