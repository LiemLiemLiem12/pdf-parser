"""Job Description domain entity."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from matching_engine.domain.exceptions import InvalidEntityError


@dataclass(frozen=True, slots=True)
class JobDescription:
    """Structured Job Description (JD) input for candidate matching."""

    jd_id: str
    role_title: str
    must_have_skills: tuple[str, ...] = ()
    nice_to_have_skills: tuple[str, ...] = ()
    min_experience_years: float = 0.0
    education_level: str | None = None
    experience_requirements: str = ""

    def __post_init__(self) -> None:
        if not self.jd_id.strip():
            raise InvalidEntityError("jd_id must not be empty.")
        if self.min_experience_years < 0:
            raise InvalidEntityError("min_experience_years must be non-negative.")

    @property
    def all_skills(self) -> tuple[str, ...]:
        seen: dict[str, str] = {}
        for skill in (*self.must_have_skills, *self.nice_to_have_skills):
            key = skill.casefold()
            if key and key not in seen:
                seen[key] = skill
        return tuple(seen.values())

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

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "JobDescription":
        if "jd_id" not in data:
            raise InvalidEntityError("Missing required field 'jd_id' in JD payload.")
        return cls(
            jd_id=str(data["jd_id"]),
            role_title=str(data.get("role_title", "")),
            must_have_skills=tuple(str(s) for s in (data.get("must_have_skills") or ())),
            nice_to_have_skills=tuple(
                str(s) for s in (data.get("nice_to_have_skills") or ())
            ),
            min_experience_years=float(data.get("min_experience_years", 0.0)),
            education_level=(
                str(data["education_level"])
                if data.get("education_level") is not None
                else None
            ),
            experience_requirements=str(data.get("experience_requirements", "")),
        )
