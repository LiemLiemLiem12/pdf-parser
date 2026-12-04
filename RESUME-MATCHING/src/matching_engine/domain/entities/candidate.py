"""Pure Python domain entities for candidate profiles and multi-vector embeddings."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class MultiVector:
    """Three-field semantic vectors (skills, experience, role) of equal dimension."""

    skills: tuple[float, ...]
    experience: tuple[float, ...]
    role: tuple[float, ...]

    def __post_init__(self) -> None:
        dim = len(self.skills)
        if dim == 0:
            raise ValueError("Vector dimension must be greater than 0.")
        if len(self.experience) != dim or len(self.role) != dim:
            raise ValueError(
                "All three vectors (skills, experience, role) must share the same dimension: "
                f"got ({len(self.skills)}, {len(self.experience)}, {len(self.role)})."
            )

    @property
    def dimension(self) -> int:
        return len(self.skills)

    @classmethod
    def from_sequences(
        cls,
        skills: Sequence[float],
        experience: Sequence[float],
        role: Sequence[float],
    ) -> "MultiVector":
        return cls(
            skills=tuple(float(x) for x in skills),
            experience=tuple(float(x) for x in experience),
            role=tuple(float(x) for x in role),
        )


@dataclass(frozen=True, slots=True)
class CVProfile:
    """Structured candidate profile normalized from CV Parsing output."""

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

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CVProfile":
        raw_skills = data.get("skills") or ()
        return cls(
            cv_id=str(data["cv_id"]),
            role_title=str(data.get("role_title", "")),
            skills=tuple(str(skill) for skill in raw_skills),
            experience_years=float(data.get("experience_years", 0.0)),
            education_level=(
                str(data["education_level"])
                if data.get("education_level") is not None
                else None
            ),
            experience_summary=str(data.get("experience_summary", "")),
        )


@dataclass(frozen=True, slots=True)
class CandidateRecord:
    """Complete candidate aggregate stored in the repository (profile + multi-vector)."""

    profile: CVProfile
    vectors: MultiVector


@dataclass(frozen=True, slots=True)
class SearchWeights:
    """Field weights (w1, w2, w3) used for multi-vector coarse retrieval."""

    skills: float = 0.45
    experience: float = 0.35
    role: float = 0.20

    def __post_init__(self) -> None:
        if self.skills < 0 or self.experience < 0 or self.role < 0:
            raise ValueError("Search weights must be non-negative.")
        if (self.skills + self.experience + self.role) <= 0:
            raise ValueError("At least one search weight must be strictly positive.")


@dataclass(frozen=True, slots=True)
class RetrievedCandidate:
    """Candidate returned from Stage-1 Coarse Retrieval via Outbound Repository."""

    profile: CVProfile
    vectors: MultiVector
    coarse_score: float
