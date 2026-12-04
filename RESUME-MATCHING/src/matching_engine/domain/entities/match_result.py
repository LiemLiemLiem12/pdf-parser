"""Match result, indexing result, and explainable score breakdown entities."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class IndexResult:
    """Result returned after indexing a CV into the repository."""

    cv_id: str
    status: str = "indexed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "cv_id": self.cv_id,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class ScoreBreakdown:
    """Detailed component scores for Explainable AI."""

    skills_score: float
    experience_score: float
    role_score: float
    constraint_penalty: float
    rerank_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "skills_score": round(self.skills_score, 4),
            "experience_score": round(self.experience_score, 4),
            "role_score": round(self.role_score, 4),
            "constraint_penalty": round(self.constraint_penalty, 4),
        }
        if self.rerank_score is not None:
            payload["rerank_score"] = round(self.rerank_score, 4)
        return payload


@dataclass(frozen=True, slots=True)
class MatchExplanation:
    """Human-readable explanation of matched/missing skills and hard constraints."""

    matched_must_have_skills: tuple[str, ...]
    missing_must_have_skills: tuple[str, ...]
    matched_nice_to_have_skills: tuple[str, ...]
    constraint_notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched_must_have_skills": list(self.matched_must_have_skills),
            "missing_must_have_skills": list(self.missing_must_have_skills),
            "matched_nice_to_have_skills": list(self.matched_nice_to_have_skills),
            "constraint_notes": list(self.constraint_notes),
        }


@dataclass(frozen=True, slots=True)
class MatchResult:
    """Final ranked match result returned by Inbound MatchingService."""

    jd_id: str
    cv_id: str
    rank: int
    total_score: float
    score_breakdown: ScoreBreakdown
    explanation: MatchExplanation

    def to_dict(self) -> dict[str, Any]:
        return {
            "jd_id": self.jd_id,
            "cv_id": self.cv_id,
            "rank": self.rank,
            "total_score": round(self.total_score, 4),
            "score_breakdown": self.score_breakdown.to_dict(),
            "explanation": self.explanation.to_dict(),
        }
