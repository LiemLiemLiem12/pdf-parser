"""Pydantic HTTP DTOs for matching_engine Driving Adapter."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from jd_parser.driving.api.schemas import JobDescriptionDTO
from pdf_parser.driving.api.schemas import CVProfileDTO


class MultiVectorDTO(BaseModel):
    """Three-field semantic embedding vectors (skills, experience, role) of equal dimension."""

    skills: list[float] = Field(..., min_length=1)
    experience: list[float] = Field(..., min_length=1)
    role: list[float] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_equal_dimension(self) -> MultiVectorDTO:
        dim = len(self.skills)
        if len(self.experience) != dim or len(self.role) != dim:
            raise ValueError(
                "All three vectors (skills, experience, role) must share the same dimension: "
                f"got ({len(self.skills)}, {len(self.experience)}, {len(self.role)})."
            )
        return self


class StatelessMatchJDInputDTO(BaseModel):
    """JD structured payload + pre-computed vectors for stateless matching."""

    matching_jd: JobDescriptionDTO
    vectors: MultiVectorDTO


class StatelessMatchCandidateInputDTO(BaseModel):
    """Candidate structured profile + pre-computed vectors for stateless matching."""

    matching_profile: CVProfileDTO
    vectors: MultiVectorDTO


class StatelessMatchRequestDTO(BaseModel):
    """Request payload for stateless CV-JD matching using pre-computed vectors."""

    jd: StatelessMatchJDInputDTO
    candidates: list[StatelessMatchCandidateInputDTO] = Field(default_factory=list)
    top_k: int = Field(default=10, ge=1, le=500)
    coarse_top_n: int = Field(default=50, ge=1, le=2000)
    use_reranker: bool = False
    weights_override: SearchWeightsDTO | None = None
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    include_profile_summary: bool = True


class SearchWeightsDTO(BaseModel):
    """Dynamic HybridScorer weights override."""

    skills: float = Field(..., ge=0.0)
    experience: float = Field(..., ge=0.0)
    role: float = Field(..., ge=0.0)

    @model_validator(mode="after")
    def _validate_positive_sum(self) -> SearchWeightsDTO:
        if (self.skills + self.experience + self.role) <= 0.0:
            raise ValueError("Sum of weights (skills + experience + role) must be > 0.")
        return self


class ScoreBreakdownDTO(BaseModel):
    skills_score: float
    experience_score: float
    role_score: float
    constraint_penalty: float
    rerank_score: float | None = None


class MatchExplanationDTO(BaseModel):
    matched_must_have_skills: list[str] = Field(default_factory=list)
    missing_must_have_skills: list[str] = Field(default_factory=list)
    matched_nice_to_have_skills: list[str] = Field(default_factory=list)
    constraint_notes: list[str] = Field(default_factory=list)


class MatchResultItemDTO(BaseModel):
    jd_id: str
    cv_id: str
    rank: int
    total_score: float
    score_breakdown: ScoreBreakdownDTO
    explanation: MatchExplanationDTO
    profile_summary: CVProfileDTO | None = None


class MatchRequestDTO(BaseModel):
    """Request payload for scoped CV-JD matching."""

    internship_batch_id: str = Field(..., min_length=1, max_length=128)
    position_id: str = Field(..., min_length=1, max_length=128)
    top_k: int = Field(default=10, ge=1, le=500)
    coarse_top_n: int = Field(default=50, ge=1, le=2000)
    use_reranker: bool = False
    weights_override: SearchWeightsDTO | None = None
    candidate_cv_ids: list[str] | None = None
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    include_profile_summary: bool = True
    strict_non_empty: bool = False
