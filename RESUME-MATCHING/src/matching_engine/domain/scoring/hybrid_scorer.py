"""Hybrid Multi-Field Scorer in Pure Python."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from matching_engine.domain.entities.candidate import CVProfile, MultiVector, SearchWeights
from matching_engine.domain.entities.job_description import JobDescription
from matching_engine.domain.entities.match_result import MatchExplanation, ScoreBreakdown
from matching_engine.domain.scoring.constraint_evaluator import ConstraintEvaluator


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute Cosine similarity clamped to [0.0, 1.0] for semantic scoring."""
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Vector dimension mismatch in cosine_similarity: {len(vec_a)} vs {len(vec_b)}."
        )
    norm_a = math.sqrt(sum(x * x for x in vec_a))
    norm_b = math.sqrt(sum(x * x for x in vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    raw = sum(a * b for a, b in zip(vec_a, vec_b, strict=True)) / (norm_a * norm_b)
    return max(0.0, min(1.0, raw))


@dataclass(frozen=True, slots=True)
class CandidateScoreDetail:
    """Intermediate scoring result for one candidate prior to final rank assignment."""

    cv_id: str
    total_score: float
    breakdown: ScoreBreakdown
    explanation: MatchExplanation


class HybridScorer:
    """Implements Baseline Hybrid Multi-Field Scoring + Explainable AI breakdown.

    Formula:
        Total = (w1 * S_skills + w2 * S_experience + w3 * S_role) * P_constraints
    """

    def __init__(
        self,
        weights: SearchWeights = SearchWeights(),
        constraint_evaluator: ConstraintEvaluator | None = None,
        skill_exact_weight: float = 0.50,
        nice_to_have_share: float = 0.15,
        rerank_blend_weight: float = 0.35,
    ) -> None:
        if not (0.0 <= skill_exact_weight <= 1.0):
            raise ValueError("skill_exact_weight must be in [0, 1].")
        if not (0.0 <= nice_to_have_share <= 0.5):
            raise ValueError("nice_to_have_share must be in [0, 0.5].")
        if not (0.0 <= rerank_blend_weight <= 1.0):
            raise ValueError("rerank_blend_weight must be in [0, 1].")

        total_w = weights.skills + weights.experience + weights.role
        self._weights = SearchWeights(
            skills=weights.skills / total_w,
            experience=weights.experience / total_w,
            role=weights.role / total_w,
        )
        self._constraint_evaluator = constraint_evaluator or ConstraintEvaluator()
        self._skill_exact_weight = skill_exact_weight
        self._nice_share = nice_to_have_share
        self._rerank_blend_weight = rerank_blend_weight

    @property
    def weights(self) -> SearchWeights:
        return self._weights

    def with_weights(self, weights: SearchWeights) -> "HybridScorer":
        """Return a new HybridScorer using custom SearchWeights while keeping other settings."""
        return HybridScorer(
            weights=weights,
            constraint_evaluator=self._constraint_evaluator,
            skill_exact_weight=self._skill_exact_weight,
            nice_to_have_share=self._nice_share,
            rerank_blend_weight=self._rerank_blend_weight,
        )

    def score_candidate(
        self,
        jd: JobDescription,
        jd_vectors: MultiVector,
        cv: CVProfile,
        cv_vectors: MultiVector,
        rerank_score: float | None = None,
    ) -> CandidateScoreDetail:
        cv_skill_keys = {skill.casefold() for skill in cv.skills}

        matched_must = tuple(
            s for s in jd.must_have_skills if s.casefold() in cv_skill_keys
        )
        missing_must = tuple(
            s for s in jd.must_have_skills if s.casefold() not in cv_skill_keys
        )
        matched_nice = tuple(
            s for s in jd.nice_to_have_skills if s.casefold() in cv_skill_keys
        )

        exact_skill_score = self._compute_exact_skill_score(
            jd=jd,
            matched_must_count=len(matched_must),
            matched_nice_count=len(matched_nice),
        )
        semantic_skill_score = cosine_similarity(jd_vectors.skills, cv_vectors.skills)

        if jd.must_have_skills or jd.nice_to_have_skills:
            skills_score = (
                self._skill_exact_weight * exact_skill_score
                + (1.0 - self._skill_exact_weight) * semantic_skill_score
            )
        else:
            skills_score = semantic_skill_score

        experience_score = cosine_similarity(jd_vectors.experience, cv_vectors.experience)
        role_score = cosine_similarity(jd_vectors.role, cv_vectors.role)

        weighted_sum = (
            self._weights.skills * skills_score
            + self._weights.experience * experience_score
            + self._weights.role * role_score
        )
        if jd.must_have_skills:
            must_ratio = len(matched_must) / len(jd.must_have_skills)
            # Gate candidates lacking must-have skills so non-zero embedding baselines
            # on unrelated domains cannot outrank domain-relevant candidates.
            must_gate = 0.25 + 0.75 * must_ratio
            weighted_sum *= must_gate

        if rerank_score is not None:
            clamped_rerank = max(0.0, min(1.0, rerank_score))
            combined = (
                (1.0 - self._rerank_blend_weight) * weighted_sum
                + self._rerank_blend_weight * clamped_rerank
            )
        else:
            clamped_rerank = None
            combined = weighted_sum

        constraint_eval = self._constraint_evaluator.evaluate(cv=cv, jd=jd)
        total_score = max(0.0, min(1.0, combined * constraint_eval.penalty))

        return CandidateScoreDetail(
            cv_id=cv.cv_id,
            total_score=total_score,
            breakdown=ScoreBreakdown(
                skills_score=skills_score,
                experience_score=experience_score,
                role_score=role_score,
                constraint_penalty=constraint_eval.penalty,
                rerank_score=clamped_rerank,
            ),
            explanation=MatchExplanation(
                matched_must_have_skills=matched_must,
                missing_must_have_skills=missing_must,
                matched_nice_to_have_skills=matched_nice,
                constraint_notes=constraint_eval.notes,
            ),
        )

    def _compute_exact_skill_score(
        self,
        jd: JobDescription,
        matched_must_count: int,
        matched_nice_count: int,
    ) -> float:
        has_must = len(jd.must_have_skills) > 0
        has_nice = len(jd.nice_to_have_skills) > 0

        if has_must and has_nice:
            must_ratio = matched_must_count / len(jd.must_have_skills)
            nice_ratio = matched_nice_count / len(jd.nice_to_have_skills)
            return (1.0 - self._nice_share) * must_ratio + self._nice_share * nice_ratio
        if has_must:
            return matched_must_count / len(jd.must_have_skills)
        if has_nice:
            return matched_nice_count / len(jd.nice_to_have_skills)
        return 1.0
