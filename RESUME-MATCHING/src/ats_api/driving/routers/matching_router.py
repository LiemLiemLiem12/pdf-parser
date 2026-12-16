"""Resume Matching HTTP endpoints (`/api/v1/matching`)."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Query, Request

from ats_api.driving.dependencies import get_container, get_matching_use_case
from ats_api.driving.schemas import (
    ApiErrorResponse,
    ScopedCandidateExplainResponse,
    ScopedMatchResponse,
    StatelessMatchResponse,
)
from ats_api.ports.inbound.scoped_matching_use_case import (
    IScopedMatchingUseCase,
    ScopedMatchOutcome,
)
from matching_engine.domain.entities.candidate import CVProfile, MultiVector, SearchWeights
from matching_engine.domain.entities.job_description import JobDescription
from matching_engine.domain.scoring.hybrid_scorer import CandidateScoreDetail, cosine_similarity
from matching_engine.driving.api.schemas import (
    MatchExplanationDTO,
    MatchRequestDTO,
    MatchResultItemDTO,
    ScoreBreakdownDTO,
    StatelessMatchRequestDTO,
)
from pdf_parser.driving.api.schemas import CVProfileDTO

router = APIRouter(prefix="/api/v1/matching", tags=["matching"])

_MATCH_ERROR_RESPONSES = {
    400: {"model": ApiErrorResponse},
    404: {"model": ApiErrorResponse},
    409: {"model": ApiErrorResponse},
    422: {"model": ApiErrorResponse},
}


def _to_match_response(request: Request, outcome: ScopedMatchOutcome) -> ScopedMatchResponse:
    return ScopedMatchResponse(
        request_id=request.state.request_id,
        internship_batch_id=outcome.internship_batch_id,
        position_id=outcome.position_id,
        jd_id=outcome.jd_id,
        total_candidates_in_scope=outcome.total_candidates_in_scope,
        returned_count=outcome.returned_count,
        matched_at_utc=outcome.matched_at_utc,
        use_reranker=outcome.use_reranker,
        weights_used=outcome.weights_used,
        results=[MatchResultItemDTO(**item) for item in outcome.results],
    )


@router.post(
    "/stateless",
    response_model=StatelessMatchResponse,
    responses=_MATCH_ERROR_RESPONSES,
)
def match_stateless_candidates(
    request: Request,
    payload: StatelessMatchRequestDTO,
) -> StatelessMatchResponse:
    """Rank candidates against a JD using pre-computed MultiVectors without encoding or persisting."""
    container = get_container(request)
    matching_container = container.matching_container

    weights_override = (
        SearchWeights(
            skills=payload.weights_override.skills,
            experience=payload.weights_override.experience,
            role=payload.weights_override.role,
        )
        if payload.weights_override is not None
        else None
    )
    active_scorer = (
        matching_container.scorer.with_weights(weights_override)
        if weights_override is not None
        else matching_container.scorer
    )
    effective_weights = active_scorer.weights
    weights_dict = {
        "skills": float(effective_weights.skills),
        "experience": float(effective_weights.experience),
        "role": float(effective_weights.role),
    }

    norm_jd = matching_container.normalizer.normalize_jd(
        JobDescription.from_dict(payload.jd.matching_jd.model_dump(mode="json"))
    )
    jd_vectors = MultiVector.from_sequences(
        skills=payload.jd.vectors.skills,
        experience=payload.jd.vectors.experience,
        role=payload.jd.vectors.role,
    )

    total_candidates = len(payload.candidates)
    if total_candidates == 0:
        return StatelessMatchResponse(
            request_id=request.state.request_id,
            jd_id=norm_jd.jd_id,
            total_candidates=0,
            returned_count=0,
            matched_at_utc=datetime.now(UTC).isoformat(),
            use_reranker=payload.use_reranker,
            weights_used=weights_dict,
            results=[],
        )

    candidates_pool: list[tuple[CVProfileDTO, CVProfile, MultiVector]] = []
    for item in payload.candidates:
        raw_profile = item.matching_profile
        norm_cv = matching_container.normalizer.normalize_cv(
            CVProfile.from_dict(raw_profile.model_dump(mode="json"))
        )
        cv_vec = MultiVector.from_sequences(
            skills=item.vectors.skills,
            experience=item.vectors.experience,
            role=item.vectors.role,
        )
        candidates_pool.append((raw_profile, norm_cv, cv_vec))

    pool_limit = max(payload.coarse_top_n, payload.top_k)
    if len(candidates_pool) > pool_limit:
        candidates_pool.sort(
            key=lambda entry: -(
                effective_weights.skills * cosine_similarity(jd_vectors.skills, entry[2].skills)
                + effective_weights.experience
                * cosine_similarity(jd_vectors.experience, entry[2].experience)
                + effective_weights.role * cosine_similarity(jd_vectors.role, entry[2].role)
            )
        )
        candidates_pool = candidates_pool[:pool_limit]

    profile_by_cv_id = {norm_cv.cv_id: raw_profile for raw_profile, norm_cv, _ in candidates_pool}
    prelim_scored = [
        (
            norm_cv,
            cv_vec,
            active_scorer.score_candidate(
                jd=norm_jd,
                jd_vectors=jd_vectors,
                cv=norm_cv,
                cv_vectors=cv_vec,
            ),
        )
        for _, norm_cv, cv_vec in candidates_pool
    ]
    prelim_scored.sort(key=lambda entry: (-entry[2].total_score, entry[2].cv_id))

    final_details: list[CandidateScoreDetail]
    if payload.use_reranker:
        rerank_window = min(len(prelim_scored), max(payload.top_k * 2, 20))
        head = prelim_scored[:rerank_window]
        tail = prelim_scored[rerank_window:]
        rerank_scores = matching_container.reranker_port.rerank(
            jd=norm_jd,
            candidates=[norm_cv for norm_cv, _, _ in head],
        )
        rescored_head = [
            active_scorer.score_candidate(
                jd=norm_jd,
                jd_vectors=jd_vectors,
                cv=norm_cv,
                cv_vectors=cv_vec,
                rerank_score=r_score,
            )
            for (norm_cv, cv_vec, _), r_score in zip(head, rerank_scores, strict=True)
        ]
        final_details = rescored_head + [detail for _, _, detail in tail]
        final_details.sort(key=lambda detail: (-detail.total_score, detail.cv_id))
    else:
        final_details = [detail for _, _, detail in prelim_scored]

    if payload.min_score is not None:
        final_details = [d for d in final_details if d.total_score >= payload.min_score]

    results = [
        MatchResultItemDTO(
            jd_id=norm_jd.jd_id,
            cv_id=detail.cv_id,
            rank=rank_idx,
            total_score=detail.total_score,
            score_breakdown=ScoreBreakdownDTO(
                skills_score=detail.breakdown.skills_score,
                experience_score=detail.breakdown.experience_score,
                role_score=detail.breakdown.role_score,
                constraint_penalty=detail.breakdown.constraint_penalty,
                rerank_score=detail.breakdown.rerank_score,
            ),
            explanation=MatchExplanationDTO(
                matched_must_have_skills=list(detail.explanation.matched_must_have_skills),
                missing_must_have_skills=list(detail.explanation.missing_must_have_skills),
                matched_nice_to_have_skills=list(detail.explanation.matched_nice_to_have_skills),
                constraint_notes=list(detail.explanation.constraint_notes),
            ),
            profile_summary=(
                profile_by_cv_id.get(detail.cv_id) if payload.include_profile_summary else None
            ),
        )
        for rank_idx, detail in enumerate(final_details[: payload.top_k], start=1)
    ]

    return StatelessMatchResponse(
        request_id=request.state.request_id,
        jd_id=norm_jd.jd_id,
        total_candidates=total_candidates,
        returned_count=len(results),
        matched_at_utc=datetime.now(UTC).isoformat(),
        use_reranker=payload.use_reranker,
        weights_used=weights_dict,
        results=results,
    )


@router.post(
    "/match",
    response_model=ScopedMatchResponse,
    responses=_MATCH_ERROR_RESPONSES,
)
def match_scoped_candidates(
    request: Request,
    payload: MatchRequestDTO,
    use_case: IScopedMatchingUseCase = Depends(get_matching_use_case),
) -> ScopedMatchResponse:
    weights_override = (
        SearchWeights(
            skills=payload.weights_override.skills,
            experience=payload.weights_override.experience,
            role=payload.weights_override.role,
        )
        if payload.weights_override is not None
        else None
    )
    outcome = use_case.match_scope(
        internship_batch_id=payload.internship_batch_id,
        position_id=payload.position_id,
        top_k=payload.top_k,
        coarse_top_n=payload.coarse_top_n,
        use_reranker=payload.use_reranker,
        weights_override=weights_override,
        candidate_cv_ids=payload.candidate_cv_ids,
        min_score=payload.min_score,
        include_profile_summary=payload.include_profile_summary,
        strict_non_empty=payload.strict_non_empty,
    )
    return _to_match_response(request, outcome)


@router.get(
    "/{internship_batch_id}/{position_id}/latest",
    response_model=ScopedMatchResponse,
    responses=_MATCH_ERROR_RESPONSES,
)
def get_latest_scoped_match(
    request: Request,
    internship_batch_id: str,
    position_id: str,
    use_case: IScopedMatchingUseCase = Depends(get_matching_use_case),
) -> ScopedMatchResponse:
    outcome = use_case.get_latest_match(
        internship_batch_id=internship_batch_id,
        position_id=position_id,
    )
    return _to_match_response(request, outcome)


@router.get(
    "/{internship_batch_id}/{position_id}/candidates/{cv_id}",
    response_model=ScopedCandidateExplainResponse,
    responses=_MATCH_ERROR_RESPONSES,
)
def explain_candidate_match(
    request: Request,
    internship_batch_id: str,
    position_id: str,
    cv_id: str,
    use_reranker: bool = Query(default=False),
    include_profile_summary: bool = Query(default=True),
    use_case: IScopedMatchingUseCase = Depends(get_matching_use_case),
) -> ScopedCandidateExplainResponse:
    item = use_case.explain_candidate_match(
        internship_batch_id=internship_batch_id,
        position_id=position_id,
        cv_id=cv_id,
        use_reranker=use_reranker,
        include_profile_summary=include_profile_summary,
    )
    return ScopedCandidateExplainResponse(
        request_id=request.state.request_id,
        internship_batch_id=internship_batch_id,
        position_id=position_id,
        result=MatchResultItemDTO(**item),
    )
