"""Resume Matching HTTP endpoints (`/api/v1/matching`)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request

from ats_api.driving.dependencies import get_matching_use_case
from ats_api.driving.schemas import (
    ApiErrorResponse,
    ScopedCandidateExplainResponse,
    ScopedMatchResponse,
)
from ats_api.ports.inbound.scoped_matching_use_case import (
    IScopedMatchingUseCase,
    ScopedMatchOutcome,
)
from matching_engine.domain.entities.candidate import SearchWeights
from matching_engine.driving.api.schemas import MatchRequestDTO, MatchResultItemDTO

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
