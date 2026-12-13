"""Scope Administration HTTP endpoints (`/api/v1/scopes`)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from ats_api.driving.dependencies import get_workspace_use_case
from ats_api.driving.schemas import (
    ApiErrorResponse,
    BatchListResponse,
    ScopeDeleteResponse,
    ScopeDetailResponse,
    ScopeInfoDTO,
    ScopeListResponse,
)
from ats_api.ports.inbound.scoped_workspace_use_case import IScopedWorkspaceUseCase
from ats_api.ports.outbound.scope_workspace_port import ScopeInfo

router = APIRouter(prefix="/api/v1/scopes", tags=["scopes"])

_SCOPE_ERROR_RESPONSES = {
    400: {"model": ApiErrorResponse},
    404: {"model": ApiErrorResponse},
}


def _to_info_dto(info: ScopeInfo) -> ScopeInfoDTO:
    return ScopeInfoDTO(
        internship_batch_id=info.internship_batch_id,
        position_id=info.position_id,
        has_jd=info.has_jd,
        jd_id=info.jd_id,
        jd_role_title=info.jd_role_title,
        jd_updated_at_utc=info.jd_updated_at_utc,
        indexed_cv_count=info.indexed_cv_count,
        has_latest_match=info.has_latest_match,
        last_matched_at_utc=info.last_matched_at_utc,
    )


@router.get("", response_model=BatchListResponse)
def list_batches(
    request: Request,
    use_case: IScopedWorkspaceUseCase = Depends(get_workspace_use_case),
) -> BatchListResponse:
    return BatchListResponse(
        request_id=request.state.request_id,
        batches=use_case.list_batches(),
    )


@router.get(
    "/{internship_batch_id}",
    response_model=ScopeListResponse,
    responses=_SCOPE_ERROR_RESPONSES,
)
def list_positions_in_batch(
    request: Request,
    internship_batch_id: str,
    use_case: IScopedWorkspaceUseCase = Depends(get_workspace_use_case),
) -> ScopeListResponse:
    infos = use_case.list_positions(internship_batch_id)
    return ScopeListResponse(
        request_id=request.state.request_id,
        internship_batch_id=internship_batch_id,
        positions=[_to_info_dto(info) for info in infos],
    )


@router.get(
    "/{internship_batch_id}/{position_id}",
    response_model=ScopeDetailResponse,
    responses=_SCOPE_ERROR_RESPONSES,
)
def get_scope_detail(
    request: Request,
    internship_batch_id: str,
    position_id: str,
    use_case: IScopedWorkspaceUseCase = Depends(get_workspace_use_case),
) -> ScopeDetailResponse:
    info = use_case.get_scope(internship_batch_id, position_id)
    return ScopeDetailResponse(
        request_id=request.state.request_id,
        scope=_to_info_dto(info),
    )


@router.delete(
    "/{internship_batch_id}/{position_id}",
    response_model=ScopeDeleteResponse,
    responses=_SCOPE_ERROR_RESPONSES,
)
def delete_scope(
    request: Request,
    internship_batch_id: str,
    position_id: str,
    use_case: IScopedWorkspaceUseCase = Depends(get_workspace_use_case),
) -> ScopeDeleteResponse:
    deleted = use_case.delete_scope(internship_batch_id, position_id)
    return ScopeDeleteResponse(
        request_id=request.state.request_id,
        internship_batch_id=internship_batch_id,
        position_id=position_id,
        deleted=deleted,
    )
