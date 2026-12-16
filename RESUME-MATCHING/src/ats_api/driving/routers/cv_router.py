"""CV Parser & FAISS Upsert HTTP endpoints (`/api/v1/cvs`)."""

from __future__ import annotations

import json
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from ats_api.application.cv_id_resolver import compute_sha256, resolve_upsert_cv_id
from ats_api.driving.dependencies import get_container, get_cv_use_case
from ats_api.driving.schemas import (
    ApiErrorResponse,
    ScopedCVBatchItemDTO,
    ScopedCVBatchResponse,
    ScopedCVDeleteResponse,
    ScopedCVDetailResponse,
    ScopedCVListResponse,
    ScopedCVResponse,
    ScopedCVSummaryDTO,
    StatelessCVExtractResponse,
)
from ats_api.exceptions import InvalidApiRequestError
from ats_api.ports.inbound.scoped_cv_use_case import (
    CVUploadInput,
    IScopedCVUseCase,
    ScopedCVOutcome,
)
from matching_engine.domain.entities.candidate import CVProfile
from matching_engine.driving.api.schemas import MultiVectorDTO
from pdf_parser.driving.api.schemas import CVBatchFailedItemDTO, CVProfileDTO

router = APIRouter(prefix="/api/v1/cvs", tags=["cvs"])

_CV_ERROR_RESPONSES = {
    400: {"model": ApiErrorResponse},
    404: {"model": ApiErrorResponse},
    413: {"model": ApiErrorResponse},
    415: {"model": ApiErrorResponse},
    422: {"model": ApiErrorResponse},
    502: {"model": ApiErrorResponse},
    503: {"model": ApiErrorResponse},
}


def _to_cv_response(request: Request, outcome: ScopedCVOutcome) -> ScopedCVResponse:
    return ScopedCVResponse(
        request_id=request.state.request_id,
        internship_batch_id=outcome.internship_batch_id,
        position_id=outcome.position_id,
        cv_id=outcome.cv_id,
        upsert_action=outcome.upsert_action,
        total_indexed_in_scope=outcome.total_indexed_in_scope,
        updated_at_utc=outcome.updated_at_utc,
        file_sha256=outcome.file_sha256,
        filename=outcome.filename,
        matching_profile=CVProfileDTO(**outcome.matching_profile),
        resume_profile=outcome.resume_profile,
        metadata=outcome.metadata,
    )


def _parse_cv_ids_json(
    raw_json: str | None,
    filenames: list[str],
) -> dict[int, str]:
    if raw_json is None or not raw_json.strip():
        return {}
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise InvalidApiRequestError(f"`cv_ids_json` is not valid JSON: {exc}") from exc

    if isinstance(parsed, list):
        if len(parsed) != len(filenames):
            raise InvalidApiRequestError(
                "`cv_ids_json` as an array must have the same length as `files`."
            )
        return {
            idx: str(val)
            for idx, val in enumerate(parsed)
            if val is not None and str(val).strip()
        }
    if isinstance(parsed, dict):
        return {
            idx: str(parsed[fname])
            for idx, fname in enumerate(filenames)
            if fname in parsed and parsed[fname] is not None and str(parsed[fname]).strip()
        }
    raise InvalidApiRequestError("`cv_ids_json` must be a JSON array or JSON object (filename -> cv_id).")


@router.post(
    "/extract",
    response_model=StatelessCVExtractResponse,
    responses=_CV_ERROR_RESPONSES,
)
def extract_cv_stateless(
    request: Request,
    file: UploadFile = File(...),
    cv_id: str | None = Form(default=None),
    include_vectors: bool = Form(default=True),
) -> StatelessCVExtractResponse:
    """Parse a CV file statelessly and return `matching_profile`, `resume_profile`, and vectors without persisting."""
    container = get_container(request)
    max_bytes = container.parser_container.settings.max_file_size_bytes
    file_bytes = file.file.read(max_bytes + 1)

    resolved_cv_id = resolve_upsert_cv_id(
        explicit_cv_id=cv_id,
        filename=file.filename,
        file_bytes=file_bytes,
    )
    file_sha256 = compute_sha256(file_bytes)
    parse_result = container.parser_container.parsing_service.parse_bytes(
        file_bytes,
        filename=file.filename,
        content_type=file.content_type,
        cv_id=resolved_cv_id,
    )
    full_dict = parse_result.to_full_dict()
    matching_profile_dict = parse_result.matching_profile.to_dict()
    vectors_dto: MultiVectorDTO | None = None
    if include_vectors:
        norm_cv = container.matching_container.normalizer.normalize_cv(
            CVProfile.from_dict(matching_profile_dict)
        )
        encoded = container.matching_container.encoder_port.encode_cv(norm_cv)
        vectors_dto = MultiVectorDTO(
            skills=list(encoded.skills),
            experience=list(encoded.experience),
            role=list(encoded.role),
        )
    return StatelessCVExtractResponse(
        request_id=request.state.request_id,
        cv_id=resolved_cv_id,
        file_sha256=file_sha256,
        filename=file.filename,
        matching_profile=CVProfileDTO(**matching_profile_dict),
        resume_profile=dict(full_dict.get("data") or {}),
        metadata=dict(full_dict.get("metadata") or {}),
        vectors=vectors_dto,
    )


@router.post(
    "/parse",
    response_model=ScopedCVResponse,
    responses=_CV_ERROR_RESPONSES,
)
def parse_and_upsert_single_cv(
    request: Request,
    internship_batch_id: str = Form(..., min_length=1, max_length=128),
    position_id: str = Form(..., min_length=1, max_length=128),
    file: UploadFile = File(...),
    cv_id: str | None = Form(default=None),
    skip_if_unchanged: bool = Form(default=False),
    use_case: IScopedCVUseCase = Depends(get_cv_use_case),
) -> ScopedCVResponse:
    container = get_container(request)
    max_bytes = container.parser_container.settings.max_file_size_bytes
    file_bytes = file.file.read(max_bytes + 1)

    outcome = use_case.parse_and_upsert_cv(
        internship_batch_id=internship_batch_id,
        position_id=position_id,
        file_bytes=file_bytes,
        filename=file.filename,
        content_type=file.content_type,
        cv_id=cv_id,
        skip_if_unchanged=skip_if_unchanged,
    )
    return _to_cv_response(request, outcome)


@router.post(
    "/parse-batch",
    response_model=ScopedCVBatchResponse,
    responses=_CV_ERROR_RESPONSES,
)
def parse_and_upsert_batch_cvs(
    request: Request,
    internship_batch_id: str = Form(..., min_length=1, max_length=128),
    position_id: str = Form(..., min_length=1, max_length=128),
    files: list[UploadFile] = File(...),
    cv_ids_json: str | None = Form(default=None),
    on_error: Literal["skip", "raise"] = Form(default="skip"),
    skip_if_unchanged: bool = Form(default=False),
    use_case: IScopedCVUseCase = Depends(get_cv_use_case),
) -> ScopedCVBatchResponse:
    container = get_container(request)
    max_bytes = container.parser_container.settings.max_file_size_bytes

    filenames = [f.filename or f"cv_{idx}.pdf" for idx, f in enumerate(files)]
    cv_id_map = _parse_cv_ids_json(cv_ids_json, filenames)

    uploads: list[CVUploadInput] = []
    for idx, upload in enumerate(files):
        uploads.append(
            CVUploadInput(
                filename=filenames[idx],
                file_bytes=upload.file.read(max_bytes + 1),
                content_type=upload.content_type,
                cv_id=cv_id_map.get(idx),
            )
        )

    outcome = use_case.parse_and_upsert_batch(
        internship_batch_id=internship_batch_id,
        position_id=position_id,
        uploads=uploads,
        on_error=on_error,
        skip_if_unchanged=skip_if_unchanged,
    )
    return ScopedCVBatchResponse(
        request_id=request.state.request_id,
        internship_batch_id=outcome.internship_batch_id,
        position_id=outcome.position_id,
        total_files=outcome.total_files,
        succeeded_count=outcome.succeeded_count,
        failed_count=outcome.failed_count,
        total_indexed_in_scope=outcome.total_indexed_in_scope,
        succeeded=[
            ScopedCVBatchItemDTO(
                cv_id=item.cv_id,
                upsert_action=item.upsert_action,
                filename=item.filename,
                file_sha256=item.file_sha256,
                matching_profile=CVProfileDTO(**item.matching_profile),
            )
            for item in outcome.succeeded
        ],
        failed=[
            CVBatchFailedItemDTO(
                filename=err.filename,
                cv_id=err.cv_id,
                error_code=err.error_code,
                message=err.message,
            )
            for err in outcome.failed
        ],
    )


@router.get(
    "/{internship_batch_id}/{position_id}",
    response_model=ScopedCVListResponse,
    responses=_CV_ERROR_RESPONSES,
)
def list_scoped_cvs(
    request: Request,
    internship_batch_id: str,
    position_id: str,
    use_case: IScopedCVUseCase = Depends(get_cv_use_case),
) -> ScopedCVListResponse:
    items = use_case.list_cvs(
        internship_batch_id=internship_batch_id,
        position_id=position_id,
    )
    return ScopedCVListResponse(
        request_id=request.state.request_id,
        internship_batch_id=internship_batch_id,
        position_id=position_id,
        total_count=len(items),
        items=[
            ScopedCVSummaryDTO(
                cv_id=str(item["cv_id"]),
                filename=item.get("filename"),
                updated_at_utc=item.get("updated_at_utc"),
                matching_profile=CVProfileDTO(**item["matching_profile"]),
            )
            for item in items
        ],
    )


@router.get(
    "/{internship_batch_id}/{position_id}/{cv_id}",
    response_model=ScopedCVDetailResponse,
    responses=_CV_ERROR_RESPONSES,
)
def get_scoped_cv_detail(
    request: Request,
    internship_batch_id: str,
    position_id: str,
    cv_id: str,
    use_case: IScopedCVUseCase = Depends(get_cv_use_case),
) -> ScopedCVDetailResponse:
    rec = use_case.get_cv(
        internship_batch_id=internship_batch_id,
        position_id=position_id,
        cv_id=cv_id,
    )
    return ScopedCVDetailResponse(
        request_id=request.state.request_id,
        internship_batch_id=str(rec.get("internship_batch_id") or internship_batch_id),
        position_id=str(rec.get("position_id") or position_id),
        cv_id=str(rec.get("cv_id") or cv_id),
        filename=rec.get("filename"),
        file_sha256=rec.get("file_sha256"),
        updated_at_utc=rec.get("updated_at_utc"),
        matching_profile=CVProfileDTO(**rec["matching_profile"]),
        resume_profile=dict(rec.get("resume_profile") or {}),
        metadata=dict(rec.get("metadata") or {}),
    )


@router.delete(
    "/{internship_batch_id}/{position_id}/{cv_id}",
    response_model=ScopedCVDeleteResponse,
    responses=_CV_ERROR_RESPONSES,
)
def delete_scoped_cv(
    request: Request,
    internship_batch_id: str,
    position_id: str,
    cv_id: str,
    use_case: IScopedCVUseCase = Depends(get_cv_use_case),
) -> ScopedCVDeleteResponse:
    outcome = use_case.delete_cv(
        internship_batch_id=internship_batch_id,
        position_id=position_id,
        cv_id=cv_id,
    )
    return ScopedCVDeleteResponse(
        request_id=request.state.request_id,
        internship_batch_id=outcome.internship_batch_id,
        position_id=outcome.position_id,
        cv_id=outcome.cv_id,
        deleted=outcome.deleted,
        total_indexed_in_scope=outcome.total_indexed_in_scope,
    )
