"""JD Parser HTTP endpoints (`/api/v1/jds`)."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from ats_api.driving.dependencies import get_container, get_jd_use_case
from ats_api.driving.schemas import (
    ApiErrorResponse,
    ScopedJDResponse,
    StatelessJDExtractResponse,
)
from ats_api.exceptions import InvalidApiRequestError
from ats_api.ports.inbound.scoped_jd_use_case import IScopedJDUseCase, ScopedJDOutcome
from jd_parser.driving.api.schemas import (
    JDExtractRequest,
    JDParseContentRequest,
    JDUpdateRequest,
    JobDescriptionDTO,
)
from matching_engine.domain.entities.job_description import JobDescription
from matching_engine.driving.api.schemas import MultiVectorDTO

router = APIRouter(prefix="/api/v1/jds", tags=["jds"])

_JD_ERROR_RESPONSES = {
    400: {"model": ApiErrorResponse},
    404: {"model": ApiErrorResponse},
    413: {"model": ApiErrorResponse},
    415: {"model": ApiErrorResponse},
    422: {"model": ApiErrorResponse},
    502: {"model": ApiErrorResponse},
    503: {"model": ApiErrorResponse},
}


def _to_response(request: Request, outcome: ScopedJDOutcome) -> ScopedJDResponse:
    return ScopedJDResponse(
        request_id=request.state.request_id,
        internship_batch_id=outcome.internship_batch_id,
        position_id=outcome.position_id,
        created_scope=outcome.created_scope,
        updated_at_utc=outcome.updated_at_utc,
        matching_jd=JobDescriptionDTO(**outcome.matching_jd),
        jd_profile=outcome.jd_profile,
        metadata=outcome.metadata,
    )


@router.post(
    "/parse",
    response_model=ScopedJDResponse,
    responses=_JD_ERROR_RESPONSES,
)
def parse_jd_formdata(
    request: Request,
    internship_batch_id: str = Form(..., min_length=1, max_length=128),
    position_id: str = Form(..., min_length=1, max_length=128),
    file: UploadFile | None = File(default=None),
    content: str | None = Form(default=None),
    content_format: Literal["auto", "md", "html"] = Form(default="auto"),
    jd_id: str | None = Form(default=None),
    use_case: IScopedJDUseCase = Depends(get_jd_use_case),
) -> ScopedJDResponse:
    has_file = file is not None and bool(file.filename)
    has_content = content is not None and bool(content.strip())

    if has_file and has_content:
        raise InvalidApiRequestError(
            "Provide only one of `file` or `content`, not both."
        )
    if not has_file and not has_content:
        raise InvalidApiRequestError(
            "Must provide at least one of `file` (.md/.html/.txt/.pdf/.docx) or `content`."
        )

    if has_file and file is not None:
        container = get_container(request)
        max_bytes = container.jd_parser_container.settings.max_file_size_bytes
        file_bytes = file.file.read(max_bytes + 1)
        outcome = use_case.parse_file_into_scope(
            internship_batch_id=internship_batch_id,
            position_id=position_id,
            file_bytes=file_bytes,
            filename=file.filename,
            content_type=file.content_type,
            jd_id=jd_id,
        )
        return _to_response(request, outcome)

    outcome = use_case.parse_content_into_scope(
        internship_batch_id=internship_batch_id,
        position_id=position_id,
        content=content or "",
        content_format=content_format,
        jd_id=jd_id,
    )
    return _to_response(request, outcome)


@router.post(
    "/extract",
    response_model=StatelessJDExtractResponse,
    responses=_JD_ERROR_RESPONSES,
)
def extract_jd_stateless(
    request: Request,
    payload: JDExtractRequest,
) -> StatelessJDExtractResponse:
    """Parse JD content statelessly and return `matching_jd` and `jd_profile` without persisting."""
    container = get_container(request)
    extracted = container.jd_parser_container.extraction_service.extract_content(
        payload.content,
        content_format=payload.content_format,
        jd_id=payload.jd_id,
    )
    full_dict = extracted.to_full_dict()
    matching_jd_dict = extracted.matching_jd.to_dict()
    vectors_dto: MultiVectorDTO | None = None
    if payload.include_vectors:
        norm_jd = container.matching_container.normalizer.normalize_jd(
            JobDescription.from_dict(matching_jd_dict)
        )
        encoded = container.matching_container.encoder_port.encode_jd(norm_jd)
        vectors_dto = MultiVectorDTO(
            skills=list(encoded.skills),
            experience=list(encoded.experience),
            role=list(encoded.role),
        )
    return StatelessJDExtractResponse(
        request_id=request.state.request_id,
        matching_jd=JobDescriptionDTO(**matching_jd_dict),
        jd_profile=dict(full_dict.get("data") or {}),
        metadata=dict(full_dict.get("metadata") or {}),
        vectors=vectors_dto,
    )


@router.post(
    "/parse-content",
    response_model=ScopedJDResponse,
    responses=_JD_ERROR_RESPONSES,
)
def parse_jd_json_content(
    request: Request,
    payload: JDParseContentRequest,
    use_case: IScopedJDUseCase = Depends(get_jd_use_case),
) -> ScopedJDResponse:
    outcome = use_case.parse_content_into_scope(
        internship_batch_id=payload.internship_batch_id,
        position_id=payload.position_id,
        content=payload.content,
        content_format=payload.content_format,
        jd_id=payload.jd_id,
    )
    return _to_response(request, outcome)


@router.get(
    "/{internship_batch_id}/{position_id}",
    response_model=ScopedJDResponse,
    responses=_JD_ERROR_RESPONSES,
)
def get_scoped_jd(
    request: Request,
    internship_batch_id: str,
    position_id: str,
    use_case: IScopedJDUseCase = Depends(get_jd_use_case),
) -> ScopedJDResponse:
    outcome = use_case.get_scoped_jd(
        internship_batch_id=internship_batch_id,
        position_id=position_id,
    )
    return _to_response(request, outcome)


@router.put(
    "/{internship_batch_id}/{position_id}",
    response_model=ScopedJDResponse,
    responses=_JD_ERROR_RESPONSES,
)
def update_scoped_jd(
    request: Request,
    internship_batch_id: str,
    position_id: str,
    payload: JDUpdateRequest,
    use_case: IScopedJDUseCase = Depends(get_jd_use_case),
) -> ScopedJDResponse:
    jd_dict = {
        "jd_id": payload.jd_id,
        "role_title": payload.role_title,
        "must_have_skills": payload.must_have_skills,
        "nice_to_have_skills": payload.nice_to_have_skills,
        "min_experience_years": payload.min_experience_years,
        "education_level": payload.education_level,
        "experience_requirements": payload.experience_requirements,
    }
    outcome = use_case.update_scoped_jd(
        internship_batch_id=internship_batch_id,
        position_id=position_id,
        jd_payload=jd_dict,
        extra_profile_fields=payload.extra_profile_fields,
    )
    return _to_response(request, outcome)
