"""FastAPI response envelopes, error schemas, and scope DTOs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from jd_parser.driving.api.schemas import JobDescriptionDTO
from matching_engine.driving.api.schemas import MatchResultItemDTO, MultiVectorDTO
from pdf_parser.driving.api.schemas import CVBatchFailedItemDTO, CVProfileDTO


class ErrorDetailDTO(BaseModel):
    code: str
    message: str


class ApiErrorResponse(BaseModel):
    request_id: str
    status: Literal["error"] = "error"
    error: ErrorDetailDTO


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    app_name: str
    version: str
    uptime_seconds: float


class ReadinessResponse(BaseModel):
    status: Literal["ready"] = "ready"
    pdf_parser_mode: str
    jd_parser_mode: str
    encoder_backend: str
    llm_shared: bool
    result_root: str
    result_root_writable: bool


class StatelessJDExtractResponse(BaseModel):
    request_id: str
    status: Literal["ok"] = "ok"
    matching_jd: JobDescriptionDTO
    jd_profile: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    vectors: MultiVectorDTO | None = None


class ScopedJDResponse(BaseModel):
    request_id: str
    status: Literal["ok"] = "ok"
    internship_batch_id: str
    position_id: str
    created_scope: bool
    updated_at_utc: str
    matching_jd: JobDescriptionDTO
    jd_profile: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class StatelessCVExtractResponse(BaseModel):
    request_id: str
    status: Literal["ok"] = "ok"
    cv_id: str
    file_sha256: str
    filename: str | None = None
    matching_profile: CVProfileDTO
    resume_profile: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    vectors: MultiVectorDTO | None = None


class ScopedCVResponse(BaseModel):
    request_id: str
    status: Literal["ok"] = "ok"
    internship_batch_id: str
    position_id: str
    cv_id: str
    upsert_action: Literal["inserted", "updated", "unchanged"]
    total_indexed_in_scope: int
    updated_at_utc: str
    file_sha256: str
    filename: str | None = None
    matching_profile: CVProfileDTO
    resume_profile: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScopedCVBatchItemDTO(BaseModel):
    cv_id: str
    upsert_action: Literal["inserted", "updated", "unchanged"]
    filename: str | None = None
    file_sha256: str
    matching_profile: CVProfileDTO


class ScopedCVBatchResponse(BaseModel):
    request_id: str
    status: Literal["ok"] = "ok"
    internship_batch_id: str
    position_id: str
    total_files: int
    succeeded_count: int
    failed_count: int
    total_indexed_in_scope: int
    succeeded: list[ScopedCVBatchItemDTO] = Field(default_factory=list)
    failed: list[CVBatchFailedItemDTO] = Field(default_factory=list)


class ScopedCVSummaryDTO(BaseModel):
    cv_id: str
    filename: str | None = None
    updated_at_utc: str | None = None
    matching_profile: CVProfileDTO


class ScopedCVListResponse(BaseModel):
    request_id: str
    status: Literal["ok"] = "ok"
    internship_batch_id: str
    position_id: str
    total_count: int
    items: list[ScopedCVSummaryDTO] = Field(default_factory=list)


class ScopedCVDetailResponse(BaseModel):
    request_id: str
    status: Literal["ok"] = "ok"
    internship_batch_id: str
    position_id: str
    cv_id: str
    filename: str | None = None
    file_sha256: str | None = None
    updated_at_utc: str | None = None
    matching_profile: CVProfileDTO
    resume_profile: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScopedCVDeleteResponse(BaseModel):
    request_id: str
    status: Literal["ok"] = "ok"
    internship_batch_id: str
    position_id: str
    cv_id: str
    deleted: bool
    total_indexed_in_scope: int


class StatelessMatchResponse(BaseModel):
    request_id: str
    status: Literal["ok"] = "ok"
    jd_id: str
    total_candidates: int
    returned_count: int
    matched_at_utc: str
    use_reranker: bool
    weights_used: dict[str, float]
    results: list[MatchResultItemDTO] = Field(default_factory=list)


class ScopedMatchResponse(BaseModel):
    request_id: str
    status: Literal["ok"] = "ok"
    internship_batch_id: str
    position_id: str
    jd_id: str
    total_candidates_in_scope: int
    returned_count: int
    matched_at_utc: str
    use_reranker: bool
    weights_used: dict[str, float]
    results: list[MatchResultItemDTO] = Field(default_factory=list)


class ScopedCandidateExplainResponse(BaseModel):
    request_id: str
    status: Literal["ok"] = "ok"
    internship_batch_id: str
    position_id: str
    result: MatchResultItemDTO


class ScopeInfoDTO(BaseModel):
    internship_batch_id: str
    position_id: str
    has_jd: bool
    jd_id: str | None = None
    jd_role_title: str | None = None
    jd_updated_at_utc: str | None = None
    indexed_cv_count: int
    has_latest_match: bool
    last_matched_at_utc: str | None = None


class BatchListResponse(BaseModel):
    request_id: str
    status: Literal["ok"] = "ok"
    batches: list[str] = Field(default_factory=list)


class ScopeListResponse(BaseModel):
    request_id: str
    status: Literal["ok"] = "ok"
    internship_batch_id: str
    positions: list[ScopeInfoDTO] = Field(default_factory=list)


class ScopeDetailResponse(BaseModel):
    request_id: str
    status: Literal["ok"] = "ok"
    scope: ScopeInfoDTO


class ScopeDeleteResponse(BaseModel):
    request_id: str
    status: Literal["ok"] = "ok"
    internship_batch_id: str
    position_id: str
    deleted: bool
