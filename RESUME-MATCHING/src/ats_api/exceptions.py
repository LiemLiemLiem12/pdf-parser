"""Typed API-layer exceptions for scoped workspace and orchestration errors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ScopedApiError(Exception):
    """Application/HTTP-level error with stable error code and HTTP status."""

    status_code: int
    code: str
    message: str
    context: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return self.message


class InvalidScopeIdentifierError(ScopedApiError):
    def __init__(self, message: str) -> None:
        super().__init__(status_code=400, code="INVALID_SCOPE_IDENTIFIER", message=message)


class ScopeNotFoundError(ScopedApiError):
    def __init__(self, internship_batch_id: str, position_id: str) -> None:
        super().__init__(
            status_code=404,
            code="SCOPE_NOT_FOUND",
            message=(
                f"Scope '{internship_batch_id}/{position_id}' does not exist. "
                "Please initialize the position via the JD Parser API before processing CVs or matching."
            ),
            context={
                "internship_batch_id": internship_batch_id,
                "position_id": position_id,
            },
        )


class ScopeJDNotFoundError(ScopedApiError):
    def __init__(self, internship_batch_id: str, position_id: str) -> None:
        super().__init__(
            status_code=404,
            code="SCOPE_JD_NOT_FOUND",
            message=(
                f"Scope '{internship_batch_id}/{position_id}' does not have a persisted JD file (jd.json)."
            ),
            context={
                "internship_batch_id": internship_batch_id,
                "position_id": position_id,
            },
        )


class CandidateNotFoundInScopeError(ScopedApiError):
    def __init__(self, internship_batch_id: str, position_id: str, cv_id: str) -> None:
        super().__init__(
            status_code=404,
            code="CANDIDATE_NOT_FOUND",
            message=(
                f"Candidate CV '{cv_id}' was not found in scope '{internship_batch_id}/{position_id}'."
            ),
            context={
                "internship_batch_id": internship_batch_id,
                "position_id": position_id,
                "cv_id": cv_id,
            },
        )


class MatchSnapshotNotFoundError(ScopedApiError):
    def __init__(self, internship_batch_id: str, position_id: str) -> None:
        super().__init__(
            status_code=404,
            code="MATCH_SNAPSHOT_NOT_FOUND",
            message=(
                f"Scope '{internship_batch_id}/{position_id}' does not have any saved matching results yet."
            ),
            context={
                "internship_batch_id": internship_batch_id,
                "position_id": position_id,
            },
        )


class InvalidApiRequestError(ScopedApiError):
    def __init__(self, message: str, *, code: str = "INVALID_REQUEST") -> None:
        super().__init__(status_code=400, code=code, message=message)
