"""Map matching_engine domain exceptions to HTTP status codes."""

from __future__ import annotations

from matching_engine.domain.exceptions import (
    DomainError,
    EmptyCandidatePoolError,
    EvaluationDataError,
    InvalidEntityError,
)


def map_matching_error(exc: DomainError) -> tuple[int, str, str]:
    """Return `(http_status_code, error_code, message)` for a DomainError."""
    if isinstance(exc, EmptyCandidatePoolError):
        return (409, "EMPTY_CANDIDATE_POOL", str(exc))
    if isinstance(exc, (InvalidEntityError, EvaluationDataError)):
        return (422, "INVALID_ENTITY", str(exc))
    return (400, "MATCHING_DOMAIN_ERROR", str(exc))
