"""Inbound Port for Scoped CV Parsing & Upsert Indexing."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

UpsertAction = Literal["inserted", "updated", "unchanged"]
BatchErrorPolicy = Literal["skip", "raise"]


@dataclass(frozen=True, slots=True)
class CVUploadInput:
    """Single uploaded CV payload for batch processing."""

    filename: str
    file_bytes: bytes
    content_type: str | None = None
    cv_id: str | None = None


@dataclass(frozen=True, slots=True)
class ScopedCVOutcome:
    internship_batch_id: str
    position_id: str
    cv_id: str
    upsert_action: UpsertAction
    total_indexed_in_scope: int
    updated_at_utc: str
    file_sha256: str
    filename: str | None
    matching_profile: dict[str, Any]
    resume_profile: dict[str, Any] | None
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ScopedCVBatchFailure:
    filename: str
    cv_id: str | None
    error_code: str
    message: str


@dataclass(frozen=True, slots=True)
class ScopedCVBatchOutcome:
    internship_batch_id: str
    position_id: str
    total_files: int
    succeeded_count: int
    failed_count: int
    total_indexed_in_scope: int
    succeeded: tuple[ScopedCVOutcome, ...]
    failed: tuple[ScopedCVBatchFailure, ...]


@dataclass(frozen=True, slots=True)
class ScopedCVDeleteOutcome:
    internship_batch_id: str
    position_id: str
    cv_id: str
    deleted: bool
    total_indexed_in_scope: int


class IScopedCVUseCase(ABC):
    """Inbound Port for fail-fast scoped CV parsing, upsert indexing, listing, and deletion."""

    @abstractmethod
    def parse_and_upsert_cv(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
        file_bytes: bytes,
        filename: str | None = None,
        content_type: str | None = None,
        cv_id: str | None = None,
        skip_if_unchanged: bool = False,
    ) -> ScopedCVOutcome:
        """Fail if scope folder missing; otherwise parse CV and upsert into FAISS."""

    @abstractmethod
    def parse_and_upsert_batch(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
        uploads: Sequence[CVUploadInput],
        on_error: BatchErrorPolicy = "skip",
        skip_if_unchanged: bool = False,
    ) -> ScopedCVBatchOutcome:
        """Fail if scope folder missing; otherwise batch-parse and upsert CVs into FAISS."""

    @abstractmethod
    def list_cvs(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
    ) -> list[dict[str, Any]]:
        """List all indexed CV summaries in an existing scope."""

    @abstractmethod
    def get_cv(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
        cv_id: str,
    ) -> dict[str, Any]:
        """Return full CV details (matching_profile + resume_profile) for one candidate."""

    @abstractmethod
    def delete_cv(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
        cv_id: str,
    ) -> ScopedCVDeleteOutcome:
        """Delete a candidate from FAISS index and remove persisted CV artifact."""
