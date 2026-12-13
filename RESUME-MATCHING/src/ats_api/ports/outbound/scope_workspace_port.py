"""Outbound Ports for Scoped Workspace Storage and Scoped FAISS Index Management."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from matching_engine.ports.outbound.candidate_repository import ICandidateRepository


@dataclass(frozen=True, slots=True)
class ScopeRef:
    """Validated `(internship_batch_id, position_id)` pair."""

    internship_batch_id: str
    position_id: str


@dataclass(frozen=True, slots=True)
class ScopeInfo:
    """Summary metadata for a single `{batch_id}/{position_id}` scope directory."""

    internship_batch_id: str
    position_id: str
    scope_dir: Path
    has_jd: bool
    jd_id: str | None
    jd_role_title: str | None
    jd_updated_at_utc: str | None
    indexed_cv_count: int
    has_latest_match: bool
    last_matched_at_utc: str | None


class IScopeWorkspacePort(ABC):
    """Outbound Port abstracting scoped storage under `result/{batch_id}/{position_id}/`."""

    @property
    @abstractmethod
    def result_root(self) -> Path:
        """Root directory containing all batch/position scope folders."""

    @abstractmethod
    def validate_scope(self, internship_batch_id: str, position_id: str) -> ScopeRef:
        """Validate and sanitize scope identifiers against path traversal."""

    @abstractmethod
    def validate_batch_id(self, internship_batch_id: str) -> str:
        """Validate a single batch identifier."""

    @abstractmethod
    def validate_cv_id(self, cv_id: str) -> str:
        """Validate a cv_id used in file/path operations."""

    @abstractmethod
    def get_scope_dir(self, scope: ScopeRef) -> Path:
        """Return the resolved directory path for `scope`."""

    @abstractmethod
    def scope_exists(self, scope: ScopeRef) -> bool:
        """Return True iff the scope directory already exists on storage."""

    @abstractmethod
    def ensure_scope_exists(self, scope: ScopeRef) -> bool:
        """Create scope directory if missing. Return True if newly created, False if existed."""

    @abstractmethod
    def get_index_path(self, scope: ScopeRef) -> Path:
        """Return target `.faiss` path inside `scope`."""

    @abstractmethod
    def read_jd(self, scope: ScopeRef) -> dict[str, Any] | None:
        """Read `jd.json` dict if present, else None."""

    @abstractmethod
    def read_jd_profile_record(self, scope: ScopeRef) -> dict[str, Any] | None:
        """Read `jd_profile.json` envelope if present, else None."""

    @abstractmethod
    def write_jd_artifacts(
        self,
        scope: ScopeRef,
        *,
        matching_jd: dict[str, Any],
        jd_profile_record: dict[str, Any],
    ) -> None:
        """Atomically persist `jd.json` and `jd_profile.json` inside `scope`."""

    @abstractmethod
    def read_cv_record(self, scope: ScopeRef, cv_id: str) -> dict[str, Any] | None:
        """Read `cvs/{cv_id}.json` if present, else None."""

    @abstractmethod
    def write_cv_record(
        self,
        scope: ScopeRef,
        cv_id: str,
        payload: dict[str, Any],
    ) -> None:
        """Atomically persist `cvs/{cv_id}.json`."""

    @abstractmethod
    def delete_cv_record(self, scope: ScopeRef, cv_id: str) -> bool:
        """Delete `cvs/{cv_id}.json` if present. Return True if deleted."""

    @abstractmethod
    def list_cv_records(self, scope: ScopeRef) -> list[dict[str, Any]]:
        """List all persisted CV records in `scope/cvs/`."""

    @abstractmethod
    def write_index_manifest(self, scope: ScopeRef, payload: dict[str, Any]) -> None:
        """Atomically persist `index_manifest.json`."""

    @abstractmethod
    def read_index_manifest(self, scope: ScopeRef) -> dict[str, Any] | None:
        """Read `index_manifest.json` if present."""

    @abstractmethod
    def write_latest_match(self, scope: ScopeRef, payload: dict[str, Any]) -> None:
        """Atomically persist `latest_match_results.json`."""

    @abstractmethod
    def read_latest_match(self, scope: ScopeRef) -> dict[str, Any] | None:
        """Read `latest_match_results.json` if present."""

    @abstractmethod
    def list_batches(self) -> list[str]:
        """List all valid batch IDs under `result_root`."""

    @abstractmethod
    def list_positions_in_batch(self, internship_batch_id: str) -> list[ScopeInfo]:
        """List summary info for every position under `internship_batch_id`."""

    @abstractmethod
    def get_scope_info(self, scope: ScopeRef) -> ScopeInfo:
        """Return summary info for a single existing scope."""

    @abstractmethod
    def delete_scope(self, scope: ScopeRef) -> bool:
        """Remove the scope directory recursively. Return True if deleted."""


class ICandidateIndexRegistryPort(ABC):
    """Outbound Port managing thread-safe, scoped `ICandidateRepository` instances."""

    @abstractmethod
    def get_repository(self, scope: ScopeRef) -> ICandidateRepository:
        """Return cached or newly constructed repository for `scope`."""

    @abstractmethod
    def scope_lock(self, scope: ScopeRef) -> AbstractContextManager[None]:
        """Acquire a reentrant lock dedicated to `scope`."""

    @abstractmethod
    def evict(self, scope: ScopeRef) -> None:
        """Evict cached repository for `scope` (e.g. before deleting scope)."""
