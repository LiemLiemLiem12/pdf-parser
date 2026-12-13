"""Inbound Port for Scoped JD Extraction & Management."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from jd_parser.domain.entities.jd_document import JDInputFormat


@dataclass(frozen=True, slots=True)
class ScopedJDOutcome:
    internship_batch_id: str
    position_id: str
    created_scope: bool
    updated_at_utc: str
    matching_jd: dict[str, Any]
    jd_profile: dict[str, Any]
    metadata: dict[str, Any]


class IScopedJDUseCase(ABC):
    """Inbound Port for parsing, reading, and manually updating scoped JDs."""

    @abstractmethod
    def parse_file_into_scope(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
        file_bytes: bytes,
        filename: str | None = None,
        content_type: str | None = None,
        jd_id: str | None = None,
    ) -> ScopedJDOutcome:
        """Create scope if missing, parse JD file, and persist JD artifacts."""

    @abstractmethod
    def parse_content_into_scope(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
        content: str,
        content_format: JDInputFormat = "auto",
        jd_id: str | None = None,
    ) -> ScopedJDOutcome:
        """Create scope if missing, parse JD text/HTML/MD content, and persist JD artifacts."""

    @abstractmethod
    def get_scoped_jd(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
    ) -> ScopedJDOutcome:
        """Return persisted JD artifacts for an existing scope."""

    @abstractmethod
    def update_scoped_jd(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
        jd_payload: dict[str, Any],
        extra_profile_fields: dict[str, Any] | None = None,
    ) -> ScopedJDOutcome:
        """Create/update scoped `jd.json` manually (human-in-the-loop)."""
