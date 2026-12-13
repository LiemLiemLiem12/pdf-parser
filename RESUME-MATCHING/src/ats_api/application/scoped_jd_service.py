"""Application Service implementing IScopedJDUseCase."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from ats_api.exceptions import ScopeJDNotFoundError, ScopeNotFoundError
from ats_api.ports.inbound.scoped_jd_use_case import IScopedJDUseCase, ScopedJDOutcome
from ats_api.ports.outbound.scope_workspace_port import (
    ICandidateIndexRegistryPort,
    IScopeWorkspacePort,
    ScopeRef,
)
from jd_parser.domain.entities.extract_result import JDExtractResult
from jd_parser.domain.entities.jd_document import JDInputFormat
from jd_parser.ports.inbound.extraction_service import IJDExtractionService
from matching_engine.domain.entities.job_description import JobDescription


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class ScopedJDService(IScopedJDUseCase):
    """Orchestrates JD extraction and scoped persistence under `result/{batch_id}/{position_id}/`."""

    def __init__(
        self,
        *,
        extraction_service: IJDExtractionService,
        workspace: IScopeWorkspacePort,
        index_registry: ICandidateIndexRegistryPort,
    ) -> None:
        self._extraction_service = extraction_service
        self._workspace = workspace
        self._index_registry = index_registry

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
        scope = self._workspace.validate_scope(internship_batch_id, position_id)
        effective_jd_id = self._resolve_jd_id(scope, jd_id)
        extracted = self._extraction_service.extract_bytes(
            file_bytes,
            filename=filename,
            content_type=content_type,
            jd_id=effective_jd_id,
        )
        return self._persist_extract_result(
            scope=scope,
            extracted=extracted,
            source_type="file",
            source_name=filename,
        )

    def parse_content_into_scope(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
        content: str,
        content_format: JDInputFormat = "auto",
        jd_id: str | None = None,
    ) -> ScopedJDOutcome:
        scope = self._workspace.validate_scope(internship_batch_id, position_id)
        effective_jd_id = self._resolve_jd_id(scope, jd_id)
        extracted = self._extraction_service.extract_content(
            content,
            content_format=content_format,
            jd_id=effective_jd_id,
        )
        return self._persist_extract_result(
            scope=scope,
            extracted=extracted,
            source_type="content",
            source_name=None,
        )

    def get_scoped_jd(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
    ) -> ScopedJDOutcome:
        scope = self._workspace.validate_scope(internship_batch_id, position_id)
        if not self._workspace.scope_exists(scope):
            raise ScopeNotFoundError(scope.internship_batch_id, scope.position_id)

        matching_jd = self._workspace.read_jd(scope)
        if matching_jd is None:
            raise ScopeJDNotFoundError(scope.internship_batch_id, scope.position_id)

        profile_record = self._workspace.read_jd_profile_record(scope) or {}
        return ScopedJDOutcome(
            internship_batch_id=scope.internship_batch_id,
            position_id=scope.position_id,
            created_scope=False,
            updated_at_utc=str(profile_record.get("updated_at_utc") or ""),
            matching_jd=matching_jd,
            jd_profile=dict(profile_record.get("jd_profile") or {}),
            metadata=dict(profile_record.get("metadata") or {}),
        )

    def update_scoped_jd(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
        jd_payload: dict[str, Any],
        extra_profile_fields: dict[str, Any] | None = None,
    ) -> ScopedJDOutcome:
        scope = self._workspace.validate_scope(internship_batch_id, position_id)
        effective_jd_id = self._resolve_jd_id(
            scope,
            str(jd_payload.get("jd_id")) if jd_payload.get("jd_id") else None,
        )
        normalized_input = {**jd_payload, "jd_id": effective_jd_id}
        validated_jd = JobDescription.from_dict(normalized_input)
        matching_jd_dict = validated_jd.to_dict()

        now_iso = _utc_now_iso()
        with self._index_registry.scope_lock(scope):
            created_scope = self._workspace.ensure_scope_exists(scope)
            existing_record = self._workspace.read_jd_profile_record(scope) or {}
            existing_profile = dict(existing_record.get("jd_profile") or {})
            if extra_profile_fields:
                existing_profile.update(extra_profile_fields)
            existing_profile["matching_jd"] = matching_jd_dict

            metadata = {
                **dict(existing_record.get("metadata") or {}),
                "manual_override": True,
            }
            jd_profile_record = {
                "internship_batch_id": scope.internship_batch_id,
                "position_id": scope.position_id,
                "updated_at_utc": now_iso,
                "source_type": "manual_update",
                "jd_profile": existing_profile,
                "metadata": metadata,
            }
            self._workspace.write_jd_artifacts(
                scope,
                matching_jd=matching_jd_dict,
                jd_profile_record=jd_profile_record,
            )

        return ScopedJDOutcome(
            internship_batch_id=scope.internship_batch_id,
            position_id=scope.position_id,
            created_scope=created_scope,
            updated_at_utc=now_iso,
            matching_jd=matching_jd_dict,
            jd_profile=existing_profile,
            metadata=metadata,
        )

    def _persist_extract_result(
        self,
        *,
        scope: ScopeRef,
        extracted: JDExtractResult,
        source_type: str,
        source_name: str | None,
    ) -> ScopedJDOutcome:
        matching_jd_dict = extracted.matching_jd.to_dict()
        full_dict = extracted.to_full_dict()
        jd_profile_dict = dict(full_dict.get("data") or {})
        metadata_dict = dict(full_dict.get("metadata") or {})
        now_iso = _utc_now_iso()

        jd_profile_record = {
            "internship_batch_id": scope.internship_batch_id,
            "position_id": scope.position_id,
            "updated_at_utc": now_iso,
            "source_type": source_type,
            "source_name": source_name,
            "jd_profile": jd_profile_dict,
            "metadata": metadata_dict,
        }

        with self._index_registry.scope_lock(scope):
            created_scope = self._workspace.ensure_scope_exists(scope)
            self._workspace.write_jd_artifacts(
                scope,
                matching_jd=matching_jd_dict,
                jd_profile_record=jd_profile_record,
            )

        return ScopedJDOutcome(
            internship_batch_id=scope.internship_batch_id,
            position_id=scope.position_id,
            created_scope=created_scope,
            updated_at_utc=now_iso,
            matching_jd=matching_jd_dict,
            jd_profile=jd_profile_dict,
            metadata=metadata_dict,
        )

    @staticmethod
    def _resolve_jd_id(scope: ScopeRef, jd_id: str | None) -> str:
        if jd_id is not None and jd_id.strip():
            return jd_id.strip()
        return f"JD_{scope.internship_batch_id}_{scope.position_id}"
