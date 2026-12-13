"""Application Service implementing IScopedCVUseCase (Fail-fast scope + Upsert FAISS)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from ats_api.application.cv_id_resolver import compute_sha256, resolve_upsert_cv_id
from ats_api.exceptions import CandidateNotFoundInScopeError, ScopeNotFoundError
from ats_api.ports.inbound.scoped_cv_use_case import (
    BatchErrorPolicy,
    CVUploadInput,
    IScopedCVUseCase,
    ScopedCVBatchFailure,
    ScopedCVBatchOutcome,
    ScopedCVDeleteOutcome,
    ScopedCVOutcome,
    UpsertAction,
)
from ats_api.ports.outbound.scope_workspace_port import (
    ICandidateIndexRegistryPort,
    IScopeWorkspacePort,
    ScopeRef,
)
from matching_engine.domain.entities.candidate import CVProfile
from matching_engine.domain.normalization.skill_normalizer import SkillNormalizer
from matching_engine.ports.inbound.indexing_service import IndexingService
from matching_engine.ports.outbound.encoder_port import ITextEncoderPort
from matching_engine.ports.outbound.taxonomy_repository import ITaxonomyRepository
from pdf_parser.domain.entities.parse_result import ParseResult
from pdf_parser.domain.exceptions import ParserError
from pdf_parser.ports.inbound.parsing_service import ICVParsingService


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class ScopedCVService(IScopedCVUseCase):
    """Orchestrates fail-fast scope validation, CV parsing, and FAISS Upsert indexing."""

    def __init__(
        self,
        *,
        parsing_service: ICVParsingService,
        workspace: IScopeWorkspacePort,
        index_registry: ICandidateIndexRegistryPort,
        encoder_port: ITextEncoderPort,
        normalizer: SkillNormalizer,
        taxonomy_repository: ITaxonomyRepository | None = None,
    ) -> None:
        self._parsing_service = parsing_service
        self._workspace = workspace
        self._index_registry = index_registry
        self._encoder = encoder_port
        self._normalizer = normalizer
        self._taxonomy_repo = taxonomy_repository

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
        scope = self._require_existing_scope(internship_batch_id, position_id)
        resolved_cv_id = self._workspace.validate_cv_id(
            resolve_upsert_cv_id(
                explicit_cv_id=cv_id,
                filename=filename,
                file_bytes=file_bytes,
            )
        )
        file_sha256 = compute_sha256(file_bytes)

        if skip_if_unchanged:
            cached = self._try_reuse_unchanged(scope, resolved_cv_id, file_sha256)
            if cached is not None:
                return cached

        parse_result = self._parsing_service.parse_bytes(
            file_bytes,
            filename=filename,
            content_type=content_type,
            cv_id=resolved_cv_id,
        )

        outcomes = self._upsert_parsed_items(
            scope=scope,
            items=[(resolved_cv_id, filename, file_sha256, parse_result)],
        )
        return outcomes[0]

    def parse_and_upsert_batch(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
        uploads: Sequence[CVUploadInput],
        on_error: BatchErrorPolicy = "skip",
        skip_if_unchanged: bool = False,
    ) -> ScopedCVBatchOutcome:
        scope = self._require_existing_scope(internship_batch_id, position_id)
        if not uploads:
            with self._index_registry.scope_lock(scope):
                total_in_repo = self._index_registry.get_repository(scope).count()
            return ScopedCVBatchOutcome(
                internship_batch_id=scope.internship_batch_id,
                position_id=scope.position_id,
                total_files=0,
                succeeded_count=0,
                failed_count=0,
                total_indexed_in_scope=total_in_repo,
                succeeded=(),
                failed=(),
            )

        unchanged_outcomes: list[ScopedCVOutcome] = []
        to_upsert: list[tuple[str, str | None, str, ParseResult]] = []
        failures: list[ScopedCVBatchFailure] = []

        for upload in uploads:
            resolved_cv_id = self._workspace.validate_cv_id(
                resolve_upsert_cv_id(
                    explicit_cv_id=upload.cv_id,
                    filename=upload.filename,
                    file_bytes=upload.file_bytes,
                )
            )
            file_sha256 = compute_sha256(upload.file_bytes)

            if skip_if_unchanged:
                cached = self._try_reuse_unchanged(scope, resolved_cv_id, file_sha256)
                if cached is not None:
                    unchanged_outcomes.append(cached)
                    continue

            try:
                parsed = self._parsing_service.parse_bytes(
                    upload.file_bytes,
                    filename=upload.filename,
                    content_type=upload.content_type,
                    cv_id=resolved_cv_id,
                )
                to_upsert.append((resolved_cv_id, upload.filename, file_sha256, parsed))
            except ParserError as exc:
                if on_error == "raise":
                    raise
                failures.append(
                    ScopedCVBatchFailure(
                        filename=upload.filename,
                        cv_id=resolved_cv_id,
                        error_code=exc.code,
                        message=exc.message,
                    )
                )

        upserted_outcomes = (
            self._upsert_parsed_items(scope=scope, items=to_upsert) if to_upsert else []
        )
        all_succeeded = [*unchanged_outcomes, *upserted_outcomes]

        with self._index_registry.scope_lock(scope):
            total_in_repo = self._index_registry.get_repository(scope).count()

        return ScopedCVBatchOutcome(
            internship_batch_id=scope.internship_batch_id,
            position_id=scope.position_id,
            total_files=len(uploads),
            succeeded_count=len(all_succeeded),
            failed_count=len(failures),
            total_indexed_in_scope=total_in_repo,
            succeeded=tuple(all_succeeded),
            failed=tuple(failures),
        )

    def list_cvs(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
    ) -> list[dict[str, Any]]:
        scope = self._require_existing_scope(internship_batch_id, position_id)
        records = self._workspace.list_cv_records(scope)
        summaries: list[dict[str, Any]] = []
        for rec in records:
            mp = rec.get("matching_profile") or {}
            summaries.append(
                {
                    "cv_id": rec.get("cv_id") or mp.get("cv_id"),
                    "filename": rec.get("filename"),
                    "updated_at_utc": rec.get("updated_at_utc"),
                    "matching_profile": mp,
                }
            )
        return summaries

    def get_cv(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
        cv_id: str,
    ) -> dict[str, Any]:
        scope = self._require_existing_scope(internship_batch_id, position_id)
        safe_cv_id = self._workspace.validate_cv_id(cv_id)
        record = self._workspace.read_cv_record(scope, safe_cv_id)
        if record is None:
            raise CandidateNotFoundInScopeError(
                scope.internship_batch_id,
                scope.position_id,
                safe_cv_id,
            )
        return record

    def delete_cv(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
        cv_id: str,
    ) -> ScopedCVDeleteOutcome:
        scope = self._require_existing_scope(internship_batch_id, position_id)
        safe_cv_id = self._workspace.validate_cv_id(cv_id)

        with self._index_registry.scope_lock(scope):
            repo = self._index_registry.get_repository(scope)
            deleted_from_index = repo.delete(safe_cv_id)
            deleted_record = self._workspace.delete_cv_record(scope, safe_cv_id)
            if not deleted_from_index and not deleted_record:
                raise CandidateNotFoundInScopeError(
                    scope.internship_batch_id,
                    scope.position_id,
                    safe_cv_id,
                )
            total_in_repo = repo.count()
            self._write_manifest(scope, total_in_repo=total_in_repo)

        return ScopedCVDeleteOutcome(
            internship_batch_id=scope.internship_batch_id,
            position_id=scope.position_id,
            cv_id=safe_cv_id,
            deleted=True,
            total_indexed_in_scope=total_in_repo,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_existing_scope(
        self,
        internship_batch_id: str,
        position_id: str,
    ) -> ScopeRef:
        scope = self._workspace.validate_scope(internship_batch_id, position_id)
        if not self._workspace.scope_exists(scope):
            raise ScopeNotFoundError(scope.internship_batch_id, scope.position_id)
        return scope

    def _try_reuse_unchanged(
        self,
        scope: ScopeRef,
        cv_id: str,
        file_sha256: str,
    ) -> ScopedCVOutcome | None:
        existing = self._workspace.read_cv_record(scope, cv_id)
        if existing is None or existing.get("file_sha256") != file_sha256:
            return None

        with self._index_registry.scope_lock(scope):
            repo = self._index_registry.get_repository(scope)
            if repo.get_by_id(cv_id) is None:
                return None
            total_in_repo = repo.count()

        return ScopedCVOutcome(
            internship_batch_id=scope.internship_batch_id,
            position_id=scope.position_id,
            cv_id=cv_id,
            upsert_action="unchanged",
            total_indexed_in_scope=total_in_repo,
            updated_at_utc=str(existing.get("updated_at_utc") or ""),
            file_sha256=file_sha256,
            filename=existing.get("filename"),
            matching_profile=dict(existing.get("matching_profile") or {}),
            resume_profile=existing.get("resume_profile"),
            metadata=dict(existing.get("metadata") or {}),
        )

    def _upsert_parsed_items(
        self,
        *,
        scope: ScopeRef,
        items: Sequence[tuple[str, str | None, str, ParseResult]],
    ) -> list[ScopedCVOutcome]:
        now_iso = _utc_now_iso()
        with self._index_registry.scope_lock(scope):
            if not self._workspace.scope_exists(scope):
                raise ScopeNotFoundError(scope.internship_batch_id, scope.position_id)

            repo = self._index_registry.get_repository(scope)
            actions_by_cv_id: dict[str, UpsertAction] = {}
            profiles_to_index: list[CVProfile] = []

            for cv_id, _filename, _sha, parsed in items:
                existed = repo.get_by_id(cv_id) is not None
                actions_by_cv_id[cv_id] = "updated" if existed else "inserted"
                profiles_to_index.append(CVProfile.from_dict(parsed.matching_profile.to_dict()))

            indexing_service = IndexingService(
                candidate_repository=repo,
                encoder_port=self._encoder,
                normalizer=self._normalizer,
                taxonomy_repository=self._taxonomy_repo,
            )
            indexing_service.index_batch(profiles_to_index)
            total_in_repo = repo.count()

            outcomes: list[ScopedCVOutcome] = []
            for cv_id, filename, file_sha256, parsed in items:
                full_dict = parsed.to_full_dict()
                matching_profile = parsed.matching_profile.to_dict()
                resume_profile = dict(full_dict.get("data") or {})
                metadata = dict(full_dict.get("metadata") or {})

                record_payload = {
                    "internship_batch_id": scope.internship_batch_id,
                    "position_id": scope.position_id,
                    "cv_id": cv_id,
                    "filename": filename,
                    "file_sha256": file_sha256,
                    "updated_at_utc": now_iso,
                    "matching_profile": matching_profile,
                    "resume_profile": resume_profile,
                    "metadata": metadata,
                }
                self._workspace.write_cv_record(scope, cv_id, record_payload)
                outcomes.append(
                    ScopedCVOutcome(
                        internship_batch_id=scope.internship_batch_id,
                        position_id=scope.position_id,
                        cv_id=cv_id,
                        upsert_action=actions_by_cv_id[cv_id],
                        total_indexed_in_scope=total_in_repo,
                        updated_at_utc=now_iso,
                        file_sha256=file_sha256,
                        filename=filename,
                        matching_profile=matching_profile,
                        resume_profile=resume_profile,
                        metadata=metadata,
                    )
                )

            self._write_manifest(scope, total_in_repo=total_in_repo)
            return outcomes

    def _write_manifest(self, scope: ScopeRef, *, total_in_repo: int) -> None:
        cv_records = self._workspace.list_cv_records(scope)
        cv_ids = [str(r.get("cv_id")) for r in cv_records if r.get("cv_id")]
        index_path = self._workspace.get_index_path(scope)
        manifest = {
            "updated_at_utc": _utc_now_iso(),
            "internship_batch_id": scope.internship_batch_id,
            "position_id": scope.position_id,
            "index_path": str(index_path),
            "meta_path": str(index_path.with_suffix(".meta.json")),
            "total_in_repository": total_in_repo,
            "cv_ids": cv_ids,
        }
        self._workspace.write_index_manifest(scope, manifest)
