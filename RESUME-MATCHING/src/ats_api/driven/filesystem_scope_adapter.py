"""FileSystem Driven Adapter implementing IScopeWorkspacePort with atomic I/O."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

from ats_api.exceptions import InvalidScopeIdentifierError
from ats_api.ports.outbound.scope_workspace_port import (
    IScopeWorkspacePort,
    ScopeInfo,
    ScopeRef,
)
from matching_engine.container import DEFAULT_SCOPED_INDEX_FILENAME, validate_scope_identifier

_SAFE_CV_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class FileSystemScopeAdapter(IScopeWorkspacePort):
    """Manages `result/{internship_batch_id}/{position_id}/` artifacts on local disk."""

    def __init__(self, result_root: str | Path) -> None:
        self._result_root = Path(result_root).resolve()

    @property
    def result_root(self) -> Path:
        return self._result_root

    def validate_batch_id(self, internship_batch_id: str) -> str:
        try:
            return validate_scope_identifier(
                internship_batch_id,
                field_name="internship_batch_id",
            )
        except ValueError as exc:
            raise InvalidScopeIdentifierError(
                f"Invalid internship_batch_id: {internship_batch_id!r}. "
                "Only alphanumeric characters, '.', '_', and '-' are allowed, starting with an alphanumeric character (max 128 chars)."
            ) from exc

    def validate_scope(self, internship_batch_id: str, position_id: str) -> ScopeRef:
        try:
            safe_batch = validate_scope_identifier(
                internship_batch_id,
                field_name="internship_batch_id",
            )
        except ValueError as exc:
            raise InvalidScopeIdentifierError(
                f"Invalid internship_batch_id: {internship_batch_id!r}. "
                "Only alphanumeric characters, '.', '_', and '-' are allowed, starting with an alphanumeric character (max 128 chars)."
            ) from exc
        try:
            safe_pos = validate_scope_identifier(
                position_id,
                field_name="position_id",
            )
        except ValueError as exc:
            raise InvalidScopeIdentifierError(
                f"Invalid position_id: {position_id!r}. "
                "Only alphanumeric characters, '.', '_', and '-' are allowed, starting with an alphanumeric character (max 128 chars)."
            ) from exc
        return ScopeRef(internship_batch_id=safe_batch, position_id=safe_pos)

    def validate_cv_id(self, cv_id: str) -> str:
        cleaned = cv_id.strip()
        if not cleaned or cleaned in (".", "..") or not _SAFE_CV_ID_RE.match(cleaned):
            raise InvalidScopeIdentifierError(
                f"Invalid cv_id: {cv_id!r}. "
                "Only alphanumeric characters, '.', '_', and '-' are allowed, starting with an alphanumeric character (max 128 chars)."
            )
        return cleaned

    def get_scope_dir(self, scope: ScopeRef) -> Path:
        return self._result_root / scope.internship_batch_id / scope.position_id

    def scope_exists(self, scope: ScopeRef) -> bool:
        return self.get_scope_dir(scope).is_dir()

    def ensure_scope_exists(self, scope: ScopeRef) -> bool:
        scope_dir = self.get_scope_dir(scope)
        existed = scope_dir.is_dir()
        scope_dir.mkdir(parents=True, exist_ok=True)
        return not existed

    def get_index_path(self, scope: ScopeRef) -> Path:
        return self.get_scope_dir(scope) / DEFAULT_SCOPED_INDEX_FILENAME

    def read_jd(self, scope: ScopeRef) -> dict[str, Any] | None:
        return self._read_json(self.get_scope_dir(scope) / "jd.json")

    def read_jd_profile_record(self, scope: ScopeRef) -> dict[str, Any] | None:
        return self._read_json(self.get_scope_dir(scope) / "jd_profile.json")

    def write_jd_artifacts(
        self,
        scope: ScopeRef,
        *,
        matching_jd: dict[str, Any],
        jd_profile_record: dict[str, Any],
    ) -> None:
        scope_dir = self.get_scope_dir(scope)
        scope_dir.mkdir(parents=True, exist_ok=True)
        self._write_json_atomic(scope_dir / "jd.json", matching_jd)
        self._write_json_atomic(scope_dir / "jd_profile.json", jd_profile_record)

    def read_cv_record(self, scope: ScopeRef, cv_id: str) -> dict[str, Any] | None:
        safe_cv_id = self.validate_cv_id(cv_id)
        return self._read_json(self.get_scope_dir(scope) / "cvs" / f"{safe_cv_id}.json")

    def write_cv_record(
        self,
        scope: ScopeRef,
        cv_id: str,
        payload: dict[str, Any],
    ) -> None:
        safe_cv_id = self.validate_cv_id(cv_id)
        cvs_dir = self.get_scope_dir(scope) / "cvs"
        cvs_dir.mkdir(parents=True, exist_ok=True)
        self._write_json_atomic(cvs_dir / f"{safe_cv_id}.json", payload)

    def delete_cv_record(self, scope: ScopeRef, cv_id: str) -> bool:
        safe_cv_id = self.validate_cv_id(cv_id)
        target = self.get_scope_dir(scope) / "cvs" / f"{safe_cv_id}.json"
        if target.is_file():
            target.unlink()
            return True
        return False

    def list_cv_records(self, scope: ScopeRef) -> list[dict[str, Any]]:
        cvs_dir = self.get_scope_dir(scope) / "cvs"
        if not cvs_dir.is_dir():
            return []
        records: list[dict[str, Any]] = []
        for path in sorted(cvs_dir.glob("*.json")):
            loaded = self._read_json(path)
            if loaded is not None:
                records.append(loaded)
        return records

    def write_index_manifest(self, scope: ScopeRef, payload: dict[str, Any]) -> None:
        self._write_json_atomic(self.get_scope_dir(scope) / "index_manifest.json", payload)

    def read_index_manifest(self, scope: ScopeRef) -> dict[str, Any] | None:
        return self._read_json(self.get_scope_dir(scope) / "index_manifest.json")

    def write_latest_match(self, scope: ScopeRef, payload: dict[str, Any]) -> None:
        self._write_json_atomic(
            self.get_scope_dir(scope) / "latest_match_results.json",
            payload,
        )

    def read_latest_match(self, scope: ScopeRef) -> dict[str, Any] | None:
        return self._read_json(self.get_scope_dir(scope) / "latest_match_results.json")

    def list_batches(self) -> list[str]:
        if not self._result_root.is_dir():
            return []
        return sorted(p.name for p in self._result_root.iterdir() if p.is_dir())

    def list_positions_in_batch(self, internship_batch_id: str) -> list[ScopeInfo]:
        safe_batch = self.validate_batch_id(internship_batch_id)
        batch_dir = self._result_root / safe_batch
        if not batch_dir.is_dir():
            return []
        infos: list[ScopeInfo] = []
        for pos_dir in sorted(p for p in batch_dir.iterdir() if p.is_dir()):
            scope = ScopeRef(internship_batch_id=safe_batch, position_id=pos_dir.name)
            infos.append(self.get_scope_info(scope))
        return infos

    def get_scope_info(self, scope: ScopeRef) -> ScopeInfo:
        scope_dir = self.get_scope_dir(scope)
        jd_data = self.read_jd(scope)
        jd_profile = self.read_jd_profile_record(scope)
        manifest = self.read_index_manifest(scope)
        latest_match = self.read_latest_match(scope)

        indexed_count = 0
        if manifest is not None and isinstance(manifest.get("total_in_repository"), int):
            indexed_count = int(manifest["total_in_repository"])
        else:
            meta_json = self._read_json(self.get_index_path(scope).with_suffix(".meta.json"))
            if meta_json is not None and isinstance(meta_json.get("cv_id_to_int_id"), dict):
                indexed_count = len(meta_json["cv_id_to_int_id"])

        return ScopeInfo(
            internship_batch_id=scope.internship_batch_id,
            position_id=scope.position_id,
            scope_dir=scope_dir,
            has_jd=jd_data is not None,
            jd_id=str(jd_data.get("jd_id")) if jd_data and jd_data.get("jd_id") else None,
            jd_role_title=(
                str(jd_data.get("role_title"))
                if jd_data and jd_data.get("role_title")
                else None
            ),
            jd_updated_at_utc=(
                str(jd_profile.get("updated_at_utc"))
                if jd_profile and jd_profile.get("updated_at_utc")
                else None
            ),
            indexed_cv_count=indexed_count,
            has_latest_match=latest_match is not None,
            last_matched_at_utc=(
                str(latest_match.get("matched_at_utc"))
                if latest_match and latest_match.get("matched_at_utc")
                else None
            ),
        )

    def delete_scope(self, scope: ScopeRef) -> bool:
        scope_dir = self.get_scope_dir(scope)
        if not scope_dir.is_dir():
            return False
        shutil.rmtree(scope_dir)
        return True

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None

    @staticmethod
    def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
