"""Unit tests for cv_id_resolver and FileSystemScopeAdapter."""

from __future__ import annotations

from pathlib import Path

import pytest

from ats_api.application.cv_id_resolver import compute_sha256, resolve_upsert_cv_id
from ats_api.driven.filesystem_scope_adapter import FileSystemScopeAdapter
from ats_api.exceptions import InvalidScopeIdentifierError


def test_resolve_upsert_cv_id_prefers_explicit_then_stable_filename() -> None:
    assert (
        resolve_upsert_cv_id(
            explicit_cv_id="  CAND_007  ",
            filename="nguyen_van_a.pdf",
            file_bytes=b"v1",
        )
        == "CAND_007"
    )

    # Same filename with different content bytes -> same cv_id for Upsert!
    id_v1 = resolve_upsert_cv_id(
        explicit_cv_id=None,
        filename="Nguyen Van A (Intern).pdf",
        file_bytes=b"content v1",
    )
    id_v2 = resolve_upsert_cv_id(
        explicit_cv_id=None,
        filename="Nguyen Van A (Intern).pdf",
        file_bytes=b"content v2 edited",
    )
    assert id_v1 == id_v2
    assert id_v1.startswith("CV_Nguyen_Van_A_Intern")

    # Fallback when no filename
    no_name_id = resolve_upsert_cv_id(
        explicit_cv_id=None,
        filename=None,
        file_bytes=b"abc",
    )
    assert no_name_id == f"CV_{compute_sha256(b'abc')[:12]}"


def test_filesystem_scope_adapter_lifecycle_and_path_traversal(tmp_path: Path) -> None:
    adapter = FileSystemScopeAdapter(tmp_path / "result")

    with pytest.raises(InvalidScopeIdentifierError):
        adapter.validate_scope("../etc", "POS_01")
    with pytest.raises(InvalidScopeIdentifierError):
        adapter.validate_scope("BATCH_01", "..")
    with pytest.raises(InvalidScopeIdentifierError):
        adapter.validate_cv_id("bad/id")

    scope = adapter.validate_scope("BATCH_2026", "POS_BACKEND")
    assert adapter.scope_exists(scope) is False
    assert adapter.ensure_scope_exists(scope) is True
    assert adapter.ensure_scope_exists(scope) is False
    assert adapter.scope_exists(scope) is True

    adapter.write_jd_artifacts(
        scope,
        matching_jd={"jd_id": "JD_1", "role_title": "Backend Intern"},
        jd_profile_record={"updated_at_utc": "2026-01-01T00:00:00Z", "jd_profile": {}},
    )
    adapter.write_cv_record(
        scope,
        "CAND_1",
        {"cv_id": "CAND_1", "matching_profile": {"cv_id": "CAND_1"}},
    )

    info = adapter.get_scope_info(scope)
    assert info.has_jd is True
    assert info.jd_role_title == "Backend Intern"
    assert len(adapter.list_cv_records(scope)) == 1
    assert adapter.list_batches() == ["BATCH_2026"]
    assert len(adapter.list_positions_in_batch("BATCH_2026")) == 1

    assert adapter.delete_cv_record(scope, "CAND_1") is True
    assert adapter.delete_cv_record(scope, "CAND_1") is False
    assert adapter.delete_scope(scope) is True
    assert adapter.scope_exists(scope) is False
