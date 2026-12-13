"""Unit tests for ScopedFaissRegistry."""

from __future__ import annotations

from pathlib import Path

from ats_api.driven.filesystem_scope_adapter import FileSystemScopeAdapter
from ats_api.driven.scoped_faiss_registry import ScopedFaissRegistry
from tests.fakes.fake_candidate_repository import FakeCandidateRepository


def test_scoped_faiss_registry_caches_isolates_and_evicts(tmp_path: Path) -> None:
    workspace = FileSystemScopeAdapter(tmp_path / "result")
    created_paths: list[Path] = []

    def fake_factory(index_path: Path, dimension: int) -> FakeCandidateRepository:
        del dimension
        created_paths.append(index_path)
        return FakeCandidateRepository()

    registry = ScopedFaissRegistry(workspace, dimension=64, repository_factory=fake_factory)
    s1 = workspace.validate_scope("B1", "P1")
    s2 = workspace.validate_scope("B1", "P2")

    repo1_a = registry.get_repository(s1)
    repo1_b = registry.get_repository(s1)
    repo2 = registry.get_repository(s2)

    assert repo1_a is repo1_b
    assert repo1_a is not repo2
    assert len(created_paths) == 2

    registry.evict(s1)
    repo1_c = registry.get_repository(s1)
    assert repo1_c is not repo1_a
    assert len(created_paths) == 3
