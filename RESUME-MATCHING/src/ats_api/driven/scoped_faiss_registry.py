"""Thread-safe registry managing scoped FaissCandidateRepository instances."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from threading import RLock

from ats_api.ports.outbound.scope_workspace_port import (
    ICandidateIndexRegistryPort,
    IScopeWorkspacePort,
    ScopeRef,
)
from matching_engine.driven.repositories.faiss_repository import (
    _load_faiss_and_numpy,
    create_faiss_repository,
)
from matching_engine.ports.outbound.candidate_repository import ICandidateRepository

RepositoryFactory = Callable[[Path, int], ICandidateRepository]


class ScopedFaissRegistry(ICandidateIndexRegistryPort):
    """Caches `ICandidateRepository` instances and provides per-scope `RLock`s."""

    def __init__(
        self,
        workspace: IScopeWorkspacePort,
        *,
        dimension: int,
        repository_factory: RepositoryFactory | None = None,
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive.")
        self._workspace = workspace
        self._dimension = dimension
        if repository_factory is None:
            # Preload FAISS on the creator/main thread so FastAPI worker threads
            # do not trigger Windows DLL load issues when importing swigfaiss lazily.
            _load_faiss_and_numpy()
        self._repository_factory: RepositoryFactory = (
            repository_factory
            or (lambda idx_path, dim: create_faiss_repository(index_path=idx_path, dimension=dim))
        )
        self._global_lock = RLock()
        self._scope_locks: dict[tuple[str, str], RLock] = {}
        self._repositories: dict[tuple[str, str], ICandidateRepository] = {}

    def _key(self, scope: ScopeRef) -> tuple[str, str]:
        return (scope.internship_batch_id, scope.position_id)

    def scope_lock(self, scope: ScopeRef) -> AbstractContextManager[None]:
        key = self._key(scope)
        with self._global_lock:
            lock = self._scope_locks.get(key)
            if lock is None:
                lock = RLock()
                self._scope_locks[key] = lock
            return lock

    def get_repository(self, scope: ScopeRef) -> ICandidateRepository:
        key = self._key(scope)
        with self._global_lock:
            repo = self._repositories.get(key)
            if repo is None:
                index_path = self._workspace.get_index_path(scope)
                repo = self._repository_factory(index_path, self._dimension)
                self._repositories[key] = repo
            return repo

    def evict(self, scope: ScopeRef) -> None:
        key = self._key(scope)
        with self._global_lock:
            self._repositories.pop(key, None)
