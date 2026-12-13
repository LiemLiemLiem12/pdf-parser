"""Application Service implementing IScopedWorkspaceUseCase."""

from __future__ import annotations

from ats_api.exceptions import ScopeNotFoundError
from ats_api.ports.inbound.scoped_workspace_use_case import IScopedWorkspaceUseCase
from ats_api.ports.outbound.scope_workspace_port import (
    ICandidateIndexRegistryPort,
    IScopeWorkspacePort,
    ScopeInfo,
)


class ScopedWorkspaceService(IScopedWorkspaceUseCase):
    """Coordinates scope inspection and cleanup across workspace storage & FAISS cache."""

    def __init__(
        self,
        *,
        workspace: IScopeWorkspacePort,
        index_registry: ICandidateIndexRegistryPort,
    ) -> None:
        self._workspace = workspace
        self._index_registry = index_registry

    def list_batches(self) -> list[str]:
        return self._workspace.list_batches()

    def list_positions(self, internship_batch_id: str) -> list[ScopeInfo]:
        return self._workspace.list_positions_in_batch(internship_batch_id)

    def get_scope(self, internship_batch_id: str, position_id: str) -> ScopeInfo:
        scope = self._workspace.validate_scope(internship_batch_id, position_id)
        if not self._workspace.scope_exists(scope):
            raise ScopeNotFoundError(scope.internship_batch_id, scope.position_id)
        return self._workspace.get_scope_info(scope)

    def delete_scope(self, internship_batch_id: str, position_id: str) -> bool:
        scope = self._workspace.validate_scope(internship_batch_id, position_id)
        if not self._workspace.scope_exists(scope):
            raise ScopeNotFoundError(scope.internship_batch_id, scope.position_id)

        with self._index_registry.scope_lock(scope):
            self._index_registry.evict(scope)
            return self._workspace.delete_scope(scope)
