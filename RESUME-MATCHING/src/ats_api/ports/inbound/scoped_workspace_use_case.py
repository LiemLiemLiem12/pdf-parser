"""Inbound Port for Scoped Workspace Administration."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ats_api.ports.outbound.scope_workspace_port import ScopeInfo


class IScopedWorkspaceUseCase(ABC):
    """Inbound Port for inspecting and deleting batch/position scopes."""

    @abstractmethod
    def list_batches(self) -> list[str]:
        """List all internship batch IDs."""

    @abstractmethod
    def list_positions(self, internship_batch_id: str) -> list[ScopeInfo]:
        """List all position scopes inside an internship batch."""

    @abstractmethod
    def get_scope(self, internship_batch_id: str, position_id: str) -> ScopeInfo:
        """Return detailed metadata for a single scope."""

    @abstractmethod
    def delete_scope(self, internship_batch_id: str, position_id: str) -> bool:
        """Evict FAISS cache and delete a scope directory."""
