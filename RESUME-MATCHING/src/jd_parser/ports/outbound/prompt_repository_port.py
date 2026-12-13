"""Outbound port for versioned JD prompt templates."""

from abc import ABC, abstractmethod


class IPromptRepositoryPort(ABC):
    """Load trusted prompt instructions without embedding prompt files in domain."""

    @abstractmethod
    def load_instructions(self, version: str = "v1") -> str:
        """Return the system prompt instructions for the requested prompt version."""
