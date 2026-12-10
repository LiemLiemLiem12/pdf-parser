"""Outbound port for loading versioned extraction prompt templates."""

from abc import ABC, abstractmethod


class IPromptRepositoryPort(ABC):
    """Outbound port abstracting prompt template storage."""

    @abstractmethod
    def load_instructions(self, version: str = "v2") -> str:
        """Load the prompt instructions text for the requested version."""
