"""Outbound port for loading skill normalization taxonomy."""

from abc import ABC, abstractmethod


class ITaxonomyRepositoryPort(ABC):
    """Load bilingual skill alias taxonomy for JD normalization."""

    @abstractmethod
    def load_skill_taxonomy(self) -> dict[str, list[str]]:
        """Return `{canonical_skill: [aliases...]}`."""
