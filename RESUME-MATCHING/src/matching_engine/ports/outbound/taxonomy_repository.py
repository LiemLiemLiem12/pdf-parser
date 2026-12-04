"""Outbound Port for loading the skill taxonomy & synonym dictionary."""

from abc import ABC, abstractmethod


class ITaxonomyRepository(ABC):
    """Contract for fetching canonical skill names and their aliases."""

    @abstractmethod
    def load_taxonomy(self) -> dict[str, list[str]]:
        """Return mapping `{canonical_skill: [synonym_1, synonym_2, ...]}`."""
