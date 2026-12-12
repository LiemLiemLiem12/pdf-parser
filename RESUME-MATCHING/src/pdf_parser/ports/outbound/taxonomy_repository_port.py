"""Outbound port for loading skill and university taxonomies in pdf_parser."""

from abc import ABC, abstractmethod
from typing import Any


class ITaxonomyRepositoryPort(ABC):
    """Port providing bilingual skill and university normalization dictionaries."""

    @abstractmethod
    def load_skill_taxonomy(self) -> dict[str, list[str]]:
        """Load mapping {canonical_english_skill: [aliases...]}."""

    @abstractmethod
    def load_university_taxonomy(self) -> list[dict[str, Any]]:
        """Load extensible university entries [{name_en, name_vi, abbreviations, ...}]."""
