"""JSON file adapter implementing ITaxonomyRepositoryPort for pdf_parser."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pdf_parser.driven.llm.model_config import PROJECT_ROOT
from pdf_parser.ports.outbound.taxonomy_repository_port import ITaxonomyRepositoryPort

DEFAULT_SKILL_TAXONOMY_PATH = PROJECT_ROOT / "data" / "skill_taxonomy.json"
DEFAULT_UNIVERSITY_TAXONOMY_PATH = PROJECT_ROOT / "data" / "university_taxonomy.json"


class JsonParserTaxonomyRepository(ITaxonomyRepositoryPort):
    """Loads skill and university taxonomies from local JSON files."""

    def __init__(
        self,
        *,
        skill_taxonomy_path: str | Path = DEFAULT_SKILL_TAXONOMY_PATH,
        university_taxonomy_path: str | Path = DEFAULT_UNIVERSITY_TAXONOMY_PATH,
    ) -> None:
        self._skill_path = Path(skill_taxonomy_path)
        self._university_path = Path(university_taxonomy_path)

    def load_skill_taxonomy(self) -> dict[str, list[str]]:
        if not self._skill_path.exists():
            return {}
        raw = json.loads(self._skill_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError(
                f"Skill taxonomy '{self._skill_path}' must be a JSON object {{canonical: [aliases]}}."
            )
        return {
            str(canonical): [str(alias) for alias in (aliases or [])]
            for canonical, aliases in raw.items()
        }

    def load_university_taxonomy(self) -> list[dict[str, Any]]:
        if not self._university_path.exists():
            return []
        raw = json.loads(self._university_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise TypeError(
                f"University taxonomy '{self._university_path}' must be a JSON array of objects."
            )
        entries: list[dict[str, Any]] = []
        for item in raw:
            if not isinstance(item, dict):
                raise TypeError(
                    f"Each entry in '{self._university_path}' must be a JSON object."
                )
            entries.append(item)
        return entries
