"""JSON file adapter implementing ITaxonomyRepositoryPort for jd_parser."""

from __future__ import annotations

import json
from pathlib import Path

from jd_parser.driven.llm.model_config import PROJECT_ROOT
from jd_parser.ports.outbound.taxonomy_repository_port import ITaxonomyRepositoryPort

DEFAULT_SKILL_TAXONOMY_PATH = PROJECT_ROOT / "data" / "skill_taxonomy.json"


class JsonSkillTaxonomyRepository(ITaxonomyRepositoryPort):
    """Loads skill taxonomy from a local JSON file."""

    def __init__(
        self,
        *,
        skill_taxonomy_path: str | Path = DEFAULT_SKILL_TAXONOMY_PATH,
    ) -> None:
        self._skill_path = Path(skill_taxonomy_path)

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
