"""JSON file adapter implementing ITaxonomyRepository."""

import json
from pathlib import Path

from matching_engine.ports.outbound.taxonomy_repository import ITaxonomyRepository

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_TAXONOMY_PATH = PROJECT_ROOT / "data" / "skill_taxonomy.json"


class JsonTaxonomyRepository(ITaxonomyRepository):
    """Loads canonical skill synonyms from a local JSON file."""

    def __init__(self, taxonomy_path: str | Path = DEFAULT_TAXONOMY_PATH) -> None:
        self._path = Path(taxonomy_path)

    @property
    def taxonomy_path(self) -> Path:
        return self._path

    def load_taxonomy(self) -> dict[str, list[str]]:
        if not self._path.exists():
            return {}
        raw = json.loads(self._path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(
                f"File taxonomy '{self._path}' phải có cấu trúc JSON object {{canonical: [aliases]}}."
            )
        return {
            str(canonical): [str(alias) for alias in (aliases or [])]
            for canonical, aliases in raw.items()
        }
