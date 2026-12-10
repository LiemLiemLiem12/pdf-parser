"""Conservative normalization for text extracted from resumes."""

import unicodedata
from typing import ClassVar


class TextProcessor:
    """Remove unsafe controls without changing resume language or structure."""

    _PRESERVED_CONTROLS: ClassVar[set[str]] = {"\n", "\t", "\f"}

    def normalize(self, text: str) -> str:
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        cleaned = "".join(
            character
            for character in normalized
            if character in self._PRESERVED_CONTROLS
            or unicodedata.category(character) not in {"Cc", "Cs"}
        )
        return cleaned.strip()
