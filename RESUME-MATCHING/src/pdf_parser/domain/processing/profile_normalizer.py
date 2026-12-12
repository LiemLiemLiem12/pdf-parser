"""Deterministic post-processing normalization for skills and universities."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

from pdf_parser.domain.entities.resume_profile import Education, MatchingProfile, ResumeProfile

_WHITESPACE = re.compile(r"\s+")
_SKILL_SPLIT = re.compile(r"[,;]+")
_PAREN_CONTENT = re.compile(r"\(([^()]+)\)")

_SKILL_PREFIX_PATTERN = re.compile(
    r"^(?:"
    r"kỹ năng\s+|ky nang\s+|"
    r"thành thạo\s+|thanh thao\s+|"
    r"sử dụng tốt\s+|su dung tot\s+|"
    r"sử dụng cơ bản\s+|su dung co ban\s+|"
    r"sử dụng\s+|su dung\s+|"
    r"có kinh nghiệm về\s+|co kinh nghiem ve\s+|"
    r"có kinh nghiệm\s+|co kinh nghiem\s+|"
    r"kinh nghiệm về\s+|kinh nghiem ve\s+|"
    r"kiến thức về\s+|kien thuc ve\s+|"
    r"hiểu biết về\s+|hieu biet ve\s+|"
    r"proficient in\s+|experienced in\s+|experienced with\s+|"
    r"familiar with\s+|knowledge of\s+|skills? in\s+|"
    r"basic\s+|intermediate\s+|advanced\s+"
    r")+",
    re.IGNORECASE,
)

_UNIVERSITY_PREFIXES = (
    "trường đại học ",
    "truong dai hoc ",
    "trường đh ",
    "truong dh ",
    "đại học ",
    "dai hoc ",
    "đh ",
    "dh ",
    "học viện ",
    "hoc vien ",
    "hv ",
)


def _clean_display(text: str) -> str:
    return _WHITESPACE.sub(" ", text.strip())


def _fold_text(text: str) -> str:
    collapsed = _clean_display(text).replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFKD", collapsed)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.casefold()


def _strip_university_prefix(folded_text: str) -> str:
    for prefix in _UNIVERSITY_PREFIXES:
        folded_prefix = _fold_text(prefix) + " "
        if folded_text.startswith(folded_prefix):
            return folded_text[len(folded_prefix) :].strip()
    return folded_text


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        cleaned = _clean_display(value)
        return [cleaned] if cleaned else []
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        items: list[str] = []
        for elem in value:
            if isinstance(elem, str):
                cleaned = _clean_display(elem)
                if cleaned:
                    items.append(cleaned)
        return items
    return []


class ProfileNormalizer:
    """Normalize skills and university names using bilingual taxonomies."""

    def __init__(
        self,
        *,
        skill_taxonomy: Mapping[str, Sequence[str]] | None = None,
        university_taxonomy: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        self._skill_alias_map: dict[str, str] = {}
        if skill_taxonomy:
            for canonical, aliases in skill_taxonomy.items():
                canonical_clean = _clean_display(canonical)
                if not canonical_clean:
                    continue
                self._register_skill_alias(canonical_clean, canonical_clean)
                for alias in aliases:
                    self._register_skill_alias(alias, canonical_clean)

        self._university_alias_map: dict[str, str] = {}
        if university_taxonomy:
            for entry in university_taxonomy:
                raw_en = entry.get("name_en")
                if not isinstance(raw_en, str) or not _clean_display(raw_en):
                    continue
                canonical_en = _clean_display(raw_en)
                candidates = [
                    canonical_en,
                    *_as_str_list(entry.get("name_vi")),
                    *_as_str_list(entry.get("abbreviations")),
                    *_as_str_list(entry.get("aliases")),
                    *_as_str_list(entry.get("code")),
                ]
                for candidate in candidates:
                    self._register_university_alias(candidate, canonical_en)

    def _register_skill_alias(self, alias: str, canonical: str) -> None:
        cleaned = _clean_display(alias)
        if not cleaned:
            return
        self._skill_alias_map[cleaned.casefold()] = canonical
        self._skill_alias_map[_fold_text(cleaned)] = canonical

    def _register_university_alias(self, alias: str, canonical_en: str) -> None:
        cleaned = _clean_display(alias)
        if not cleaned:
            return
        folded = _fold_text(cleaned)
        self._university_alias_map.setdefault(cleaned.casefold(), canonical_en)
        self._university_alias_map.setdefault(folded, canonical_en)
        stripped = _strip_university_prefix(folded)
        if stripped:
            self._university_alias_map.setdefault(stripped, canonical_en)

    def _lookup_skill(self, text: str) -> str | None:
        return self._skill_alias_map.get(text.casefold()) or self._skill_alias_map.get(
            _fold_text(text)
        )

    def normalize_skill(self, raw_skill: str) -> list[str]:
        """Clean prefixes, split comma/semicolon lists, and map to canonical English."""

        results: list[str] = []
        for part in _SKILL_SPLIT.split(raw_skill):
            cleaned = _clean_display(part)
            if not cleaned:
                continue
            mapped = self._lookup_skill(cleaned)
            if mapped is not None:
                results.append(mapped)
                continue
            stripped = _SKILL_PREFIX_PATTERN.sub("", cleaned).strip(" :-–—")
            if not stripped:
                continue
            mapped_stripped = self._lookup_skill(stripped)
            results.append(mapped_stripped if mapped_stripped is not None else stripped)
        return results

    def normalize_skills(self, skills: Sequence[str]) -> list[str]:
        deduped: list[str] = []
        seen: set[str] = set()
        for raw_skill in skills:
            for normalized in self.normalize_skill(raw_skill):
                key = normalized.casefold()
                if key not in seen:
                    seen.add(key)
                    deduped.append(normalized)
        return deduped

    def normalize_institution(self, institution: str | None) -> str | None:
        if institution is None:
            return None
        cleaned = _clean_display(institution)
        if not cleaned:
            return None

        folded = _fold_text(cleaned)
        candidates = [
            cleaned.casefold(),
            folded,
            _strip_university_prefix(folded),
        ]

        # Also check text outside/inside parentheses, e.g. "Đại học Ngoại thương (FTU)".
        without_parens = _clean_display(_PAREN_CONTENT.sub("", cleaned))
        if without_parens:
            folded_wo = _fold_text(without_parens)
            candidates.extend([folded_wo, _strip_university_prefix(folded_wo)])
        for match in _PAREN_CONTENT.findall(cleaned):
            inner = _clean_display(match)
            if inner:
                candidates.append(_fold_text(inner))

        for key in candidates:
            if key in self._university_alias_map:
                return self._university_alias_map[key]
        return cleaned

    def normalize(self, profile: ResumeProfile) -> ResumeProfile:
        normalized_edu: list[Education] = [
            edu.model_copy(update={"institution": self.normalize_institution(edu.institution)})
            for edu in profile.education
        ]
        normalized_mp: MatchingProfile = profile.matching_profile.model_copy(
            update={"skills": self.normalize_skills(profile.matching_profile.skills)}
        )
        return profile.model_copy(
            update={
                "education": normalized_edu,
                "skills": self.normalize_skills(profile.skills),
                "matching_profile": normalized_mp,
            }
        )
