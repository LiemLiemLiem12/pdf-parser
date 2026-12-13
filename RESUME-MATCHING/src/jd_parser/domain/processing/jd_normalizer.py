"""Deterministic post-processing normalization for JD skills and cross-field deduplication."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence

from jd_parser.domain.entities.jd_profile import JDProfile, MatchingJDProfile

_WHITESPACE = re.compile(r"\s+")
_SKILL_SPLIT = re.compile(r"[,;]+")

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
    r"required:\s*|preferred:\s*|nice to have:\s*|"
    r"basic\s+|intermediate\s+|advanced\s+"
    r")+",
    re.IGNORECASE,
)


def _clean_display(text: str) -> str:
    return _WHITESPACE.sub(" ", text.strip())


def _fold_text(text: str) -> str:
    collapsed = _clean_display(text).replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFKD", collapsed)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.casefold()


class JDNormalizer:
    """Normalize JD skills using bilingual taxonomy and deduplicate must-have vs nice-to-have."""

    def __init__(
        self,
        *,
        skill_taxonomy: Mapping[str, Sequence[str]] | None = None,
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

    def _register_skill_alias(self, alias: str, canonical: str) -> None:
        cleaned = _clean_display(alias)
        if not cleaned:
            return
        self._skill_alias_map[cleaned.casefold()] = canonical
        self._skill_alias_map[_fold_text(cleaned)] = canonical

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

    def normalize_skills(
        self,
        skills: Sequence[str],
        *,
        exclude_keys: set[str] | None = None,
    ) -> list[str]:
        deduped: list[str] = []
        seen: set[str] = set(exclude_keys) if exclude_keys else set()
        for raw_skill in skills:
            for normalized in self.normalize_skill(raw_skill):
                key = normalized.casefold()
                if key not in seen:
                    seen.add(key)
                    deduped.append(normalized)
        return deduped

    def normalize(self, profile: JDProfile) -> JDProfile:
        top_must = self.normalize_skills(profile.must_have_skills)
        top_must_keys = {s.casefold() for s in top_must}
        top_nice = self.normalize_skills(
            profile.nice_to_have_skills,
            exclude_keys=top_must_keys,
        )

        mp = profile.matching_jd
        mp_must = self.normalize_skills(mp.must_have_skills)
        mp_must_keys = {s.casefold() for s in mp_must}
        mp_nice = self.normalize_skills(
            mp.nice_to_have_skills,
            exclude_keys=mp_must_keys,
        )

        normalized_mp: MatchingJDProfile = mp.model_copy(
            update={
                "role_title": _clean_display(mp.role_title),
                "must_have_skills": mp_must,
                "nice_to_have_skills": mp_nice,
                "experience_requirements": _clean_display(mp.experience_requirements),
            }
        )
        return profile.model_copy(
            update={
                "role_title": _clean_display(profile.role_title),
                "must_have_skills": top_must,
                "nice_to_have_skills": top_nice,
                "matching_jd": normalized_mp,
            }
        )
