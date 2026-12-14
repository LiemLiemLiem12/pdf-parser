"""Strict schema validation with conservative deterministic warnings for JDProfile."""

import re
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from jd_parser.domain.entities.jd_profile import JDProfile
from jd_parser.domain.exceptions import JDSchemaValidationError

_VIETNAMESE_DIACRITICS = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]",
    re.IGNORECASE,
)
_NUMERIC_EXP_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s*(?:\+)?\s*(?:years?|yrs?)?\s*$",
    re.IGNORECASE,
)
_EDUCATION_LEVEL_ALIASES: dict[str, str | None] = {
    "": None,
    "null": None,
    "none": None,
    "n/a": None,
    "na": None,
    "not specified": None,
    "not required": None,
    "any": None,
    "high school": "High School",
    "highschool": "High School",
    "ged": "High School",
    "associate": "Associate",
    "associate's": "Associate",
    "associate degree": "Associate",
    "bachelor": "Bachelor",
    "bachelor's": "Bachelor",
    "bachelor degree": "Bachelor",
    "bachelor's degree": "Bachelor",
    "bs": "Bachelor",
    "ba": "Bachelor",
    "bsc": "Bachelor",
    "undergraduate": "Bachelor",
    "university": "Bachelor",
    "college": "Bachelor",
    "master": "Master",
    "master's": "Master",
    "master degree": "Master",
    "master's degree": "Master",
    "ms": "Master",
    "ma": "Master",
    "msc": "Master",
    "mba": "Master",
    "phd": "PhD",
    "ph.d": "PhD",
    "ph.d.": "PhD",
    "doctorate": "PhD",
    "doctoral": "PhD",
}
_TOP_NULLABLE_SCALARS = (
    "company_name",
    "location",
    "employment_type",
    "summary",
    "education_level",
)
_TOP_LIST_FIELDS = (
    "responsibilities",
    "must_have_skills",
    "nice_to_have_skills",
    "benefits",
)
_MATCHING_LIST_FIELDS = ("must_have_skills", "nice_to_have_skills")


def _coerce_experience_years(value: Any) -> Any:
    if value is None:
        return 0.0
    if isinstance(value, str):
        match = _NUMERIC_EXP_RE.fullmatch(value)
        if match:
            return float(match.group(1))
    return value


def _coerce_education_level(value: Any) -> Any:
    if isinstance(value, str):
        key = " ".join(value.strip().split()).casefold()
        if key in _EDUCATION_LEVEL_ALIASES:
            return _EDUCATION_LEVEL_ALIASES[key]
    return value


def _coerce_string_list(value: Any) -> Any:
    if value is None:
        return []
    if isinstance(value, str):
        cleaned = value.strip()
        return [cleaned] if cleaned else []
    return value


def _format_validation_errors(exc: ValidationError, *, limit: int = 5) -> list[str]:
    formatted: list[str] = []
    for err in exc.errors()[:limit]:
        loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
        msg = str(err.get("msg", "Invalid value"))
        formatted.append(f"{loc}: {msg}")
    return formatted


@dataclass(frozen=True, slots=True)
class ValidationResult:
    profile: JDProfile
    warnings: tuple[str, ...]


class JDValidator:
    """Validate JDProfile v1.0 strictly and emit non-fatal warnings."""

    @staticmethod
    def _coerce_payload(payload: dict[str, Any]) -> dict[str, Any]:
        """Coerce harmless LLM formatting quirks before strict schema validation."""

        data = dict(payload)
        for field in _TOP_NULLABLE_SCALARS:
            data.setdefault(field, None)
        for field in _TOP_LIST_FIELDS:
            data[field] = _coerce_string_list(data.get(field))

        if "min_experience_years" in data or not isinstance(data.get("matching_jd"), dict):
            data["min_experience_years"] = _coerce_experience_years(
                data.get("min_experience_years")
            )
        data["education_level"] = _coerce_education_level(data.get("education_level"))

        raw_matching = data.get("matching_jd")
        if isinstance(raw_matching, dict):
            mp = dict(raw_matching)
            if not mp.get("role_title") and isinstance(data.get("role_title"), str):
                mp["role_title"] = data["role_title"]
            for field in _MATCHING_LIST_FIELDS:
                mp[field] = _coerce_string_list(mp.get(field))

            if mp.get("min_experience_years") is None and "min_experience_years" in data:
                mp["min_experience_years"] = data["min_experience_years"]
            mp["min_experience_years"] = _coerce_experience_years(
                mp.get("min_experience_years")
            )
            if "min_experience_years" not in data:
                data["min_experience_years"] = mp["min_experience_years"]

            if "education_level" not in mp:
                mp["education_level"] = data["education_level"]
            mp["education_level"] = _coerce_education_level(mp.get("education_level"))

            if mp.get("experience_requirements") is None:
                mp["experience_requirements"] = ""

            data["matching_jd"] = mp

        return data

    def validate(self, payload: dict[str, Any]) -> ValidationResult:
        coerced = self._coerce_payload(payload)
        try:
            profile = JDProfile.model_validate(coerced, strict=True)
        except ValidationError as exc:
            raise JDSchemaValidationError(
                context={
                    "validation_error_count": exc.error_count(),
                    "validation_errors": _format_validation_errors(exc),
                }
            ) from exc

        warnings: list[str] = []
        mp = profile.matching_jd
        if not mp.role_title.strip():
            warnings.append("matching_jd.role_title is empty")
        if not mp.must_have_skills and not mp.nice_to_have_skills:
            warnings.append("Both must_have_skills and nice_to_have_skills are empty")
        if not mp.experience_requirements.strip():
            warnings.append("matching_jd.experience_requirements is empty")

        return ValidationResult(profile=profile, warnings=tuple(warnings))

    @staticmethod
    def _has_vietnamese(value: str | None) -> bool:
        return bool(value and _VIETNAMESE_DIACRITICS.search(value))

    def find_non_english_fields(self, profile: JDProfile) -> tuple[str, ...]:
        """Return field paths containing Vietnamese diacritics across all English fields."""

        flagged: list[str] = []
        if self._has_vietnamese(profile.role_title):
            flagged.append("role_title")
        if self._has_vietnamese(profile.employment_type):
            flagged.append("employment_type")
        if self._has_vietnamese(profile.summary):
            flagged.append("summary")

        for idx, item in enumerate(profile.responsibilities):
            if self._has_vietnamese(item):
                flagged.append(f"responsibilities[{idx}]")
        for idx, skill in enumerate(profile.must_have_skills):
            if self._has_vietnamese(skill):
                flagged.append(f"must_have_skills[{idx}]")
        for idx, skill in enumerate(profile.nice_to_have_skills):
            if self._has_vietnamese(skill):
                flagged.append(f"nice_to_have_skills[{idx}]")
        for idx, benefit in enumerate(profile.benefits):
            if self._has_vietnamese(benefit):
                flagged.append(f"benefits[{idx}]")

        mp = profile.matching_jd
        if self._has_vietnamese(mp.role_title):
            flagged.append("matching_jd.role_title")
        for idx, skill in enumerate(mp.must_have_skills):
            if self._has_vietnamese(skill):
                flagged.append(f"matching_jd.must_have_skills[{idx}]")
        for idx, skill in enumerate(mp.nice_to_have_skills):
            if self._has_vietnamese(skill):
                flagged.append(f"matching_jd.nice_to_have_skills[{idx}]")
        if self._has_vietnamese(mp.experience_requirements):
            flagged.append("matching_jd.experience_requirements")

        return tuple(flagged)
