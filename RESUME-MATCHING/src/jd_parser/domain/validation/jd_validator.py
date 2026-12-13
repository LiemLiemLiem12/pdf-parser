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


@dataclass(frozen=True, slots=True)
class ValidationResult:
    profile: JDProfile
    warnings: tuple[str, ...]


class JDValidator:
    """Validate JDProfile v1.0 strictly and emit non-fatal warnings."""

    def validate(self, payload: dict[str, Any]) -> ValidationResult:
        try:
            profile = JDProfile.model_validate(payload, strict=True)
        except ValidationError as exc:
            raise JDSchemaValidationError(
                context={"validation_error_count": exc.error_count()}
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
