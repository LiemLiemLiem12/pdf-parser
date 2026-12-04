"""Pure Python Skill & Entity Normalizer using a canonical taxonomy dictionary."""

from collections.abc import Mapping, Sequence

from matching_engine.domain.entities.candidate import CVProfile
from matching_engine.domain.entities.job_description import JobDescription


def _clean_key(raw: str) -> str:
    return " ".join(raw.strip().split()).casefold()


def _clean_display(raw: str) -> str:
    return " ".join(raw.strip().split())


class SkillNormalizer:
    """Maps skill aliases/abbreviations to canonical skill names."""

    def __init__(self, taxonomy: Mapping[str, Sequence[str]] | None = None) -> None:
        self._alias_to_canonical: dict[str, str] = {}
        if taxonomy:
            for canonical, aliases in taxonomy.items():
                canonical_clean = _clean_display(canonical)
                if not canonical_clean:
                    continue
                self._alias_to_canonical[_clean_key(canonical_clean)] = canonical_clean
                for alias in aliases:
                    alias_key = _clean_key(alias)
                    if alias_key:
                        self._alias_to_canonical[alias_key] = canonical_clean

    @property
    def alias_count(self) -> int:
        return len(self._alias_to_canonical)

    def normalize_skill(self, skill: str) -> str:
        cleaned = _clean_display(skill)
        if not cleaned:
            return ""
        return self._alias_to_canonical.get(_clean_key(cleaned), cleaned)

    def normalize_skills(self, skills: Sequence[str]) -> tuple[str, ...]:
        deduped: dict[str, str] = {}
        for raw_skill in skills:
            canonical = self.normalize_skill(raw_skill)
            if not canonical:
                continue
            key = canonical.casefold()
            if key not in deduped:
                deduped[key] = canonical
        return tuple(deduped.values())

    def normalize_cv(self, cv: CVProfile) -> CVProfile:
        return CVProfile(
            cv_id=_clean_display(cv.cv_id),
            role_title=_clean_display(cv.role_title),
            skills=self.normalize_skills(cv.skills),
            experience_years=cv.experience_years,
            education_level=(
                _clean_display(cv.education_level)
                if cv.education_level is not None and _clean_display(cv.education_level)
                else None
            ),
            experience_summary=_clean_display(cv.experience_summary),
        )

    def normalize_jd(self, jd: JobDescription) -> JobDescription:
        must_have = self.normalize_skills(jd.must_have_skills)
        must_have_keys = {s.casefold() for s in must_have}
        nice_to_have = tuple(
            s
            for s in self.normalize_skills(jd.nice_to_have_skills)
            if s.casefold() not in must_have_keys
        )
        return JobDescription(
            jd_id=_clean_display(jd.jd_id),
            role_title=_clean_display(jd.role_title),
            must_have_skills=must_have,
            nice_to_have_skills=nice_to_have,
            min_experience_years=jd.min_experience_years,
            education_level=(
                _clean_display(jd.education_level)
                if jd.education_level is not None and _clean_display(jd.education_level)
                else None
            ),
            experience_requirements=_clean_display(jd.experience_requirements),
        )
