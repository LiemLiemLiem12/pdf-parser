"""Thin Bridge mapping JDProfile.matching_jd to JobDescriptionPayload."""

import hashlib
import re
from pathlib import Path

from jd_parser.domain.entities.jd_profile import JDProfile
from jd_parser.domain.entities.matching_bridge import JobDescriptionPayload

_SAFE_STEM = re.compile(r"[^A-Za-z0-9_-]+")


def generate_jd_id(
    *,
    source_name: str | None = None,
    role_title: str | None = None,
    seed_text: str | None = None,
) -> str:
    """Generate a deterministic, non-empty jd_id from filename/role and/or content hash."""

    digest_source = f"{source_name or ''}:{role_title or ''}:{seed_text or ''}".encode()
    short_hash = hashlib.sha256(digest_source).hexdigest()[:8]

    label = Path(source_name).stem if source_name else (role_title or "")
    safe_label = _SAFE_STEM.sub("_", label).strip("_")
    if safe_label:
        return f"JD_{safe_label}_{short_hash}"
    return f"JD_{short_hash}"


def _dedupe_skills(skills: list[str], *, exclude_keys: set[str] | None = None) -> tuple[str, ...]:
    deduped: list[str] = []
    seen: set[str] = set(exclude_keys) if exclude_keys else set()
    for raw_skill in skills:
        cleaned = raw_skill.strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            deduped.append(cleaned)
    return tuple(deduped)


class JobDescriptionMapper:
    """Map validated JDProfile v1.0 into JobDescriptionPayload for matching_engine."""

    def to_matching_payload(
        self,
        profile: JDProfile,
        *,
        jd_id: str | None = None,
        source_name: str | None = None,
        seed_text: str | None = None,
    ) -> JobDescriptionPayload:
        mp = profile.matching_jd
        resolved_jd_id = (
            jd_id.strip()
            if jd_id and jd_id.strip()
            else generate_jd_id(
                source_name=source_name,
                role_title=mp.role_title.strip(),
                seed_text=seed_text,
            )
        )

        must_have = _dedupe_skills(mp.must_have_skills)
        must_keys = {s.casefold() for s in must_have}
        nice_to_have = _dedupe_skills(mp.nice_to_have_skills, exclude_keys=must_keys)

        min_exp_years = round(max(0.0, float(mp.min_experience_years)), 1)

        return JobDescriptionPayload(
            jd_id=resolved_jd_id,
            role_title=mp.role_title.strip(),
            must_have_skills=must_have,
            nice_to_have_skills=nice_to_have,
            min_experience_years=min_exp_years,
            education_level=mp.education_level,
            experience_requirements=mp.experience_requirements.strip(),
        )
