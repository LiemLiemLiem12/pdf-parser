"""Thin Bridge mapping ResumeProfile.matching_profile to CVProfilePayload."""

import hashlib
import re
from pathlib import Path

from pdf_parser.domain.entities.matching_bridge import CVProfilePayload
from pdf_parser.domain.entities.resume_profile import ResumeProfile

_SAFE_STEM = re.compile(r"[^A-Za-z0-9_-]+")


def generate_cv_id(
    *,
    source_name: str | None = None,
    seed_text: str | None = None,
) -> str:
    """Generate a deterministic, non-empty cv_id from filename and/or content hash."""

    digest_source = f"{source_name or ''}:{seed_text or ''}".encode()
    short_hash = hashlib.sha256(digest_source).hexdigest()[:8]

    if source_name:
        stem = Path(source_name).stem
        safe_stem = _SAFE_STEM.sub("_", stem).strip("_")
        if safe_stem:
            return f"CV_{safe_stem}_{short_hash}"
    return f"CV_{short_hash}"


class CVProfileMapper:
    """Map validated ResumeProfile v2.0 into CVProfilePayload for matching_engine."""

    def to_matching_payload(
        self,
        profile: ResumeProfile,
        *,
        cv_id: str | None = None,
        source_name: str | None = None,
        seed_text: str | None = None,
    ) -> CVProfilePayload:
        resolved_cv_id = (
            cv_id.strip()
            if cv_id and cv_id.strip()
            else generate_cv_id(source_name=source_name, seed_text=seed_text)
        )
        mp = profile.matching_profile

        deduped_skills: list[str] = []
        seen: set[str] = set()
        for raw_skill in mp.skills:
            cleaned = raw_skill.strip()
            if not cleaned:
                continue
            key = cleaned.casefold()
            if key not in seen:
                seen.add(key)
                deduped_skills.append(cleaned)

        exp_years = round(max(0.0, float(mp.experience_years)), 1)

        return CVProfilePayload(
            cv_id=resolved_cv_id,
            role_title=mp.role_title.strip(),
            skills=tuple(deduped_skills),
            experience_years=exp_years,
            education_level=mp.education_level,
            experience_summary=mp.experience_summary.strip(),
        )
