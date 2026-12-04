"""Formatting helpers converting CVProfile / JobDescription fields into text inputs for ML models."""

from matching_engine.domain.entities.candidate import CVProfile
from matching_engine.domain.entities.job_description import JobDescription


def format_cv_triplet(cv: CVProfile) -> tuple[str, str, str]:
    """Return `(skills_text, experience_text, role_text)` for Bi-Encoder input."""
    skills_text = ", ".join(cv.skills) if cv.skills else cv.role_title
    experience_text = cv.experience_summary if cv.experience_summary else skills_text
    role_text = cv.role_title if cv.role_title else skills_text
    return (skills_text or "unknown", experience_text or "unknown", role_text or "unknown")


def format_jd_triplet(jd: JobDescription) -> tuple[str, str, str]:
    """Return `(skills_text, experience_text, role_text)` for Bi-Encoder input."""
    skills_text = ", ".join(jd.all_skills) if jd.all_skills else jd.role_title
    experience_text = (
        jd.experience_requirements if jd.experience_requirements else skills_text
    )
    role_text = jd.role_title if jd.role_title else skills_text
    return (skills_text or "unknown", experience_text or "unknown", role_text or "unknown")


def format_rerank_pair(jd: JobDescription, cv: CVProfile) -> tuple[str, str]:
    """Build `(query_text, candidate_text)` pair for Cross-Encoder reranking."""
    jd_text = (
        f"Role: {jd.role_title}\n"
        f"Must-have skills: {', '.join(jd.must_have_skills)}\n"
        f"Nice-to-have skills: {', '.join(jd.nice_to_have_skills)}\n"
        f"Min experience: {jd.min_experience_years:.1f} years\n"
        f"Requirements: {jd.experience_requirements}"
    )
    cv_text = (
        f"Role: {cv.role_title}\n"
        f"Skills: {', '.join(cv.skills)}\n"
        f"Experience: {cv.experience_years:.1f} years\n"
        f"Summary: {cv.experience_summary}"
    )
    return jd_text, cv_text
