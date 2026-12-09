"""Hard constraint evaluation (experience years & education level) in Pure Python."""

from dataclasses import dataclass

from matching_engine.domain.entities.candidate import CVProfile
from matching_engine.domain.entities.job_description import JobDescription

_EDUCATION_RANKS: dict[str, int] = {
    "high school": 1,
    "thpt": 1,
    "trung học": 1,
    "associate": 2,
    "college": 2,
    "diploma": 2,
    "cao đẳng": 2,
    "trung cấp": 2,
    "bachelor": 3,
    "bachelor's": 3,
    "bs": 3,
    "ba": 3,
    "bsc": 3,
    "beng": 3,
    "b.eng": 3,
    "engineer": 3,
    "cử nhân": 3,
    "đại học": 3,
    "kỹ sư": 3,
    "master": 4,
    "master's": 4,
    "ms": 4,
    "msc": 4,
    "ma": 4,
    "mba": 4,
    "thạc sĩ": 4,
    "phd": 5,
    "ph.d": 5,
    "doctorate": 5,
    "doctor": 5,
    "tiến sĩ": 5,
}


def _education_rank(level: str | None) -> int | None:
    if not level:
        return None
    normalized = " ".join(level.strip().split()).casefold()
    if normalized in _EDUCATION_RANKS:
        return _EDUCATION_RANKS[normalized]
    for token, rank in _EDUCATION_RANKS.items():
        if token in normalized:
            return rank
    return None


@dataclass(frozen=True, slots=True)
class ConstraintEvaluation:
    """Computed penalty multiplier P_constraints in (0, 1] and human-readable notes."""

    penalty: float
    notes: tuple[str, ...]


class ConstraintEvaluator:
    """Evaluates hard constraints between a CVProfile and a JobDescription."""

    def __init__(
        self,
        min_experience_penalty_floor: float = 0.30,
        education_mismatch_penalty: float = 0.90,
        missing_education_penalty: float = 0.95,
    ) -> None:
        if not (0.0 < min_experience_penalty_floor <= 1.0):
            raise ValueError("min_experience_penalty_floor must be in (0, 1].")
        if not (0.0 < education_mismatch_penalty <= 1.0):
            raise ValueError("education_mismatch_penalty must be in (0, 1].")
        if not (0.0 < missing_education_penalty <= 1.0):
            raise ValueError("missing_education_penalty must be in (0, 1].")

        self._min_exp_floor = min_experience_penalty_floor
        self._edu_mismatch = education_mismatch_penalty
        self._missing_edu = missing_education_penalty

    def evaluate(self, cv: CVProfile, jd: JobDescription) -> ConstraintEvaluation:
        penalty = 1.0
        notes: list[str] = []

        # 1. Kiểm tra số năm kinh nghiệm tối thiểu
        req_exp = jd.min_experience_years
        cv_exp = cv.experience_years
        if req_exp <= 0.0:
            notes.append(
                f"No minimum experience required (candidate: {cv_exp:.1f} years)"
            )
        elif cv_exp >= req_exp:
            notes.append(
                f"Meets experience requirement ({cv_exp:.1f} >= {req_exp:.1f} years)"
            )
        else:
            ratio = cv_exp / req_exp
            exp_factor = max(self._min_exp_floor, ratio)
            penalty *= exp_factor
            notes.append(
                f"Insufficient experience ({cv_exp:.1f} < {req_exp:.1f} years, "
                f"adjustment factor {exp_factor:.2f})"
            )

        # 2. Kiểm tra trình độ học vấn (nếu JD có yêu cầu)
        req_edu_rank = _education_rank(jd.education_level)
        if req_edu_rank is not None:
            cv_edu_rank = _education_rank(cv.education_level)
            if cv_edu_rank is None:
                penalty *= self._missing_edu
                notes.append(
                    f"Education level not specified compared to requirement ({jd.education_level})"
                )
            elif cv_edu_rank < req_edu_rank:
                penalty *= self._edu_mismatch
                notes.append(
                    f"Education level below requirement ({cv.education_level} < {jd.education_level})"
                )

        clamped_penalty = max(1e-4, min(1.0, penalty))
        return ConstraintEvaluation(penalty=clamped_penalty, notes=tuple(notes))
