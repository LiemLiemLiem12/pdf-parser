"""Deterministic ML fakes (`FakeEncoder`, `FakeReranker`) for fast tests without GPU."""

from collections.abc import Mapping, Sequence

from matching_engine.domain.entities.candidate import CVProfile
from matching_engine.domain.entities.job_description import JobDescription
from matching_engine.driven.ml.hashing_encoder_adapter import HashingEncoderAdapter
from matching_engine.ports.outbound.reranker_port import IRerankerPort


class FakeEncoder(HashingEncoderAdapter):
    """Fast deterministic Pure-Python ITextEncoderPort implementation for tests."""


class FakeReranker(IRerankerPort):
    """Deterministic IRerankerPort returning pre-configured or lexical overlap scores."""

    def __init__(self, fixed_scores: Mapping[str, float] | None = None) -> None:
        self._fixed_scores = dict(fixed_scores or {})
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def rerank(
        self,
        jd: JobDescription,
        candidates: Sequence[CVProfile],
    ) -> list[float]:
        self.calls.append((jd.jd_id, tuple(c.cv_id for c in candidates)))
        jd_skills = {s.casefold() for s in jd.all_skills}
        scores: list[float] = []
        for cv in candidates:
            if cv.cv_id in self._fixed_scores:
                scores.append(self._fixed_scores[cv.cv_id])
            elif jd_skills:
                overlap = sum(1 for s in cv.skills if s.casefold() in jd_skills)
                scores.append(min(1.0, overlap / len(jd_skills)))
            else:
                scores.append(0.5)
        return scores
