"""Pure Python in-memory FakeCandidateRepository for fast unit tests without GPU/FAISS."""

import math
from collections.abc import Sequence

from matching_engine.domain.entities.candidate import (
    CandidateRecord,
    MultiVector,
    RetrievedCandidate,
    SearchWeights,
)
from matching_engine.ports.outbound.candidate_repository import ICandidateRepository


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return sum(x * y for x, y in zip(a, b, strict=True)) / (norm_a * norm_b)


class FakeCandidateRepository(ICandidateRepository):
    """Deterministic pure-Python repository used in Domain/Service unit tests."""

    def __init__(self) -> None:
        self._records: dict[str, CandidateRecord] = {}

    def save(self, record: CandidateRecord) -> None:
        self._records[record.profile.cv_id] = record

    def save_batch(self, records: Sequence[CandidateRecord]) -> int:
        deduped = {rec.profile.cv_id: rec for rec in records}
        self._records.update(deduped)
        return len(deduped)

    def search_similar(
        self,
        query_vectors: MultiVector,
        top_k: int = 50,
        weights: SearchWeights = SearchWeights(),
    ) -> list[RetrievedCandidate]:
        if top_k <= 0 or not self._records:
            return []

        scored: list[RetrievedCandidate] = []
        for rec in self._records.values():
            score = (
                weights.skills * _cosine(query_vectors.skills, rec.vectors.skills)
                + weights.experience * _cosine(query_vectors.experience, rec.vectors.experience)
                + weights.role * _cosine(query_vectors.role, rec.vectors.role)
            )
            scored.append(
                RetrievedCandidate(
                    profile=rec.profile,
                    vectors=rec.vectors,
                    coarse_score=score,
                )
            )
        scored.sort(key=lambda item: item.coarse_score, reverse=True)
        return scored[:top_k]

    def get_by_id(self, cv_id: str) -> CandidateRecord | None:
        return self._records.get(cv_id)

    def delete(self, cv_id: str) -> bool:
        return self._records.pop(cv_id, None) is not None

    def count(self) -> int:
        return len(self._records)
