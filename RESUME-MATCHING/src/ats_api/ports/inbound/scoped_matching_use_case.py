"""Inbound Port for Scoped Resume Matching & Ranking."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from matching_engine.domain.entities.candidate import SearchWeights


@dataclass(frozen=True, slots=True)
class ScopedMatchOutcome:
    internship_batch_id: str
    position_id: str
    jd_id: str
    total_candidates_in_scope: int
    returned_count: int
    matched_at_utc: str
    use_reranker: bool
    weights_used: dict[str, float]
    results: tuple[dict[str, Any], ...]


class IScopedMatchingUseCase(ABC):
    """Inbound Port for matching candidates inside a `{batch_id}/{position_id}` scope."""

    @abstractmethod
    def match_scope(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
        top_k: int = 10,
        coarse_top_n: int = 50,
        use_reranker: bool = False,
        weights_override: SearchWeights | None = None,
        candidate_cv_ids: Sequence[str] | None = None,
        min_score: float | None = None,
        include_profile_summary: bool = True,
        strict_non_empty: bool = False,
    ) -> ScopedMatchOutcome:
        """Run matching using persisted `jd.json` and `candidates.faiss` in the scope."""

    @abstractmethod
    def get_latest_match(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
    ) -> ScopedMatchOutcome:
        """Read latest persisted match snapshot for the scope."""

    @abstractmethod
    def explain_candidate_match(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
        cv_id: str,
        use_reranker: bool = False,
        include_profile_summary: bool = True,
    ) -> dict[str, Any]:
        """Score and explain a single candidate against the scoped JD."""
