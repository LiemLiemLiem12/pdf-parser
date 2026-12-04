"""Outbound Port for Stage-3 Cross-Encoder candidate reranking."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from matching_engine.domain.entities.candidate import CVProfile
from matching_engine.domain.entities.job_description import JobDescription


class IRerankerPort(ABC):
    """Contract abstracting Cross-Encoder reranking (e.g., BAAI/bge-reranker-v2-m3)."""

    @abstractmethod
    def rerank(
        self,
        jd: JobDescription,
        candidates: Sequence[CVProfile],
    ) -> list[float]:
        """Return relevance scores normalized to [0.0, 1.0] aligned with `candidates`."""
