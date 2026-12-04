"""Outbound repository contract for persisting and searching candidate vectors."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from matching_engine.domain.entities.candidate import (
    CandidateRecord,
    MultiVector,
    RetrievedCandidate,
    SearchWeights,
)


class ICandidateRepository(ABC):
    """Outbound Port abstracting candidate vector + metadata storage."""

    @abstractmethod
    def save(self, record: CandidateRecord) -> None:
        """Insert or update (upsert) a single candidate record."""

    @abstractmethod
    def save_batch(self, records: Sequence[CandidateRecord]) -> int:
        """Insert or update multiple candidate records and return saved count."""

    @abstractmethod
    def search_similar(
        self,
        query_vectors: MultiVector,
        top_k: int = 50,
        weights: SearchWeights = SearchWeights(),
    ) -> list[RetrievedCandidate]:
        """Retrieve top-K candidates ranked by weighted multi-vector similarity."""

    @abstractmethod
    def get_by_id(self, cv_id: str) -> CandidateRecord | None:
        """Fetch a stored candidate record by cv_id, or None if not found."""

    @abstractmethod
    def delete(self, cv_id: str) -> bool:
        """Delete a candidate by cv_id; return True if existed and removed."""

    @abstractmethod
    def count(self) -> int:
        """Return total number of indexed candidates."""
