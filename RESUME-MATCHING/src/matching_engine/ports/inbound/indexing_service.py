"""Inbound Port & Application Service for CV indexing (offline & batch)."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from matching_engine.domain.entities.candidate import CandidateRecord, CVProfile
from matching_engine.domain.entities.match_result import IndexResult
from matching_engine.domain.normalization.skill_normalizer import SkillNormalizer
from matching_engine.ports.outbound.candidate_repository import ICandidateRepository
from matching_engine.ports.outbound.encoder_port import ITextEncoderPort
from matching_engine.ports.outbound.taxonomy_repository import ITaxonomyRepository


class IIndexingService(ABC):
    """Inbound Port exposing CV indexing use cases to Driving Adapters (CLI / FastAPI)."""

    @abstractmethod
    def index_cv(self, cv: CVProfile) -> IndexResult:
        """Normalize, encode, and persist a single CVProfile."""

    @abstractmethod
    def index_batch(self, cvs: Sequence[CVProfile]) -> list[IndexResult]:
        """Normalize, batch-encode, and persist multiple CVProfiles."""


class IndexingService(IIndexingService):
    """Orchestrates Domain normalization, Outbound ML encoding, and Repository storage."""

    def __init__(
        self,
        candidate_repository: ICandidateRepository,
        encoder_port: ITextEncoderPort,
        normalizer: SkillNormalizer | None = None,
        taxonomy_repository: ITaxonomyRepository | None = None,
    ) -> None:
        self._candidate_repo = candidate_repository
        self._encoder = encoder_port
        self._normalizer = normalizer
        self._taxonomy_repo = taxonomy_repository

    def _get_normalizer(self) -> SkillNormalizer:
        if self._normalizer is None:
            taxonomy = (
                self._taxonomy_repo.load_taxonomy()
                if self._taxonomy_repo is not None
                else {}
            )
            self._normalizer = SkillNormalizer(taxonomy)
        return self._normalizer

    def index_cv(self, cv: CVProfile) -> IndexResult:
        return self.index_batch((cv,))[0]

    def index_batch(self, cvs: Sequence[CVProfile]) -> list[IndexResult]:
        if not cvs:
            return []

        normalizer = self._get_normalizer()
        normalized_cvs = [normalizer.normalize_cv(cv) for cv in cvs]
        vectors_list = self._encoder.encode_cv_batch(normalized_cvs)

        records = [
            CandidateRecord(profile=norm_cv, vectors=vecs)
            for norm_cv, vecs in zip(normalized_cvs, vectors_list, strict=True)
        ]
        self._candidate_repo.save_batch(records)

        return [IndexResult(cv_id=cv.cv_id, status="indexed") for cv in normalized_cvs]
