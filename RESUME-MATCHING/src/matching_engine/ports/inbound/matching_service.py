"""Inbound Port & Application Service for CV-JD semantic matching and ranking."""

from abc import ABC, abstractmethod

from matching_engine.domain.entities.job_description import JobDescription
from matching_engine.domain.entities.match_result import MatchResult
from matching_engine.domain.normalization.skill_normalizer import SkillNormalizer
from matching_engine.domain.scoring.hybrid_scorer import CandidateScoreDetail, HybridScorer
from matching_engine.ports.outbound.candidate_repository import ICandidateRepository
from matching_engine.ports.outbound.encoder_port import ITextEncoderPort
from matching_engine.ports.outbound.reranker_port import IRerankerPort
from matching_engine.ports.outbound.taxonomy_repository import ITaxonomyRepository


class IMatchingService(ABC):
    """Inbound Port exposing candidate matching & ranking use cases."""

    @abstractmethod
    def match(
        self,
        jd: JobDescription,
        top_k: int = 10,
        coarse_top_n: int = 50,
        use_reranker: bool = False,
    ) -> list[MatchResult]:
        """Execute Two-Stage Retrieval & Hybrid Ranking for a JobDescription."""


class MatchingService(IMatchingService):
    """Orchestrates Domain normalization/scoring with Outbound Encoder, Repo & Reranker."""

    def __init__(
        self,
        candidate_repository: ICandidateRepository,
        encoder_port: ITextEncoderPort,
        scorer: HybridScorer | None = None,
        normalizer: SkillNormalizer | None = None,
        taxonomy_repository: ITaxonomyRepository | None = None,
        reranker_port: IRerankerPort | None = None,
    ) -> None:
        self._candidate_repo = candidate_repository
        self._encoder = encoder_port
        self._scorer = scorer or HybridScorer()
        self._normalizer = normalizer
        self._taxonomy_repo = taxonomy_repository
        self._reranker = reranker_port

    def _get_normalizer(self) -> SkillNormalizer:
        if self._normalizer is None:
            taxonomy = (
                self._taxonomy_repo.load_taxonomy()
                if self._taxonomy_repo is not None
                else {}
            )
            self._normalizer = SkillNormalizer(taxonomy)
        return self._normalizer

    def match(
        self,
        jd: JobDescription,
        top_k: int = 10,
        coarse_top_n: int = 50,
        use_reranker: bool = False,
    ) -> list[MatchResult]:
        if top_k <= 0:
            return []

        normalizer = self._get_normalizer()
        norm_jd = normalizer.normalize_jd(jd)
        jd_vectors = self._encoder.encode_jd(norm_jd)

        # Giai đoạn 1: Coarse Retrieval qua Outbound Repository (.faiss ở Giai đoạn 1)
        pool_limit = max(coarse_top_n, top_k)
        retrieved = self._candidate_repo.search_similar(
            query_vectors=jd_vectors,
            top_k=pool_limit,
            weights=self._scorer.weights,
        )
        if not retrieved:
            return []

        # Giai đoạn 2: Chấm điểm Hybrid Multi-Field & Phạt điều kiện cứng (Domain)
        prelim_scored = [
            (
                cand,
                self._scorer.score_candidate(
                    jd=norm_jd,
                    jd_vectors=jd_vectors,
                    cv=cand.profile,
                    cv_vectors=cand.vectors,
                ),
            )
            for cand in retrieved
        ]
        prelim_scored.sort(key=lambda pair: (-pair[1].total_score, pair[1].cv_id))

        # Giai đoạn 3 (Tùy chọn): Cross-Encoder Rerank trên nhóm ứng viên dẫn đầu
        final_details: list[CandidateScoreDetail]
        if use_reranker:
            if self._reranker is None:
                raise RuntimeError(
                    "Đã bật chế độ `use_reranker=True` nhưng chưa cấu hình `IRerankerPort`."
                )
            rerank_window = min(len(prelim_scored), max(top_k * 2, 20))
            head = prelim_scored[:rerank_window]
            tail = prelim_scored[rerank_window:]

            rerank_scores = self._reranker.rerank(
                jd=norm_jd,
                candidates=[cand.profile for cand, _ in head],
            )
            rescored_head = [
                self._scorer.score_candidate(
                    jd=norm_jd,
                    jd_vectors=jd_vectors,
                    cv=cand.profile,
                    cv_vectors=cand.vectors,
                    rerank_score=r_score,
                )
                for (cand, _), r_score in zip(head, rerank_scores, strict=True)
            ]
            final_details = rescored_head + [detail for _, detail in tail]
            final_details.sort(key=lambda item: (-item.total_score, item.cv_id))
        else:
            final_details = [detail for _, detail in prelim_scored]

        return [
            MatchResult(
                jd_id=norm_jd.jd_id,
                cv_id=detail.cv_id,
                rank=rank_idx,
                total_score=detail.total_score,
                score_breakdown=detail.breakdown,
                explanation=detail.explanation,
            )
            for rank_idx, detail in enumerate(final_details[:top_k], start=1)
        ]
