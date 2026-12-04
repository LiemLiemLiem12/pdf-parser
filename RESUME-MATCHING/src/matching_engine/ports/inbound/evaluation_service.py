"""Inbound Port & Application Service for offline ranking evaluation (NDCG@K, MRR, Recall@K)."""

from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Sequence

from matching_engine.domain.entities.evaluation import (
    EvaluationPair,
    EvaluationReport,
    JDQueryEvaluation,
)
from matching_engine.domain.entities.job_description import JobDescription
from matching_engine.domain.exceptions import EvaluationDataError
from matching_engine.domain.scoring.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from matching_engine.ports.inbound.matching_service import IMatchingService


class IEvaluationService(ABC):
    """Inbound Port exposing offline Golden Dataset evaluation."""

    @abstractmethod
    def evaluate(
        self,
        jds: Sequence[JobDescription],
        pairs: Sequence[EvaluationPair],
        k: int = 10,
        coarse_top_n: int = 50,
        use_reranker: bool = False,
    ) -> EvaluationReport:
        """Compute NDCG@K, MRR, and Recall@K across a set of JDs and labeled pairs."""


class EvaluationService(IEvaluationService):
    """Orchestrates MatchingService queries and aggregates Domain IR metrics."""

    def __init__(
        self,
        matching_service: IMatchingService,
        min_relevant_grade: int = 2,
    ) -> None:
        self._matching_service = matching_service
        self._min_relevant_grade = min_relevant_grade

    def evaluate(
        self,
        jds: Sequence[JobDescription],
        pairs: Sequence[EvaluationPair],
        k: int = 10,
        coarse_top_n: int = 50,
        use_reranker: bool = False,
    ) -> EvaluationReport:
        if k <= 0:
            raise EvaluationDataError("Evaluation cutoff `k` must be a positive integer.")
        if not pairs:
            raise EvaluationDataError("Danh sách cặp đánh giá (evaluation pairs) đang rỗng.")

        jd_by_id = {jd.jd_id: jd for jd in jds}
        grades_by_jd: dict[str, dict[str, int]] = defaultdict(dict)
        for pair in pairs:
            grades_by_jd[pair.jd_id][pair.cv_id] = pair.ground_truth.relevance_grade

        missing_jds = sorted(jd_id for jd_id in grades_by_jd if jd_id not in jd_by_id)
        if missing_jds:
            raise EvaluationDataError(
                f"Không tìm thấy dữ liệu JobDescription cho các jd_id: {', '.join(missing_jds)}"
            )

        per_jd: list[JDQueryEvaluation] = []
        total_evaluated_pairs = 0

        for jd_id in sorted(grades_by_jd.keys()):
            jd = jd_by_id[jd_id]
            grade_map = grades_by_jd[jd_id]
            matches = self._matching_service.match(
                jd=jd,
                top_k=max(k, len(grade_map)),
                coarse_top_n=max(coarse_top_n, k, len(grade_map)),
                use_reranker=use_reranker,
            )
            ranked_cv_ids = [m.cv_id for m in matches]

            q_ndcg = ndcg_at_k(ranked_cv_ids, grade_map, k=k)
            q_rr = reciprocal_rank(
                ranked_cv_ids[:k],
                grade_map,
                min_relevant_grade=self._min_relevant_grade,
            )
            q_recall = recall_at_k(
                ranked_cv_ids,
                grade_map,
                k=k,
                min_relevant_grade=self._min_relevant_grade,
            )
            per_jd.append(
                JDQueryEvaluation(
                    jd_id=jd_id,
                    ndcg_at_k=q_ndcg,
                    reciprocal_rank=q_rr,
                    recall_at_k=q_recall,
                    evaluated_pairs=len(grade_map),
                )
            )
            total_evaluated_pairs += len(grade_map)

        query_count = len(per_jd)
        mean_ndcg = sum(x.ndcg_at_k for x in per_jd) / query_count
        mrr = sum(x.reciprocal_rank for x in per_jd) / query_count
        mean_recall = sum(x.recall_at_k for x in per_jd) / query_count

        return EvaluationReport(
            k=k,
            num_queries=query_count,
            num_pairs=total_evaluated_pairs,
            ndcg_at_k=mean_ndcg,
            mrr=mrr,
            recall_at_k=mean_recall,
            per_jd_results=tuple(per_jd),
        )
