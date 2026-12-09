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
from matching_engine.domain.scoring.metrics import (
    condensed_ndcg_at_k,
    condensed_reciprocal_rank,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from matching_engine.ports.inbound.matching_service import IMatchingService
from matching_engine.ports.outbound.candidate_repository import ICandidateRepository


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
        judged_only: bool = False,
    ) -> EvaluationReport:
        """Compute NDCG@K, MRR, Recall@K and Condensed metrics across JDs and labeled pairs."""


class EvaluationService(IEvaluationService):
    """Orchestrates MatchingService queries and aggregates Domain IR metrics."""

    def __init__(
        self,
        matching_service: IMatchingService,
        min_relevant_grade: int = 2,
        candidate_repository: ICandidateRepository | None = None,
    ) -> None:
        self._matching_service = matching_service
        self._min_relevant_grade = min_relevant_grade
        self._candidate_repo = candidate_repository

    def evaluate(
        self,
        jds: Sequence[JobDescription],
        pairs: Sequence[EvaluationPair],
        k: int = 10,
        coarse_top_n: int = 50,
        use_reranker: bool = False,
        judged_only: bool = False,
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

        repo_count = self._candidate_repo.count() if self._candidate_repo is not None else 0
        per_jd: list[JDQueryEvaluation] = []
        total_evaluated_pairs = 0

        for jd_id in sorted(grades_by_jd.keys()):
            jd = jd_by_id[jd_id]
            grade_map = grades_by_jd[jd_id]
            if judged_only:
                matches = self._matching_service.match(
                    jd=jd,
                    top_k=len(grade_map),
                    coarse_top_n=len(grade_map),
                    use_reranker=use_reranker,
                    candidate_cv_ids=set(grade_map.keys()),
                )
            else:
                full_k = max(k, len(grade_map)) if use_reranker else max(k, len(grade_map), repo_count)
                matches = self._matching_service.match(
                    jd=jd,
                    top_k=full_k,
                    coarse_top_n=max(coarse_top_n, full_k),
                    use_reranker=use_reranker,
                )
            ranked_cv_ids = [m.cv_id for m in matches]

            has_positive_labels = any(
                grade >= self._min_relevant_grade for grade in grade_map.values()
            )
            has_graded_gain = any(grade >= 1 for grade in grade_map.values())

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
            q_cond_ndcg = condensed_ndcg_at_k(ranked_cv_ids, grade_map, k=k)
            q_cond_rr = condensed_reciprocal_rank(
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
                    condensed_ndcg_at_k=q_cond_ndcg,
                    condensed_reciprocal_rank=q_cond_rr,
                    has_positive_labels=has_positive_labels,
                    has_graded_gain=has_graded_gain,
                )
            )
            total_evaluated_pairs += len(grade_map)

        query_count = len(per_jd)
        graded_queries = [x for x in per_jd if x.has_graded_gain]
        positive_queries = [x for x in per_jd if x.has_positive_labels]

        mean_ndcg = (
            sum(x.ndcg_at_k for x in graded_queries) / len(graded_queries)
            if graded_queries
            else 0.0
        )
        mean_cond_ndcg = (
            sum(x.condensed_ndcg_at_k for x in graded_queries) / len(graded_queries)
            if graded_queries
            else 0.0
        )
        mrr = (
            sum(x.reciprocal_rank for x in positive_queries) / len(positive_queries)
            if positive_queries
            else 0.0
        )
        mean_cond_mrr = (
            sum(x.condensed_reciprocal_rank for x in positive_queries) / len(positive_queries)
            if positive_queries
            else 0.0
        )
        mean_recall = (
            sum(x.recall_at_k for x in positive_queries) / len(positive_queries)
            if positive_queries
            else 0.0
        )

        return EvaluationReport(
            k=k,
            num_queries=query_count,
            num_pairs=total_evaluated_pairs,
            ndcg_at_k=mean_ndcg,
            mrr=mrr,
            recall_at_k=mean_recall,
            condensed_ndcg_at_k=mean_cond_ndcg,
            condensed_mrr=mean_cond_mrr,
            num_queries_with_positives=len(positive_queries),
            num_queries_with_graded_gain=len(graded_queries),
            evaluation_mode="judged_only" if judged_only else "full_corpus",
            per_jd_results=tuple(per_jd),
        )
