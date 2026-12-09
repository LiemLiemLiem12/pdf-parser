"""Pure Python Information Retrieval ranking metrics: NDCG@K, MRR, Recall@K."""

import math
from collections.abc import Mapping, Sequence


def dcg_at_k(relevances: Sequence[int], k: int) -> float:
    """Compute Discounted Cumulative Gain at K using graded gain (2^rel - 1)."""
    if k <= 0 or not relevances:
        return 0.0
    total = 0.0
    for idx, rel in enumerate(relevances[:k]):
        gain = (2**rel) - 1
        discount = math.log2(idx + 2)
        total += gain / discount
    return total


def ndcg_at_k(
    ranked_cv_ids: Sequence[str],
    grade_by_cv_id: Mapping[str, int],
    k: int,
) -> float:
    """Compute Normalized Discounted Cumulative Gain (NDCG@K) for relevance grades 0..3."""
    if k <= 0 or not grade_by_cv_id:
        return 0.0

    ideal_grades = sorted(grade_by_cv_id.values(), reverse=True)
    idcg = dcg_at_k(ideal_grades, k)
    if idcg <= 1e-12:
        return 0.0

    actual_grades = [grade_by_cv_id.get(cv_id, 0) for cv_id in ranked_cv_ids[:k]]
    return dcg_at_k(actual_grades, k) / idcg


def reciprocal_rank(
    ranked_cv_ids: Sequence[str],
    grade_by_cv_id: Mapping[str, int],
    min_relevant_grade: int = 2,
) -> float:
    """Compute Reciprocal Rank (RR) of the first relevant candidate (grade >= 2 by default)."""
    for idx, cv_id in enumerate(ranked_cv_ids):
        if grade_by_cv_id.get(cv_id, 0) >= min_relevant_grade:
            return 1.0 / float(idx + 1)
    return 0.0


def recall_at_k(
    ranked_cv_ids: Sequence[str],
    grade_by_cv_id: Mapping[str, int],
    k: int,
    min_relevant_grade: int = 2,
) -> float:
    """Compute Recall@K over candidates whose ground-truth grade >= min_relevant_grade."""
    if k <= 0:
        return 0.0
    relevant_ids = {
        cv_id for cv_id, grade in grade_by_cv_id.items() if grade >= min_relevant_grade
    }
    if not relevant_ids:
        return 0.0

    retrieved_relevant = sum(1 for cv_id in ranked_cv_ids[:k] if cv_id in relevant_ids)
    return retrieved_relevant / float(len(relevant_ids))


def filter_judged_ids(
    ranked_cv_ids: Sequence[str],
    grade_by_cv_id: Mapping[str, int],
) -> list[str]:
    """Keep only judged cv_ids from ranked_cv_ids while preserving ranking order."""
    return [cv_id for cv_id in ranked_cv_ids if cv_id in grade_by_cv_id]


def condensed_ndcg_at_k(
    ranked_cv_ids: Sequence[str],
    grade_by_cv_id: Mapping[str, int],
    k: int,
) -> float:
    """Compute NDCG@K on the condensed list (unjudged candidates removed)."""
    condensed = filter_judged_ids(ranked_cv_ids, grade_by_cv_id)
    return ndcg_at_k(condensed, grade_by_cv_id, k=k)


def condensed_reciprocal_rank(
    ranked_cv_ids: Sequence[str],
    grade_by_cv_id: Mapping[str, int],
    k: int | None = None,
    min_relevant_grade: int = 2,
) -> float:
    """Compute Reciprocal Rank on the condensed list (unjudged candidates removed)."""
    condensed = filter_judged_ids(ranked_cv_ids, grade_by_cv_id)
    if k is not None:
        if k <= 0:
            return 0.0
        condensed = condensed[:k]
    return reciprocal_rank(condensed, grade_by_cv_id, min_relevant_grade=min_relevant_grade)
