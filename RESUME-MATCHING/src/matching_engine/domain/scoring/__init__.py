"""Domain scoring, constraints, and evaluation metrics package."""

from matching_engine.domain.scoring.constraint_evaluator import (
    ConstraintEvaluation,
    ConstraintEvaluator,
)
from matching_engine.domain.scoring.hybrid_scorer import (
    CandidateScoreDetail,
    HybridScorer,
    cosine_similarity,
)
from matching_engine.domain.scoring.metrics import (
    condensed_ndcg_at_k,
    condensed_reciprocal_rank,
    dcg_at_k,
    filter_judged_ids,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)

__all__ = [
    "CandidateScoreDetail",
    "ConstraintEvaluation",
    "ConstraintEvaluator",
    "HybridScorer",
    "condensed_ndcg_at_k",
    "condensed_reciprocal_rank",
    "cosine_similarity",
    "dcg_at_k",
    "filter_judged_ids",
    "ndcg_at_k",
    "recall_at_k",
    "reciprocal_rank",
]
