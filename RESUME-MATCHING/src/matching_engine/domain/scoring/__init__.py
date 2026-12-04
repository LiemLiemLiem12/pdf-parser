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
    dcg_at_k,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)

__all__ = [
    "CandidateScoreDetail",
    "ConstraintEvaluation",
    "ConstraintEvaluator",
    "HybridScorer",
    "cosine_similarity",
    "dcg_at_k",
    "ndcg_at_k",
    "recall_at_k",
    "reciprocal_rank",
]
