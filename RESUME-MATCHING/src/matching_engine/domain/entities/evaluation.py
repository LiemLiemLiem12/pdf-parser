"""Evaluation entities for benchmarking on the Golden Evaluation Dataset."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from matching_engine.domain.exceptions import EvaluationDataError


@dataclass(frozen=True, slots=True)
class GroundTruthLabel:
    """Expert / LLM-as-a-Judge ground truth annotation for a (JD, CV) pair."""

    overall_score: float
    relevance_grade: int
    sub_scores: Mapping[str, float]
    notes: str = ""

    def __post_init__(self) -> None:
        if self.relevance_grade not in (0, 1, 2, 3):
            raise EvaluationDataError(
                f"relevance_grade must be in {{0, 1, 2, 3}}, got {self.relevance_grade}."
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GroundTruthLabel":
        raw_sub = data.get("sub_scores") or {}
        return cls(
            overall_score=float(data.get("overall_score", 0.0)),
            relevance_grade=int(data["relevance_grade"]),
            sub_scores={str(k): float(v) for k, v in raw_sub.items()},
            notes=str(data.get("notes", "")),
        )


@dataclass(frozen=True, slots=True)
class EvaluationPair:
    """Single labeled (JD, CV) benchmark item from golden_eval_dataset.jsonl."""

    pair_id: str
    jd_id: str
    cv_id: str
    ground_truth: GroundTruthLabel

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvaluationPair":
        for key in ("pair_id", "jd_id", "cv_id", "ground_truth"):
            if key not in data:
                raise EvaluationDataError(f"Missing required field '{key}' in evaluation pair.")
        return cls(
            pair_id=str(data["pair_id"]),
            jd_id=str(data["jd_id"]),
            cv_id=str(data["cv_id"]),
            ground_truth=GroundTruthLabel.from_dict(data["ground_truth"]),
        )


@dataclass(frozen=True, slots=True)
class JDQueryEvaluation:
    """Ranking metric results for a single JD query."""

    jd_id: str
    ndcg_at_k: float
    reciprocal_rank: float
    recall_at_k: float
    evaluated_pairs: int
    condensed_ndcg_at_k: float = 0.0
    condensed_reciprocal_rank: float = 0.0
    has_positive_labels: bool = True
    has_graded_gain: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "jd_id": self.jd_id,
            "ndcg_at_k": round(self.ndcg_at_k, 4),
            "reciprocal_rank": round(self.reciprocal_rank, 4),
            "recall_at_k": round(self.recall_at_k, 4),
            "condensed_ndcg_at_k": round(self.condensed_ndcg_at_k, 4),
            "condensed_reciprocal_rank": round(self.condensed_reciprocal_rank, 4),
            "has_positive_labels": self.has_positive_labels,
            "has_graded_gain": self.has_graded_gain,
            "evaluated_pairs": self.evaluated_pairs,
        }


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Aggregated ranking quality metrics across all evaluated JDs."""

    k: int
    num_queries: int
    num_pairs: int
    ndcg_at_k: float
    mrr: float
    recall_at_k: float
    condensed_ndcg_at_k: float = 0.0
    condensed_mrr: float = 0.0
    num_queries_with_positives: int = 0
    num_queries_with_graded_gain: int = 0
    evaluation_mode: str = "full_corpus"
    per_jd_results: tuple[JDQueryEvaluation, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "evaluation_mode": self.evaluation_mode,
            "num_queries": self.num_queries,
            "num_queries_with_positives": self.num_queries_with_positives,
            "num_queries_with_graded_gain": self.num_queries_with_graded_gain,
            "num_pairs": self.num_pairs,
            "metrics": {
                f"ndcg@{self.k}": round(self.ndcg_at_k, 4),
                "mrr": round(self.mrr, 4),
                f"recall@{self.k}": round(self.recall_at_k, 4),
                f"condensed_ndcg@{self.k}": round(self.condensed_ndcg_at_k, 4),
                "condensed_mrr": round(self.condensed_mrr, 4),
            },
            "per_jd_results": [item.to_dict() for item in self.per_jd_results],
        }
