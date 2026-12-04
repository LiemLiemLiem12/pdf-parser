"""Domain entities package."""

from matching_engine.domain.entities.candidate import (
    CandidateRecord,
    CVProfile,
    MultiVector,
    RetrievedCandidate,
    SearchWeights,
)
from matching_engine.domain.entities.evaluation import (
    EvaluationPair,
    EvaluationReport,
    GroundTruthLabel,
    JDQueryEvaluation,
)
from matching_engine.domain.entities.job_description import JobDescription
from matching_engine.domain.entities.match_result import (
    IndexResult,
    MatchExplanation,
    MatchResult,
    ScoreBreakdown,
)

__all__ = [
    "CVProfile",
    "CandidateRecord",
    "EvaluationPair",
    "EvaluationReport",
    "GroundTruthLabel",
    "IndexResult",
    "JDQueryEvaluation",
    "JobDescription",
    "MatchExplanation",
    "MatchResult",
    "MultiVector",
    "RetrievedCandidate",
    "ScoreBreakdown",
    "SearchWeights",
]
