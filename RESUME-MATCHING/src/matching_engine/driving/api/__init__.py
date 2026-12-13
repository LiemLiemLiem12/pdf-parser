"""HTTP DTO schemas and error mapper for matching_engine Driving Adapter."""

from matching_engine.driving.api.error_mapper import map_matching_error
from matching_engine.driving.api.schemas import (
    MatchExplanationDTO,
    MatchRequestDTO,
    MatchResultItemDTO,
    ScoreBreakdownDTO,
    SearchWeightsDTO,
)

__all__ = [
    "MatchExplanationDTO",
    "MatchRequestDTO",
    "MatchResultItemDTO",
    "ScoreBreakdownDTO",
    "SearchWeightsDTO",
    "map_matching_error",
]
