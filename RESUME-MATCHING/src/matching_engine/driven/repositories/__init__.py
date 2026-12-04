"""Driven persistence repositories."""

from matching_engine.driven.repositories.faiss_repository import (
    DEFAULT_FAISS_INDEX_PATH,
    DEFAULT_VECTOR_DIMENSION,
    FaissCandidateRepository,
    create_faiss_repository,
    faiss_candidate_repository,
)

__all__ = [
    "DEFAULT_FAISS_INDEX_PATH",
    "DEFAULT_VECTOR_DIMENSION",
    "FaissCandidateRepository",
    "create_faiss_repository",
    "faiss_candidate_repository",
]
