"""Domain-specific exceptions for the CV-JD Matching & Ranking Engine."""


class DomainError(Exception):
    """Base exception for all domain-level errors."""


class InvalidEntityError(DomainError, ValueError):
    """Raised when a domain entity or value object violates invariants."""


class EmptyCandidatePoolError(DomainError):
    """Raised when attempting an operation that requires indexed candidates."""


class EvaluationDataError(DomainError, ValueError):
    """Raised when evaluation pairs or ground-truth records are malformed."""
