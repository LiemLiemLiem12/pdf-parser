"""Map pdf_parser domain/application exceptions to HTTP status codes."""

from __future__ import annotations

from pdf_parser.domain.exceptions import (
    ContextLimitExceededError,
    DocumentExtractorUnavailableError,
    DocumentLimitError,
    FileTooLargeError,
    GenerationFailedError,
    InvalidDocumentError,
    InvalidInputError,
    InvalidModelOutputError,
    ModelNotReadyError,
    NoExtractableTextError,
    ParserError,
    UnsupportedDocumentTypeError,
)


def map_cv_parser_error(exc: ParserError) -> tuple[int, str, str]:
    """Return `(http_status_code, error_code, message)` for a ParserError."""
    if isinstance(exc, (ModelNotReadyError, DocumentExtractorUnavailableError)):
        return (503, exc.code, exc.message)
    if isinstance(exc, FileTooLargeError):
        return (413, exc.code, exc.message)
    if isinstance(exc, UnsupportedDocumentTypeError):
        return (415, exc.code, exc.message)
    if isinstance(exc, (DocumentLimitError, NoExtractableTextError, ContextLimitExceededError)):
        return (422, exc.code, exc.message)
    if isinstance(exc, (InvalidDocumentError, InvalidInputError)):
        return (400, exc.code, exc.message)
    if isinstance(exc, (InvalidModelOutputError, GenerationFailedError)):
        return (502, exc.code, exc.message)
    return (400, exc.code, exc.message)
