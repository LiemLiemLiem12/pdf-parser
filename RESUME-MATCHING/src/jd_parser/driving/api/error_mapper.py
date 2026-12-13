"""Map jd_parser domain/application exceptions to HTTP status codes."""

from __future__ import annotations

from jd_parser.domain.exceptions import (
    ContextLimitExceededError,
    DocumentLimitError,
    FileTooLargeError,
    GenerationFailedError,
    InvalidDocumentError,
    InvalidInputError,
    InvalidModelOutputError,
    JDParserError,
    ModelNotReadyError,
    NoExtractableTextError,
    UnsupportedDocumentTypeError,
)


def map_jd_parser_error(exc: JDParserError) -> tuple[int, str, str]:
    """Return `(http_status_code, error_code, message)` for a JDParserError."""
    if isinstance(exc, ModelNotReadyError):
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
