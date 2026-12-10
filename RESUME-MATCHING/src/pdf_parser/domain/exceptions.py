"""Typed domain and application exceptions with stable error codes."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ParserError(Exception):
    """Base error for pdf_parser carrying a machine-readable error code."""

    code: str
    message: str
    context: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return self.message


class ModelNotReadyError(ParserError):
    def __init__(self, message: str = "Model is not ready") -> None:
        super().__init__(code="MODEL_NOT_READY", message=message)


class InvalidInputError(ParserError):
    def __init__(self, message: str = "Invalid input") -> None:
        super().__init__(code="INVALID_INPUT", message=message)


class InvalidDocumentError(ParserError):
    def __init__(self, message: str = "The document is invalid or corrupt") -> None:
        super().__init__(code="INVALID_DOCUMENT", message=message)


class FileTooLargeError(ParserError):
    def __init__(self, message: str = "The uploaded file is too large") -> None:
        super().__init__(code="FILE_TOO_LARGE", message=message)


class UnsupportedDocumentTypeError(ParserError):
    def __init__(self, message: str = "Only PDF and DOCX documents are supported") -> None:
        super().__init__(code="UNSUPPORTED_DOCUMENT_TYPE", message=message)


class DocumentLimitError(ParserError):
    def __init__(self, message: str = "The document exceeds a processing limit") -> None:
        super().__init__(code="DOCUMENT_LIMIT_EXCEEDED", message=message)


class NoExtractableTextError(ParserError):
    def __init__(self, message: str = "The document contains no extractable text") -> None:
        super().__init__(code="NO_EXTRACTABLE_TEXT", message=message)


class DocumentExtractorUnavailableError(ParserError):
    def __init__(self) -> None:
        super().__init__(
            code="DOCUMENT_EXTRACTOR_UNAVAILABLE",
            message="Document extraction dependencies are unavailable",
        )


class InvalidModelOutputError(ParserError):
    def __init__(
        self,
        message: str,
        *,
        code: str = "INVALID_MODEL_OUTPUT",
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(code=code, message=message, context=context or {})


class ResumeSchemaValidationError(InvalidModelOutputError):
    def __init__(
        self,
        message: str = "Model output does not match the resume schema",
        *,
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code="INVALID_RESUME_SCHEMA", context=context)


class GenerationFailedError(ParserError):
    def __init__(
        self,
        message: str = "Model generation failed",
        *,
        code: str = "GENERATION_FAILED",
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(code=code, message=message, context=context or {})


class ContextLimitExceededError(ParserError):
    def __init__(self, message: str = "Resume prompt exceeds the model context limit") -> None:
        super().__init__(code="CONTEXT_LIMIT_EXCEEDED", message=message)
