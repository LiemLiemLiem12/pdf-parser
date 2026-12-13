"""Typed domain and application exceptions with stable error codes."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class JDParserError(Exception):
    """Base error for jd_parser carrying a machine-readable error code."""

    code: str
    message: str
    context: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return self.message


class ModelNotReadyError(JDParserError):
    def __init__(self, message: str = "Model is not ready") -> None:
        super().__init__(code="MODEL_NOT_READY", message=message)


class InvalidInputError(JDParserError):
    def __init__(self, message: str = "Invalid input") -> None:
        super().__init__(code="INVALID_INPUT", message=message)


class InvalidDocumentError(JDParserError):
    def __init__(self, message: str = "The JD document is invalid or corrupt") -> None:
        super().__init__(code="INVALID_DOCUMENT", message=message)


class FileTooLargeError(JDParserError):
    def __init__(self, message: str = "The uploaded JD file is too large") -> None:
        super().__init__(code="FILE_TOO_LARGE", message=message)


class UnsupportedDocumentTypeError(JDParserError):
    def __init__(
        self, message: str = "Only Markdown (.md) and HTML (.html) JD documents are supported"
    ) -> None:
        super().__init__(code="UNSUPPORTED_DOCUMENT_TYPE", message=message)


class DocumentLimitError(JDParserError):
    def __init__(self, message: str = "The JD document exceeds a processing limit") -> None:
        super().__init__(code="DOCUMENT_LIMIT_EXCEEDED", message=message)


class NoExtractableTextError(JDParserError):
    def __init__(self, message: str = "The JD document contains no extractable text") -> None:
        super().__init__(code="NO_EXTRACTABLE_TEXT", message=message)


class InvalidModelOutputError(JDParserError):
    def __init__(
        self,
        message: str,
        *,
        code: str = "INVALID_MODEL_OUTPUT",
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(code=code, message=message, context=context or {})


class JDSchemaValidationError(InvalidModelOutputError):
    def __init__(
        self,
        message: str = "Model output does not match the JD schema",
        *,
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code="INVALID_JD_SCHEMA", context=context)


class GenerationFailedError(JDParserError):
    def __init__(
        self,
        message: str = "Model generation failed",
        *,
        code: str = "GENERATION_FAILED",
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(code=code, message=message, context=context or {})


class ContextLimitExceededError(JDParserError):
    def __init__(self, message: str = "JD prompt exceeds the model context limit") -> None:
        super().__init__(code="CONTEXT_LIMIT_EXCEEDED", message=message)
