"""Outbound port for structured logging across CV parsing components."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from enum import StrEnum
from typing import Any


class LogLevel(StrEnum):
    """Standard log severity levels supported by pdf_parser."""

    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class ILoggerPort(ABC):
    """Outbound port abstracting structured logging for external or default backends."""

    @abstractmethod
    def log(
        self,
        level: LogLevel,
        event: str,
        *,
        context: Mapping[str, Any] | None = None,
        exc: BaseException | None = None,
    ) -> None:
        """Emit one structured log event with optional metadata context and exception."""

    @abstractmethod
    def with_context(self, **context: Any) -> ILoggerPort:
        """Return a derived logger that attaches the given context fields to every event."""

    def debug(self, event: str, **context: Any) -> None:
        """Emit a DEBUG-level log event."""
        self.log(LogLevel.DEBUG, event, context=context or None)

    def info(self, event: str, **context: Any) -> None:
        """Emit an INFO-level log event."""
        self.log(LogLevel.INFO, event, context=context or None)

    def warning(self, event: str, **context: Any) -> None:
        """Emit a WARNING-level log event."""
        self.log(LogLevel.WARNING, event, context=context or None)

    def error(
        self,
        event: str,
        *,
        exc: BaseException | None = None,
        **context: Any,
    ) -> None:
        """Emit an ERROR-level log event with optional exception."""
        self.log(LogLevel.ERROR, event, context=context or None, exc=exc)
