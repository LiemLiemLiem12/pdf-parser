"""No-op logger adapter used when logging is disabled or omitted."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pdf_parser.ports.outbound.logger_port import ILoggerPort, LogLevel


class NullLoggerAdapter(ILoggerPort):
    """Silent ILoggerPort implementation for tests or unconfigured callers."""

    def log(
        self,
        level: LogLevel,
        event: str,
        *,
        context: Mapping[str, Any] | None = None,
        exc: BaseException | None = None,
    ) -> None:
        return None

    def with_context(self, **context: Any) -> ILoggerPort:
        return self
