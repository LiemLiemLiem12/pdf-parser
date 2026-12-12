"""Default stdlib-backed structured logger adapter implementing ILoggerPort."""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, Literal, TextIO

from pdf_parser.ports.outbound.logger_port import ILoggerPort, LogLevel

LogFormat = Literal["text", "json"]

_LEVEL_MAP: dict[LogLevel, int] = {
    LogLevel.DEBUG: logging.DEBUG,
    LogLevel.INFO: logging.INFO,
    LogLevel.WARNING: logging.WARNING,
    LogLevel.ERROR: logging.ERROR,
}

_VALID_LEVEL_NAMES = {"DEBUG", "INFO", "WARNING", "ERROR"}


class _JsonLogFormatter(logging.Formatter):
    """Format log records as single-line JSON payloads."""

    def format(self, record: logging.LogRecord) -> str:
        event = getattr(record, "event", record.getMessage())
        context = getattr(record, "context", None)
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": event,
        }
        if context:
            payload["context"] = context
        if record.exc_info and record.exc_info[0] is not None:
            payload["exception_type"] = record.exc_info[0].__name__
            payload["exception_message"] = str(record.exc_info[1])
        return json.dumps(payload, ensure_ascii=False, default=str)


class _TextLogFormatter(logging.Formatter):
    """Format log records as human-readable lines for CLI/local debugging."""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        event = getattr(record, "event", record.getMessage())
        context = getattr(record, "context", None)
        line = f"{ts} [{record.levelname}] {event}"
        if context:
            pairs = " ".join(f"{k}={_format_value(v)}" for k, v in context.items())
            line = f"{line} | {pairs}"
        if record.exc_info and record.exc_info[0] is not None:
            line = f"{line} | error={record.exc_info[0].__name__}: {record.exc_info[1]}"
        return line


def _format_value(value: Any) -> str:
    if isinstance(value, str) and (" " in value or "=" in value):
        return repr(value)
    return str(value)


def _clean_context(context: Mapping[str, Any] | None) -> dict[str, Any]:
    if not context:
        return {}
    return {k: v for k, v in context.items() if v is not None}


class StdlibLoggerAdapter(ILoggerPort):
    """Default driven logger adapter wrapping Python's standard `logging` module."""

    def __init__(
        self,
        *,
        logger_name: str = "pdf_parser",
        level: str = "INFO",
        fmt: LogFormat = "text",
        stream: TextIO | None = None,
        propagate: bool = False,
        _stdlib_logger: logging.Logger | None = None,
        _context: Mapping[str, Any] | None = None,
    ) -> None:
        normalized_level = level.upper()
        if normalized_level not in _VALID_LEVEL_NAMES:
            raise ValueError(f"Unsupported log level: {level!r}")
        if fmt not in ("text", "json"):
            raise ValueError(f"Unsupported log format: {fmt!r}")

        if _stdlib_logger is not None:
            self._logger = _stdlib_logger
        else:
            self._logger = logging.getLogger(logger_name)
            handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
            formatter: logging.Formatter = (
                _JsonLogFormatter() if fmt == "json" else _TextLogFormatter()
            )
            handler.setFormatter(formatter)
            self._logger.handlers.clear()
            self._logger.addHandler(handler)
            self._logger.setLevel(getattr(logging, normalized_level))
            self._logger.propagate = propagate

        self._level = normalized_level
        self._fmt: LogFormat = fmt
        self._context: dict[str, Any] = _clean_context(_context)

    def log(
        self,
        level: LogLevel,
        event: str,
        *,
        context: Mapping[str, Any] | None = None,
        exc: BaseException | None = None,
    ) -> None:
        stdlib_level = _LEVEL_MAP[level]
        if not self._logger.isEnabledFor(stdlib_level):
            return

        merged_context = dict(self._context)
        merged_context.update(_clean_context(context))
        exc_info = (type(exc), exc, exc.__traceback__) if exc is not None else None
        self._logger.log(
            stdlib_level,
            event,
            extra={"event": event, "context": merged_context},
            exc_info=exc_info,
        )

    def with_context(self, **context: Any) -> ILoggerPort:
        merged = dict(self._context)
        merged.update(_clean_context(context))
        return StdlibLoggerAdapter(
            level=self._level,
            fmt=self._fmt,
            _stdlib_logger=self._logger,
            _context=merged,
        )
