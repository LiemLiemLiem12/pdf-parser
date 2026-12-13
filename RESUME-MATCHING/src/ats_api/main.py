"""FastAPI Unified Application Factory (1 Port for JD Parser, CV Parser & Matching)."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from ats_api.container import UnifiedApiContainer
from ats_api.driving.routers.cv_router import router as cv_router
from ats_api.driving.routers.health_router import router as health_router
from ats_api.driving.routers.jd_router import router as jd_router
from ats_api.driving.routers.matching_router import router as matching_router
from ats_api.driving.routers.scope_router import router as scope_router
from ats_api.exceptions import ScopedApiError
from ats_api.settings import ApiSettings
from jd_parser.domain.exceptions import JDParserError
from jd_parser.driving.api.error_mapper import map_jd_parser_error
from matching_engine.domain.exceptions import DomainError
from matching_engine.driving.api.error_mapper import map_matching_error
from pdf_parser.domain.exceptions import ParserError
from pdf_parser.driving.api.error_mapper import map_cv_parser_error

logger = logging.getLogger(__name__)
_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


def _select_request_id(candidate: str | None) -> str:
    if candidate and _SAFE_REQUEST_ID_RE.fullmatch(candidate.strip()):
        return candidate.strip()
    return f"req_{uuid4().hex}"


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", f"req_{uuid4().hex}")


def _error_json(
    request: Request,
    *,
    status_code: int,
    code: str,
    message: str,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "request_id": _request_id(request),
            "status": "error",
            "error": {"code": code, "message": message},
        },
    )


def create_app(
    settings: ApiSettings | None = None,
    *,
    container: UnifiedApiContainer | None = None,
) -> FastAPI:
    """Create the single-port Unified FastAPI application."""
    app_settings = settings or (container.settings if container else ApiSettings.from_toml())

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        active_container = container or UnifiedApiContainer(settings=app_settings)
        app.state.container = active_container
        logger.info(
            "ats_api_started",
            extra={
                "result_root": str(active_container.workspace.result_root),
                "llm_shared": active_container.llm_shared,
            },
        )
        try:
            yield
        finally:
            if container is None:
                active_container.close()
            logger.info("ats_api_stopped")

    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        lifespan=lifespan,
    )
    app.state.settings = app_settings
    if container is not None:
        app.state.container = container

    if app_settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(app_settings.cors_origins),
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        header_name = app_settings.request_id_header
        request.state.request_id = _select_request_id(request.headers.get(header_name))
        started_at = time.perf_counter()
        response = await call_next(request)
        response.headers[header_name] = request.state.request_id
        logger.info(
            "http_request_completed",
            extra={
                "request_id": request.state.request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": round((time.perf_counter() - started_at) * 1000, 2),
            },
        )
        return response

    @app.exception_handler(ScopedApiError)
    async def scoped_error_handler(request: Request, exc: ScopedApiError) -> JSONResponse:
        return _error_json(
            request,
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
        )

    @app.exception_handler(JDParserError)
    async def jd_error_handler(request: Request, exc: JDParserError) -> JSONResponse:
        status_code, code, message = map_jd_parser_error(exc)
        return _error_json(request, status_code=status_code, code=code, message=message)

    @app.exception_handler(ParserError)
    async def cv_error_handler(request: Request, exc: ParserError) -> JSONResponse:
        status_code, code, message = map_cv_parser_error(exc)
        return _error_json(request, status_code=status_code, code=code, message=message)

    @app.exception_handler(DomainError)
    async def matching_error_handler(request: Request, exc: DomainError) -> JSONResponse:
        status_code, code, message = map_matching_error(exc)
        return _error_json(request, status_code=status_code, code=code, message=message)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        first_err = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(x) for x in first_err.get("loc", []))
        msg = first_err.get("msg", "Request validation failed")
        detail_msg = f"{loc}: {msg}" if loc else msg
        return _error_json(
            request,
            status_code=422,
            code="REQUEST_VALIDATION_ERROR",
            message=detail_msg,
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        message = exc.detail if isinstance(exc.detail, str) else "HTTP request failed"
        return _error_json(
            request,
            status_code=exc.status_code,
            code="HTTP_ERROR",
            message=message,
        )

    @app.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "unexpected_internal_error",
            extra={"request_id": _request_id(request)},
        )
        return _error_json(
            request,
            status_code=500,
            code="INTERNAL_ERROR",
            message="An unexpected internal error occurred",
        )

    app.include_router(health_router)
    app.include_router(jd_router)
    app.include_router(cv_router)
    app.include_router(matching_router)
    app.include_router(scope_router)
    return app


def get_default_app() -> FastAPI:
    return create_app()
