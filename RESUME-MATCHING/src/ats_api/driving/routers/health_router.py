"""Health and readiness endpoints."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi import APIRouter, Depends

from ats_api.container import UnifiedApiContainer
from ats_api.driving.dependencies import get_container
from ats_api.driving.schemas import HealthResponse, ReadinessResponse

router = APIRouter(prefix="/api/v1/health", tags=["health"])


@router.get("", response_model=HealthResponse)
def health_check(
    container: UnifiedApiContainer = Depends(get_container),
) -> HealthResponse:
    return HealthResponse(
        app_name=container.settings.app_name,
        version=container.settings.app_version,
        uptime_seconds=round(time.monotonic() - container.started_at_monotonic, 3),
    )


@router.get("/ready", response_model=ReadinessResponse)
def readiness_check(
    container: UnifiedApiContainer = Depends(get_container),
) -> ReadinessResponse:
    root: Path = container.workspace.result_root
    writable = True
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError:
        writable = False

    return ReadinessResponse(
        pdf_parser_mode=container.parser_container.settings.inference_mode,
        jd_parser_mode=container.jd_parser_container.settings.inference_mode,
        encoder_backend=container.matching_container.settings.encoder_backend,
        llm_shared=container.llm_shared,
        result_root=str(root),
        result_root_writable=writable,
    )
