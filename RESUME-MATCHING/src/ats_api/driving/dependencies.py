"""FastAPI dependency providers pulling Inbound Use Cases from app.state.container."""

from __future__ import annotations

from fastapi import Request

from ats_api.container import UnifiedApiContainer
from ats_api.ports.inbound.scoped_cv_use_case import IScopedCVUseCase
from ats_api.ports.inbound.scoped_jd_use_case import IScopedJDUseCase
from ats_api.ports.inbound.scoped_matching_use_case import IScopedMatchingUseCase
from ats_api.ports.inbound.scoped_workspace_use_case import IScopedWorkspaceUseCase


def get_container(request: Request) -> UnifiedApiContainer:
    return request.app.state.container


def get_jd_use_case(request: Request) -> IScopedJDUseCase:
    return get_container(request).jd_use_case


def get_cv_use_case(request: Request) -> IScopedCVUseCase:
    return get_container(request).cv_use_case


def get_matching_use_case(request: Request) -> IScopedMatchingUseCase:
    return get_container(request).matching_use_case


def get_workspace_use_case(request: Request) -> IScopedWorkspaceUseCase:
    return get_container(request).workspace_use_case
