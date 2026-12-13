"""Typed runtime settings for the Unified ATS API Server."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from matching_engine.container import DEFAULT_RESULT_ROOT, PROJECT_ROOT

DEFAULT_API_CONFIG_PATH = PROJECT_ROOT / "configs" / "api.toml"


@dataclass(frozen=True, slots=True)
class ApiSettings:
    """Configuration loaded from `configs/api.toml` with `ATS_API_*` env overrides."""

    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    app_name: str = "ATS Resume Matching Unified API"
    app_version: str = "0.1.0"
    request_id_header: str = "X-Request-ID"
    cors_origins: tuple[str, ...] = ("*",)

    parser_config_path: Path = PROJECT_ROOT / "configs" / "parser.toml"
    jd_parser_config_path: Path = PROJECT_ROOT / "configs" / "jd_parser.toml"
    matching_config_path: Path = PROJECT_ROOT / "configs" / "matching.toml"
    result_root: Path = DEFAULT_RESULT_ROOT
    share_llm_when_compatible: bool = True

    @classmethod
    def from_toml(cls, config_path: str | Path = DEFAULT_API_CONFIG_PATH) -> ApiSettings:
        path = Path(config_path)
        raw = tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        srv = raw.get("server", {})
        cfg = raw.get("configs", {})
        stg = raw.get("storage", {})

        def _resolve_path(raw_val: object, default: Path) -> Path:
            if not raw_val:
                return default
            p = Path(str(raw_val))
            return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()

        raw_origins = srv.get("cors_origins", ["*"])
        env_origins = os.getenv("ATS_API_CORS_ORIGINS")
        if env_origins is not None:
            cors_origins = tuple(o.strip() for o in env_origins.split(",") if o.strip())
        else:
            cors_origins = tuple(str(o) for o in raw_origins) if raw_origins else ("*",)

        return cls(
            host=os.getenv("ATS_API_HOST", str(srv.get("host", "0.0.0.0"))),
            port=int(os.getenv("ATS_API_PORT", str(srv.get("port", 8000)))),
            workers=int(os.getenv("ATS_API_WORKERS", str(srv.get("workers", 1)))),
            app_name=str(srv.get("app_name", "ATS Resume Matching Unified API")),
            app_version=str(srv.get("app_version", "0.1.0")),
            request_id_header=str(srv.get("request_id_header", "X-Request-ID")),
            cors_origins=cors_origins,
            parser_config_path=_resolve_path(
                os.getenv("ATS_API_PARSER_CONFIG") or cfg.get("parser_config_path"),
                PROJECT_ROOT / "configs" / "parser.toml",
            ),
            jd_parser_config_path=_resolve_path(
                os.getenv("ATS_API_JD_PARSER_CONFIG") or cfg.get("jd_parser_config_path"),
                PROJECT_ROOT / "configs" / "jd_parser.toml",
            ),
            matching_config_path=_resolve_path(
                os.getenv("ATS_API_MATCHING_CONFIG") or cfg.get("matching_config_path"),
                PROJECT_ROOT / "configs" / "matching.toml",
            ),
            result_root=_resolve_path(
                os.getenv("ATS_API_RESULT_ROOT") or stg.get("result_root"),
                DEFAULT_RESULT_ROOT,
            ),
            share_llm_when_compatible=bool(stg.get("share_llm_when_compatible", True)),
        )
