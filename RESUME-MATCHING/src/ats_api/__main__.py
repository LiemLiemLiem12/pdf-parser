"""CLI entrypoint for launching the single-port Unified ATS API Server."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from ats_api.main import create_app
from ats_api.settings import DEFAULT_API_CONFIG_PATH, ApiSettings


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ats_api",
        description="Run the single-port Unified FastAPI Server for JD Parser, CV Parser & Matching.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_API_CONFIG_PATH,
        help="Path to configs/api.toml (default: configs/api.toml).",
    )
    parser.add_argument("--host", type=str, default=None, help="Bind host override.")
    parser.add_argument("--port", type=int, default=None, help="Single HTTP port override.")
    parser.add_argument(
        "--result-root",
        type=Path,
        default=None,
        help="Override scoped result root directory.",
    )
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload (dev only).")
    args = parser.parse_args(argv)

    settings = ApiSettings.from_toml(args.config)
    if args.host is not None:
        settings = replace(settings, host=args.host)
    if args.port is not None:
        settings = replace(settings, port=args.port)
    if args.result_root is not None:
        settings = replace(settings, result_root=args.result_root.resolve())

    import uvicorn

    if args.reload:
        uvicorn.run(
            "ats_api.main:get_default_app",
            factory=True,
            host=settings.host,
            port=settings.port,
            reload=True,
        )
    else:
        app = create_app(settings=settings)
        uvicorn.run(
            app,
            host=settings.host,
            port=settings.port,
            workers=1,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
