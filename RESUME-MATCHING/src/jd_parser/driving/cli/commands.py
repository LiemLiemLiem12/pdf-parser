"""CLI commands for jd_parser (`extract`, `extract-batch`, `extract-and-match`)."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from jd_parser.container import (
    DEFAULT_JD_PARSER_CONFIG_PATH,
    JDParserContainer,
    JDParserSettings,
)
from jd_parser.domain.entities.extract_result import BatchFileError, JDExtractResult
from jd_parser.domain.entities.jd_document import JDInputFormat
from jd_parser.domain.exceptions import JDParserError
from jd_parser.driving.cli.presenters import (
    OutputFormat,
    format_console_summary,
    serialize_result,
    write_json_result,
    write_jsonl_batch,
)

_SUPPORTED_JD_EXTENSIONS = {".md", ".markdown", ".html", ".htm"}


def _collect_jd_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(
            p
            for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() in _SUPPORTED_JD_EXTENSIONS
        )
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def _add_single_jd_source_options(subparser: argparse.ArgumentParser) -> None:
    source_group = subparser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to Markdown (.md) or HTML (.html) JD file.",
    )
    source_group.add_argument(
        "--content",
        type=str,
        default=None,
        help="Direct Markdown or HTML JD content string.",
    )
    source_group.add_argument(
        "--stdin",
        action="store_true",
        help="Read Markdown or HTML JD content from stdin.",
    )
    subparser.add_argument(
        "--input-format",
        choices=("auto", "md", "html"),
        default="auto",
        help="Format hint when passing --content or --stdin (default: auto).",
    )
    subparser.add_argument("--jd-id", type=str, default=None, help="Optional explicit jd_id.")


def _extract_single_jd(
    container: JDParserContainer,
    args: argparse.Namespace,
) -> JDExtractResult:
    if args.input is not None:
        return container.extraction_service.extract_file(args.input, jd_id=args.jd_id)
    raw_content = sys.stdin.read() if args.stdin else str(args.content)
    fmt: JDInputFormat = args.input_format
    return container.extraction_service.extract_content(
        raw_content,
        content_format=fmt,
        jd_id=args.jd_id,
    )


def _add_batch_options(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "-k",
        "--k",
        "--workers",
        dest="k",
        type=int,
        default=None,
        help="Number of JDs to extract in parallel (overrides jd_parser.toml batch_concurrency).",
    )
    subparser.add_argument(
        "--skip-errors",
        action="store_true",
        help="Skip failed JD files, log warnings to stderr, and continue processing valid files.",
    )


def _run_batch_extract(
    container: JDParserContainer,
    files: Sequence[Path],
    args: argparse.Namespace,
) -> tuple[list[JDExtractResult], list[BatchFileError]]:
    errors: list[BatchFileError] = []
    results = container.extraction_service.extract_batch(
        files,
        k=args.k,
        on_error="skip" if args.skip_errors else "raise",
        error_sink=errors,
    )
    for err in errors:
        print(
            f"[SKIP] {err.file_path.name} ({err.error_code}): {err.message}",
            file=sys.stderr,
        )
    return results, errors


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jd_parser",
        description="Hexagonal Markdown/HTML JD Parser (outputting matching_engine JobDescription).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_JD_PARSER_CONFIG_PATH,
        help="Path to jd_parser.toml configuration file.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default=None,
        help="Override logging level (default from jd_parser.toml or INFO).",
    )
    parser.add_argument(
        "--log-format",
        choices=("text", "json"),
        default=None,
        help="Override log output format ('text' or 'json').",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. extract
    p_extract = subparsers.add_parser("extract", help="Extract a single Markdown/HTML JD.")
    _add_single_jd_source_options(p_extract)
    p_extract.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON path. Prints to stdout if omitted.",
    )
    p_extract.add_argument(
        "--format",
        choices=("matching", "full"),
        default="matching",
        help="Output format: 'matching' (JobDescription JSON) or 'full' (JDProfile + metadata).",
    )

    # 2. extract-batch
    p_batch = subparsers.add_parser(
        "extract-batch",
        help="Extract a folder of Markdown/HTML JDs to JSONL.",
    )
    p_batch.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Directory of .md/.html files.",
    )
    p_batch.add_argument("--output", type=Path, required=True, help="Output JSONL path.")
    p_batch.add_argument(
        "--format",
        choices=("matching", "full"),
        default="matching",
        help="Output format per JSONL line.",
    )
    _add_batch_options(p_batch)

    # 3. extract-and-match
    p_match = subparsers.add_parser(
        "extract-and-match",
        help="Extract a Markdown/HTML JD and match candidates directly in matching_engine.",
    )
    _add_single_jd_source_options(p_match)
    p_match.add_argument(
        "--matching-config",
        type=Path,
        default=None,
        help="Optional path to matching.toml.",
    )
    p_match.add_argument(
        "--internship-batch-id",
        "--batch-id",
        dest="internship_batch_id",
        type=str,
        default=None,
        help="Internship batch ID used with --position-id to resolve result/{batch_id}/{position_id}/candidates.faiss.",
    )
    p_match.add_argument(
        "--position-id",
        dest="position_id",
        type=str,
        default=None,
        help="Position ID used with --internship-batch-id to resolve result/{batch_id}/{position_id}/candidates.faiss.",
    )
    p_match.add_argument(
        "--result-root",
        type=Path,
        default=None,
        help="Optional root directory for scoped FAISS outputs.",
    )
    p_match.add_argument(
        "--index-path",
        type=Path,
        default=None,
        help="Optional explicit path to .faiss index file.",
    )
    p_match.add_argument(
        "--encoder",
        choices=("bge-m3", "hashing"),
        default=None,
        help="Optional encoder backend override ('bge-m3' or 'hashing').",
    )
    p_match.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of top candidates to return (default: 10).",
    )
    p_match.add_argument(
        "--coarse-top-n",
        type=int,
        default=50,
        help="Number of coarse candidates in Stage 1 retrieval (default: 50).",
    )
    p_match.add_argument(
        "--rerank",
        action="store_true",
        help="Enable Stage 3 Cross-Encoder reranking.",
    )
    p_match.add_argument(
        "--save-jd",
        type=Path,
        default=None,
        help="Optional path to save the extracted JobDescription JSON.",
    )
    p_match.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save MatchResult JSON output.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            with contextlib.suppress(Exception):
                stream.reconfigure(encoding="utf-8", errors="replace")

    parser = _build_parser()
    args = parser.parse_args(argv)

    settings = JDParserSettings.from_toml(args.config)
    if args.log_level is not None:
        settings = replace(settings, log_level=args.log_level)
    if args.log_format is not None:
        settings = replace(settings, log_format=args.log_format)

    container = JDParserContainer(settings=settings)
    cli_log = container.logger.with_context(component="cli", command=args.command)
    cli_log.info(
        "cli_command_started",
        inference_mode=settings.inference_mode,
        model_alias=settings.model_alias,
        prompt_version=settings.prompt_version,
    )
    try:
        if args.command == "extract":
            result = _extract_single_jd(container, args)
            fmt: OutputFormat = args.format
            if args.output is not None:
                write_json_result(result, args.output, output_format=fmt)
                print(format_console_summary(result))
                print(f"Saved extracted JD to {args.output}")
            else:
                print(
                    json.dumps(
                        serialize_result(result, output_format=fmt),
                        indent=2,
                        ensure_ascii=False,
                    )
                )
            return 0

        if args.command == "extract-batch":
            files = _collect_jd_files(args.input)
            results, errors = _run_batch_extract(container, files, args)
            container.close()
            if files and not results:
                print("Error: All JD files failed to extract.", file=sys.stderr)
                return 1
            write_jsonl_batch(results, args.output, output_format=args.format)
            for res in results:
                print(format_console_summary(res))
            print(f"Extracted {len(results)} file(s) ({len(errors)} skipped) -> {args.output}")
            return 0

        if args.command == "extract-and-match":
            from matching_engine.container import (
                DEFAULT_CONFIG_PATH,
                EngineSettings,
                build_container,
                resolve_index_path,
            )
            from matching_engine.domain.entities.job_description import JobDescription
            from matching_engine.driving.cli.presenters import present_match_results

            result = _extract_single_jd(container, args)
            container.close()

            if args.save_jd is not None:
                write_json_result(result, args.save_jd, output_format="matching")

            effective_matching_cfg = (
                args.matching_config if args.matching_config is not None else DEFAULT_CONFIG_PATH
            )
            matching_settings = EngineSettings.from_toml(effective_matching_cfg)
            target_index_path = resolve_index_path(
                settings=matching_settings,
                index_path=args.index_path,
                internship_batch_id=args.internship_batch_id,
                position_id=args.position_id,
                result_root=args.result_root,
            )
            matching_container = build_container(
                config_path=effective_matching_cfg,
                index_path=target_index_path,
                encoder_backend=args.encoder,
            )
            jd = JobDescription.from_dict(result.matching_jd.to_dict())
            matches = matching_container.matching_service.match(
                jd=jd,
                top_k=args.top_k,
                coarse_top_n=args.coarse_top_n,
                use_reranker=bool(args.rerank),
            )
            present_match_results(
                jd_id=jd.jd_id,
                results=matches,
                stream=sys.stdout,
                output_path=args.output,
            )
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    except (JDParserError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        container.close()
