"""CLI commands for pdf_parser (`parse`, `parse-batch`, `parse-and-index`)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from pdf_parser.container import DEFAULT_PARSER_CONFIG_PATH, ParserContainer, ParserSettings
from pdf_parser.domain.entities.parse_result import BatchFileError, ParseResult
from pdf_parser.domain.exceptions import ParserError
from pdf_parser.driving.cli.presenters import (
    OutputFormat,
    format_console_summary,
    serialize_result,
    write_json_result,
    write_jsonl_batch,
)


def _collect_resume_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        files = sorted(
            p
            for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() in {".pdf", ".docx"}
        )
        return files
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def _add_batch_options(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "-k",
        "--k",
        "--workers",
        dest="k",
        type=int,
        default=None,
        help="Number of CVs to parse in parallel (overrides parser.toml batch_concurrency).",
    )
    subparser.add_argument(
        "--skip-errors",
        action="store_true",
        help="Skip failed CV files, log warnings to stderr, and continue processing valid files.",
    )


def _run_batch_parse(
    container: ParserContainer,
    files: Sequence[Path],
    args: argparse.Namespace,
) -> tuple[list[ParseResult], list[BatchFileError]]:
    errors: list[BatchFileError] = []
    results = container.parsing_service.parse_batch(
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
        prog="pdf_parser",
        description="Hexagonal PDF/DOCX CV Parser (outputting matching_engine CVProfile).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_PARSER_CONFIG_PATH,
        help="Path to parser.toml configuration file.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default=None,
        help="Override logging level (default from parser.toml or INFO).",
    )
    parser.add_argument(
        "--log-format",
        choices=("text", "json"),
        default=None,
        help="Override log output format ('text' or 'json').",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. parse
    p_parse = subparsers.add_parser("parse", help="Parse a single PDF/DOCX CV.")
    p_parse.add_argument("--input", type=Path, required=True, help="Path to PDF or DOCX file.")
    p_parse.add_argument("--cv-id", type=str, default=None, help="Optional explicit cv_id.")
    p_parse.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON path. Prints to stdout if omitted.",
    )
    p_parse.add_argument(
        "--format",
        choices=("matching", "full"),
        default="matching",
        help="Output format: 'matching' (CVProfile JSON) or 'full' (ResumeProfile + metadata).",
    )

    # 2. parse-batch
    p_batch = subparsers.add_parser("parse-batch", help="Parse a folder of PDF/DOCX CVs to JSONL.")
    p_batch.add_argument("--input", type=Path, required=True, help="Directory of PDF/DOCX files.")
    p_batch.add_argument("--output", type=Path, required=True, help="Output JSONL path.")
    p_batch.add_argument(
        "--format",
        choices=("matching", "full"),
        default="matching",
        help="Output format per JSONL line.",
    )
    _add_batch_options(p_batch)

    # 3. parse-and-index
    p_index = subparsers.add_parser(
        "parse-and-index",
        help="Parse PDF/DOCX CV(s) and index directly into matching_engine.",
    )
    p_index.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to a PDF/DOCX file or directory of CVs.",
    )
    p_index.add_argument(
        "--matching-config",
        type=Path,
        default=None,
        help="Optional path to matching.toml.",
    )
    p_index.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to also save parsed CVProfile JSON/JSONL.",
    )
    _add_batch_options(p_index)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    settings = ParserSettings.from_toml(args.config)
    if args.log_level is not None:
        settings = replace(settings, log_level=args.log_level)
    if args.log_format is not None:
        settings = replace(settings, log_format=args.log_format)

    container = ParserContainer(settings=settings)
    cli_log = container.logger.with_context(component="cli", command=args.command)
    cli_log.info(
        "cli_command_started",
        inference_mode=settings.inference_mode,
        model_alias=settings.model_alias,
        prompt_version=settings.prompt_version,
    )
    try:
        if args.command == "parse":
            result = container.parsing_service.parse_file(args.input, cv_id=args.cv_id)
            fmt: OutputFormat = args.format
            if args.output is not None:
                write_json_result(result, args.output, output_format=fmt)
                print(format_console_summary(result))
                print(f"Saved parsed output to {args.output}")
            else:
                print(json.dumps(serialize_result(result, output_format=fmt), indent=2, ensure_ascii=False))
            return 0

        if args.command == "parse-batch":
            files = _collect_resume_files(args.input)
            results, errors = _run_batch_parse(container, files, args)
            if files and not results:
                print("Error: All resume files failed to parse.", file=sys.stderr)
                return 1
            write_jsonl_batch(results, args.output, output_format=args.format)
            for res in results:
                print(format_console_summary(res))
            print(f"Parsed {len(results)} file(s) ({len(errors)} skipped) -> {args.output}")
            return 0

        if args.command == "parse-and-index":
            from matching_engine.container import build_container
            from matching_engine.domain.entities.candidate import CVProfile

            files = _collect_resume_files(args.input)
            results, _ = _run_batch_parse(container, files, args)
            if files and not results:
                print("Error: All resume files failed to parse.", file=sys.stderr)
                return 1

            if args.output is not None:
                if len(results) == 1 and args.input.is_file():
                    write_json_result(results[0], args.output, output_format="matching")
                else:
                    write_jsonl_batch(results, args.output, output_format="matching")

            matching_container = (
                build_container(config_path=args.matching_config)
                if args.matching_config is not None
                else build_container()
            )
            cv_profiles = [
                CVProfile.from_dict(res.matching_profile.to_dict())
                for res in results
            ]
            index_results = matching_container.indexing_service.index_batch(cv_profiles)
            for res, idx_res in zip(results, index_results, strict=True):
                print(f"{format_console_summary(res)} -> {idx_res.status}")
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    except (ParserError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        container.close()
