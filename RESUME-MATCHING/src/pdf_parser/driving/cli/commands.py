"""CLI commands for pdf_parser (`parse`, `parse-batch`, `parse-and-index`)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from pdf_parser.container import DEFAULT_PARSER_CONFIG_PATH, ParserContainer, ParserSettings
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

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    settings = ParserSettings.from_toml(args.config)
    container = ParserContainer(settings=settings)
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
            results = container.parsing_service.parse_batch(files)
            write_jsonl_batch(results, args.output, output_format=args.format)
            for res in results:
                print(format_console_summary(res))
            print(f"Parsed {len(results)} file(s) -> {args.output}")
            return 0

        if args.command == "parse-and-index":
            from matching_engine.container import AppContainer, EngineSettings
            from matching_engine.domain.entities.candidate import CVProfile

            files = _collect_resume_files(args.input)
            results = container.parsing_service.parse_batch(files)

            if args.output is not None:
                if len(results) == 1 and args.input.is_file():
                    write_json_result(results[0], args.output, output_format="matching")
                else:
                    write_jsonl_batch(results, args.output, output_format="matching")

            matching_settings = (
                EngineSettings.from_toml(args.matching_config)
                if args.matching_config is not None
                else EngineSettings.from_toml()
            )
            matching_container = AppContainer(settings=matching_settings)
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
