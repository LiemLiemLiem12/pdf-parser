"""Presenters formatting JDExtractResult outputs for console and JSON/JSONL files."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from jd_parser.domain.entities.extract_result import JDExtractResult

OutputFormat = Literal["matching", "full"]


def serialize_result(
    result: JDExtractResult,
    *,
    output_format: OutputFormat = "matching",
) -> dict[str, object]:
    if output_format == "matching":
        return result.matching_jd.to_dict()
    return result.to_full_dict()


def write_json_result(
    result: JDExtractResult,
    output_path: str | Path,
    *,
    output_format: OutputFormat = "matching",
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = serialize_result(result, output_format=output_format)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl_batch(
    results: Sequence[JDExtractResult],
    output_path: str | Path,
    *,
    output_format: OutputFormat = "matching",
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(serialize_result(item, output_format=output_format), ensure_ascii=False)
        for item in results
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def format_console_summary(result: JDExtractResult) -> str:
    jd = result.matching_jd
    return (
        f"[{jd.jd_id}] role={jd.role_title!r} | "
        f"exp>={jd.min_experience_years:.1f}y | "
        f"edu={jd.education_level or 'N/A'} | "
        f"must={len(jd.must_have_skills)} | "
        f"nice={len(jd.nice_to_have_skills)} | "
        f"attempts={result.metadata.attempt_count}"
    )
