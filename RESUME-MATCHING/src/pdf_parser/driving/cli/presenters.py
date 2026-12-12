"""Presenters formatting ParseResult outputs for console and JSON/JSONL files."""

from datetime import datetime, timezone
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pdf_parser.domain.entities.parse_result import BatchFileError, ParseResult

OutputFormat = Literal["matching", "full"]


def serialize_result(result: ParseResult, *, output_format: OutputFormat = "matching") -> dict[str, object]:
    if output_format == "matching":
        return result.matching_profile.to_dict()
    return result.to_full_dict()


def write_json_result(
    result: ParseResult,
    output_path: str | Path,
    *,
    output_format: OutputFormat = "matching",
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = serialize_result(result, output_format=output_format)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl_batch(
    results: Sequence[ParseResult],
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


def format_console_summary(result: ParseResult) -> str:
    mp = result.matching_profile
    return (
        f"[{mp.cv_id}] role={mp.role_title!r} | "
        f"exp={mp.experience_years:.1f}y | "
        f"edu={mp.education_level or 'N/A'} | "
        f"skills={len(mp.skills)} | "
        f"attempts={result.metadata.attempt_count}"
    )


def write_index_manifest(
    manifest_path: str | Path,
    *,
    internship_batch_id: str | None,
    position_id: str | None,
    index_path: Path,
    meta_path: Path,
    parsed_jsonl_path: Path | None,
    results: Sequence[ParseResult],
    errors: Sequence[BatchFileError],
    total_in_repository: int,
    overwrite_index: bool,
) -> None:
    """Persist a summary manifest JSON alongside scoped FAISS index artifacts."""
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "internship_batch_id": internship_batch_id,
        "position_id": position_id,
        "index_path": str(index_path),
        "meta_path": str(meta_path),
        "parsed_cvs_path": str(parsed_jsonl_path) if parsed_jsonl_path is not None else None,
        "overwrite_index": overwrite_index,
        "parsed_count": len(results),
        "skipped_count": len(errors),
        "total_in_repository": total_in_repository,
        "cv_ids": [res.matching_profile.cv_id for res in results],
        "errors": [
            {
                "file_path": str(err.file_path),
                "error_code": err.error_code,
                "message": err.message,
            }
            for err in errors
        ],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
