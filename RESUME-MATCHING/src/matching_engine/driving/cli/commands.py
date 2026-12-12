"""CLI Driving Adapter (`python -m matching_engine <command> ...`)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TextIO

from matching_engine.container import (
    DEFAULT_CONFIG_PATH,
    AppContainer,
    EncoderBackend,
    EngineSettings,
    PROJECT_ROOT,
    build_container,
    resolve_index_path,
)
from matching_engine.domain.entities.candidate import CVProfile
from matching_engine.domain.entities.evaluation import EvaluationPair
from matching_engine.domain.entities.job_description import JobDescription
from matching_engine.driving.cli.presenters import (
    present_evaluation_report,
    present_index_results,
    present_match_results,
)


def _load_json_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy đường dẫn dữ liệu: {path}")

    if path.is_dir():
        collected: list[dict[str, Any]] = []
        for child in sorted(path.iterdir()):
            if child.is_file() and child.suffix.lower() in (".json", ".jsonl"):
                collected.extend(_load_json_records(child))
        return collected

    if path.suffix.lower() == ".jsonl":
        records: list[dict[str, Any]] = []
        for line_no, raw_line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            stripped = raw_line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not isinstance(item, dict):
                raise ValueError(f"Dòng {line_no} trong '{path}' phải là JSON object.")
            records.append(item)
        return records

    loaded = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(loaded, dict):
        return [loaded]
    if isinstance(loaded, list):
        return [dict(item) for item in loaded]
    raise ValueError(f"Định dạng JSON không hợp lệ tại '{path}'.")


def _discover_default_jds() -> list[JobDescription]:
    candidates = [
        PROJECT_ROOT / "data" / "jds",
        PROJECT_ROOT / "data" / "jd_sample.json",
    ]
    found: dict[str, JobDescription] = {}
    for path in candidates:
        if path.exists():
            for raw in _load_json_records(path):
                if "jd_id" in raw:
                    jd = JobDescription.from_dict(raw)
                    found[jd.jd_id] = jd
    return list(found.values())


def _add_common_flags(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Đường dẫn tới file cấu hình TOML (mặc định: configs/matching.toml).",
    )
    subparser.add_argument(
        "--index-path",
        type=Path,
        default=None,
        help="Đường dẫn tới file lưu vector `.faiss` (mặc định từ cấu hình).",
    )
    subparser.add_argument(
        "--internship-batch-id",
        "--batch-id",
        dest="internship_batch_id",
        type=str,
        default=None,
        help="Mã đợt thực tập, dùng kèm --position-id để trỏ tới result/{batch_id}/{position_id}/candidates.faiss.",
    )
    subparser.add_argument(
        "--position-id",
        dest="position_id",
        type=str,
        default=None,
        help="Mã vị trí tuyển dụng, dùng kèm --internship-batch-id để trỏ tới result/{batch_id}/{position_id}/candidates.faiss.",
    )
    subparser.add_argument(
        "--result-root",
        type=Path,
        default=None,
        help="Thư mục gốc cho result/{batch_id}/{position_id}/ (mặc định từ matching.toml hoặc 'result/').",
    )
    subparser.add_argument(
        "--taxonomy-path",
        type=Path,
        default=None,
        help="Đường dẫn tới file từ điển `skill_taxonomy.json`.",
    )
    subparser.add_argument(
        "--encoder",
        choices=("bge-m3", "hashing"),
        default=None,
        help="Chọn backend sinh vector: 'bge-m3' (Transformer) hoặc 'hashing' (nhẹ offline).",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m matching_engine",
        description="CV-JD Matching & Ranking Engine (Hexagonal CLI Driving Adapter)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. Subcommand: index
    p_index = subparsers.add_parser(
        "index",
        help="Lập chỉ mục một CV hoặc lô CV (.json / .jsonl / thư mục) vào file .faiss.",
    )
    p_index.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Đường dẫn tới file CV (.json/.jsonl) hoặc thư mục chứa các file CV.",
    )
    p_index.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Đường dẫn file JSON xuất kết quả lập chỉ mục (tùy chọn).",
    )
    _add_common_flags(p_index)

    # 2. Subcommand: match
    p_match = subparsers.add_parser(
        "match",
        help="Đối chiếu và xếp hạng Top-K ứng viên phù hợp nhất cho một JD.",
    )
    p_match.add_argument(
        "--jd",
        type=Path,
        required=True,
        help="Đường dẫn tới file JSON mô tả công việc (JD).",
    )
    p_match.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Số lượng ứng viên xếp hạng cao nhất cần trả về (mặc định: 10).",
    )
    p_match.add_argument(
        "--coarse-top-n",
        type=int,
        default=50,
        help="Số lượng ứng viên lọc sơ bộ ở Giai đoạn 1 (mặc định: 50).",
    )
    p_match.add_argument(
        "--rerank",
        action="store_true",
        help="Bật Giai đoạn 3 Cross-Encoder Rerank (BAAI/bge-reranker-v2-m3).",
    )
    p_match.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Đường dẫn file JSON lưu danh sách MatchResult (tùy chọn).",
    )
    _add_common_flags(p_match)

    # 3. Subcommand: evaluate
    p_eval = subparsers.add_parser(
        "evaluate",
        help="Chạy đánh giá chất lượng xếp hạng (NDCG@K, MRR, Recall@K) trên Golden Dataset.",
    )
    p_eval.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Đường dẫn tới file Golden Evaluation Dataset (.jsonl / .json).",
    )
    p_eval.add_argument(
        "--jds",
        type=Path,
        default=None,
        help="Đường dẫn tới file/thư mục JD (mặc định tự tìm trong data/jd_sample.json).",
    )
    p_eval.add_argument(
        "--cvs",
        type=Path,
        default=None,
        help="Tùy chọn: nạp & lập chỉ mục thêm tập CV này trước khi chạy đánh giá.",
    )
    p_eval.add_argument(
        "--k",
        type=int,
        default=10,
        help="Ngưỡng K để tính NDCG@K và Recall@K (mặc định: 10).",
    )
    p_eval.add_argument(
        "--coarse-top-n",
        type=int,
        default=50,
        help="Số lượng ứng viên lọc sơ bộ ở Giai đoạn 1 (mặc định: 50).",
    )
    p_eval.add_argument(
        "--rerank",
        action="store_true",
        help="Bật Giai đoạn 3 Cross-Encoder Rerank khi đánh giá.",
    )
    p_eval.add_argument(
        "--judged-only",
        action="store_true",
        help="Chỉ chấm điểm và xếp hạng trên tập CV đã gán nhãn của từng JD (bỏ CV unjudged).",
    )
    p_eval.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Đường dẫn xuất báo cáo đánh giá ra file JSON (tùy chọn).",
    )
    _add_common_flags(p_eval)

    return parser


ContainerFactory = Callable[..., AppContainer]


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    container_factory: ContainerFactory = build_container,
) -> int:
    out_stream = stdout if stdout is not None else sys.stdout
    err_stream = stderr if stderr is not None else sys.stderr

    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        encoder_choice: EncoderBackend | None = args.encoder
        effective_index_override = args.index_path
        if (
            args.internship_batch_id is not None
            or args.position_id is not None
            or args.result_root is not None
        ):
            cli_settings = EngineSettings.from_toml(args.config)
            effective_index_override = resolve_index_path(
                settings=cli_settings,
                index_path=args.index_path,
                internship_batch_id=args.internship_batch_id,
                position_id=args.position_id,
                result_root=args.result_root,
            )

        container = container_factory(
            config_path=args.config,
            index_path=effective_index_override,
            taxonomy_path=args.taxonomy_path,
            encoder_backend=encoder_choice,
        )

        if args.command == "index":
            raw_cvs = _load_json_records(args.input)
            profiles = [CVProfile.from_dict(item) for item in raw_cvs]
            results = container.indexing_service.index_batch(profiles)
            total_count = container.candidate_repository.count()
            effective_path = effective_index_override or container.settings.index_path
            present_index_results(
                results=results,
                total_in_repo=total_count,
                index_path=effective_path,
                stream=out_stream,
                output_path=args.output,
            )
            return 0

        if args.command == "match":
            raw_jds = _load_json_records(args.jd)
            if not raw_jds:
                raise ValueError(f"File JD '{args.jd}' không chứa dữ liệu.")
            jd = JobDescription.from_dict(raw_jds[0])
            matches = container.matching_service.match(
                jd=jd,
                top_k=args.top_k,
                coarse_top_n=args.coarse_top_n,
                use_reranker=bool(args.rerank),
            )
            present_match_results(
                jd_id=jd.jd_id,
                results=matches,
                stream=out_stream,
                output_path=args.output,
            )
            return 0

        if args.command == "evaluate":
            if args.cvs is not None:
                cv_records = _load_json_records(args.cvs)
                container.indexing_service.index_batch(
                    [CVProfile.from_dict(item) for item in cv_records]
                )

            raw_pairs = _load_json_records(args.dataset)
            pairs = [EvaluationPair.from_dict(item) for item in raw_pairs]

            if args.jds is not None:
                jds = [JobDescription.from_dict(item) for item in _load_json_records(args.jds)]
            else:
                jds = _discover_default_jds()

            report = container.evaluation_service.evaluate(
                jds=jds,
                pairs=pairs,
                k=args.k,
                coarse_top_n=args.coarse_top_n,
                use_reranker=bool(args.rerank),
                judged_only=bool(args.judged_only),
            )
            present_evaluation_report(
                report=report,
                stream=out_stream,
                output_path=args.output,
            )
            return 0

    except Exception as exc:  # noqa: BLE001
        err_stream.write(f"[ERROR] {exc}\n")
        return 1

    return 0


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass
    raise SystemExit(run_cli())
