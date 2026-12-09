"""Terminal & JSON output presenters for the CLI Driving Adapter."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from matching_engine.domain.entities.evaluation import EvaluationReport
from matching_engine.domain.entities.match_result import IndexResult, MatchResult


def present_index_results(
    results: Sequence[IndexResult],
    total_in_repo: int,
    index_path: Path,
    stream: TextIO,
    output_path: Path | None = None,
) -> None:
    payload = {
        "indexed_count": len(results),
        "total_in_repository": total_in_repo,
        "index_path": str(index_path),
        "items": [r.to_dict() for r in results],
    }
    stream.write(
        f"[OK] Đã lập chỉ mục {len(results)} CV (tổng trong kho: {total_in_repo}) "
        f"-> {index_path}\n"
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        stream.write(f"[OK] Đã xuất kết quả indexing ra: {output_path}\n")


def present_match_results(
    jd_id: str,
    results: Sequence[MatchResult],
    stream: TextIO,
    output_path: Path | None = None,
) -> None:
    serialized = [r.to_dict() for r in results]
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(serialized, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    if not results:
        stream.write(f"[INFO] Không tìm thấy ứng viên nào trong kho cho JD '{jd_id}'.\n")
        return

    stream.write(f"\n=== KẾT QUẢ XẾP HẠNG CHO JD: {jd_id} (Top {len(results)}) ===\n")
    header = (
        f"{'Rank':<6}{'CV ID':<14}{'Total':<9}"
        f"{'Skills':<9}{'Exp':<9}{'Role':<9}{'Penalty':<9}\n"
    )
    stream.write(header)
    stream.write("-" * len(header.strip()) + "\n")

    for item in results:
        b = item.score_breakdown
        stream.write(
            f"#{item.rank:<5}{item.cv_id:<14}{item.total_score:<9.4f}"
            f"{b.skills_score:<9.4f}{b.experience_score:<9.4f}"
            f"{b.role_score:<9.4f}{b.constraint_penalty:<9.4f}\n"
        )
        exp = item.explanation
        if exp.matched_must_have_skills:
            stream.write(
                f"      + Kỹ năng bắt buộc đạt: {', '.join(exp.matched_must_have_skills)}\n"
            )
        if exp.missing_must_have_skills:
            stream.write(
                f"      - Kỹ năng bắt buộc thiếu: {', '.join(exp.missing_must_have_skills)}\n"
            )
        if exp.matched_nice_to_have_skills:
            stream.write(
                f"      * Kỹ năng cộng thêm: {', '.join(exp.matched_nice_to_have_skills)}\n"
            )
        for note in exp.constraint_notes:
            stream.write(f"      ! Ràng buộc: {note}\n")

    if output_path is not None:
        stream.write(f"\n[OK] Đã xuất JSON chi tiết ra: {output_path}\n")


def present_evaluation_report(
    report: EvaluationReport,
    stream: TextIO,
    output_path: Path | None = None,
) -> None:
    payload = report.to_dict()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    stream.write(
        f"\n=== BÁO CÁO ĐÁNH GIÁ MÔ HÌNH ({report.evaluation_mode}, K = {report.k}, "
        f"JDs = {report.num_queries} [Có dương = {report.num_queries_with_positives}], "
        f"Pairs = {report.num_pairs}) ===\n"
    )
    stream.write(f"  * NDCG@{report.k:<4}          : {report.ndcg_at_k:.4f}\n")
    stream.write(f"  * MRR                : {report.mrr:.4f}\n")
    stream.write(f"  * Recall@{report.k:<2}          : {report.recall_at_k:.4f}\n")
    stream.write(f"  * Condensed NDCG@{report.k:<4}: {report.condensed_ndcg_at_k:.4f}\n")
    stream.write(f"  * Condensed MRR      : {report.condensed_mrr:.4f}\n")

    if output_path is not None:
        stream.write(f"\n[OK] Đã xuất báo cáo đánh giá JSON ra: {output_path}\n")
