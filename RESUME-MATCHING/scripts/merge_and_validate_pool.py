"""Merge original test_golden_eval_dataset.json with newly judged candidate pools,
validate all domain invariants, and export a stratified human-audit CSV sample.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from matching_engine.domain.entities.evaluation import EvaluationPair

GRADE_BANDS: dict[int, tuple[float, float, str]] = {
    3: (0.85, 0.96, "Phù hợp cao (Good Fit):"),
    2: (0.64, 0.79, "Phù hợp tiềm năng (Potential Fit):"),
    1: (0.36, 0.52, "Ít phù hợp (No Fit - mức độ liên quan thấp):"),
    0: (0.10, 0.21, "Không phù hợp (No Fit):"),
}


def merge_and_validate(
    dataset_dir: Path,
    pools_dir: Path,
    judged_dir: Path,
    output_json: Path,
    audit_csv: Path,
    max_pairs_per_jd_for_zeros: int = 100,
) -> dict:
    jds = {
        json.loads(line)["jd_id"]: json.loads(line)
        for line in (dataset_dir / "test_jds.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    cvs = {
        json.loads(line)["cv_id"]: json.loads(line)
        for line in (dataset_dir / "test_cvs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    original_pairs: list[dict] = json.loads(
        (dataset_dir / "test_golden_eval_dataset.json").read_text(encoding="utf-8")
    )

    orig_keys = {(p["jd_id"], p["cv_id"]) for p in original_pairs}
    orig_by_jd: dict[str, list[dict]] = defaultdict(list)
    for p in original_pairs:
        orig_by_jd[p["jd_id"]].append(p)

    errors: list[str] = []
    new_by_jd: dict[str, list[dict]] = {}

    for jid in sorted(jds.keys()):
        pool_file = pools_dir / f"{jid}.json"
        judged_file = judged_dir / f"{jid}.json"
        if not judged_file.exists():
            errors.append(f"Missing judged file: {judged_file}")
            continue

        pool_data = json.loads(pool_file.read_text(encoding="utf-8"))
        expected_cv_ids = [c["cv_id"] for c in pool_data["candidates"]]
        judged_items = json.loads(judged_file.read_text(encoding="utf-8"))

        got_cv_ids = [item["cv_id"] for item in judged_items]
        if set(got_cv_ids) != set(expected_cv_ids) or len(got_cv_ids) != len(expected_cv_ids):
            missing = sorted(set(expected_cv_ids) - set(got_cv_ids))
            extra = sorted(set(got_cv_ids) - set(expected_cv_ids))
            errors.append(
                f"{jid}: candidate mismatch (expected {len(expected_cv_ids)}, got {len(got_cv_ids)}; "
                f"missing={missing[:5]}, extra={extra[:5]})"
            )
            continue

        validated_for_jd: list[dict] = []
        for item in judged_items:
            cid = item["cv_id"]
            if item.get("jd_id") != jid:
                errors.append(f"{jid}/{cid}: wrong jd_id '{item.get('jd_id')}'")
                continue
            if (jid, cid) in orig_keys:
                errors.append(f"{jid}/{cid}: overlaps with original 855 pairs!")
                continue
            if cid not in cvs:
                errors.append(f"{jid}/{cid}: cv_id not found in test_cvs.jsonl")
                continue

            gt = item.get("ground_truth", {})
            grade = gt.get("relevance_grade")
            score = gt.get("overall_score")
            sub = gt.get("sub_scores", {})
            notes = str(gt.get("notes", "")).strip()

            if grade not in GRADE_BANDS:
                errors.append(f"{jid}/{cid}: invalid grade {grade}")
                continue
            lo, hi, prefix = GRADE_BANDS[grade]
            if not isinstance(score, (int, float)) or not (lo - 1e-6 <= float(score) <= hi + 1e-6):
                errors.append(f"{jid}/{cid}: grade={grade} score={score} outside [{lo}, {hi}]")
            if not notes.startswith(prefix):
                errors.append(f"{jid}/{cid}: notes does not start with '{prefix}' -> '{notes[:40]}'")
            if set(sub.keys()) != {"skills_match", "experience_match", "role_match"}:
                errors.append(f"{jid}/{cid}: invalid sub_scores keys {list(sub.keys())}")
            for sk, sv in sub.items():
                if not isinstance(sv, (int, float)) or not (0.0 <= float(sv) <= 1.0):
                    errors.append(f"{jid}/{cid}: invalid sub_score {sk}={sv}")

            validated_for_jd.append(
                {
                    "jd_id": jid,
                    "cv_id": cid,
                    "ground_truth": {
                        "overall_score": round(float(score), 2),
                        "relevance_grade": int(grade),
                        "sub_scores": {
                            "skills_match": round(float(sub["skills_match"]), 2),
                            "experience_match": round(float(sub["experience_match"]), 2),
                            "role_match": round(float(sub["role_match"]), 2),
                        },
                        "notes": notes,
                    },
                }
            )

        # Keep 100% of grade >= 1; if total pairs for this JD would exceed max_pairs_per_jd_for_zeros,
        # trim surplus newly-judged grade=0 pairs so coarse_top_n at k=100 is not inflated.
        non_zeros = [x for x in validated_for_jd if x["ground_truth"]["relevance_grade"] >= 1]
        zeros = [x for x in validated_for_jd if x["ground_truth"]["relevance_grade"] == 0]
        zeros.sort(key=lambda x: x["ground_truth"]["overall_score"], reverse=True)

        allowed_zeros = max(
            0, max_pairs_per_jd_for_zeros - len(orig_by_jd[jid]) - len(non_zeros)
        )
        kept_for_jd = non_zeros + zeros[:allowed_zeros]
        kept_for_jd.sort(key=lambda x: x["cv_id"])
        new_by_jd[jid] = kept_for_jd

    if errors:
        raise ValueError("Validation errors found:\n" + "\n".join(errors[:40]))

    # Keep 100% of the 855 original pairs intact at the head, then append new pairs with sequential IDs
    merged: list[dict] = list(original_pairs)
    next_idx = len(original_pairs) + 1
    appended_pairs: list[dict] = []

    for jid in sorted(new_by_jd.keys()):
        for item in new_by_jd[jid]:
            record = {
                "pair_id": f"TEST_PAIR_{next_idx:04d}",
                "jd_id": item["jd_id"],
                "cv_id": item["cv_id"],
                "ground_truth": item["ground_truth"],
            }
            # Validate through the actual Domain entity class
            EvaluationPair.from_dict(record)
            merged.append(record)
            appended_pairs.append(record)
            next_idx += 1

    # Final duplicate check across entire merged dataset
    all_keys = [(p["jd_id"], p["cv_id"]) for p in merged]
    if len(all_keys) != len(set(all_keys)):
        raise ValueError("Duplicate (jd_id, cv_id) detected in merged dataset!")

    output_json.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Export stratified 60-pair human audit CSV (UTF-8 with BOM for Excel compatibility)
    rng = random.Random(20261206)
    by_grade: dict[int, list[dict]] = defaultdict(list)
    for p in appended_pairs:
        by_grade[p["ground_truth"]["relevance_grade"]].append(p)

    audit_rows: list[dict] = []
    for g, target_n in ((3, 18), (2, 18), (1, 14), (0, 10)):
        pool_g = list(by_grade[g])
        rng.shuffle(pool_g)
        audit_rows.extend(pool_g[:target_n])
    audit_rows.sort(key=lambda x: (x["jd_id"], -x["ground_truth"]["relevance_grade"], x["cv_id"]))

    with audit_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "pair_id",
                "jd_id",
                "jd_role_title",
                "jd_must_have_skills",
                "jd_nice_to_have_skills",
                "jd_min_exp",
                "jd_edu",
                "cv_id",
                "cv_role_title",
                "cv_skills",
                "cv_exp",
                "cv_edu",
                "relevance_grade",
                "overall_score",
                "skills_match",
                "experience_match",
                "role_match",
                "notes",
            ]
        )
        for p in audit_rows:
            jd = jds[p["jd_id"]]
            cv = cvs[p["cv_id"]]
            gt = p["ground_truth"]
            sub = gt["sub_scores"]
            writer.writerow(
                [
                    p["pair_id"],
                    p["jd_id"],
                    jd["role_title"],
                    ", ".join(jd["must_have_skills"]),
                    ", ".join(jd["nice_to_have_skills"]),
                    jd["min_experience_years"],
                    jd["education_level"],
                    p["cv_id"],
                    cv["role_title"],
                    ", ".join(cv["skills"]),
                    cv["experience_years"],
                    cv["education_level"],
                    gt["relevance_grade"],
                    gt["overall_score"],
                    sub["skills_match"],
                    sub["experience_match"],
                    sub["role_match"],
                    gt["notes"],
                ]
            )

    # Compute before/after summary statistics
    orig_grades = Counter(p["ground_truth"]["relevance_grade"] for p in original_pairs)
    new_grades = Counter(p["ground_truth"]["relevance_grade"] for p in appended_pairs)
    merged_grades = Counter(p["ground_truth"]["relevance_grade"] for p in merged)

    merged_by_jd: dict[str, list[dict]] = defaultdict(list)
    for p in merged:
        merged_by_jd[p["jd_id"]].append(p)

    zero_pos_before = sorted(
        jid
        for jid in jds
        if sum(1 for p in orig_by_jd[jid] if p["ground_truth"]["relevance_grade"] >= 2) == 0
    )
    zero_pos_after = sorted(
        jid
        for jid in jds
        if sum(1 for p in merged_by_jd[jid] if p["ground_truth"]["relevance_grade"] >= 2) == 0
    )

    return {
        "original_count": len(original_pairs),
        "appended_count": len(appended_pairs),
        "merged_count": len(merged),
        "orig_grades": dict(sorted(orig_grades.items())),
        "appended_grades": dict(sorted(new_grades.items())),
        "merged_grades": dict(sorted(merged_grades.items())),
        "zero_pos_before": zero_pos_before,
        "zero_pos_after": zero_pos_after,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge and validate pooled test golden dataset.")
    parser.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "datasets" / "test")
    parser.add_argument("--pools-dir", type=Path, required=True)
    parser.add_argument("--judged-dir", type=Path, required=True)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "test" / "test_golden_eval_pooled.json",
    )
    parser.add_argument(
        "--audit-csv",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "test" / "test_pooled_audit_sample.csv",
    )
    args = parser.parse_args()
    stats = merge_and_validate(
        dataset_dir=args.dataset_dir,
        pools_dir=args.pools_dir,
        judged_dir=args.judged_dir,
        output_json=args.output_json,
        audit_csv=args.audit_csv,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
