"""Multi-Signal Candidate Pooling (TREC-style) for unjudged (JD, CV) pairs in datasets/test.

Builds an unbiased candidate pool per JD using 4 independent signals (without HybridScorer):
  1. Exact / High-coverage Must-Have Skill Overlap
  2. Role & Domain Family Equivalence / Neighborhood
  3. IDF-weighted Lexical TF-IDF Cosine Top-K
  4. Character + Word N-gram Multi-Vector Hashing Top-K
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from matching_engine.domain.entities.candidate import CVProfile
from matching_engine.domain.entities.job_description import JobDescription
from matching_engine.driven.ml.hashing_encoder_adapter import HashingEncoderAdapter

EQUIV_ROLES: dict[str, set[str]] = {
    "Senior Accountant / Financial Analyst": {"Senior Accountant / Financial Analyst"},
    "Business / Systems Analyst": {"Business / Systems Analyst"},
    "Salesforce BALocation: Phoenix or Salt Lake City (Onsite)": {
        "Business / Systems Analyst",
        "Enterprise Specialist / Analyst",
    },
    "Enterprise Specialist / Analyst": {
        "Enterprise Specialist / Analyst",
        "Business / Systems Analyst",
    },
    "Software Engineer / Developer": {
        "Software Engineer / Developer",
        "Senior Software Engineer",
        "Senior Backend Software Engineer",
        "Senior Full Stack Software Engineer",
        "Senior Frontend Software Engineer",
    },
    "Senior Frontend Software Engineer": {
        "Senior Frontend Software Engineer",
        "Senior Full Stack Software Engineer",
        "Software Engineer / Developer",
        "Senior Software Engineer",
    },
    "Electrical / Industrial Engineer": {"Electrical / Industrial Engineer"},
}

NEIGHBOR_ROLES: dict[str, set[str]] = {
    "Senior Accountant / Financial Analyst": {
        "Enterprise Specialist / Analyst",
        "Business / Systems Analyst",
    },
    "Business / Systems Analyst": {
        "Enterprise Specialist / Analyst",
        "Data Engineer / Architect",
        "Senior Accountant / Financial Analyst",
        "Supply Chain / Operations Manager",
        "Senior QA & Automation Engineer",
    },
    "Salesforce BALocation: Phoenix or Salt Lake City (Onsite)": {
        "Sales & Account Executive",
        "Software Engineer / Developer",
        "Marketing Specialist / Manager",
    },
    "Enterprise Specialist / Analyst": {
        "Senior Accountant / Financial Analyst",
        "Supply Chain / Operations Manager",
        "Data Engineer / Architect",
    },
    "Software Engineer / Developer": {
        "Software Engineering Manager",
        "DevOps / Cloud Engineer",
        "Data Engineer / Architect",
        "Machine Learning / AI Engineer",
        "Senior QA & Automation Engineer",
        "Systems / Network Administrator",
    },
    "Senior Frontend Software Engineer": {
        "Senior Backend Software Engineer",
        "Software Engineering Manager",
        "DevOps / Cloud Engineer",
        "Senior QA & Automation Engineer",
    },
    "Electrical / Industrial Engineer": {
        "Supply Chain / Operations Manager",
        "Systems / Network Administrator",
    },
}

GENERIC_UTILITY_SKILLS: set[str] = {
    "Microsoft Office",
    "Microsoft Excel",
    "Customer Service",
    "Network Administration",
    "Project Management",
    "Linux",
    "SQL",
    "Manual Testing",
}


def _dot(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _tfidf_vec(role: str, skills: list[str], skill_idf: dict[str, float]) -> Counter[str]:
    vec: Counter[str] = Counter()
    cleaned = role.lower()
    for ch in ("/", ":", "(", ")", "-", ",", "&"):
        cleaned = cleaned.replace(ch, " ")
    for token in cleaned.split():
        if len(token) > 1:
            vec[f"r:{token}"] += 2.0
    for skill in skills:
        vec[f"s:{skill.casefold()}"] += skill_idf.get(skill, 2.0)
    return vec


def _sparse_cosine(v1: Counter[str], v2: Counter[str]) -> float:
    common = set(v1) & set(v2)
    if not common:
        return 0.0
    num = sum(v1[k] * v2[k] for k in common)
    den = math.sqrt(sum(x * x for x in v1.values())) * math.sqrt(sum(x * x for x in v2.values()))
    return num / den if den > 1e-12 else 0.0


def build_pools(
    dataset_dir: Path,
    output_dir: Path,
    max_pool_per_jd: int = 65,
    prefix: str | None = None,
) -> dict:
    dataset_prefix = prefix or dataset_dir.resolve().name
    jds_raw = [
        json.loads(line)
        for line in (dataset_dir / f"{dataset_prefix}_jds.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cvs_raw = [
        json.loads(line)
        for line in (dataset_dir / f"{dataset_prefix}_cvs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    existing_pairs = json.loads(
        (dataset_dir / f"{dataset_prefix}_golden_eval_dataset.json").read_text(encoding="utf-8")
    )

    existing_keys = {(p["jd_id"], p["cv_id"]) for p in existing_pairs}
    existing_counts = Counter(p["jd_id"] for p in existing_pairs)

    n_cvs = len(cvs_raw)
    skill_df = Counter(s for c in cvs_raw for s in set(c["skills"]))
    skill_idf = {s: math.log((n_cvs + 1) / (df + 1)) + 1.0 for s, df in skill_df.items()}

    # Precompute TF-IDF and Hashing vectors for independent multi-retriever pooling
    encoder = HashingEncoderAdapter(dimension=512)
    cv_profiles = {c["cv_id"]: CVProfile.from_dict(c) for c in cvs_raw}
    cv_hash_vecs = {cid: encoder.encode_cv(prof) for cid, prof in cv_profiles.items()}
    cv_tfidf_vecs = {
        c["cv_id"]: _tfidf_vec(c["role_title"], c["skills"], skill_idf) for c in cvs_raw
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    total_pooled = 0

    for jd in jds_raw:
        jid = jd["jd_id"]
        jrole = jd["role_title"]
        must = set(jd["must_have_skills"])
        nice = set(jd["nice_to_have_skills"])
        equiv = EQUIV_ROLES.get(jrole, {jrole})
        neigh = NEIGHBOR_ROLES.get(jrole, set())

        jd_prof = JobDescription.from_dict(jd)
        jd_hash = encoder.encode_jd(jd_prof)
        jd_tfidf = _tfidf_vec(
            jrole, jd["must_have_skills"] * 2 + jd["nice_to_have_skills"], skill_idf
        )

        unjudged = [c for c in cvs_raw if (jid, c["cv_id"]) not in existing_keys]

        tfidf_scores = {
            c["cv_id"]: _sparse_cosine(jd_tfidf, cv_tfidf_vecs[c["cv_id"]]) for c in unjudged
        }
        hash_scores = {
            c["cv_id"]: (
                _dot(jd_hash.skills, cv_hash_vecs[c["cv_id"]].skills)
                + _dot(jd_hash.experience, cv_hash_vecs[c["cv_id"]].experience)
                + _dot(jd_hash.role, cv_hash_vecs[c["cv_id"]].role)
            )
            / 3.0
            for c in unjudged
        }

        top_tfidf_ids = {
            c["cv_id"]
            for c in sorted(unjudged, key=lambda x: tfidf_scores[x["cv_id"]], reverse=True)[:25]
        }
        top_hash_ids = {
            c["cv_id"]
            for c in sorted(unjudged, key=lambda x: hash_scores[x["cv_id"]], reverse=True)[:25]
        }

        mandatory_pool: list[dict] = []
        optional_pool: list[dict] = []

        for c in unjudged:
            cid = c["cv_id"]
            cskills = set(c["skills"])
            crole = c["role_title"]
            matched_must = must & cskills
            matched_nice = nice & cskills
            specific_must = matched_must - GENERIC_UTILITY_SKILLS

            # Mandatory keep: high likelihood of grade >= 2 (never drop these)
            is_mandatory = False
            if must and matched_must == must:
                if len(must) >= 2 or next(iter(must)) not in ("Audit", "Microsoft Office"):
                    is_mandatory = True
                elif crole in equiv or crole in neigh or matched_nice:
                    is_mandatory = True
            if crole in equiv and (
                len(matched_must) >= max(1, len(must) // 2) or (not must and matched_nice)
            ):
                is_mandatory = True
            if len(must) >= 3 and len(matched_must) >= len(must) - 1 and (
                crole in equiv or crole in neigh
            ):
                is_mandatory = True

            if is_mandatory:
                mandatory_pool.append(c)
                continue

            # Secondary pool: partial relevance (grade 1-2) or hard negatives
            is_secondary = False
            if len(must) >= 2 and len(matched_must) >= math.ceil(len(must) / 2):
                if specific_must or crole in equiv or crole in neigh:
                    is_secondary = True
            if any(skill_df.get(s, 0) <= 65 for s in matched_must):
                is_secondary = True
            if crole in equiv:
                is_secondary = True
            if crole in neigh and (matched_must or len(matched_nice) >= 2):
                is_secondary = True
            if cid in top_tfidf_ids or cid in top_hash_ids:
                is_secondary = True

            if is_secondary:
                optional_pool.append(c)

        def _rank_key(c: dict) -> float:
            cskills = set(c["skills"])
            role_b = 2.0 if c["role_title"] in equiv else (1.0 if c["role_title"] in neigh else 0.0)
            m_ratio = len(must & cskills) / max(1, len(must))
            n_ratio = len(nice & cskills) / max(1, len(nice)) if nice else 0.0
            return (
                m_ratio * 3.0
                + role_b
                + n_ratio * 0.5
                + tfidf_scores[c["cv_id"]]
                + hash_scores[c["cv_id"]]
            )

        mandatory_pool.sort(key=_rank_key, reverse=True)
        optional_pool.sort(key=_rank_key, reverse=True)

        remaining_slots = max(0, max_pool_per_jd - len(mandatory_pool))
        selected = mandatory_pool + optional_pool[:remaining_slots]
        # Sort by cv_id so Judge sees candidates in neutral ID order (no ranking position bias!)
        selected.sort(key=lambda c: c["cv_id"])

        payload = {
            "jd": jd,
            "candidates": [
                {
                    "cv_id": c["cv_id"],
                    "role_title": c["role_title"],
                    "skills": c["skills"],
                    "experience_years": c["experience_years"],
                    "education_level": c["education_level"],
                }
                for c in selected
            ],
        }
        (output_dir / f"{jid}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        total_pooled += len(selected)
        summary_rows.append(
            {
                "jd_id": jid,
                "role_title": jrole,
                "existing_pairs": existing_counts[jid],
                "mandatory_count": len(mandatory_pool),
                "pooled_count": len(selected),
            }
        )

    summary = {
        "num_jds": len(jds_raw),
        "num_cvs": len(cvs_raw),
        "existing_pairs": len(existing_pairs),
        "total_pooled_unjudged": total_pooled,
        "per_jd": summary_rows,
    }
    (output_dir / "_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build multi-signal candidate pools for test JDs.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "test",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--max-pool-per-jd",
        type=int,
        default=55,
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default=None,
        help="Dataset filename prefix (defaults to the dataset_dir folder name, e.g. 'validate').",
    )
    args = parser.parse_args()
    summary = build_pools(args.dataset_dir, args.output_dir, args.max_pool_per_jd, args.prefix)
    print(
        f"[OK] Built pools for {summary['num_jds']} JDs: "
        f"{summary['total_pooled_unjudged']} unjudged pairs pooled "
        f"(mandatory sum = {sum(r['mandatory_count'] for r in summary['per_jd'])})."
    )
    for row in summary["per_jd"]:
        print(
            f"  {row['jd_id']}: exist={row['existing_pairs']:3d} | "
            f"mandatory={row['mandatory_count']:2d} | pooled={row['pooled_count']:2d} | {row['role_title']}"
        )


if __name__ == "__main__":
    main()
