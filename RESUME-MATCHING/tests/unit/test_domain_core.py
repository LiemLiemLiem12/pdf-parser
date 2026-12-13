"""Unit tests for Pure Python Domain modules: Normalizer, Constraints, Scorer, Metrics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from matching_engine.domain.entities import CVProfile, JobDescription, MultiVector  # noqa: E402
from matching_engine.domain.normalization import SkillNormalizer  # noqa: E402
from matching_engine.domain.scoring import (  # noqa: E402
    ConstraintEvaluator,
    HybridScorer,
    condensed_ndcg_at_k,
    condensed_reciprocal_rank,
    filter_judged_ids,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from matching_engine.driven.storage import JsonTaxonomyRepository  # noqa: E402


class DomainCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        taxonomy = JsonTaxonomyRepository().load_taxonomy()
        self.normalizer = SkillNormalizer(taxonomy)

    def test_skill_normalizer_maps_aliases_and_deduplicates(self) -> None:
        cv = CVProfile(
            cv_id="CV_1",
            role_title="  Backend   Developer ",
            skills=("nodejs", "Node.js", "psql", "k8s", "AWS EC2"),
            experience_years=3.5,
            education_level="Bachelor",
        )
        norm_cv = self.normalizer.normalize_cv(cv)
        self.assertEqual(norm_cv.role_title, "Backend Developer")
        self.assertEqual(
            norm_cv.skills,
            ("Node.js", "PostgreSQL", "Kubernetes", "Amazon Web Services"),
        )

        jd = JobDescription(
            jd_id="JD_1",
            role_title="Senior Backend",
            must_have_skills=("NodeJS", "Postgres"),
            nice_to_have_skills=("PostgreSQL", "AWS"),
            min_experience_years=3.0,
        )
        norm_jd = self.normalizer.normalize_jd(jd)
        self.assertEqual(norm_jd.must_have_skills, ("Node.js", "PostgreSQL"))
        self.assertEqual(norm_jd.nice_to_have_skills, ("Amazon Web Services",))

    def test_constraint_evaluator_experience_and_education(self) -> None:
        evaluator = ConstraintEvaluator(min_experience_penalty_floor=0.30)
        jd = JobDescription(
            jd_id="JD_1",
            role_title="Senior Dev",
            min_experience_years=4.0,
            education_level="Bachelor",
        )

        qualified_cv = CVProfile(
            cv_id="CV_OK",
            role_title="Senior Dev",
            skills=(),
            experience_years=4.5,
            education_level="Master",
        )
        res_ok = evaluator.evaluate(qualified_cv, jd)
        self.assertAlmostEqual(res_ok.penalty, 1.0)
        self.assertIn("Meets experience requirement (4.5 >= 4.0 years)", res_ok.notes)

        under_exp_cv = CVProfile(
            cv_id="CV_LOW",
            role_title="Junior Dev",
            skills=(),
            experience_years=2.0,
            education_level="Cao đẳng",
        )
        res_low = evaluator.evaluate(under_exp_cv, jd)
        # 2.0 / 4.0 = 0.50 * 0.90 (college < bachelor) = 0.45
        self.assertAlmostEqual(res_low.penalty, 0.45)
        self.assertEqual(len(res_low.notes), 2)

    def test_hybrid_scorer_explainable_breakdown(self) -> None:
        scorer = HybridScorer()
        jd = self.normalizer.normalize_jd(
            JobDescription(
                jd_id="JD_2026_001",
                role_title="Senior Backend Engineer (Node.js)",
                must_have_skills=("Node.js", "TypeScript", "PostgreSQL", "Docker"),
                nice_to_have_skills=("AWS", "Redis", "Kubernetes"),
                min_experience_years=3.0,
                education_level="Bachelor",
            )
        )
        cv = self.normalizer.normalize_cv(
            CVProfile(
                cv_id="CV_98412",
                role_title="Backend Developer",
                skills=("TypeScript", "Node.js", "PostgreSQL", "Docker", "AWS EC2"),
                experience_years=3.5,
                education_level="Bachelor",
            )
        )
        unit = MultiVector.from_sequences([1.0, 0.0], [1.0, 0.0], [1.0, 0.0])
        detail = scorer.score_candidate(jd=jd, jd_vectors=unit, cv=cv, cv_vectors=unit)

        self.assertEqual(
            detail.explanation.matched_must_have_skills,
            ("Node.js", "TypeScript", "PostgreSQL", "Docker"),
        )
        self.assertEqual(detail.explanation.missing_must_have_skills, ())
        self.assertEqual(
            detail.explanation.matched_nice_to_have_skills,
            ("Amazon Web Services",),
        )
        self.assertEqual(
            detail.explanation.constraint_notes,
            ("Meets experience requirement (3.5 >= 3.0 years)",),
        )
        self.assertGreater(detail.total_score, 0.90)

    def test_hybrid_scorer_relevant_intern_outranks_unrelated_experienced_cv(self) -> None:
        scorer = HybridScorer()
        jd = self.normalizer.normalize_jd(
            JobDescription(
                jd_id="JD_IT_001",
                role_title="Senior Backend & Data Engineer (Python)",
                must_have_skills=("Python", "SQL", "PostgreSQL", "Docker", "FastAPI"),
                nice_to_have_skills=("Redis", "Kubernetes", "AWS"),
                min_experience_years=3.0,
                education_level="Bachelor",
            )
        )
        intern_cv = self.normalizer.normalize_cv(
            CVProfile(
                cv_id="CV_TranThanhLiem",
                role_title="Software Engineer Intern",
                skills=("Python", "PostgreSQL", "Docker", "Redis", "AWS"),
                experience_years=0.0,
                education_level="Bachelor",
            )
        )
        unrelated_cv = self.normalizer.normalize_cv(
            CVProfile(
                cv_id="CV_ScienceTeacher",
                role_title="Science Teacher",
                skills=("Lesson Planning", "Classroom Management"),
                experience_years=4.0,
                education_level="Bachelor",
            )
        )

        # Simulate BGE-M3 dense vectors: ~0.75 similarity for IT intern, ~0.45 baseline for unrelated
        jd_vec = MultiVector.from_sequences([1.0, 0.0], [1.0, 0.0], [1.0, 0.0])
        intern_vec = MultiVector.from_sequences([0.75, 0.6614], [0.75, 0.6614], [0.75, 0.6614])
        unrelated_vec = MultiVector.from_sequences([0.45, 0.8930], [0.45, 0.8930], [0.45, 0.8930])

        intern_score = scorer.score_candidate(jd=jd, jd_vectors=jd_vec, cv=intern_cv, cv_vectors=intern_vec)
        unrelated_score = scorer.score_candidate(jd=jd, jd_vectors=jd_vec, cv=unrelated_cv, cv_vectors=unrelated_vec)

        self.assertGreater(intern_score.total_score, unrelated_score.total_score)
        self.assertEqual(unrelated_score.explanation.matched_must_have_skills, ())

    def test_ranking_metrics_ndcg_mrr_recall(self) -> None:
        grades = {"CV_A": 3, "CV_B": 2, "CV_C": 1, "CV_D": 0}
        ideal_order = ["CV_A", "CV_B", "CV_C", "CV_D"]
        self.assertAlmostEqual(ndcg_at_k(ideal_order, grades, k=4), 1.0)
        self.assertAlmostEqual(reciprocal_rank(ideal_order, grades), 1.0)
        self.assertAlmostEqual(recall_at_k(ideal_order, grades, k=2), 1.0)

        suboptimal = ["CV_D", "CV_B", "CV_A", "CV_C"]
        self.assertLess(ndcg_at_k(suboptimal, grades, k=4), 1.0)
        self.assertAlmostEqual(reciprocal_rank(suboptimal, grades), 0.5)
        self.assertAlmostEqual(recall_at_k(suboptimal, grades, k=2), 0.5)

    def test_condensed_metrics_ignore_unjudged_candidates(self) -> None:
        grades = {"CV_A": 3, "CV_B": 2, "CV_C": 0}
        ranked_with_unjudged = ["CV_U1", "CV_U2", "CV_A", "CV_U3", "CV_B", "CV_C"]

        self.assertEqual(filter_judged_ids(ranked_with_unjudged, grades), ["CV_A", "CV_B", "CV_C"])
        # Raw metrics penalize unjudged candidates at the top
        self.assertLess(ndcg_at_k(ranked_with_unjudged, grades, k=3), 1.0)
        self.assertAlmostEqual(reciprocal_rank(ranked_with_unjudged[:3], grades), 1.0 / 3.0)
        # Condensed metrics ignore unjudged candidates and preserve judged order
        self.assertAlmostEqual(condensed_ndcg_at_k(ranked_with_unjudged, grades, k=3), 1.0)
        self.assertAlmostEqual(condensed_reciprocal_rank(ranked_with_unjudged, grades, k=3), 1.0)


if __name__ == "__main__":
    unittest.main()
