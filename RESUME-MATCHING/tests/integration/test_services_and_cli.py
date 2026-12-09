"""End-to-end integration tests for Services, DI Container, and CLI (`index`, `match`, `evaluate`)."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from matching_engine.container import AppContainer, build_container  # noqa: E402
from matching_engine.driving.cli.commands import run_cli  # noqa: E402
from tests.fakes import FakeCandidateRepository, FakeEncoder, FakeReranker  # noqa: E402


class ServicesAndCliIntegrationTests(unittest.TestCase):
    def test_end_to_end_cli_index_match_and_evaluate_with_sample_datasets(self) -> None:
        shared_repo = FakeCandidateRepository()
        fake_encoder = FakeEncoder(dimension=256)
        fake_reranker = FakeReranker(
            fixed_scores={
                "CV_98413": 0.99,
                "CV_98412": 0.94,
                "CV_98414": 0.65,
                "CV_98415": 0.45,
                "CV_98416": 0.05,
            }
        )

        def test_container_factory(**kwargs: object) -> AppContainer:
            return build_container(
                config_path=kwargs.get("config_path", PROJECT_ROOT / "configs" / "matching.toml"),  # type: ignore[arg-type]
                candidate_repository=shared_repo,
                encoder_port=fake_encoder,
                reranker_port=fake_reranker,
            )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            match_out = tmp_path / "match_results.json"
            eval_out = tmp_path / "eval_report.json"

            # 1. Chạy CLI `index` với tập 5 CV mẫu
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            code_index = run_cli(
                ["index", "--input", str(PROJECT_ROOT / "data" / "sample_cvs.jsonl")],
                stdout=out_buf,
                stderr=err_buf,
                container_factory=test_container_factory,
            )
            self.assertEqual(code_index, 0, msg=err_buf.getvalue())
            self.assertEqual(shared_repo.count(), 5)

            # 2. Chạy CLI `match` (kèm --rerank) với JD_2026_001
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            code_match = run_cli(
                [
                    "match",
                    "--jd",
                    str(PROJECT_ROOT / "data" / "jd_sample.json"),
                    "--top-k",
                    "5",
                    "--rerank",
                    "--output",
                    str(match_out),
                ],
                stdout=out_buf,
                stderr=err_buf,
                container_factory=test_container_factory,
            )
            self.assertEqual(code_match, 0, msg=err_buf.getvalue())
            self.assertTrue(match_out.exists())

            ranked_json = json.loads(match_out.read_text(encoding="utf-8"))
            self.assertEqual(len(ranked_json), 5)

            # Hai ứng viên Node.js Senior/Mid đủ kinh nghiệm (CV_98413, CV_98412) phải đứng Top 2
            top_two_ids = {ranked_json[0]["cv_id"], ranked_json[1]["cv_id"]}
            self.assertEqual(top_two_ids, {"CV_98413", "CV_98412"})
            # Ứng viên thuần Frontend React (CV_98416) phải xếp cuối cùng
            self.assertEqual(ranked_json[-1]["cv_id"], "CV_98416")
            # Kiểm tra cấu trúc JSON contract khớp Mục 5.4 của plan.md
            self.assertIn("score_breakdown", ranked_json[0])
            self.assertIn("explanation", ranked_json[0])
            self.assertEqual(ranked_json[0]["rank"], 1)

            # 3. Chạy CLI `evaluate` trên Golden Evaluation Dataset
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            code_eval = run_cli(
                [
                    "evaluate",
                    "--dataset",
                    str(PROJECT_ROOT / "data" / "golden_eval_dataset.jsonl"),
                    "--k",
                    "5",
                    "--output",
                    str(eval_out),
                ],
                stdout=out_buf,
                stderr=err_buf,
                container_factory=test_container_factory,
            )
            self.assertEqual(code_eval, 0, msg=err_buf.getvalue())
            self.assertTrue(eval_out.exists())

            report_json = json.loads(eval_out.read_text(encoding="utf-8"))
            self.assertEqual(report_json["num_queries"], 1)
            self.assertEqual(report_json["num_queries_with_positives"], 1)
            self.assertEqual(report_json["evaluation_mode"], "full_corpus")
            self.assertEqual(report_json["num_pairs"], 5)
            self.assertGreaterEqual(report_json["metrics"]["ndcg@5"], 0.95)
            self.assertGreaterEqual(report_json["metrics"]["condensed_ndcg@5"], 0.95)
            self.assertAlmostEqual(report_json["metrics"]["mrr"], 1.0)
            self.assertAlmostEqual(report_json["metrics"]["condensed_mrr"], 1.0)
            self.assertAlmostEqual(report_json["metrics"]["recall@5"], 1.0)

            # 4. Chạy CLI `evaluate --judged-only` kèm JD không có nhãn dương để kiểm tra lọc mẫu số (#3)
            judged_out = tmp_path / "eval_judged_only.json"
            sample_jds = json.loads((PROJECT_ROOT / "data" / "jd_sample.json").read_text(encoding="utf-8"))
            extra_jd = dict(sample_jds if isinstance(sample_jds, dict) else sample_jds[0])
            extra_jd["jd_id"] = "JD_NO_POS"
            jds_file = tmp_path / "jds.json"
            jds_file.write_text(
                json.dumps([sample_jds if isinstance(sample_jds, dict) else sample_jds[0], extra_jd]),
                encoding="utf-8",
            )
            base_pairs = [
                json.loads(line)
                for line in (PROJECT_ROOT / "data" / "golden_eval_dataset.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            # Chỉ giữ cặp nhãn 0/1 cho JD_NO_POS (không có grade >= 2)
            base_pairs.append(
                {
                    "pair_id": "PAIR_NO_POS_1",
                    "jd_id": "JD_NO_POS",
                    "cv_id": "CV_98416",
                    "ground_truth": {
                        "overall_score": 0.18,
                        "relevance_grade": 0,
                        "sub_scores": {"skills_match": 0.1, "experience_match": 0.2, "role_match": 0.2},
                        "notes": "No fit",
                    },
                }
            )
            dataset_file = tmp_path / "golden_mixed.json"
            dataset_file.write_text(json.dumps(base_pairs), encoding="utf-8")

            out_buf = io.StringIO()
            err_buf = io.StringIO()
            code_judged = run_cli(
                [
                    "evaluate",
                    "--dataset",
                    str(dataset_file),
                    "--jds",
                    str(jds_file),
                    "--k",
                    "5",
                    "--judged-only",
                    "--rerank",
                    "--output",
                    str(judged_out),
                ],
                stdout=out_buf,
                stderr=err_buf,
                container_factory=test_container_factory,
            )
            self.assertEqual(code_judged, 0, msg=err_buf.getvalue())
            judged_report = json.loads(judged_out.read_text(encoding="utf-8"))
            self.assertEqual(judged_report["evaluation_mode"], "judged_only")
            self.assertEqual(judged_report["num_queries"], 2)
            self.assertEqual(judged_report["num_queries_with_positives"], 1)
            self.assertEqual(judged_report["num_queries_with_graded_gain"], 1)
            # JD_NO_POS bị loại khỏi mẫu số MRR/Recall/NDCG nên vẫn đạt 1.0
            self.assertAlmostEqual(judged_report["metrics"]["condensed_mrr"], 1.0)
            self.assertAlmostEqual(judged_report["metrics"]["recall@5"], 1.0)
            self.assertGreaterEqual(judged_report["metrics"]["condensed_ndcg@5"], 0.95)


if __name__ == "__main__":
    unittest.main()
