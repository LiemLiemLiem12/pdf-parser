"""Integration tests: pdf_parser output -> matching_engine indexing & matching."""

import json
from pathlib import Path

from matching_engine.domain.entities.candidate import CVProfile
from matching_engine.domain.entities.job_description import JobDescription
from matching_engine.domain.normalization.skill_normalizer import SkillNormalizer
from matching_engine.domain.scoring.hybrid_scorer import HybridScorer
from matching_engine.driven.ml.hashing_encoder_adapter import HashingEncoderAdapter
from matching_engine.ports.inbound.indexing_service import IndexingService
from matching_engine.ports.inbound.matching_service import MatchingService
from pdf_parser.container import ParserContainer, ParserSettings
from pdf_parser.driving.cli.commands import main as parser_cli_main
from tests.fakes.fake_candidate_repository import FakeCandidateRepository


def test_parsed_cv_feeds_directly_into_matching_engine() -> None:
    container = ParserContainer(ParserSettings())
    parsed = container.parsing_service.parse_text(
        "Nguyen Van A - Backend Developer - Python, PostgreSQL, Docker",
        cv_id="CV_PARSED_001",
    )

    cv_profile = CVProfile.from_dict(parsed.matching_profile.to_dict())

    repo = FakeCandidateRepository()
    encoder = HashingEncoderAdapter(dimension=64)
    normalizer = SkillNormalizer({})
    indexing_service = IndexingService(
        candidate_repository=repo,
        encoder_port=encoder,
        normalizer=normalizer,
    )
    idx_res = indexing_service.index_cv(cv_profile)
    assert idx_res.cv_id == "CV_PARSED_001"
    assert idx_res.status == "indexed"

    matching_service = MatchingService(
        candidate_repository=repo,
        encoder_port=encoder,
        scorer=HybridScorer(),
        normalizer=normalizer,
    )
    jd = JobDescription(
        jd_id="JD_001",
        role_title="Backend Developer",
        must_have_skills=("Python", "PostgreSQL"),
        nice_to_have_skills=("Docker",),
        min_experience_years=2.0,
        education_level="Bachelor",
        experience_requirements="Build REST APIs in Python and PostgreSQL.",
    )
    results = matching_service.match(jd, top_k=5)
    assert len(results) == 1
    assert results[0].cv_id == "CV_PARSED_001"
    assert results[0].total_score > 0.0
    assert results[0].score_breakdown.constraint_penalty == 1.0


def test_cli_parse_outputs_valid_matching_json(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PDF_PARSER_MODE", "mock")
    monkeypatch.setenv("PDF_PARSER_MODEL_ALIAS", "mock")
    missing = tmp_path / "missing.pdf"
    exit_code = parser_cli_main(["parse", "--input", str(missing)])
    assert exit_code == 1

    container = ParserContainer(ParserSettings())
    parsed = container.parsing_service.parse_text("Python developer", cv_id="CV_CLI_01")
    out_file = tmp_path / "cv_cli.json"
    out_file.write_text(
        json.dumps(parsed.matching_profile.to_dict(), indent=2),
        encoding="utf-8",
    )
    loaded = CVProfile.from_dict(json.loads(out_file.read_text(encoding="utf-8")))
    assert loaded.cv_id == "CV_CLI_01"


def _write_minimal_pdf(path: Path, text: str) -> None:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


def test_cli_parse_batch_parallel_with_skip_errors(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("PDF_PARSER_MODE", "mock")
    monkeypatch.setenv("PDF_PARSER_MODEL_ALIAS", "mock")

    in_dir = tmp_path / "cvs"
    in_dir.mkdir()
    _write_minimal_pdf(in_dir / "cv_01.pdf", "Alice - Python Backend Engineer - 3 years")
    _write_minimal_pdf(in_dir / "cv_02.pdf", "Bob - Data Engineer - 4 years")
    (in_dir / "cv_03_corrupt.pdf").write_bytes(b"not a valid pdf")

    out_jsonl = tmp_path / "parsed.jsonl"

    # Without --skip-errors, fail-fast returns exit code 1
    code_fail = parser_cli_main(
        ["parse-batch", "--input", str(in_dir), "--output", str(out_jsonl), "-k", "3"]
    )
    assert code_fail == 1
    assert not out_jsonl.exists()

    # With --skip-errors, valid files are written to JSONL and corrupt file is skipped
    code_ok = parser_cli_main(
        [
            "parse-batch",
            "--input",
            str(in_dir),
            "--output",
            str(out_jsonl),
            "-k",
            "3",
            "--skip-errors",
        ]
    )
    captured = capsys.readouterr()
    assert code_ok == 0
    assert "[SKIP] cv_03_corrupt.pdf" in captured.err
    lines = [line for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    parsed_profiles = [CVProfile.from_dict(json.loads(line)) for line in lines]
    assert len(parsed_profiles) == 2


def test_cli_parse_and_index_with_k(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PDF_PARSER_MODE", "mock")
    monkeypatch.setenv("PDF_PARSER_MODEL_ALIAS", "mock")

    in_dir = tmp_path / "cvs"
    in_dir.mkdir()
    _write_minimal_pdf(in_dir / "cv_01.pdf", "Alice - Python Backend Engineer")
    _write_minimal_pdf(in_dir / "cv_02.pdf", "Bob - ML Engineer")
    out_jsonl = tmp_path / "indexed_cvs.jsonl"

    index_path = tmp_path / "test_faiss.index"
    taxonomy_path = Path(__file__).resolve().parents[2] / "data" / "skill_taxonomy.json"
    matching_cfg = tmp_path / "matching.toml"
    matching_cfg.write_text(
        f'[ml]\nencoder_backend = "hashing"\nvector_dimension = 64\n\n'
        f'[storage]\nfaiss_index_path = "{index_path.as_posix()}"\n'
        f'taxonomy_path = "{taxonomy_path.as_posix()}"\n',
        encoding="utf-8",
    )

    exit_code = parser_cli_main(
        [
            "parse-and-index",
            "--input",
            str(in_dir),
            "--matching-config",
            str(matching_cfg),
            "--output",
            str(out_jsonl),
            "--k",
            "2",
        ]
    )
    assert exit_code == 0
    lines = [line for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2


def test_cli_parse_and_index_scoped_result_directory_and_matching_cli(
    tmp_path: Path, monkeypatch
) -> None:
    from matching_engine.driving.cli.commands import run_cli as matching_run_cli

    monkeypatch.setenv("PDF_PARSER_MODE", "mock")
    monkeypatch.setenv("PDF_PARSER_MODEL_ALIAS", "mock")

    in_dir = tmp_path / "cvs"
    in_dir.mkdir()
    _write_minimal_pdf(in_dir / "cv_01.pdf", "Alice - Python Backend Engineer")
    _write_minimal_pdf(in_dir / "cv_02.pdf", "Bob - ML Engineer")

    result_root = tmp_path / "result"
    taxonomy_path = Path(__file__).resolve().parents[2] / "data" / "skill_taxonomy.json"
    matching_cfg = tmp_path / "matching.toml"
    matching_cfg.write_text(
        f'[ml]\nencoder_backend = "bge-m3"\nvector_dimension = 64\n\n'
        f'[storage]\ntaxonomy_path = "{taxonomy_path.as_posix()}"\n',
        encoding="utf-8",
    )

    exit_code = parser_cli_main(
        [
            "parse-and-index",
            "--input",
            str(in_dir),
            "--matching-config",
            str(matching_cfg),
            "--internship-batch-id",
            "BATCH_2026_01",
            "--position-id",
            "POS_BACKEND",
            "--result-root",
            str(result_root),
            "--encoder",
            "hashing",
            "--k",
            "2",
        ]
    )
    assert exit_code == 0

    scoped_dir = result_root / "BATCH_2026_01" / "POS_BACKEND"
    faiss_path = scoped_dir / "candidates.faiss"
    meta_path = scoped_dir / "candidates.meta.json"
    parsed_jsonl_path = scoped_dir / "parsed_cvs.jsonl"
    manifest_path = scoped_dir / "index_manifest.json"

    assert faiss_path.exists()
    assert meta_path.exists()
    assert parsed_jsonl_path.exists()
    assert manifest_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["internship_batch_id"] == "BATCH_2026_01"
    assert manifest["position_id"] == "POS_BACKEND"
    assert manifest["parsed_count"] == 2
    assert manifest["total_in_repository"] == 2

    jd_path = tmp_path / "jd.json"
    jd_path.write_text(
        json.dumps(
            {
                "jd_id": "JD_POS_BACKEND",
                "role_title": "Backend Engineer",
                "must_have_skills": ["Python"],
                "nice_to_have_skills": [],
                "min_experience_years": 0.0,
                "education_level": "Bachelor",
                "experience_requirements": "Build Python services.",
            }
        ),
        encoding="utf-8",
    )
    match_out = tmp_path / "match_results.json"
    match_code = matching_run_cli(
        [
            "match",
            "--jd",
            str(jd_path),
            "--config",
            str(matching_cfg),
            "--internship-batch-id",
            "BATCH_2026_01",
            "--position-id",
            "POS_BACKEND",
            "--result-root",
            str(result_root),
            "--encoder",
            "hashing",
            "--output",
            str(match_out),
        ]
    )
    assert match_code == 0
    matched = json.loads(match_out.read_text(encoding="utf-8"))
    assert len(matched) == 2


def test_cli_parse_and_index_overwrite_index(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PDF_PARSER_MODE", "mock")
    monkeypatch.setenv("PDF_PARSER_MODEL_ALIAS", "mock")

    in_dir = tmp_path / "cvs"
    in_dir.mkdir()
    cv1 = in_dir / "cv_01.pdf"
    cv2 = in_dir / "cv_02.pdf"
    _write_minimal_pdf(cv1, "Alice - Python Engineer")
    _write_minimal_pdf(cv2, "Bob - Data Engineer")

    result_root = tmp_path / "result"
    taxonomy_path = Path(__file__).resolve().parents[2] / "data" / "skill_taxonomy.json"
    matching_cfg = tmp_path / "matching.toml"
    matching_cfg.write_text(
        f'[ml]\nencoder_backend = "hashing"\nvector_dimension = 64\n\n'
        f'[storage]\ntaxonomy_path = "{taxonomy_path.as_posix()}"\n',
        encoding="utf-8",
    )

    base_args = [
        "parse-and-index",
        "--input",
        str(in_dir),
        "--matching-config",
        str(matching_cfg),
        "--internship-batch-id",
        "BATCH_02",
        "--position-id",
        "POS_DATA",
        "--result-root",
        str(result_root),
    ]
    assert parser_cli_main(base_args) == 0

    cv2.unlink()
    assert parser_cli_main([*base_args, "--overwrite-index"]) == 0

    manifest = json.loads(
        (result_root / "BATCH_02" / "POS_DATA" / "index_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["total_in_repository"] == 1
    assert manifest["overwrite_index"] is True


def test_cli_parse_and_index_scope_validation_errors(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("PDF_PARSER_MODE", "mock")
    monkeypatch.setenv("PDF_PARSER_MODEL_ALIAS", "mock")

    in_dir = tmp_path / "cvs"
    in_dir.mkdir()
    _write_minimal_pdf(in_dir / "cv_01.pdf", "Alice - Python Engineer")

    # Missing --position-id
    assert (
        parser_cli_main(
            [
                "parse-and-index",
                "--input",
                str(in_dir),
                "--internship-batch-id",
                "BATCH_01",
            ]
        )
        == 1
    )
    assert "position-id" in capsys.readouterr().err

    # Path traversal attempt
    assert (
        parser_cli_main(
            [
                "parse-and-index",
                "--input",
                str(in_dir),
                "--internship-batch-id",
                "BATCH_01",
                "--position-id",
                "../escape",
            ]
        )
        == 1
    )
    assert "position_id" in capsys.readouterr().err

    # Conflicting --index-path and batch/position
    assert (
        parser_cli_main(
            [
                "parse-and-index",
                "--input",
                str(in_dir),
                "--internship-batch-id",
                "BATCH_01",
                "--position-id",
                "POS_01",
                "--index-path",
                str(tmp_path / "custom.faiss"),
            ]
        )
        == 1
    )
    assert "index-path" in capsys.readouterr().err
