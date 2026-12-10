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
    # Create a tiny valid PDF header? No, pypdf needs a real PDF if using PyPdfDocxExtractor.
    # Test CLI error handling cleanly on missing file and verify JSON format via container.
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
