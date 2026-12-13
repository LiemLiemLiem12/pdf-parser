"""Integration tests: jd_parser output -> matching_engine matching & CLI."""

import json
from pathlib import Path

from jd_parser.container import JDParserContainer, JDParserSettings
from jd_parser.driving.cli.commands import main as jd_cli_main
from matching_engine.container import build_container
from matching_engine.domain.entities.candidate import CVProfile
from matching_engine.domain.entities.job_description import JobDescription
from matching_engine.domain.normalization.skill_normalizer import SkillNormalizer
from matching_engine.domain.scoring.hybrid_scorer import HybridScorer
from matching_engine.driven.ml.hashing_encoder_adapter import HashingEncoderAdapter
from matching_engine.ports.inbound.indexing_service import IndexingService
from matching_engine.ports.inbound.matching_service import MatchingService
from tests.fakes.fake_candidate_repository import FakeCandidateRepository


def test_extracted_jd_from_markdown_and_html_matches_candidates(tmp_path: Path) -> None:
    container = JDParserContainer(JDParserSettings())

    md_result = container.extraction_service.extract_content(
        "# Senior Backend Engineer\n- Python\n- FastAPI\n- PostgreSQL\n- Docker",
        content_format="md",
        jd_id="JD_MD_001",
    )
    html_file = tmp_path / "backend_jd.html"
    html_file.write_text(
        "<html><body><h1>Senior Backend Engineer</h1><ul><li>Python</li><li>Docker</li></ul></body></html>",
        encoding="utf-8",
    )
    html_result = container.extraction_service.extract_file(html_file, jd_id="JD_HTML_001")

    repo = FakeCandidateRepository()
    encoder = HashingEncoderAdapter(dimension=64)
    normalizer = SkillNormalizer({})
    indexing = IndexingService(
        candidate_repository=repo,
        encoder_port=encoder,
        normalizer=normalizer,
    )
    indexing.index_cv(
        CVProfile(
            cv_id="CV_MATCH_1",
            role_title="Senior Backend Engineer",
            skills=("Python", "FastAPI", "PostgreSQL", "Docker"),
            experience_years=4.0,
            education_level="Bachelor",
            experience_summary="Built scalable Python and FastAPI microservices on PostgreSQL and Docker.",
        )
    )

    matching = MatchingService(
        candidate_repository=repo,
        encoder_port=encoder,
        scorer=HybridScorer(),
        normalizer=normalizer,
    )
    for res in (md_result, html_result):
        jd = JobDescription.from_dict(res.matching_jd.to_dict())
        matches = matching.match(jd, top_k=3)
        assert len(matches) == 1
        assert matches[0].cv_id == "CV_MATCH_1"
        assert matches[0].total_score > 0.0


def test_cli_extract_and_extract_and_match_end_to_end(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("JD_PARSER_MODE", "mock")
    monkeypatch.setenv("JD_PARSER_MODEL_ALIAS", "mock")

    jd_md = tmp_path / "jd.md"
    jd_md.write_text("# Senior Backend Engineer\n- Python\n- FastAPI", encoding="utf-8")
    out_jd = tmp_path / "extracted_jd.json"

    exit_code = jd_cli_main(
        [
            "extract",
            "--input",
            str(jd_md),
            "--jd-id",
            "JD_CLI_001",
            "--output",
            str(out_jd),
        ]
    )
    assert exit_code == 0
    loaded_jd = JobDescription.from_dict(json.loads(out_jd.read_text(encoding="utf-8")))
    assert loaded_jd.jd_id == "JD_CLI_001"

    # Also test direct --content + extract-and-match with an in-memory FakeCandidateRepository
    shared_repo = FakeCandidateRepository()
    encoder = HashingEncoderAdapter(dimension=64)

    def fake_build_container(**kwargs):
        return build_container(
            config_path=kwargs.get("config_path") or Path("configs/matching.toml"),
            candidate_repository=shared_repo,
            encoder_port=encoder,
        )

    fake_build_container().indexing_service.index_cv(
        CVProfile(
            cv_id="CV_FAISS_1",
            role_title="Senior Backend Engineer",
            skills=("Python", "FastAPI", "PostgreSQL", "Docker"),
            experience_years=4.0,
            education_level="Bachelor",
            experience_summary="Backend engineer building Python FastAPI microservices.",
        )
    )

    monkeypatch.setattr("matching_engine.container.build_container", fake_build_container)

    match_out = tmp_path / "match_results.json"
    match_exit = jd_cli_main(
        [
            "extract-and-match",
            "--content",
            "<div><h1>Senior Backend Engineer</h1><p>Python, FastAPI, Docker</p></div>",
            "--input-format",
            "html",
            "--jd-id",
            "JD_HTML_MATCH",
            "--index-path",
            str(tmp_path / "candidates.faiss"),
            "--encoder",
            "hashing",
            "--output",
            str(match_out),
        ]
    )
    assert match_exit == 0
    match_payload = json.loads(match_out.read_text(encoding="utf-8"))
    assert len(match_payload) == 1
    assert match_payload[0]["jd_id"] == "JD_HTML_MATCH"
    assert match_payload[0]["cv_id"] == "CV_FAISS_1"
