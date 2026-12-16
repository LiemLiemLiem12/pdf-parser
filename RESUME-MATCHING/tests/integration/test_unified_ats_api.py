"""End-to-end integration tests for the single-port Unified ATS FastAPI Server."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from ats_api.container import UnifiedApiContainer
from ats_api.main import create_app
from ats_api.settings import ApiSettings
from jd_parser.container import JDParserContainer, JDParserSettings
from matching_engine.container import build_container
from matching_engine.driven.ml.hashing_encoder_adapter import HashingEncoderAdapter
from pdf_parser.container import ParserContainer, ParserSettings


def _make_pdf_bytes(text: str) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _build_test_client(tmp_path: Path) -> tuple[TestClient, Path]:
    result_root = tmp_path / "result"
    taxonomy_path = Path(__file__).resolve().parents[2] / "data" / "skill_taxonomy.json"
    matching_cfg = tmp_path / "matching.toml"
    matching_cfg.write_text(
        f'[ml]\nencoder_backend = "hashing"\nvector_dimension = 64\n\n'
        f'[storage]\nresult_root = "{result_root.as_posix()}"\n'
        f'taxonomy_path = "{taxonomy_path.as_posix()}"\n',
        encoding="utf-8",
    )

    api_settings = ApiSettings(
        result_root=result_root,
        matching_config_path=matching_cfg,
    )
    parser_container = ParserContainer(ParserSettings(inference_mode="mock", model_alias="mock"))
    jd_container = JDParserContainer(JDParserSettings(inference_mode="mock", model_alias="mock"))
    matching_container = build_container(
        config_path=matching_cfg,
        result_root=result_root,
        encoder_port=HashingEncoderAdapter(dimension=64),
    )
    container = UnifiedApiContainer(
        settings=api_settings,
        parser_container=parser_container,
        jd_parser_container=jd_container,
        matching_container=matching_container,
    )
    app = create_app(settings=api_settings, container=container)
    return TestClient(app), result_root


def test_health_and_readiness(tmp_path: Path) -> None:
    client, _ = _build_test_client(tmp_path)
    with client:
        r_health = client.get("/api/v1/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"
        assert "X-Request-ID" in r_health.headers

        r_ready = client.get("/api/v1/health/ready")
        assert r_ready.status_code == 200
        ready_body = r_ready.json()
        assert ready_body["status"] == "ready"
        assert ready_body["result_root_writable"] is True


def test_cv_parser_fails_fast_when_scope_folder_missing(tmp_path: Path) -> None:
    client, _ = _build_test_client(tmp_path)
    pdf_bytes = _make_pdf_bytes("Nguyen Van A - Python Backend Intern")

    with client:
        resp = client.post(
            "/api/v1/cvs/parse",
            data={
                "internship_batch_id": "BATCH_MISSING",
                "position_id": "POS_MISSING",
            },
            files={"file": ("cv_a.pdf", pdf_bytes, "application/pdf")},
        )
        assert resp.status_code == 404
        body = resp.json()
        assert body["status"] == "error"
        assert body["error"]["code"] == "SCOPE_NOT_FOUND"

        resp_batch = client.post(
            "/api/v1/cvs/parse-batch",
            data={
                "internship_batch_id": "BATCH_MISSING",
                "position_id": "POS_MISSING",
            },
            files=[("files", ("cv_a.pdf", pdf_bytes, "application/pdf"))],
        )
        assert resp_batch.status_code == 404
        assert resp_batch.json()["error"]["code"] == "SCOPE_NOT_FOUND"


def test_jd_parser_formdata_json_get_put_and_preserve_cvs(tmp_path: Path) -> None:
    client, result_root = _build_test_client(tmp_path)

    with client:
        # 1. Validation error when neither file nor content is provided
        bad_resp = client.post(
            "/api/v1/jds/parse",
            data={"internship_batch_id": "BATCH_2026", "position_id": "POS_BE"},
        )
        assert bad_resp.status_code == 400
        assert bad_resp.json()["error"]["code"] == "INVALID_REQUEST"

        # 2. FormData with `content` field -> creates scope folder automatically
        r1 = client.post(
            "/api/v1/jds/parse",
            data={
                "internship_batch_id": "BATCH_2026",
                "position_id": "POS_BE",
                "content": "# Backend Intern\n- Python\n- FastAPI\n- Docker",
                "content_format": "md",
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["created_scope"] is True
        assert d1["matching_jd"]["jd_id"] == "JD_BATCH_2026_POS_BE"
        assert (result_root / "BATCH_2026" / "POS_BE" / "jd.json").is_file()

        # 3. FormData with PDF file upload
        jd_pdf = _make_pdf_bytes("Backend Engineer Intern\nMust have: Python, PostgreSQL")
        r2 = client.post(
            "/api/v1/jds/parse",
            data={"internship_batch_id": "BATCH_2026", "position_id": "POS_BE"},
            files={"file": ("backend_jd.pdf", jd_pdf, "application/pdf")},
        )
        assert r2.status_code == 200
        assert r2.json()["created_scope"] is False

        # 4. JSON body `/parse-content` on another position
        r3 = client.post(
            "/api/v1/jds/parse-content",
            json={
                "internship_batch_id": "BATCH_2026",
                "position_id": "POS_FE",
                "content": "<h1>Frontend Intern</h1><ul><li>React</li><li>TypeScript</li></ul>",
                "content_format": "html",
            },
        )
        assert r3.status_code == 200
        assert r3.json()["created_scope"] is True

        # 5. GET & PUT manual JD update
        r_get = client.get("/api/v1/jds/BATCH_2026/POS_BE")
        assert r_get.status_code == 200
        assert r_get.json()["matching_jd"]["jd_id"] == "JD_BATCH_2026_POS_BE"

        r_put = client.put(
            "/api/v1/jds/BATCH_2026/POS_BE",
            json={
                "role_title": "Backend Intern (Updated)",
                "must_have_skills": ["Python", "FastAPI"],
                "nice_to_have_skills": ["Docker"],
                "min_experience_years": 0.5,
                "education_level": "Bachelor",
                "experience_requirements": "Build REST APIs with FastAPI.",
            },
        )
        assert r_put.status_code == 200
        assert r_put.json()["matching_jd"]["role_title"] == "Backend Intern (Updated)"
        assert r_put.json()["metadata"]["manual_override"] is True


def test_stateless_jd_extract_returns_matching_jd_and_profile_without_persisting(
    tmp_path: Path,
) -> None:
    client, result_root = _build_test_client(tmp_path)
    with client:
        r = client.post(
            "/api/v1/jds/extract",
            json={
                "content": "# Backend Intern\n\n- Python\n- PostgreSQL\n",
                "content_format": "md",
                "jd_id": "POS_UUID_123",
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["request_id"]
        assert body["matching_jd"]["jd_id"] == "POS_UUID_123"
        assert body["matching_jd"]["role_title"]
        assert isinstance(body["jd_profile"], dict)
        assert body["jd_profile"]
        assert isinstance(body["metadata"], dict)
        assert "created_scope" not in body
        assert set(body["vectors"].keys()) == {"skills", "experience", "role"}
        assert len(body["vectors"]["skills"]) > 0

        r_no_vec = client.post(
            "/api/v1/jds/extract",
            json={
                "content": "# Backend Intern\n\n- Python\n",
                "content_format": "md",
                "include_vectors": False,
            },
        )
        assert r_no_vec.status_code == 200
        assert r_no_vec.json()["vectors"] is None

        # Must not persist any scope/files on disk
        assert list(result_root.iterdir()) == [] if result_root.exists() else True


def test_stateless_cv_extract_returns_matching_profile_without_persisting(
    tmp_path: Path,
) -> None:
    client, result_root = _build_test_client(tmp_path)
    cv_pdf = _make_pdf_bytes(
        "Nguyen Van A\nBackend Engineer\nSkills: Python, FastAPI, PostgreSQL\n2 years experience"
    )
    with client:
        r = client.post(
            "/api/v1/cvs/extract",
            data={"cv_id": "CV_UUID_456"},
            files={"file": ("candidate_a.pdf", cv_pdf, "application/pdf")},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["request_id"]
        assert body["cv_id"] == "CV_UUID_456"
        assert len(body["file_sha256"]) == 64
        assert body["filename"] == "candidate_a.pdf"
        assert body["matching_profile"]["cv_id"] == "CV_UUID_456"
        assert isinstance(body["resume_profile"], dict)
        assert body["resume_profile"]
        assert isinstance(body["metadata"], dict)
        assert "upsert_action" not in body
        assert set(body["vectors"].keys()) == {"skills", "experience", "role"}
        assert len(body["vectors"]["skills"]) > 0

        r_no_vec = client.post(
            "/api/v1/cvs/extract",
            data={"cv_id": "CV_NO_VEC", "include_vectors": "false"},
            files={"file": ("candidate_a.pdf", cv_pdf, "application/pdf")},
        )
        assert r_no_vec.status_code == 200
        assert r_no_vec.json()["vectors"] is None

        # Must not persist any scope/files on disk
        assert list(result_root.iterdir()) == [] if result_root.exists() else True


def test_stateless_matching_end_to_end_without_reencoding(tmp_path: Path) -> None:
    client, result_root = _build_test_client(tmp_path)
    cv_pdf_1 = _make_pdf_bytes(
        "Alice\nBackend Engineer\nSkills: Python, FastAPI, PostgreSQL\n2 years experience"
    )
    cv_pdf_2 = _make_pdf_bytes(
        "Bob\nMarketing Intern\nSkills: Content Writing, SEO\n0 years experience"
    )
    with client:
        jd_res = client.post(
            "/api/v1/jds/extract",
            json={
                "content": "# Backend Intern\n\n## Requirements\n- Python, FastAPI, PostgreSQL\n",
                "content_format": "md",
                "jd_id": "JD_STATELESS_1",
            },
        )
        assert jd_res.status_code == 200
        jd_body = jd_res.json()

        cv1_res = client.post(
            "/api/v1/cvs/extract",
            data={"cv_id": "CV_ALICE"},
            files={"file": ("alice.pdf", cv_pdf_1, "application/pdf")},
        )
        cv2_res = client.post(
            "/api/v1/cvs/extract",
            data={"cv_id": "CV_BOB"},
            files={"file": ("bob.pdf", cv_pdf_2, "application/pdf")},
        )
        assert cv1_res.status_code == 200
        assert cv2_res.status_code == 200

        # Ensure stateless matching never calls encoder_port again
        encoder = client.app.state.container.matching_container.encoder_port

        def _fail_encode(*_args: object, **_kwargs: object) -> object:
            raise AssertionError("encoder_port must not be called during stateless matching")

        encoder.encode_jd = _fail_encode  # type: ignore[method-assign]
        encoder.encode_cv = _fail_encode  # type: ignore[method-assign]

        match_res = client.post(
            "/api/v1/matching/stateless",
            json={
                "jd": {
                    "matching_jd": jd_body["matching_jd"],
                    "vectors": jd_body["vectors"],
                },
                "candidates": [
                    {
                        "matching_profile": cv1_res.json()["matching_profile"],
                        "vectors": cv1_res.json()["vectors"],
                    },
                    {
                        "matching_profile": cv2_res.json()["matching_profile"],
                        "vectors": cv2_res.json()["vectors"],
                    },
                ],
                "top_k": 5,
                "use_reranker": False,
            },
        )
        assert match_res.status_code == 200
        match_body = match_res.json()
        assert match_body["status"] == "ok"
        assert match_body["jd_id"] == "JD_STATELESS_1"
        assert match_body["total_candidates"] == 2
        assert match_body["returned_count"] == 2
        assert match_body["use_reranker"] is False
        assert match_body["results"][0]["rank"] == 1
        assert match_body["results"][0]["profile_summary"] is not None

        # Must not persist any scope/files on disk
        assert list(result_root.iterdir()) == [] if result_root.exists() else True

        # Must not persist any scope/files on disk
        assert list(result_root.iterdir()) == [] if result_root.exists() else True


def test_full_end_to_end_jd_cv_upsert_batch_matching_and_scopes(tmp_path: Path) -> None:
    client, _ = _build_test_client(tmp_path)
    batch_id = "BATCH_SUMMER_2026"
    pos_id = "POS_BACKEND"

    with client:
        # 1. Initialize scope with JD
        r_jd = client.post(
            "/api/v1/jds/parse-content",
            json={
                "internship_batch_id": batch_id,
                "position_id": pos_id,
                "content": "# Backend Developer\n- Python\n- FastAPI\n- Docker",
                "content_format": "md",
            },
        )
        assert r_jd.status_code == 200

        # 2. Upload CV #1 (insert)
        cv1_v1 = _make_pdf_bytes("Alice - Python Backend Developer - FastAPI")
        r_cv1_insert = client.post(
            "/api/v1/cvs/parse",
            data={
                "internship_batch_id": batch_id,
                "position_id": pos_id,
                "cv_id": "CAND_ALICE",
            },
            files={"file": ("alice_cv.pdf", cv1_v1, "application/pdf")},
        )
        assert r_cv1_insert.status_code == 200
        b_ins = r_cv1_insert.json()
        assert b_ins["upsert_action"] == "inserted"
        assert b_ins["total_indexed_in_scope"] == 1
        assert b_ins["cv_id"] == "CAND_ALICE"

        # 3. Re-upload same bytes with skip_if_unchanged=true -> unchanged
        r_cv1_same = client.post(
            "/api/v1/cvs/parse",
            data={
                "internship_batch_id": batch_id,
                "position_id": pos_id,
                "cv_id": "CAND_ALICE",
                "skip_if_unchanged": "true",
            },
            files={"file": ("alice_cv.pdf", cv1_v1, "application/pdf")},
        )
        assert r_cv1_same.status_code == 200
        assert r_cv1_same.json()["upsert_action"] == "unchanged"
        assert r_cv1_same.json()["total_indexed_in_scope"] == 1

        # 4. Re-upload edited CV with same cv_id -> updated (count stays 1!)
        cv1_v2 = _make_pdf_bytes("Alice - Senior Python Backend - FastAPI, Docker, PostgreSQL")
        r_cv1_upd = client.post(
            "/api/v1/cvs/parse",
            data={
                "internship_batch_id": batch_id,
                "position_id": pos_id,
                "cv_id": "CAND_ALICE",
            },
            files={"file": ("alice_cv_v2.pdf", cv1_v2, "application/pdf")},
        )
        assert r_cv1_upd.status_code == 200
        assert r_cv1_upd.json()["upsert_action"] == "updated"
        assert r_cv1_upd.json()["total_indexed_in_scope"] == 1

        # 5. Batch upload (1 valid + 1 corrupt with on_error=skip)
        cv2_bytes = _make_pdf_bytes("Bob - Data Analyst - SQL")
        r_batch = client.post(
            "/api/v1/cvs/parse-batch",
            data={
                "internship_batch_id": batch_id,
                "position_id": pos_id,
                "cv_ids_json": json.dumps({"bob.pdf": "CAND_BOB"}),
                "on_error": "skip",
            },
            files=[
                ("files", ("bob.pdf", cv2_bytes, "application/pdf")),
                ("files", ("broken.pdf", b"not-a-pdf", "application/pdf")),
            ],
        )
        assert r_batch.status_code == 200
        batch_body = r_batch.json()
        assert batch_body["total_files"] == 2
        assert batch_body["succeeded_count"] == 1
        assert batch_body["failed_count"] == 1
        assert batch_body["total_indexed_in_scope"] == 2

        # 6. List & Detail CVs
        r_list = client.get(f"/api/v1/cvs/{batch_id}/{pos_id}")
        assert r_list.status_code == 200
        assert r_list.json()["total_count"] == 2

        r_detail = client.get(f"/api/v1/cvs/{batch_id}/{pos_id}/CAND_ALICE")
        assert r_detail.status_code == 200
        assert r_detail.json()["cv_id"] == "CAND_ALICE"

        # 7. Match with weights_override + profile_summary
        r_match = client.post(
            "/api/v1/matching/match",
            json={
                "internship_batch_id": batch_id,
                "position_id": pos_id,
                "top_k": 5,
                "weights_override": {"skills": 0.6, "experience": 0.25, "role": 0.15},
                "include_profile_summary": True,
            },
        )
        assert r_match.status_code == 200
        m_body = r_match.json()
        assert m_body["total_candidates_in_scope"] == 2
        assert m_body["returned_count"] == 2
        assert m_body["results"][0]["profile_summary"] is not None

        # 8. Get latest match snapshot & single candidate explain
        r_latest = client.get(f"/api/v1/matching/{batch_id}/{pos_id}/latest")
        assert r_latest.status_code == 200
        assert r_latest.json()["returned_count"] == 2

        r_explain = client.get(
            f"/api/v1/matching/{batch_id}/{pos_id}/candidates/CAND_ALICE"
        )
        assert r_explain.status_code == 200
        assert r_explain.json()["result"]["cv_id"] == "CAND_ALICE"

        # 9. Delete 1 candidate from scope
        r_del_cv = client.delete(f"/api/v1/cvs/{batch_id}/{pos_id}/CAND_BOB")
        assert r_del_cv.status_code == 200
        assert r_del_cv.json()["total_indexed_in_scope"] == 1

        # 10. Scope administration endpoints
        r_batches = client.get("/api/v1/scopes")
        assert r_batches.status_code == 200
        assert batch_id in r_batches.json()["batches"]

        r_positions = client.get(f"/api/v1/scopes/{batch_id}")
        assert r_positions.status_code == 200
        assert len(r_positions.json()["positions"]) == 1
        assert r_positions.json()["positions"][0]["indexed_cv_count"] == 1

        r_del_scope = client.delete(f"/api/v1/scopes/{batch_id}/{pos_id}")
        assert r_del_scope.status_code == 200
        assert r_del_scope.json()["deleted"] is True

        # After deletion, CV upload fails again with 404 SCOPE_NOT_FOUND
        r_after_del = client.post(
            "/api/v1/cvs/parse",
            data={"internship_batch_id": batch_id, "position_id": pos_id},
            files={"file": ("alice_cv.pdf", cv1_v1, "application/pdf")},
        )
        assert r_after_del.status_code == 404
        assert r_after_del.json()["error"]["code"] == "SCOPE_NOT_FOUND"


def test_shared_vllm_shares_engine_but_keeps_jd_schema_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jd_parser.driven.llm.vllm_llm_adapter import VLLMLLMAdapter as JDVLLMLLMAdapter
    from pdf_parser.driven.llm.vllm_llm_adapter import VLLMLLMAdapter as PDFVLLMLLMAdapter

    result_root = tmp_path / "result"
    taxonomy_path = Path(__file__).resolve().parents[2] / "data" / "skill_taxonomy.json"
    matching_cfg = tmp_path / "matching.toml"
    matching_cfg.write_text(
        f'[ml]\nencoder_backend = "hashing"\nvector_dimension = 64\n\n'
        f'[storage]\nresult_root = "{result_root.as_posix()}"\n'
        f'taxonomy_path = "{taxonomy_path.as_posix()}"\n',
        encoding="utf-8",
    )

    class _FakeLLM:
        def get_tokenizer(self):  # noqa: ANN202
            return object()

    class _FakeSamplingParams:
        def __init__(self, **kwargs):  # noqa: ANN003
            self.kwargs = kwargs

    class _FakeGuidedParams:
        def __init__(self, **kwargs):  # noqa: ANN003
            self.kwargs = kwargs

    fake_llm = _FakeLLM()
    fake_loader = lambda: (_FakeLLM, _FakeSamplingParams, _FakeGuidedParams)  # noqa: E731

    pdf_adapter = PDFVLLMLLMAdapter(
        model_id="Qwen/Qwen2.5-7B-Instruct-AWQ",
        llm_instance=fake_llm,
        vllm_loader=fake_loader,
    )

    parser_container = ParserContainer(
        ParserSettings(
            inference_mode="vllm",
            model_alias="qwen7b-awq",
            quantization="awq",
        )
    )
    parser_container._generator = pdf_adapter

    jd_container = JDParserContainer(
        JDParserSettings(
            inference_mode="vllm",
            model_alias="qwen7b-awq",
            quantization="awq",
        )
    )

    monkeypatch.setattr(
        "jd_parser.driven.llm.vllm_llm_adapter._load_vllm_dependencies",
        fake_loader,
    )

    api_container = UnifiedApiContainer(
        settings=ApiSettings(
            result_root=result_root,
            matching_config_path=matching_cfg,
            share_llm_when_compatible=True,
        ),
        parser_container=parser_container,
        jd_parser_container=jd_container,
        matching_container=build_container(
            matching_cfg,
            encoder_port=HashingEncoderAdapter(dimension=64),
        ),
    )

    assert api_container.llm_shared is True
    assert isinstance(jd_container.generator, JDVLLMLLMAdapter)
    assert jd_container.generator is not pdf_adapter
    assert jd_container.generator._llm is fake_llm
    sampling = jd_container.generator._build_sampling_params()
    guided = sampling.kwargs.get("structured_outputs") or sampling.kwargs.get("guided_decoding")
    assert guided is not None
    assert "matching_jd" in guided.kwargs["json"]["properties"]
    assert "personal_info" not in guided.kwargs["json"]["properties"]
