"""Composition Root (Dependency Injection / Wiring) cho Matching Engine.

Kết nối đầy đủ các tầng của kiến trúc Hexagonal:
Driving (CLI / FastAPI) -> Inbound Services -> Domain & Outbound Ports -> Driven Adapters.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from matching_engine.domain.entities.candidate import SearchWeights
from matching_engine.domain.normalization.skill_normalizer import SkillNormalizer
from matching_engine.domain.scoring.constraint_evaluator import ConstraintEvaluator
from matching_engine.domain.scoring.hybrid_scorer import HybridScorer
from matching_engine.driven.ml.bge_encoder_adapter import (
    DEFAULT_ENCODER_MODEL,
    BgeM3EncoderAdapter,
)
from matching_engine.driven.ml.bge_reranker_adapter import (
    DEFAULT_RERANKER_MODEL,
    BgeRerankerAdapter,
)
from matching_engine.driven.ml.hashing_encoder_adapter import HashingEncoderAdapter
from matching_engine.driven.repositories.faiss_repository import (
    DEFAULT_FAISS_INDEX_PATH,
    DEFAULT_VECTOR_DIMENSION,
    PROJECT_ROOT,
    create_faiss_repository,
    faiss_candidate_repository,
)
from matching_engine.driven.storage.json_taxonomy_loader import (
    DEFAULT_TAXONOMY_PATH,
    JsonTaxonomyRepository,
)
from matching_engine.ports.inbound.evaluation_service import (
    EvaluationService,
    IEvaluationService,
)
from matching_engine.ports.inbound.indexing_service import (
    IIndexingService,
    IndexingService,
)
from matching_engine.ports.inbound.matching_service import (
    IMatchingService,
    MatchingService,
)
from matching_engine.ports.outbound.candidate_repository import ICandidateRepository
from matching_engine.ports.outbound.encoder_port import ITextEncoderPort
from matching_engine.ports.outbound.reranker_port import IRerankerPort
from matching_engine.ports.outbound.taxonomy_repository import ITaxonomyRepository

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "matching.toml"
DEFAULT_RESULT_ROOT = PROJECT_ROOT / "result"
DEFAULT_SCOPED_INDEX_FILENAME = "candidates.faiss"
EncoderBackend = Literal["bge-m3", "hashing"]
_SAFE_SCOPE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


@dataclass(frozen=True, slots=True)
class EngineSettings:
    """Typed runtime configuration loaded from `configs/matching.toml`."""

    encoder_backend: EncoderBackend = "bge-m3"
    encoder_model_name: str = DEFAULT_ENCODER_MODEL
    reranker_model_name: str = DEFAULT_RERANKER_MODEL
    vector_dimension: int = DEFAULT_VECTOR_DIMENSION
    device: str | None = None
    batch_size: int = 32

    skills_weight: float = 0.45
    experience_weight: float = 0.35
    role_weight: float = 0.20
    skill_exact_weight: float = 0.50
    nice_to_have_share: float = 0.15
    rerank_blend_weight: float = 0.35

    min_experience_penalty_floor: float = 0.30
    education_mismatch_penalty: float = 0.90
    missing_education_penalty: float = 0.95

    index_path: Path = DEFAULT_FAISS_INDEX_PATH
    result_root: Path = DEFAULT_RESULT_ROOT
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH

    @classmethod
    def from_toml(cls, config_path: str | Path = DEFAULT_CONFIG_PATH) -> "EngineSettings":
        path = Path(config_path)
        if not path.exists():
            return cls()

        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        ml_cfg = raw.get("ml", {})
        weights_cfg = raw.get("scoring", {})
        constraints_cfg = raw.get("constraints", {})
        storage_cfg = raw.get("storage", {})

        raw_index = storage_cfg.get("faiss_index_path")
        raw_result_root = storage_cfg.get("result_root")
        raw_tax = storage_cfg.get("taxonomy_path")
        resolved_index = (
            (PROJECT_ROOT / raw_index).resolve()
            if raw_index and not Path(raw_index).is_absolute()
            else (Path(raw_index) if raw_index else DEFAULT_FAISS_INDEX_PATH)
        )
        resolved_result_root = (
            (PROJECT_ROOT / raw_result_root).resolve()
            if raw_result_root and not Path(raw_result_root).is_absolute()
            else (Path(raw_result_root) if raw_result_root else DEFAULT_RESULT_ROOT)
        )
        resolved_tax = (
            (PROJECT_ROOT / raw_tax).resolve()
            if raw_tax and not Path(raw_tax).is_absolute()
            else (Path(raw_tax) if raw_tax else DEFAULT_TAXONOMY_PATH)
        )

        raw_device = ml_cfg.get("device")
        device = str(raw_device) if raw_device not in (None, "", "auto") else None

        backend_raw = str(ml_cfg.get("encoder_backend", "bge-m3"))
        if backend_raw not in ("bge-m3", "hashing"):
            raise ValueError(
                f"encoder_backend không hợp lệ '{backend_raw}'. Hỗ trợ: 'bge-m3' hoặc 'hashing'."
            )

        return cls(
            encoder_backend=backend_raw,  # type: ignore[arg-type]
            encoder_model_name=str(ml_cfg.get("encoder_model_name", DEFAULT_ENCODER_MODEL)),
            reranker_model_name=str(
                ml_cfg.get("reranker_model_name", DEFAULT_RERANKER_MODEL)
            ),
            vector_dimension=int(ml_cfg.get("vector_dimension", DEFAULT_VECTOR_DIMENSION)),
            device=device,
            batch_size=int(ml_cfg.get("batch_size", 32)),
            skills_weight=float(weights_cfg.get("skills_weight", 0.45)),
            experience_weight=float(weights_cfg.get("experience_weight", 0.35)),
            role_weight=float(weights_cfg.get("role_weight", 0.20)),
            skill_exact_weight=float(weights_cfg.get("skill_exact_weight", 0.50)),
            nice_to_have_share=float(weights_cfg.get("nice_to_have_share", 0.15)),
            rerank_blend_weight=float(weights_cfg.get("rerank_blend_weight", 0.35)),
            min_experience_penalty_floor=float(
                constraints_cfg.get("min_experience_penalty_floor", 0.30)
            ),
            education_mismatch_penalty=float(
                constraints_cfg.get("education_mismatch_penalty", 0.90)
            ),
            missing_education_penalty=float(
                constraints_cfg.get("missing_education_penalty", 0.95)
            ),
            index_path=resolved_index,
            result_root=resolved_result_root,
            taxonomy_path=resolved_tax,
        )


def validate_scope_identifier(value: str, *, field_name: str) -> str:
    """Validate an internship_batch_id or position_id to prevent path traversal."""
    cleaned = value.strip()
    if not cleaned or cleaned in (".", "..") or not _SAFE_SCOPE_ID_RE.match(cleaned):
        raise ValueError(
            f"{field_name} không hợp lệ: {value!r}. "
            "Chỉ cho phép chữ, số, '.', '_', '-' và bắt đầu bằng chữ hoặc số (tối đa 128 ký tự)."
        )
    return cleaned


def resolve_index_path(
    *,
    settings: EngineSettings,
    index_path: str | Path | None = None,
    internship_batch_id: str | None = None,
    position_id: str | None = None,
    result_root: str | Path | None = None,
) -> Path:
    """Resolve effective `.faiss` file path from explicit path or batch/position scope."""
    has_batch = internship_batch_id is not None
    has_position = position_id is not None
    if has_batch != has_position:
        raise ValueError(
            "Phải truyền đồng thời cả --internship-batch-id và --position-id."
        )

    if has_batch and has_position:
        if index_path is not None:
            raise ValueError(
                "Không thể dùng đồng thời --index-path với "
                "--internship-batch-id / --position-id."
            )
        safe_batch = validate_scope_identifier(
            internship_batch_id or "", field_name="internship_batch_id"
        )
        safe_pos = validate_scope_identifier(
            position_id or "", field_name="position_id"
        )
        root = Path(result_root) if result_root is not None else settings.result_root
        return root / safe_batch / safe_pos / DEFAULT_SCOPED_INDEX_FILENAME

    if index_path is not None:
        raw_str = str(index_path)
        candidate = Path(index_path)
        if raw_str.endswith(("/", "\\")) or (candidate.exists() and candidate.is_dir()):
            return candidate / DEFAULT_SCOPED_INDEX_FILENAME
        return candidate

    return settings.index_path


def get_candidate_repository(
    index_path: str | Path | None = None,
    dimension: int = DEFAULT_VECTOR_DIMENSION,
) -> ICandidateRepository:
    """Trả về instance `ICandidateRepository` mặc định (.faiss) hoặc theo đường dẫn tùy chọn."""
    if (
        index_path is None or Path(index_path).resolve() == DEFAULT_FAISS_INDEX_PATH.resolve()
    ) and dimension == DEFAULT_VECTOR_DIMENSION:
        return faiss_candidate_repository
    return create_faiss_repository(
        index_path=index_path or DEFAULT_FAISS_INDEX_PATH,
        dimension=dimension,
    )


@dataclass(frozen=True, slots=True)
class AppContainer:
    """Wired application graph ready for Driving Adapters (CLI & FastAPI)."""

    settings: EngineSettings
    candidate_repository: ICandidateRepository
    taxonomy_repository: ITaxonomyRepository
    encoder_port: ITextEncoderPort
    reranker_port: IRerankerPort
    normalizer: SkillNormalizer
    scorer: HybridScorer
    indexing_service: IIndexingService
    matching_service: IMatchingService
    evaluation_service: IEvaluationService


def build_container(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    *,
    index_path: str | Path | None = None,
    internship_batch_id: str | None = None,
    position_id: str | None = None,
    result_root: str | Path | None = None,
    taxonomy_path: str | Path | None = None,
    encoder_backend: EncoderBackend | None = None,
    candidate_repository: ICandidateRepository | None = None,
    encoder_port: ITextEncoderPort | None = None,
    reranker_port: IRerankerPort | None = None,
) -> AppContainer:
    """Build and wire all Hexagonal ports & adapters from configuration + overrides."""
    settings = EngineSettings.from_toml(config_path)

    effective_backend: EncoderBackend = encoder_backend or settings.encoder_backend
    effective_index_path = resolve_index_path(
        settings=settings,
        index_path=index_path,
        internship_batch_id=internship_batch_id,
        position_id=position_id,
        result_root=result_root,
    )
    effective_tax_path = (
        Path(taxonomy_path) if taxonomy_path is not None else settings.taxonomy_path
    )

    wired_encoder: ITextEncoderPort
    if encoder_port is not None:
        wired_encoder = encoder_port
    elif effective_backend == "hashing":
        wired_encoder = HashingEncoderAdapter(dimension=settings.vector_dimension)
    else:
        wired_encoder = BgeM3EncoderAdapter(
            model_name=settings.encoder_model_name,
            dimension=settings.vector_dimension,
            device=settings.device,
            batch_size=settings.batch_size,
        )

    wired_repo = candidate_repository or get_candidate_repository(
        index_path=effective_index_path,
        dimension=wired_encoder.dimension,
    )
    wired_tax_repo = JsonTaxonomyRepository(taxonomy_path=effective_tax_path)
    wired_reranker = reranker_port or BgeRerankerAdapter(
        model_name=settings.reranker_model_name,
        device=settings.device,
    )

    normalizer = SkillNormalizer(wired_tax_repo.load_taxonomy())
    constraint_evaluator = ConstraintEvaluator(
        min_experience_penalty_floor=settings.min_experience_penalty_floor,
        education_mismatch_penalty=settings.education_mismatch_penalty,
        missing_education_penalty=settings.missing_education_penalty,
    )
    scorer = HybridScorer(
        weights=SearchWeights(
            skills=settings.skills_weight,
            experience=settings.experience_weight,
            role=settings.role_weight,
        ),
        constraint_evaluator=constraint_evaluator,
        skill_exact_weight=settings.skill_exact_weight,
        nice_to_have_share=settings.nice_to_have_share,
        rerank_blend_weight=settings.rerank_blend_weight,
    )

    indexing_service = IndexingService(
        candidate_repository=wired_repo,
        encoder_port=wired_encoder,
        normalizer=normalizer,
        taxonomy_repository=wired_tax_repo,
    )
    matching_service = MatchingService(
        candidate_repository=wired_repo,
        encoder_port=wired_encoder,
        scorer=scorer,
        normalizer=normalizer,
        taxonomy_repository=wired_tax_repo,
        reranker_port=wired_reranker,
    )
    evaluation_service = EvaluationService(
        matching_service=matching_service,
        candidate_repository=wired_repo,
    )

    return AppContainer(
        settings=settings,
        candidate_repository=wired_repo,
        taxonomy_repository=wired_tax_repo,
        encoder_port=wired_encoder,
        reranker_port=wired_reranker,
        normalizer=normalizer,
        scorer=scorer,
        indexing_service=indexing_service,
        matching_service=matching_service,
        evaluation_service=evaluation_service,
    )


__all__ = [
    "AppContainer",
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_FAISS_INDEX_PATH",
    "DEFAULT_RESULT_ROOT",
    "DEFAULT_SCOPED_INDEX_FILENAME",
    "DEFAULT_VECTOR_DIMENSION",
    "EngineSettings",
    "build_container",
    "faiss_candidate_repository",
    "get_candidate_repository",
    "resolve_index_path",
    "validate_scope_identifier",
]
