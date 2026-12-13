"""Composition Root (Dependency Injection / Wiring) for pdf_parser."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pdf_parser.driven.extractors.pymupdf_docx_extractor import PyMuPdfDocxExtractor
from pdf_parser.driven.llm.mock_llm_adapter import MockLLMAdapter
from pdf_parser.driven.llm.model_config import (
    DEFAULT_MODEL_CONFIG_PATH,
    PROJECT_ROOT,
    resolve_model_config,
)
from pdf_parser.driven.llm.model_manager import ModelManager
from pdf_parser.driven.llm.transformers_llm_adapter import TransformersLLMAdapter
from pdf_parser.driven.llm.vllm_llm_adapter import VLLMLLMAdapter
from pdf_parser.driven.logging.stdlib_logger_adapter import LogFormat, StdlibLoggerAdapter
from pdf_parser.driven.storage.file_prompt_repository import (
    DEFAULT_PROMPTS_DIR,
    FilePromptRepository,
)
from pdf_parser.driven.storage.json_taxonomy_repository import (
    DEFAULT_SKILL_TAXONOMY_PATH,
    DEFAULT_UNIVERSITY_TAXONOMY_PATH,
    JsonParserTaxonomyRepository,
)
from pdf_parser.ports.inbound.parsing_service import CVParsingService, ICVParsingService
from pdf_parser.ports.outbound.document_extractor_port import IDocumentExtractorPort
from pdf_parser.ports.outbound.llm_generator_port import ILLMGeneratorPort
from pdf_parser.ports.outbound.logger_port import ILoggerPort
from pdf_parser.ports.outbound.prompt_repository_port import IPromptRepositoryPort
from pdf_parser.ports.outbound.taxonomy_repository_port import ITaxonomyRepositoryPort

DEFAULT_PARSER_CONFIG_PATH = PROJECT_ROOT / "configs" / "parser.toml"
InferenceMode = Literal["mock", "transformers", "vllm"]


@dataclass(frozen=True, slots=True)
class ParserSettings:
    """Typed runtime configuration loaded from `configs/parser.toml` with env overrides."""

    inference_mode: InferenceMode = "mock"
    model_alias: str = "mock"
    model_id: str | None = None
    model_revision: str = "main"
    quantization: str = "none"
    models_config_path: Path = DEFAULT_MODEL_CONFIG_PATH
    vllm_gpu_memory_utilization: float = 0.75
    vllm_max_num_batched_tokens: int = 2_048
    vllm_enable_prefix_caching: bool = True
    vllm_use_guided_json: bool = True
    vllm_enforce_eager: bool = True
    vllm_dtype: str = "float16"

    input_max_chars: int = 50_000
    context_window_tokens: int = 16_384
    max_new_tokens: int = 2_048
    retry_cap: int = 1
    max_file_size_bytes: int = 10 * 1024 * 1024
    max_pdf_pages: int = 30
    max_decompressed_size_bytes: int = 50 * 1024 * 1024
    batch_concurrency: int = 1

    prompt_version: str = "v3"
    prompts_dir: Path = DEFAULT_PROMPTS_DIR
    skill_taxonomy_path: Path = DEFAULT_SKILL_TAXONOMY_PATH
    university_taxonomy_path: Path = DEFAULT_UNIVERSITY_TAXONOMY_PATH
    log_level: str = "INFO"
    log_format: LogFormat = "text"

    def __post_init__(self) -> None:
        if self.inference_mode == "mock":
            if self.model_alias != "mock":
                raise ValueError("model_alias must be 'mock' when inference_mode is 'mock'")
        elif self.model_alias == "mock" and not self.model_id:
            raise ValueError(
                "model_alias must select a real model (or model_id must be set) "
                "when inference_mode is 'transformers'"
            )
        if self.max_new_tokens >= self.context_window_tokens:
            raise ValueError("max_new_tokens must be less than context_window_tokens")
        if self.retry_cap not in (0, 1):
            raise ValueError("retry_cap must be 0 or 1")
        if self.batch_concurrency < 1:
            raise ValueError("batch_concurrency must be >= 1")
        if self.log_level.upper() not in ("DEBUG", "INFO", "WARNING", "ERROR"):
            raise ValueError(f"Unsupported log_level: {self.log_level!r}")
        if self.log_format not in ("text", "json"):
            raise ValueError(f"Unsupported log_format: {self.log_format!r}")

    @classmethod
    def from_toml(cls, config_path: str | Path = DEFAULT_PARSER_CONFIG_PATH) -> ParserSettings:
        path = Path(config_path)
        raw = tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

        inf_cfg = raw.get("inference", {})
        lim_cfg = raw.get("limits", {})
        prm_cfg = raw.get("prompts", {})
        tax_cfg = raw.get("taxonomy", {})
        log_cfg = raw.get("logging", {})

        mode_raw = os.getenv("PDF_PARSER_MODE", str(inf_cfg.get("mode", "mock")))
        if mode_raw not in ("mock", "transformers", "vllm"):
            raise ValueError(f"Unsupported inference mode: {mode_raw!r}")

        model_alias = os.getenv("PDF_PARSER_MODEL_ALIAS", str(inf_cfg.get("model_alias", "mock")))
        model_id = os.getenv("PDF_PARSER_MODEL_ID") or inf_cfg.get("model_id")
        quantization = os.getenv(
            "PDF_PARSER_QUANTIZATION",
            str(inf_cfg.get("quantization", "none")),
        )
        raw_models_cfg = inf_cfg.get("models_config_path")
        models_cfg_path = (
            (PROJECT_ROOT / raw_models_cfg).resolve()
            if raw_models_cfg and not Path(raw_models_cfg).is_absolute()
            else (Path(raw_models_cfg) if raw_models_cfg else DEFAULT_MODEL_CONFIG_PATH)
        )

        raw_batch_concurrency = os.getenv("PDF_PARSER_BATCH_CONCURRENCY")
        batch_concurrency = (
            int(raw_batch_concurrency)
            if raw_batch_concurrency is not None
            else int(lim_cfg.get("batch_concurrency", 1))
        )

        raw_skill_tax = tax_cfg.get("skill_taxonomy_path")
        skill_taxonomy_path = (
            (PROJECT_ROOT / raw_skill_tax).resolve()
            if raw_skill_tax and not Path(raw_skill_tax).is_absolute()
            else (Path(raw_skill_tax) if raw_skill_tax else DEFAULT_SKILL_TAXONOMY_PATH)
        )
        raw_univ_tax = tax_cfg.get("university_taxonomy_path")
        university_taxonomy_path = (
            (PROJECT_ROOT / raw_univ_tax).resolve()
            if raw_univ_tax and not Path(raw_univ_tax).is_absolute()
            else (Path(raw_univ_tax) if raw_univ_tax else DEFAULT_UNIVERSITY_TAXONOMY_PATH)
        )

        return cls(
            inference_mode=mode_raw,  # type: ignore[arg-type]
            model_alias=model_alias,
            model_id=str(model_id) if model_id else None,
            model_revision=str(inf_cfg.get("model_revision", "main")),
            quantization=quantization,
            models_config_path=models_cfg_path,
            vllm_gpu_memory_utilization=float(inf_cfg.get("gpu_memory_utilization", 0.75)),
            vllm_max_num_batched_tokens=int(inf_cfg.get("max_num_batched_tokens", 2_048)),
            vllm_enable_prefix_caching=bool(inf_cfg.get("enable_prefix_caching", True)),
            vllm_use_guided_json=bool(inf_cfg.get("use_guided_json", True)),
            vllm_enforce_eager=bool(inf_cfg.get("enforce_eager", True)),
            vllm_dtype=str(inf_cfg.get("dtype", "float16")),
            input_max_chars=int(lim_cfg.get("input_max_chars", 50_000)),
            context_window_tokens=int(lim_cfg.get("context_window_tokens", 16_384)),
            max_new_tokens=int(lim_cfg.get("max_new_tokens", 2_048)),
            retry_cap=int(lim_cfg.get("retry_cap", 1)),
            max_file_size_bytes=int(lim_cfg.get("max_file_size_bytes", 10 * 1024 * 1024)),
            max_pdf_pages=int(lim_cfg.get("max_pdf_pages", 30)),
            max_decompressed_size_bytes=int(
                lim_cfg.get("max_decompressed_size_bytes", 50 * 1024 * 1024)
            ),
            batch_concurrency=batch_concurrency,
            prompt_version=str(prm_cfg.get("version", "v3")),
            skill_taxonomy_path=skill_taxonomy_path,
            university_taxonomy_path=university_taxonomy_path,
            log_level=os.getenv("PDF_PARSER_LOG_LEVEL", str(log_cfg.get("level", "INFO"))).upper(),
            log_format=os.getenv(  # type: ignore[arg-type]
                "PDF_PARSER_LOG_FORMAT",
                str(log_cfg.get("format", "text")),
            ),
        )


class ParserContainer:
    """Lazy-wired dependency container for pdf_parser."""

    def __init__(
        self,
        settings: ParserSettings | None = None,
        *,
        logger: ILoggerPort | None = None,
    ) -> None:
        self.settings = settings or ParserSettings.from_toml()
        self._logger: ILoggerPort | None = logger
        self._model_manager: ModelManager | None = None
        self._generator: ILLMGeneratorPort | None = None
        self._extractor: IDocumentExtractorPort | None = None
        self._prompt_repo: IPromptRepositoryPort | None = None
        self._taxonomy_repo: ITaxonomyRepositoryPort | None = None
        self._parsing_service: ICVParsingService | None = None

    @property
    def logger(self) -> ILoggerPort:
        if self._logger is None:
            self._logger = StdlibLoggerAdapter(
                level=self.settings.log_level,
                fmt=self.settings.log_format,
            )
        return self._logger

    @property
    def document_extractor(self) -> IDocumentExtractorPort:
        if self._extractor is None:
            self._extractor = PyMuPdfDocxExtractor(
                max_file_size_bytes=self.settings.max_file_size_bytes,
                max_pdf_pages=self.settings.max_pdf_pages,
                max_decompressed_size_bytes=self.settings.max_decompressed_size_bytes,
                max_text_chars=self.settings.input_max_chars,
                logger=self.logger.with_context(component="extractor"),
            )
        return self._extractor

    @property
    def prompt_repository(self) -> IPromptRepositoryPort:
        if self._prompt_repo is None:
            self._prompt_repo = FilePromptRepository(self.settings.prompts_dir)
        return self._prompt_repo

    @property
    def taxonomy_repository(self) -> ITaxonomyRepositoryPort:
        if self._taxonomy_repo is None:
            self._taxonomy_repo = JsonParserTaxonomyRepository(
                skill_taxonomy_path=self.settings.skill_taxonomy_path,
                university_taxonomy_path=self.settings.university_taxonomy_path,
            )
        return self._taxonomy_repo

    @property
    def generator(self) -> ILLMGeneratorPort:
        if self._generator is None:
            if self.settings.inference_mode == "mock":
                self._generator = MockLLMAdapter()
            elif self.settings.inference_mode == "vllm":
                resolved = resolve_model_config(
                    self.settings.model_alias,
                    self.settings.quantization,
                    model_id_override=self.settings.model_id,
                    config_path=self.settings.models_config_path,
                )
                self._generator = VLLMLLMAdapter(
                    model_id=resolved.model_id,
                    quantization=resolved.quantization,
                    revision=self.settings.model_revision,
                    context_window_tokens=self.settings.context_window_tokens,
                    max_new_tokens=self.settings.max_new_tokens,
                    gpu_memory_utilization=self.settings.vllm_gpu_memory_utilization,
                    max_num_batched_tokens=self.settings.vllm_max_num_batched_tokens,
                    enable_prefix_caching=self.settings.vllm_enable_prefix_caching,
                    use_guided_json=self.settings.vllm_use_guided_json,
                    enforce_eager=self.settings.vllm_enforce_eager,
                    dtype=self.settings.vllm_dtype,
                    logger=self.logger.with_context(component="vllm_adapter"),
                )
            else:
                if self._model_manager is None:
                    self._model_manager = ModelManager(
                        model_alias=self.settings.model_alias,
                        quantization=self.settings.quantization,
                        model_revision=self.settings.model_revision,
                        model_id=self.settings.model_id,
                        models_config_path=self.settings.models_config_path,
                    )
                    self._model_manager.load()
                self._generator = TransformersLLMAdapter(
                    self._model_manager,
                    context_window_tokens=self.settings.context_window_tokens,
                    max_new_tokens=self.settings.max_new_tokens,
                    logger=self.logger.with_context(component="llm_adapter"),
                )
        return self._generator

    @property
    def parsing_service(self) -> ICVParsingService:
        if self._parsing_service is None:
            self._parsing_service = CVParsingService(
                generator=self.generator,
                document_extractor=self.document_extractor,
                prompt_repository=self.prompt_repository,
                prompt_version=self.settings.prompt_version,
                taxonomy_repository=self.taxonomy_repository,
                retry_cap=self.settings.retry_cap,
                max_input_chars=self.settings.input_max_chars,
                default_batch_concurrency=self.settings.batch_concurrency,
                logger=self.logger.with_context(component="parsing_service"),
            )
        return self._parsing_service

    def close(self) -> None:
        if self._model_manager is not None:
            self._model_manager.close()
            self._model_manager = None
        if self._generator is not None:
            close_fn = getattr(self._generator, "close", None)
            if callable(close_fn):
                close_fn()
        self._generator = None
        self._parsing_service = None
