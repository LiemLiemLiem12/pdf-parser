"""Unified Composition Root sharing LLM, BGE-M3 Encoder/Reranker, and Scoped FAISS."""

from __future__ import annotations

import time

from ats_api.application.scoped_cv_service import ScopedCVService
from ats_api.application.scoped_jd_service import ScopedJDService
from ats_api.application.scoped_matching_service import ScopedMatchingService
from ats_api.application.scoped_workspace_service import ScopedWorkspaceService
from ats_api.driven.filesystem_scope_adapter import FileSystemScopeAdapter
from ats_api.driven.scoped_faiss_registry import ScopedFaissRegistry
from ats_api.ports.inbound.scoped_cv_use_case import IScopedCVUseCase
from ats_api.ports.inbound.scoped_jd_use_case import IScopedJDUseCase
from ats_api.ports.inbound.scoped_matching_use_case import IScopedMatchingUseCase
from ats_api.ports.inbound.scoped_workspace_use_case import IScopedWorkspaceUseCase
from ats_api.ports.outbound.scope_workspace_port import (
    ICandidateIndexRegistryPort,
    IScopeWorkspacePort,
)
from ats_api.settings import ApiSettings
from jd_parser.container import JDParserContainer, JDParserSettings
from matching_engine.container import AppContainer, build_container
from pdf_parser.container import ParserContainer, ParserSettings


class UnifiedApiContainer:
    """Single-process DI container wiring all 3 Hexagonal contexts onto 1 HTTP server."""

    def __init__(
        self,
        settings: ApiSettings | None = None,
        *,
        parser_container: ParserContainer | None = None,
        jd_parser_container: JDParserContainer | None = None,
        matching_container: AppContainer | None = None,
        workspace: IScopeWorkspacePort | None = None,
        index_registry: ICandidateIndexRegistryPort | None = None,
    ) -> None:
        self.settings = settings or ApiSettings.from_toml()
        self.started_at_monotonic = time.monotonic()

        self.parser_container = parser_container or ParserContainer(
            ParserSettings.from_toml(self.settings.parser_config_path)
        )
        self.jd_parser_container = jd_parser_container or JDParserContainer(
            JDParserSettings.from_toml(self.settings.jd_parser_config_path)
        )
        self.matching_container = matching_container or build_container(
            config_path=self.settings.matching_config_path,
            result_root=self.settings.result_root,
        )

        self.llm_shared = self._maybe_share_llm_instance()

        self.workspace: IScopeWorkspacePort = workspace or FileSystemScopeAdapter(
            self.settings.result_root
        )
        self.index_registry: ICandidateIndexRegistryPort = (
            index_registry
            or ScopedFaissRegistry(
                self.workspace,
                dimension=self.matching_container.encoder_port.dimension,
            )
        )

        self._jd_use_case: IScopedJDUseCase | None = None
        self._cv_use_case: IScopedCVUseCase | None = None
        self._matching_use_case: IScopedMatchingUseCase | None = None
        self._workspace_use_case: IScopedWorkspaceUseCase | None = None

    def _maybe_share_llm_instance(self) -> bool:
        if not self.settings.share_llm_when_compatible:
            return False

        p_cfg = self.parser_container.settings
        j_cfg = self.jd_parser_container.settings
        if p_cfg.inference_mode == "mock" or j_cfg.inference_mode == "mock":
            return False

        same_model = (
            p_cfg.inference_mode == j_cfg.inference_mode
            and p_cfg.model_alias == j_cfg.model_alias
            and p_cfg.model_id == j_cfg.model_id
            and p_cfg.quantization == j_cfg.quantization
            and p_cfg.model_revision == j_cfg.model_revision
        )
        if not same_model:
            return False

        if self.jd_parser_container._generator is not None:
            return False

        if p_cfg.inference_mode == "vllm":
            shared_llm = getattr(self.parser_container.generator, "_llm", None)
            if shared_llm is None:
                return False
            # Share only the underlying vLLM engine so jd_parser keeps JDProfile guided JSON
            # instead of inheriting pdf_parser's ResumeProfile schema.
            self.jd_parser_container.use_shared_vllm_instance(shared_llm)
            return True

        self.jd_parser_container._generator = self.parser_container.generator  # type: ignore[assignment]
        return True

    @property
    def jd_use_case(self) -> IScopedJDUseCase:
        if self._jd_use_case is None:
            self._jd_use_case = ScopedJDService(
                extraction_service=self.jd_parser_container.extraction_service,
                workspace=self.workspace,
                index_registry=self.index_registry,
            )
        return self._jd_use_case

    @property
    def cv_use_case(self) -> IScopedCVUseCase:
        if self._cv_use_case is None:
            self._cv_use_case = ScopedCVService(
                parsing_service=self.parser_container.parsing_service,
                workspace=self.workspace,
                index_registry=self.index_registry,
                encoder_port=self.matching_container.encoder_port,
                normalizer=self.matching_container.normalizer,
                taxonomy_repository=self.matching_container.taxonomy_repository,
            )
        return self._cv_use_case

    @property
    def matching_use_case(self) -> IScopedMatchingUseCase:
        if self._matching_use_case is None:
            self._matching_use_case = ScopedMatchingService(
                workspace=self.workspace,
                index_registry=self.index_registry,
                encoder_port=self.matching_container.encoder_port,
                scorer=self.matching_container.scorer,
                normalizer=self.matching_container.normalizer,
                taxonomy_repository=self.matching_container.taxonomy_repository,
                reranker_port=self.matching_container.reranker_port,
            )
        return self._matching_use_case

    @property
    def workspace_use_case(self) -> IScopedWorkspaceUseCase:
        if self._workspace_use_case is None:
            self._workspace_use_case = ScopedWorkspaceService(
                workspace=self.workspace,
                index_registry=self.index_registry,
            )
        return self._workspace_use_case

    def close(self) -> None:
        self.parser_container.close()
        if not self.llm_shared:
            self.jd_parser_container.close()
        else:
            self.jd_parser_container._generator = None
            self.jd_parser_container._extraction_service = None
