"""Inbound Port & Application Service orchestrating CV extraction, LLM parsing, validation, and mapping."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

from pdf_parser.domain.entities.parse_result import (
    FirstAttemptStatus,
    GenerationMetadata,
    ParseMetadata,
    ParseResult,
)
from pdf_parser.domain.entities.resume_profile import SCHEMA_VERSION
from pdf_parser.domain.exceptions import (
    ContextLimitExceededError,
    GenerationFailedError,
    InvalidDocumentError,
    InvalidInputError,
    InvalidModelOutputError,
    ResumeSchemaValidationError,
)
from pdf_parser.domain.mapping.cv_profile_mapper import CVProfileMapper
from pdf_parser.domain.processing.output_processor import OutputProcessor
from pdf_parser.domain.processing.prompt_builder import PromptBuilder
from pdf_parser.domain.processing.text_processor import TextProcessor
from pdf_parser.domain.validation.resume_validator import ResumeValidator
from pdf_parser.ports.outbound.document_extractor_port import IDocumentExtractorPort
from pdf_parser.ports.outbound.llm_generator_port import (
    CompletionStatus,
    GenerationResult,
    ILLMGeneratorPort,
)
from pdf_parser.ports.outbound.prompt_repository_port import IPromptRepositoryPort


class ICVParsingService(ABC):
    """Inbound Port exposing CV parsing use cases to Driving Adapters (CLI / FastAPI)."""

    @abstractmethod
    def parse_text(
        self,
        text: str,
        *,
        cv_id: str | None = None,
        source_name: str | None = None,
        allow_retry: bool = True,
    ) -> ParseResult:
        """Parse normalized or raw CV text into ResumeProfile + CVProfilePayload."""

    @abstractmethod
    def parse_bytes(
        self,
        file_bytes: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
        cv_id: str | None = None,
        allow_retry: bool = True,
    ) -> ParseResult:
        """Extract text from PDF/DOCX bytes and parse it into ResumeProfile + CVProfilePayload."""

    @abstractmethod
    def parse_file(
        self,
        file_path: str | Path,
        *,
        cv_id: str | None = None,
        allow_retry: bool = True,
    ) -> ParseResult:
        """Read a PDF/DOCX file from disk and parse it."""

    @abstractmethod
    def parse_batch(
        self,
        file_paths: Sequence[str | Path],
        *,
        allow_retry: bool = True,
    ) -> list[ParseResult]:
        """Parse multiple PDF/DOCX files in sequence."""


class CVParsingService(ICVParsingService):
    """Orchestrates Document Extraction, Domain processing, LLM generation, and Mapping."""

    def __init__(
        self,
        generator: ILLMGeneratorPort,
        document_extractor: IDocumentExtractorPort,
        *,
        prompt_repository: IPromptRepositoryPort | None = None,
        prompt_builder: PromptBuilder | None = None,
        prompt_version: str = "v2",
        text_processor: TextProcessor | None = None,
        output_processor: OutputProcessor | None = None,
        validator: ResumeValidator | None = None,
        mapper: CVProfileMapper | None = None,
        retry_cap: int = 1,
        max_input_chars: int | None = 50_000,
    ) -> None:
        if retry_cap not in (0, 1):
            raise ValueError("retry_cap must be 0 or 1")
        if prompt_builder is None:
            if prompt_repository is None:
                raise ValueError("Either prompt_builder or prompt_repository must be provided")
            instructions = prompt_repository.load_instructions(prompt_version)
            prompt_builder = PromptBuilder(instructions, version=prompt_version)

        self._generator = generator
        self._extractor = document_extractor
        self._prompt_builder = prompt_builder
        self._text_processor = text_processor or TextProcessor()
        self._output_processor = output_processor or OutputProcessor()
        self._validator = validator or ResumeValidator()
        self._mapper = mapper or CVProfileMapper()
        self._retry_cap = retry_cap
        self._max_input_chars = max_input_chars

    def parse_bytes(
        self,
        file_bytes: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
        cv_id: str | None = None,
        allow_retry: bool = True,
    ) -> ParseResult:
        extracted = self._extractor.extract(
            file_bytes,
            filename=filename,
            content_type=content_type,
        )
        return self._parse_normalized_text(
            extracted.text,
            extra_warnings=extracted.warnings,
            cv_id=cv_id,
            source_name=filename,
            allow_retry=allow_retry,
        )

    def parse_file(
        self,
        file_path: str | Path,
        *,
        cv_id: str | None = None,
        allow_retry: bool = True,
    ) -> ParseResult:
        path = Path(file_path)
        if not path.is_file():
            raise InvalidDocumentError(f"Resume file not found: {path}")
        return self.parse_bytes(
            path.read_bytes(),
            filename=path.name,
            cv_id=cv_id,
            allow_retry=allow_retry,
        )

    def parse_batch(
        self,
        file_paths: Sequence[str | Path],
        *,
        allow_retry: bool = True,
    ) -> list[ParseResult]:
        return [
            self.parse_file(path, allow_retry=allow_retry)
            for path in file_paths
        ]

    def parse_text(
        self,
        text: str,
        *,
        cv_id: str | None = None,
        source_name: str | None = None,
        allow_retry: bool = True,
    ) -> ParseResult:
        normalized = self._text_processor.normalize(text)
        return self._parse_normalized_text(
            normalized,
            extra_warnings=(),
            cv_id=cv_id,
            source_name=source_name,
            allow_retry=allow_retry,
        )

    def _parse_normalized_text(
        self,
        text: str,
        *,
        extra_warnings: tuple[str, ...],
        cv_id: str | None,
        source_name: str | None,
        allow_retry: bool,
    ) -> ParseResult:
        if not text.strip():
            raise InvalidInputError("Resume text must not be empty")
        if self._max_input_chars is not None and len(text) > self._max_input_chars:
            raise InvalidInputError("Resume text exceeds the configured input limit")

        messages = self._prompt_builder.build(text)
        attempt_count = 0
        first_attempt_status: FirstAttemptStatus | None = None

        while True:
            attempt_count += 1
            generation = self._generate(messages, attempt_count, first_attempt_status)

            if generation.completion_status is CompletionStatus.FAILED:
                if generation.error_code == "CONTEXT_LIMIT_EXCEEDED":
                    raise ContextLimitExceededError(
                        generation.error_message
                        or "Resume prompt exceeds the model context limit"
                    )
                raise GenerationFailedError(
                    generation.error_message or "Model generation failed",
                    code=generation.error_code or "GENERATION_FAILED",
                    context={
                        "attempt_count": attempt_count,
                        "first_attempt_status": first_attempt_status or "generation_failed",
                    },
                )
            if generation.completion_status is CompletionStatus.TRUNCATED:
                raise GenerationFailedError(
                    "Model generation was truncated",
                    code="GENERATION_TRUNCATED",
                    context={
                        "attempt_count": attempt_count,
                        "first_attempt_status": first_attempt_status or "truncated",
                    },
                )

            try:
                payload = self._output_processor.parse(generation.raw_text)
                validation = self._validator.validate(payload)
            except (InvalidModelOutputError, ResumeSchemaValidationError) as exc:
                status: FirstAttemptStatus = (
                    "invalid_schema"
                    if isinstance(exc, ResumeSchemaValidationError)
                    else "invalid_json"
                )
                if first_attempt_status is None:
                    first_attempt_status = status

                can_retry = allow_retry and attempt_count <= self._retry_cap
                if can_retry:
                    messages = self._prompt_builder.build_correction(
                        messages,
                        generation.raw_text,
                        exc.code,
                    )
                    continue

                exc.context.update(
                    {
                        "attempt_count": attempt_count,
                        "first_attempt_status": first_attempt_status,
                    }
                )
                raise

            if first_attempt_status is None:
                first_attempt_status = "valid"

            matching_payload = self._mapper.to_matching_payload(
                validation.profile,
                cv_id=cv_id,
                source_name=source_name,
                seed_text=text,
            )

            return ParseResult(
                data=validation.profile,
                matching_profile=matching_payload,
                metadata=ParseMetadata(
                    prompt_version=self._prompt_builder.version,
                    schema_version=SCHEMA_VERSION,
                    warnings=[*extra_warnings, *validation.warnings],
                    attempt_count=attempt_count,
                    first_attempt_status=first_attempt_status,
                    generation=GenerationMetadata(
                        input_tokens=generation.input_tokens,
                        output_tokens=generation.output_tokens,
                        generation_ms=generation.generation_ms,
                        peak_allocated_vram_bytes=generation.peak_allocated_vram_bytes,
                        peak_reserved_vram_bytes=generation.peak_reserved_vram_bytes,
                        completion_status=generation.completion_status.value,
                    ),
                ),
            )

    def _generate(
        self,
        messages,  # type: ignore[no-untyped-def]
        attempt_count: int,
        first_attempt_status: FirstAttemptStatus | None,
    ) -> GenerationResult:
        try:
            return self._generator.generate(messages)
        except Exception as exc:
            raise GenerationFailedError(
                context={
                    "attempt_count": attempt_count,
                    "first_attempt_status": first_attempt_status or "generation_failed",
                }
            ) from exc
