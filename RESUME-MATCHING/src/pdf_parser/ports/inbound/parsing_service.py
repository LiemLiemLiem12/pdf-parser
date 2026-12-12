"""Inbound Port & Application Service orchestrating CV extraction, LLM parsing, validation, and mapping."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal

from pdf_parser.domain.entities.parse_result import (
    BatchFileError,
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
    ParserError,
    ResumeSchemaValidationError,
)
from pdf_parser.domain.mapping.cv_profile_mapper import CVProfileMapper
from pdf_parser.domain.processing.output_processor import OutputProcessor
from pdf_parser.domain.processing.profile_normalizer import ProfileNormalizer
from pdf_parser.domain.processing.prompt_builder import PromptBuilder
from pdf_parser.domain.processing.text_processor import TextProcessor
from pdf_parser.domain.validation.resume_validator import ResumeValidator, ValidationResult
from pdf_parser.driven.logging.null_logger_adapter import NullLoggerAdapter
from pdf_parser.ports.outbound.document_extractor_port import IDocumentExtractorPort
from pdf_parser.ports.outbound.llm_generator_port import (
    ChatMessage,
    CompletionStatus,
    GenerationResult,
    ILLMGeneratorPort,
)
from pdf_parser.ports.outbound.logger_port import ILoggerPort
from pdf_parser.ports.outbound.prompt_repository_port import IPromptRepositoryPort
from pdf_parser.ports.outbound.taxonomy_repository_port import ITaxonomyRepositoryPort

ErrorHandlingPolicy = Literal["raise", "skip"]


@dataclass(frozen=True, slots=True)
class _PreparedBatchItem:
    idx: int
    path: Path
    text: str
    extra_warnings: tuple[str, ...]
    messages: tuple[ChatMessage, ...]


@dataclass(frozen=True, slots=True)
class _RetryBatchItem:
    prepared: _PreparedBatchItem
    messages: tuple[ChatMessage, ...]
    first_attempt_status: FirstAttemptStatus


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
        k: int | None = None,
        allow_retry: bool = True,
        on_error: ErrorHandlingPolicy = "raise",
        error_sink: list[BatchFileError] | None = None,
    ) -> list[ParseResult]:
        """Parse multiple PDF/DOCX files with optional concurrency k and error policy."""


class CVParsingService(ICVParsingService):
    """Orchestrates Document Extraction, Domain processing, LLM generation, and Mapping."""

    def __init__(
        self,
        generator: ILLMGeneratorPort,
        document_extractor: IDocumentExtractorPort,
        *,
        prompt_repository: IPromptRepositoryPort | None = None,
        prompt_builder: PromptBuilder | None = None,
        prompt_version: str = "v3",
        text_processor: TextProcessor | None = None,
        output_processor: OutputProcessor | None = None,
        validator: ResumeValidator | None = None,
        profile_normalizer: ProfileNormalizer | None = None,
        taxonomy_repository: ITaxonomyRepositoryPort | None = None,
        mapper: CVProfileMapper | None = None,
        retry_cap: int = 1,
        max_input_chars: int | None = 50_000,
        default_batch_concurrency: int = 1,
        logger: ILoggerPort | None = None,
    ) -> None:
        if retry_cap not in (0, 1):
            raise ValueError("retry_cap must be 0 or 1")
        if default_batch_concurrency < 1:
            raise ValueError("default_batch_concurrency must be >= 1")
        if prompt_builder is None:
            if prompt_repository is None:
                raise ValueError("Either prompt_builder or prompt_repository must be provided")
            instructions = prompt_repository.load_instructions(prompt_version)
            prompt_builder = PromptBuilder(instructions, version=prompt_version)

        if profile_normalizer is None:
            if taxonomy_repository is not None:
                profile_normalizer = ProfileNormalizer(
                    skill_taxonomy=taxonomy_repository.load_skill_taxonomy(),
                    university_taxonomy=taxonomy_repository.load_university_taxonomy(),
                )
            else:
                profile_normalizer = ProfileNormalizer()

        self._generator = generator
        self._extractor = document_extractor
        self._prompt_builder = prompt_builder
        self._text_processor = text_processor or TextProcessor()
        self._output_processor = output_processor or OutputProcessor()
        self._validator = validator or ResumeValidator()
        self._profile_normalizer = profile_normalizer
        self._mapper = mapper or CVProfileMapper()
        self._retry_cap = retry_cap
        self._max_input_chars = max_input_chars
        self._default_batch_concurrency = default_batch_concurrency
        self._logger = logger or NullLoggerAdapter()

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
        k: int | None = None,
        allow_retry: bool = True,
        on_error: ErrorHandlingPolicy = "raise",
        error_sink: list[BatchFileError] | None = None,
    ) -> list[ParseResult]:
        effective_k = self._default_batch_concurrency if k is None else k
        if effective_k < 1:
            raise ValueError("k must be >= 1")
        if on_error not in ("raise", "skip"):
            raise ValueError("on_error must be 'raise' or 'skip'")
        if not file_paths:
            return []

        batch_start = perf_counter()
        self._logger.info(
            "batch_parse_started",
            total_files=len(file_paths),
            k=effective_k,
            on_error=on_error,
            allow_retry=allow_retry,
        )
        if effective_k == 1 or len(file_paths) == 1:
            results = self._parse_batch_sequential(
                file_paths,
                allow_retry=allow_retry,
                on_error=on_error,
                error_sink=error_sink,
            )
        else:
            results = self._parse_batch_parallel(
                file_paths,
                k=effective_k,
                allow_retry=allow_retry,
                on_error=on_error,
                error_sink=error_sink,
            )
        self._logger.info(
            "batch_parse_completed",
            total_files=len(file_paths),
            succeeded=len(results),
            failed=len(file_paths) - len(results),
            total_ms=round((perf_counter() - batch_start) * 1000, 2),
        )
        return results

    def _parse_batch_sequential(
        self,
        file_paths: Sequence[str | Path],
        *,
        allow_retry: bool,
        on_error: ErrorHandlingPolicy,
        error_sink: list[BatchFileError] | None,
    ) -> list[ParseResult]:
        results: list[ParseResult] = []
        for raw_path in file_paths:
            path = Path(raw_path)
            try:
                results.append(self.parse_file(path, allow_retry=allow_retry))
            except (ParserError, OSError) as exc:
                if on_error == "raise":
                    raise
                if error_sink is not None:
                    error_sink.append(self._to_batch_file_error(path, exc))
        return results

    def _parse_batch_parallel(
        self,
        file_paths: Sequence[str | Path],
        *,
        k: int,
        allow_retry: bool,
        on_error: ErrorHandlingPolicy,
        error_sink: list[BatchFileError] | None,
    ) -> list[ParseResult]:
        paths = [Path(p) for p in file_paths]
        errors: dict[int, Exception] = {}
        prepared: list[_PreparedBatchItem] = []

        # Phase 1: Parallel CPU file I/O, extraction, and prompt construction.
        workers = min(k, len(paths))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            phase1_outputs = list(executor.map(self._prepare_batch_item, range(len(paths)), paths))

        for idx, item, exc in phase1_outputs:
            if exc is not None:
                errors[idx] = exc
            elif item is not None:
                prepared.append(item)

        self._logger.info(
            "batch_phase1_completed",
            prepared=len(prepared),
            failed=len(errors),
        )
        if on_error == "raise" and errors:
            raise errors[min(errors)]

        results_by_idx: dict[int, ParseResult] = {}
        if prepared:
            # Phase 2: Batched / concurrent LLM generation (attempt 1).
            attempt1_gens = self._generate_batch_safe(
                [item.messages for item in prepared],
                max_concurrency=k,
            )

            # Phase 3: Validation + batched retry queue (attempt 2).
            retry_queue: list[_RetryBatchItem] = []
            for item, generation in zip(prepared, attempt1_gens, strict=True):
                result, retry_item, err = self._process_batch_generation(
                    item=item,
                    messages=item.messages,
                    generation=generation,
                    attempt_count=1,
                    first_attempt_status=None,
                    allow_retry=allow_retry,
                )
                if result is not None:
                    results_by_idx[item.idx] = result
                elif retry_item is not None:
                    retry_queue.append(retry_item)
                elif err is not None:
                    errors[item.idx] = err

            self._logger.info(
                "batch_phase2_completed",
                succeeded=len(results_by_idx),
                retry_queued=len(retry_queue),
                failed=len(errors),
            )
            if retry_queue and (on_error == "skip" or not errors):
                attempt2_gens = self._generate_batch_safe(
                    [r.messages for r in retry_queue],
                    max_concurrency=k,
                )
                for r_item, generation in zip(retry_queue, attempt2_gens, strict=True):
                    result, _, err = self._process_batch_generation(
                        item=r_item.prepared,
                        messages=r_item.messages,
                        generation=generation,
                        attempt_count=2,
                        first_attempt_status=r_item.first_attempt_status,
                        allow_retry=False,
                    )
                    if result is not None:
                        results_by_idx[r_item.prepared.idx] = result
                    elif err is not None:
                        errors[r_item.prepared.idx] = err
                self._logger.info(
                    "batch_phase3_completed",
                    retried=len(retry_queue),
                    total_succeeded=len(results_by_idx),
                    total_failed=len(errors),
                )

        if on_error == "raise" and errors:
            raise errors[min(errors)]

        if error_sink is not None:
            for idx in sorted(errors):
                error_sink.append(self._to_batch_file_error(paths[idx], errors[idx]))

        return [results_by_idx[idx] for idx in sorted(results_by_idx)]

    def _prepare_batch_item(
        self,
        idx: int,
        path: Path,
    ) -> tuple[int, _PreparedBatchItem | None, Exception | None]:
        try:
            if not path.is_file():
                raise InvalidDocumentError(f"Resume file not found: {path}")
            extracted = self._extractor.extract(
                path.read_bytes(),
                filename=path.name,
            )
            self._validate_normalized_text(extracted.text)
            messages = self._prompt_builder.build(extracted.text)
            return (
                idx,
                _PreparedBatchItem(
                    idx=idx,
                    path=path,
                    text=extracted.text,
                    extra_warnings=extracted.warnings,
                    messages=messages,
                ),
                None,
            )
        except (ParserError, OSError) as exc:
            return (idx, None, exc)

    def _generate_batch_safe(
        self,
        batch_messages: Sequence[Sequence[ChatMessage]],
        *,
        max_concurrency: int,
    ) -> list[GenerationResult]:
        try:
            return self._generator.generate_batch(
                batch_messages,
                max_concurrency=max_concurrency,
            )
        except Exception as exc:  # noqa: BLE001
            return [
                GenerationResult(
                    raw_text="",
                    completion_status=CompletionStatus.FAILED,
                    error_code="GENERATION_FAILED",
                    error_message=str(exc) or "Model generation failed",
                )
                for _ in batch_messages
            ]

    def _process_batch_generation(
        self,
        *,
        item: _PreparedBatchItem,
        messages: tuple[ChatMessage, ...],
        generation: GenerationResult,
        attempt_count: int,
        first_attempt_status: FirstAttemptStatus | None,
        allow_retry: bool,
    ) -> tuple[ParseResult | None, _RetryBatchItem | None, Exception | None]:
        gen_error = self._check_generation_status(
            generation,
            attempt_count=attempt_count,
            first_attempt_status=first_attempt_status,
        )
        if gen_error is not None:
            return (None, None, gen_error)

        try:
            payload = self._output_processor.parse(generation.raw_text)
            validation = self._validator.validate(payload)
        except (InvalidModelOutputError, ResumeSchemaValidationError) as exc:
            status: FirstAttemptStatus = (
                "invalid_schema"
                if isinstance(exc, ResumeSchemaValidationError)
                else "invalid_json"
            )
            resolved_first = first_attempt_status or status
            can_retry = allow_retry and attempt_count <= self._retry_cap
            if can_retry:
                correction_messages = self._prompt_builder.build_correction(
                    messages,
                    generation.raw_text,
                    exc.code,
                )
                return (
                    None,
                    _RetryBatchItem(
                        prepared=item,
                        messages=correction_messages,
                        first_attempt_status=resolved_first,
                    ),
                    None,
                )
            exc.context.update(
                {
                    "attempt_count": attempt_count,
                    "first_attempt_status": resolved_first,
                }
            )
            return (None, None, exc)

        resolved_first = first_attempt_status or "valid"
        final_validation, retry_messages = self._apply_normalization_and_language_guard(
            validation=validation,
            messages=messages,
            raw_text=generation.raw_text,
            attempt_count=attempt_count,
            allow_retry=allow_retry,
        )
        if retry_messages is not None:
            return (
                None,
                _RetryBatchItem(
                    prepared=item,
                    messages=retry_messages,
                    first_attempt_status=first_attempt_status or "non_english",
                ),
                None,
            )

        result = self._build_parse_result(
            validation=final_validation,
            generation=generation,
            extra_warnings=item.extra_warnings,
            cv_id=None,
            source_name=item.path.name,
            seed_text=item.text,
            attempt_count=attempt_count,
            first_attempt_status=resolved_first,
        )
        return (result, None, None)

    def _apply_normalization_and_language_guard(
        self,
        *,
        validation: ValidationResult,
        messages: Sequence[ChatMessage],
        raw_text: str,
        attempt_count: int,
        allow_retry: bool,
    ) -> tuple[ValidationResult, tuple[ChatMessage, ...] | None]:
        """Normalize skills/universities and either retry or warn on remaining Vietnamese text."""

        normalized_profile = self._profile_normalizer.normalize(validation.profile)
        non_english_fields = self._validator.find_non_english_fields(normalized_profile)

        if non_english_fields:
            can_retry = allow_retry and attempt_count <= self._retry_cap
            self._logger.warning(
                "non_english_output_detected",
                attempt_count=attempt_count,
                non_english_fields=list(non_english_fields),
                will_retry=can_retry,
            )
            if can_retry:
                correction_messages = self._prompt_builder.build_correction(
                    messages,
                    raw_text,
                    "NON_ENGLISH_OUTPUT",
                    non_english_fields=non_english_fields,
                )
                return validation, correction_messages

            warnings = (
                *validation.warnings,
                f"non_english_detected: {', '.join(non_english_fields)}",
            )
            return ValidationResult(profile=normalized_profile, warnings=warnings), None

        return ValidationResult(profile=normalized_profile, warnings=validation.warnings), None

    @staticmethod
    def _to_batch_file_error(path: Path, exc: Exception) -> BatchFileError:
        error_code = exc.code if isinstance(exc, ParserError) else type(exc).__name__
        return BatchFileError(
            file_path=path,
            error_code=error_code,
            message=str(exc),
        )

    def _validate_normalized_text(self, text: str) -> None:
        if not text.strip():
            raise InvalidInputError("Resume text must not be empty")
        if self._max_input_chars is not None and len(text) > self._max_input_chars:
            raise InvalidInputError("Resume text exceeds the configured input limit")

    @staticmethod
    def _check_generation_status(
        generation: GenerationResult,
        *,
        attempt_count: int,
        first_attempt_status: FirstAttemptStatus | None,
    ) -> ParserError | None:
        if generation.completion_status is CompletionStatus.FAILED:
            if generation.error_code == "CONTEXT_LIMIT_EXCEEDED":
                return ContextLimitExceededError(
                    generation.error_message
                    or "Resume prompt exceeds the model context limit"
                )
            return GenerationFailedError(
                generation.error_message or "Model generation failed",
                code=generation.error_code or "GENERATION_FAILED",
                context={
                    "attempt_count": attempt_count,
                    "first_attempt_status": first_attempt_status or "generation_failed",
                },
            )
        if generation.completion_status is CompletionStatus.TRUNCATED:
            return GenerationFailedError(
                "Model generation was truncated",
                code="GENERATION_TRUNCATED",
                context={
                    "attempt_count": attempt_count,
                    "first_attempt_status": first_attempt_status or "truncated",
                },
            )
        return None

    def _build_parse_result(
        self,
        *,
        validation,  # type: ignore[no-untyped-def]
        generation: GenerationResult,
        extra_warnings: tuple[str, ...],
        cv_id: str | None,
        source_name: str | None,
        seed_text: str,
        attempt_count: int,
        first_attempt_status: FirstAttemptStatus,
    ) -> ParseResult:
        matching_payload = self._mapper.to_matching_payload(
            validation.profile,
            cv_id=cv_id,
            source_name=source_name,
            seed_text=seed_text,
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
        started_at = perf_counter()
        parse_log = self._logger.with_context(cv_id=cv_id, source_name=source_name)
        self._validate_normalized_text(text)

        parse_log.info(
            "cv_parse_started",
            text_chars=len(text),
            prompt_version=self._prompt_builder.version,
            allow_retry=allow_retry,
        )
        messages = self._prompt_builder.build(text)
        attempt_count = 0
        first_attempt_status: FirstAttemptStatus | None = None

        while True:
            attempt_count += 1
            parse_log.debug(
                "llm_attempt_started",
                attempt_count=attempt_count,
                message_count=len(messages),
            )
            try:
                generation = self._generate(messages, attempt_count, first_attempt_status)
            except ParserError as exc:
                parse_log.error(
                    "cv_parse_failed",
                    exc=exc,
                    attempt_count=attempt_count,
                    error_code=exc.code,
                )
                raise

            parse_log.info(
                "llm_attempt_completed",
                attempt_count=attempt_count,
                completion_status=generation.completion_status.value,
                input_tokens=generation.input_tokens,
                output_tokens=generation.output_tokens,
                generation_ms=generation.generation_ms,
            )

            gen_error = self._check_generation_status(
                generation,
                attempt_count=attempt_count,
                first_attempt_status=first_attempt_status,
            )
            if gen_error is not None:
                parse_log.error(
                    "cv_parse_failed",
                    exc=gen_error,
                    attempt_count=attempt_count,
                    error_code=gen_error.code,
                )
                raise gen_error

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
                parse_log.warning(
                    "llm_output_retry_triggered",
                    attempt_count=attempt_count,
                    error_code=exc.code,
                    can_retry=can_retry,
                )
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
                parse_log.error(
                    "cv_parse_failed",
                    exc=exc,
                    attempt_count=attempt_count,
                    error_code=exc.code,
                )
                raise

            final_validation, retry_messages = self._apply_normalization_and_language_guard(
                validation=validation,
                messages=messages,
                raw_text=generation.raw_text,
                attempt_count=attempt_count,
                allow_retry=allow_retry,
            )
            if retry_messages is not None:
                if first_attempt_status is None:
                    first_attempt_status = "non_english"
                messages = retry_messages
                continue

            if first_attempt_status is None:
                first_attempt_status = "valid"

            result = self._build_parse_result(
                validation=final_validation,
                generation=generation,
                extra_warnings=extra_warnings,
                cv_id=cv_id,
                source_name=source_name,
                seed_text=text,
                attempt_count=attempt_count,
                first_attempt_status=first_attempt_status,
            )
            parse_log.info(
                "cv_parse_completed",
                attempt_count=attempt_count,
                first_attempt_status=first_attempt_status,
                warnings_count=len(result.metadata.warnings),
                total_ms=round((perf_counter() - started_at) * 1000, 2),
            )
            return result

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
