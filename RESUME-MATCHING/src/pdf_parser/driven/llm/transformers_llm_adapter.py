"""Transformers-backed LLM generation adapter implementing ILLMGeneratorPort."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from typing import Any

from pdf_parser.driven.llm.model_manager import ModelManager
from pdf_parser.driven.logging.null_logger_adapter import NullLoggerAdapter
from pdf_parser.ports.outbound.llm_generator_port import (
    ChatMessage,
    CompletionStatus,
    GenerationResult,
    ILLMGeneratorPort,
)
from pdf_parser.ports.outbound.logger_port import ILoggerPort


def _load_torch() -> Any:
    """Import torch only when real inference is explicitly constructed."""

    import torch

    return torch


def _model_input_device(model: Any) -> Any:
    """Resolve the device used by the model's input embedding layer."""

    get_embeddings = getattr(model, "get_input_embeddings", None)
    if callable(get_embeddings):
        embeddings = get_embeddings()
        weight = getattr(embeddings, "weight", None)
        device = getattr(weight, "device", None)
        if device is not None:
            return device

    device = getattr(model, "device", None)
    if device is None:
        raise RuntimeError("Loaded model did not expose an input device")
    return device


def _eos_token_ids(model: Any, tokenizer: Any) -> set[int]:
    """Collect tokenizer and generation-config EOS IDs in a normalized set."""

    values = [getattr(tokenizer, "eos_token_id", None)]
    generation_config = getattr(model, "generation_config", None)
    values.append(getattr(generation_config, "eos_token_id", None))

    result: set[int] = set()
    for value in values:
        if isinstance(value, int):
            result.add(value)
        elif isinstance(value, (list, tuple, set)):
            result.update(item for item in value if isinstance(item, int))
    return result


class TransformersLLMAdapter(ILLMGeneratorPort):
    """Run deterministic, serialized generation using one loaded ModelManager."""

    def __init__(
        self,
        manager: ModelManager,
        *,
        context_window_tokens: int,
        max_new_tokens: int,
        torch_module: Any | None = None,
        generation_lock: threading.Lock | None = None,
        logger: ILoggerPort | None = None,
    ) -> None:
        if max_new_tokens >= context_window_tokens:
            raise ValueError("max_new_tokens must be less than context_window_tokens")

        self._model = manager.model
        self._tokenizer = manager.tokenizer
        self._torch = torch_module or _load_torch()
        self._context_window_tokens = context_window_tokens
        self._max_new_tokens = max_new_tokens
        self._generation_lock = generation_lock or threading.Lock()
        self._logger = logger or NullLoggerAdapter()

    def generate(self, messages: Sequence[ChatMessage]) -> GenerationResult:
        prompt = self._tokenizer.apply_chat_template(
            [
                {"role": message.role.value, "content": message.content}
                for message in messages
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = self._tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
        )
        input_tokens = int(encoded["input_ids"].shape[-1])
        if input_tokens + self._max_new_tokens > self._context_window_tokens:
            self._logger.warning(
                "context_limit_exceeded",
                input_tokens=input_tokens,
                max_new_tokens=self._max_new_tokens,
                context_window_tokens=self._context_window_tokens,
            )
            return GenerationResult(
                raw_text="",
                completion_status=CompletionStatus.FAILED,
                input_tokens=input_tokens,
                output_tokens=0,
                error_code="CONTEXT_LIMIT_EXCEEDED",
                error_message=(
                    "Resume prompt exceeds the model context limit "
                    f"(input_tokens={input_tokens}, max_new_tokens={self._max_new_tokens}, "
                    f"context_window_tokens={self._context_window_tokens})"
                ),
            )

        device = _model_input_device(self._model)
        model_inputs = {
            name: tensor.to(device)
            for name, tensor in encoded.items()
        }

        with self._generation_lock:
            result = self._generate_locked(model_inputs, input_tokens, device)
        self._logger.debug(
            "llm_generation_metrics",
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            generation_ms=result.generation_ms,
            completion_status=result.completion_status.value,
            peak_allocated_vram_bytes=result.peak_allocated_vram_bytes,
        )
        return result

    def generate_batch(
        self,
        batch_messages: Sequence[Sequence[ChatMessage]],
        *,
        max_concurrency: int = 1,
    ) -> list[GenerationResult]:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        if not batch_messages:
            return []
        if max_concurrency == 1 or len(batch_messages) == 1:
            return [self.generate(messages) for messages in batch_messages]

        results: list[GenerationResult | None] = [None] * len(batch_messages)
        eligible: list[tuple[int, str, int]] = []

        for idx, messages in enumerate(batch_messages):
            prompt = self._render_prompt(messages)
            encoded = self._tokenizer(
                prompt,
                return_tensors="pt",
                add_special_tokens=False,
            )
            input_tokens = int(encoded["input_ids"].shape[-1])
            if input_tokens + self._max_new_tokens > self._context_window_tokens:
                self._logger.warning(
                    "context_limit_exceeded",
                    batch_index=idx,
                    input_tokens=input_tokens,
                    max_new_tokens=self._max_new_tokens,
                    context_window_tokens=self._context_window_tokens,
                )
                results[idx] = GenerationResult(
                    raw_text="",
                    completion_status=CompletionStatus.FAILED,
                    input_tokens=input_tokens,
                    output_tokens=0,
                    error_code="CONTEXT_LIMIT_EXCEEDED",
                    error_message=(
                        "Resume prompt exceeds the model context limit "
                        f"(input_tokens={input_tokens}, max_new_tokens={self._max_new_tokens}, "
                        f"context_window_tokens={self._context_window_tokens})"
                    ),
                )
            else:
                eligible.append((idx, prompt, input_tokens))

        if eligible:
            # Sort by unpadded length so similarly sized CVs share a micro-batch.
            eligible.sort(key=lambda item: item[2])
            device = _model_input_device(self._model)
            for start in range(0, len(eligible), max_concurrency):
                chunk = eligible[start : start + max_concurrency]
                self._logger.debug(
                    "llm_micro_batch_started",
                    batch_size=len(chunk),
                    eligible_total=len(eligible),
                )
                with self._generation_lock:
                    self._run_micro_batch_locked(chunk, device, results)

        return [item for item in results if item is not None]

    def _render_prompt(self, messages: Sequence[ChatMessage]) -> str:
        return str(
            self._tokenizer.apply_chat_template(
                [
                    {"role": message.role.value, "content": message.content}
                    for message in messages
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
        )

    def _run_micro_batch_locked(
        self,
        chunk: list[tuple[int, str, int]],
        device: Any,
        results: list[GenerationResult | None],
    ) -> None:
        cuda = self._torch.cuda
        prompts = [item[1] for item in chunk]
        original_padding_side = getattr(self._tokenizer, "padding_side", "right")
        original_pad_token_id = getattr(self._tokenizer, "pad_token_id", None)
        eos_ids = _eos_token_ids(self._model, self._tokenizer)
        pad_token_id = (
            original_pad_token_id
            if original_pad_token_id is not None
            else next(iter(eos_ids), getattr(self._tokenizer, "eos_token_id", None))
        )

        try:
            self._tokenizer.padding_side = "left"
            if original_pad_token_id is None and pad_token_id is not None:
                self._tokenizer.pad_token_id = pad_token_id

            encoded = self._tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            padded_input_len = int(encoded["input_ids"].shape[-1])
            model_inputs = {
                name: tensor.to(device)
                for name, tensor in encoded.items()
            }
            generate_kwargs: dict[str, Any] = {
                "do_sample": False,
                "max_new_tokens": self._max_new_tokens,
            }
            if pad_token_id is not None:
                generate_kwargs["pad_token_id"] = pad_token_id

            cuda.reset_peak_memory_stats(device)
            cuda.synchronize(device)
            started_at = time.perf_counter()
            with self._torch.inference_mode():
                generated = self._model.generate(
                    **model_inputs,
                    **generate_kwargs,
                )
            cuda.synchronize(device)
            batch_ms = (time.perf_counter() - started_at) * 1_000
            peak_alloc = int(cuda.max_memory_allocated(device))
            peak_reserved = int(cuda.max_memory_reserved(device))

            sequences = getattr(generated, "sequences", generated)
            continuation = sequences[:, padded_input_len:]

            for row_idx, (orig_idx, _, item_input_tokens) in enumerate(chunk):
                row_tokens = continuation[row_idx].tolist()
                eos_pos = next(
                    (pos for pos, tok in enumerate(row_tokens) if tok in eos_ids),
                    None,
                )
                if eos_pos is not None:
                    effective_tokens = row_tokens[: eos_pos + 1]
                    reached_eos = True
                else:
                    effective_tokens = list(row_tokens)
                    if pad_token_id is not None and pad_token_id not in eos_ids:
                        while effective_tokens and effective_tokens[-1] == pad_token_id:
                            effective_tokens.pop()
                    reached_eos = False

                output_tokens = len(effective_tokens)
                truncated = output_tokens >= self._max_new_tokens and not reached_eos
                status = (
                    CompletionStatus.TRUNCATED
                    if truncated
                    else CompletionStatus.COMPLETED
                )
                raw_text = self._tokenizer.decode(
                    effective_tokens,
                    skip_special_tokens=True,
                )
                results[orig_idx] = GenerationResult(
                    raw_text=raw_text,
                    completion_status=status,
                    input_tokens=item_input_tokens,
                    output_tokens=output_tokens,
                    generation_ms=batch_ms,
                    peak_allocated_vram_bytes=peak_alloc,
                    peak_reserved_vram_bytes=peak_reserved,
                    error_code="MAX_NEW_TOKENS" if truncated else None,
                    error_message=(
                        "Generation reached its output token limit" if truncated else None
                    ),
                )
        except Exception as exc:  # noqa: BLE001
            is_oom = self._is_cuda_oom(exc)
            if is_oom:
                try:
                    cuda.empty_cache()
                except (AttributeError, RuntimeError):
                    pass
                if len(chunk) > 1:
                    mid = len(chunk) // 2
                    self._run_micro_batch_locked(chunk[:mid], device, results)
                    self._run_micro_batch_locked(chunk[mid:], device, results)
                    return

            for orig_idx, _, item_input_tokens in chunk:
                results[orig_idx] = GenerationResult(
                    raw_text="",
                    completion_status=CompletionStatus.FAILED,
                    input_tokens=item_input_tokens,
                    output_tokens=0,
                    error_code="CUDA_OUT_OF_MEMORY" if is_oom else "GENERATION_FAILED",
                    error_message=(
                        "Model generation ran out of GPU memory"
                        if is_oom
                        else "Model generation failed"
                    ),
                )
        finally:
            self._tokenizer.padding_side = original_padding_side
            if original_pad_token_id is None:
                self._tokenizer.pad_token_id = original_pad_token_id

    def _generate_locked(
        self,
        model_inputs: dict[str, Any],
        input_tokens: int,
        device: Any,
    ) -> GenerationResult:
        cuda = self._torch.cuda
        try:
            cuda.reset_peak_memory_stats(device)
            cuda.synchronize(device)
            started_at = time.perf_counter()
            with self._torch.inference_mode():
                generated = self._model.generate(
                    **model_inputs,
                    do_sample=False,
                    max_new_tokens=self._max_new_tokens,
                )
            cuda.synchronize(device)
            generation_ms = (time.perf_counter() - started_at) * 1_000

            sequences = getattr(generated, "sequences", generated)
            continuation = sequences[:, input_tokens:]
            output_tokens = int(continuation.shape[-1])
            token_ids = continuation[0].tolist()
            eos_ids = _eos_token_ids(self._model, self._tokenizer)
            reached_eos = any(token_id in eos_ids for token_id in token_ids)
            truncated = output_tokens >= self._max_new_tokens and not reached_eos
            status = (
                CompletionStatus.TRUNCATED
                if truncated
                else CompletionStatus.COMPLETED
            )
            raw_text = self._tokenizer.decode(
                continuation[0],
                skip_special_tokens=True,
            )
            return GenerationResult(
                raw_text=raw_text,
                completion_status=status,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                generation_ms=generation_ms,
                peak_allocated_vram_bytes=int(cuda.max_memory_allocated(device)),
                peak_reserved_vram_bytes=int(cuda.max_memory_reserved(device)),
                error_code="MAX_NEW_TOKENS" if truncated else None,
                error_message=(
                    "Generation reached its output token limit" if truncated else None
                ),
            )
        except Exception as exc:  # noqa: BLE001
            is_oom = self._is_cuda_oom(exc)
            if is_oom:
                try:
                    cuda.empty_cache()
                except (AttributeError, RuntimeError):
                    pass
            return GenerationResult(
                raw_text="",
                completion_status=CompletionStatus.FAILED,
                input_tokens=input_tokens,
                output_tokens=0,
                error_code="CUDA_OUT_OF_MEMORY" if is_oom else "GENERATION_FAILED",
                error_message=(
                    "Model generation ran out of GPU memory"
                    if is_oom
                    else "Model generation failed"
                ),
            )

    def _is_cuda_oom(self, exc: Exception) -> bool:
        cuda_oom_type = getattr(self._torch.cuda, "OutOfMemoryError", None)
        return (
            isinstance(cuda_oom_type, type)
            and isinstance(exc, cuda_oom_type)
        ) or "out of memory" in str(exc).lower()
