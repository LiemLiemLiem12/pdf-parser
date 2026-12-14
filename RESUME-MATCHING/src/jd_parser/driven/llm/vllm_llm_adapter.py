"""vLLM-backed LLM generation adapter implementing ILLMGeneratorPort for jd_parser."""

from __future__ import annotations

import gc
import os
import time
from collections.abc import Callable, Sequence
from typing import Any

from jd_parser.domain.entities.jd_profile import JDProfile
from jd_parser.driven.logging.null_logger_adapter import NullLoggerAdapter
from jd_parser.ports.outbound.llm_generator_port import (
    ChatMessage,
    CompletionStatus,
    GenerationResult,
    ILLMGeneratorPort,
)
from jd_parser.ports.outbound.logger_port import ILoggerPort


def _configure_vllm_attention_backend() -> str | None:
    """Select TRITON_ATTN on pre-Ampere GPUs (e.g. T4 SM 7.5) unless overridden."""

    existing = os.environ.get("VLLM_ATTENTION_BACKEND")
    if existing:
        return existing
    try:
        import torch

        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(0)
            if major < 8:
                os.environ["VLLM_ATTENTION_BACKEND"] = "TRITON_ATTN"
                return "TRITON_ATTN"
    except (ImportError, RuntimeError):
        pass
    return None


def _load_vllm_dependencies() -> tuple[Any, Any, Any]:
    """Import vLLM lazily so CPU/mock environments do not require vllm."""

    _configure_vllm_attention_backend()
    try:
        from vllm import LLM, SamplingParams
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "vLLM dependencies are unavailable; install requirements-vllm.txt to use mode='vllm'"
        ) from exc

    try:
        from vllm.sampling_params import StructuredOutputsParams
    except ImportError:
        StructuredOutputsParams = None

    try:
        from vllm.sampling_params import GuidedDecodingParams
    except ImportError:
        GuidedDecodingParams = None

    return LLM, SamplingParams, StructuredOutputsParams or GuidedDecodingParams


class VLLMLLMAdapter(ILLMGeneratorPort):
    """Run high-throughput offline batched generation with vLLM (PagedAttention + Continuous Batching)."""

    def __init__(
        self,
        *,
        model_id: str,
        quantization: str = "awq",
        revision: str = "main",
        context_window_tokens: int = 8_192,
        max_new_tokens: int = 1_280,
        gpu_memory_utilization: float = 0.75,
        max_num_batched_tokens: int = 2_048,
        enable_prefix_caching: bool = True,
        use_guided_json: bool = True,
        enforce_eager: bool = True,
        dtype: str = "float16",
        llm_instance: Any | None = None,
        vllm_loader: Callable[[], tuple[Any, Any, Any]] | None = None,
        logger: ILoggerPort | None = None,
    ) -> None:
        if max_new_tokens >= context_window_tokens:
            raise ValueError("max_new_tokens must be less than context_window_tokens")
        if not 0.1 <= gpu_memory_utilization <= 0.98:
            raise ValueError("gpu_memory_utilization must be between 0.1 and 0.98")

        self._model_id = model_id
        self._quantization = None if quantization in ("", "none") else quantization
        self._revision = revision
        self._context_window_tokens = context_window_tokens
        self._max_new_tokens = max_new_tokens
        self._gpu_memory_utilization = gpu_memory_utilization
        self._max_num_batched_tokens = max_num_batched_tokens
        self._enable_prefix_caching = enable_prefix_caching
        self._use_guided_json = use_guided_json
        self._enforce_eager = enforce_eager
        self._dtype = dtype
        self._logger = logger or NullLoggerAdapter()

        loader = vllm_loader or _load_vllm_dependencies
        llm_cls, sampling_params_cls, guided_params_cls = loader()
        self._sampling_params_cls = sampling_params_cls
        self._guided_params_cls = guided_params_cls

        if llm_instance is not None:
            self._llm: Any | None = llm_instance
        else:
            llm_kwargs: dict[str, Any] = {
                "model": self._model_id,
                "revision": self._revision,
                "dtype": self._dtype,
                "max_model_len": self._context_window_tokens,
                "max_num_batched_tokens": self._max_num_batched_tokens,
                "gpu_memory_utilization": self._gpu_memory_utilization,
                "enable_prefix_caching": self._enable_prefix_caching,
                "enforce_eager": self._enforce_eager,
                "trust_remote_code": False,
            }
            if self._quantization is not None:
                llm_kwargs["quantization"] = self._quantization
            attention_backend = _configure_vllm_attention_backend()
            if attention_backend is not None:
                llm_kwargs["attention_backend"] = attention_backend
                self._logger.info(
                    "vllm_attention_backend_selected",
                    attention_backend=attention_backend,
                )
            try:
                self._llm = llm_cls(**llm_kwargs)
            except TypeError:
                if "attention_backend" in llm_kwargs:
                    llm_kwargs.pop("attention_backend")
                    self._llm = llm_cls(**llm_kwargs)
                else:
                    raise

        self._tokenizer = self._llm.get_tokenizer()

    def generate(self, messages: Sequence[ChatMessage]) -> GenerationResult:
        return self.generate_batch([messages], max_concurrency=1)[0]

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
        if self._llm is None:
            raise RuntimeError("VLLMLLMAdapter has been closed")

        results: list[GenerationResult | None] = [None] * len(batch_messages)
        eligible: list[tuple[int, str, int]] = []

        for idx, messages in enumerate(batch_messages):
            prompt = self._render_prompt(messages)
            input_ids = self._tokenizer.encode(prompt, add_special_tokens=False)
            input_tokens = len(input_ids)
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
                        "JD prompt exceeds the model context limit "
                        f"(input_tokens={input_tokens}, max_new_tokens={self._max_new_tokens}, "
                        f"context_window_tokens={self._context_window_tokens})"
                    ),
                )
            else:
                eligible.append((idx, prompt, input_tokens))

        if eligible:
            sampling_params = self._build_sampling_params()
            prompts = [item[1] for item in eligible]
            started_at = time.perf_counter()
            try:
                outputs = self._llm.generate(prompts, sampling_params, use_tqdm=False)
                batch_ms = (time.perf_counter() - started_at) * 1_000
                for (orig_idx, _, input_tokens), request_output in zip(
                    eligible, outputs, strict=True
                ):
                    results[orig_idx] = self._to_generation_result(
                        request_output,
                        input_tokens=input_tokens,
                        batch_ms=batch_ms,
                    )
            except Exception as exc:  # noqa: BLE001
                self._logger.error("vllm_generation_failed", exc=exc)
                for orig_idx, _, input_tokens in eligible:
                    results[orig_idx] = GenerationResult(
                        raw_text="",
                        completion_status=CompletionStatus.FAILED,
                        input_tokens=input_tokens,
                        output_tokens=0,
                        error_code="GENERATION_FAILED",
                        error_message=f"vLLM generation failed: {type(exc).__name__}",
                    )

        return [item for item in results if item is not None]

    def close(self) -> None:
        self._llm = None
        self._tokenizer = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except (ImportError, AttributeError, RuntimeError):
            pass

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

    def _build_sampling_params(self) -> Any:
        kwargs: dict[str, Any] = {
            "temperature": 0.0,
            "max_tokens": self._max_new_tokens,
        }
        if self._use_guided_json and self._guided_params_cls is not None:
            schema = JDProfile.model_json_schema()
            param_name = (
                "structured_outputs"
                if self._guided_params_cls.__name__ == "StructuredOutputsParams"
                else "guided_decoding"
            )
            try:
                return self._sampling_params_cls(
                    **kwargs,
                    **{param_name: self._guided_params_cls(json=schema)},
                )
            except TypeError as exc:
                self._logger.warning(
                    "vllm_guided_json_fallback",
                    guided_params_cls=self._guided_params_cls.__name__,
                    error=str(exc),
                )
        return self._sampling_params_cls(**kwargs)

    @staticmethod
    def _to_generation_result(
        request_output: Any,
        *,
        input_tokens: int,
        batch_ms: float,
    ) -> GenerationResult:
        candidate = request_output.outputs[0]
        raw_text = str(getattr(candidate, "text", ""))
        token_ids = getattr(candidate, "token_ids", ())
        output_tokens = len(token_ids)
        finish_reason = getattr(candidate, "finish_reason", None)
        truncated = finish_reason == "length"
        status = CompletionStatus.TRUNCATED if truncated else CompletionStatus.COMPLETED
        return GenerationResult(
            raw_text=raw_text,
            completion_status=status,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            generation_ms=batch_ms,
            error_code="MAX_NEW_TOKENS" if truncated else None,
            error_message=(
                "Generation reached its output token limit" if truncated else None
            ),
        )
