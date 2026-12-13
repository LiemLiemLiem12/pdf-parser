"""Unit tests for VLLMLLMAdapter and vLLM container wiring without requiring real vLLM/GPU."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pdf_parser.container import ParserContainer, ParserSettings
from pdf_parser.driven.llm.vllm_llm_adapter import VLLMLLMAdapter
from pdf_parser.ports.outbound.llm_generator_port import ChatMessage, CompletionStatus, MessageRole


class _FakeTokenizer:
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        del tokenize, add_generation_prompt
        return "\n".join(f"{m['role']}:{m['content']}" for m in messages)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return list(range(len(text.split())))


@dataclass
class _FakeCompletionOutput:
    text: str
    token_ids: tuple[int, ...]
    finish_reason: str = "stop"


@dataclass
class _FakeRequestOutput:
    outputs: list[_FakeCompletionOutput]


class _FakeSamplingParams:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _FakeGuidedDecodingParams:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class StructuredOutputsParams:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _FakeVLLM:
    def __init__(self, responses: list[_FakeCompletionOutput] | None = None) -> None:
        self.init_kwargs: dict[str, Any] = {}
        self.calls: list[tuple[list[str], _FakeSamplingParams]] = []
        self._responses = responses or []
        self._tokenizer = _FakeTokenizer()

    def get_tokenizer(self) -> _FakeTokenizer:
        return self._tokenizer

    def generate(
        self,
        prompts: list[str],
        sampling_params: _FakeSamplingParams,
        *,
        use_tqdm: bool = False,
    ) -> list[_FakeRequestOutput]:
        del use_tqdm
        self.calls.append((prompts, sampling_params))
        return [_FakeRequestOutput(outputs=[resp]) for resp in self._responses[: len(prompts)]]


def _fake_loader_with_factory(fake_llm: _FakeVLLM):  # type: ignore[no-untyped-def]
    def _loader() -> tuple[Any, Any, Any]:
        def _llm_cls(**kwargs: Any) -> _FakeVLLM:
            fake_llm.init_kwargs = kwargs
            return fake_llm

        return _llm_cls, _FakeSamplingParams, _FakeGuidedDecodingParams

    return _loader


def test_vllm_adapter_generate_batch_completed_truncated_and_context_limit() -> None:
    fake_llm = _FakeVLLM(
        responses=[
            _FakeCompletionOutput(text='{"ok": 1}', token_ids=(1, 2, 3), finish_reason="stop"),
            _FakeCompletionOutput(text='{"partial":', token_ids=(1, 2, 3, 4), finish_reason="length"),
        ]
    )
    adapter = VLLMLLMAdapter(
        model_id="Qwen/Qwen2.5-7B-Instruct-AWQ",
        quantization="awq",
        context_window_tokens=16,
        max_new_tokens=4,
        llm_instance=fake_llm,
        vllm_loader=_fake_loader_with_factory(fake_llm),
    )

    msg_ok = [ChatMessage(role=MessageRole.USER, content="one two three")]
    msg_too_long = [
        ChatMessage(
            role=MessageRole.USER,
            content=" ".join(["tok"] * 15),
        )
    ]
    msg_trunc = [ChatMessage(role=MessageRole.USER, content="four five")]

    results = adapter.generate_batch([msg_ok, msg_too_long, msg_trunc], max_concurrency=4)
    assert len(results) == 3

    assert results[0].completion_status is CompletionStatus.COMPLETED
    assert results[0].raw_text == '{"ok": 1}'
    assert results[0].output_tokens == 3

    assert results[1].completion_status is CompletionStatus.FAILED
    assert results[1].error_code == "CONTEXT_LIMIT_EXCEEDED"

    assert results[2].completion_status is CompletionStatus.TRUNCATED
    assert results[2].error_code == "MAX_NEW_TOKENS"

    # Guided JSON should be attached to SamplingParams
    _, sampling = fake_llm.calls[0]
    assert "guided_decoding" in sampling.kwargs


def test_vllm_adapter_initializes_from_loader_and_closes() -> None:
    fake_llm = _FakeVLLM(
        responses=[_FakeCompletionOutput(text="{}", token_ids=(1,), finish_reason="stop")]
    )
    adapter = VLLMLLMAdapter(
        model_id="Qwen/Qwen2.5-7B-Instruct-AWQ",
        quantization="awq",
        context_window_tokens=8192,
        max_new_tokens=1024,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=True,
        dtype="float16",
        vllm_loader=_fake_loader_with_factory(fake_llm),
    )
    assert fake_llm.init_kwargs["model"] == "Qwen/Qwen2.5-7B-Instruct-AWQ"
    assert fake_llm.init_kwargs["quantization"] == "awq"
    assert fake_llm.init_kwargs["enable_prefix_caching"] is True
    assert fake_llm.init_kwargs["dtype"] == "float16"

    res = adapter.generate([ChatMessage(role=MessageRole.USER, content="hello")])
    assert res.completion_status is CompletionStatus.COMPLETED

    adapter.close()


def test_vllm_adapter_uses_structured_outputs_and_batch_token_cap() -> None:
    fake_llm = _FakeVLLM(
        responses=[_FakeCompletionOutput(text="{}", token_ids=(1,), finish_reason="stop")]
    )

    def _v1_loader() -> tuple[Any, Any, Any]:
        def _llm_cls(**kwargs: Any) -> _FakeVLLM:
            fake_llm.init_kwargs = kwargs
            return fake_llm

        return _llm_cls, _FakeSamplingParams, StructuredOutputsParams

    adapter = VLLMLLMAdapter(
        model_id="Qwen/Qwen2.5-7B-Instruct-AWQ",
        quantization="awq",
        context_window_tokens=8192,
        max_new_tokens=1280,
        gpu_memory_utilization=0.75,
        max_num_batched_tokens=2048,
        enforce_eager=True,
        vllm_loader=_v1_loader,
    )
    assert fake_llm.init_kwargs["max_num_batched_tokens"] == 2048
    assert fake_llm.init_kwargs["enforce_eager"] is True
    assert fake_llm.init_kwargs["gpu_memory_utilization"] == 0.75

    res = adapter.generate([ChatMessage(role=MessageRole.USER, content="hello")])
    assert res.completion_status is CompletionStatus.COMPLETED
    _, sampling = fake_llm.calls[0]
    assert "structured_outputs" in sampling.kwargs


def test_parser_settings_accepts_vllm_and_transformers_modes(tmp_path) -> None:  # type: ignore[no-untyped-def]
    vllm_cfg = tmp_path / "vllm.toml"
    vllm_cfg.write_text(
        '[inference]\nmode = "vllm"\nmodel_alias = "qwen7b-awq"\nquantization = "awq"\n',
        encoding="utf-8",
    )
    s_vllm = ParserSettings.from_toml(vllm_cfg)
    assert s_vllm.inference_mode == "vllm"
    assert s_vllm.model_alias == "qwen7b-awq"
    assert s_vllm.quantization == "awq"

    tf_cfg = tmp_path / "tf.toml"
    tf_cfg.write_text(
        '[inference]\nmode = "transformers"\nmodel_alias = "qwen7b"\nquantization = "nf4-4bit"\n',
        encoding="utf-8",
    )
    s_tf = ParserContainer(settings=ParserSettings.from_toml(tf_cfg)).settings
    assert s_tf.inference_mode == "transformers"
    assert s_tf.model_alias == "qwen7b"
    assert s_tf.quantization == "nf4-4bit"
