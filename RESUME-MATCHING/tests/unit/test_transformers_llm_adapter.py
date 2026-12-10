"""CPU-only unit tests for TransformersLLMAdapter.generate_batch."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from pdf_parser.driven.llm.transformers_llm_adapter import TransformersLLMAdapter
from pdf_parser.ports.outbound.llm_generator_port import (
    ChatMessage,
    CompletionStatus,
    MessageRole,
)


class FakeTensor:
    def __init__(self, rows: list[list[int]]) -> None:
        self.rows = rows
        self.shape = (len(rows), len(rows[0]) if rows else 0)
        self.device = None

    def to(self, device):  # type: ignore[no-untyped-def]
        self.device = device
        return self

    def __getitem__(self, key):  # type: ignore[no-untyped-def]
        if isinstance(key, tuple):
            row_key, col_key = key
            rows = self.rows[row_key]
            if rows and isinstance(rows[0], int):
                rows = [rows]
            return FakeTensor([row[col_key] for row in rows])
        return FakeVector(self.rows[key])


class FakeVector:
    def __init__(self, values: list[int]) -> None:
        self.values = values

    def tolist(self) -> list[int]:
        return list(self.values)


class FakeBatchTokenizer:
    eos_token_id = 99

    def __init__(self, prompt_tokens: dict[str, list[int]], decoded_map: dict[tuple[int, ...], str]) -> None:
        self._prompt_tokens = prompt_tokens
        self._decoded_map = decoded_map
        self.padding_side = "right"
        self.pad_token_id: int | None = None
        self.batch_calls: list[tuple[list[str], str, int | None]] = []

    def apply_chat_template(self, messages, **kwargs):  # type: ignore[no-untyped-def]
        return messages[-1]["content"]

    def __call__(self, prompt_or_prompts, **kwargs):  # type: ignore[no-untyped-def]
        if isinstance(prompt_or_prompts, str):
            ids = list(self._prompt_tokens[prompt_or_prompts])
            return {
                "input_ids": FakeTensor([ids]),
                "attention_mask": FakeTensor([[1] * len(ids)]),
            }

        prompts = list(prompt_or_prompts)
        self.batch_calls.append((prompts, self.padding_side, self.pad_token_id))
        assert kwargs.get("padding") is True
        assert self.padding_side == "left"
        pad_id = self.pad_token_id if self.pad_token_id is not None else 0

        raw_seqs = [list(self._prompt_tokens[p]) for p in prompts]
        max_len = max(len(seq) for seq in raw_seqs)
        padded_ids: list[list[int]] = []
        masks: list[list[int]] = []
        for seq in raw_seqs:
            pad_len = max_len - len(seq)
            padded_ids.append(([pad_id] * pad_len) + seq)
            masks.append(([0] * pad_len) + ([1] * len(seq)))
        return {
            "input_ids": FakeTensor(padded_ids),
            "attention_mask": FakeTensor(masks),
        }

    def decode(self, token_ids, **kwargs) -> str:  # type: ignore[no-untyped-def]
        seq = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
        return self._decoded_map[tuple(seq)]


class FakeBatchModel:
    def __init__(
        self,
        outputs_by_last_input_token: dict[int, list[int]],
        *,
        oom_above_batch_size: int | None = None,
    ) -> None:
        self._outputs = outputs_by_last_input_token
        self._oom_above = oom_above_batch_size
        self.generation_config = SimpleNamespace(eos_token_id=[99])
        self.batch_sizes_seen: list[int] = []

    def get_input_embeddings(self):  # type: ignore[no-untyped-def]
        return SimpleNamespace(weight=SimpleNamespace(device="cuda:0"))

    def generate(self, **kwargs):  # type: ignore[no-untyped-def]
        input_ids: FakeTensor = kwargs["input_ids"]
        batch_size = input_ids.shape[0]
        self.batch_sizes_seen.append(batch_size)
        if self._oom_above is not None and batch_size > self._oom_above:
            raise FakeCuda.OutOfMemoryError("CUDA out of memory")

        raw_continuations = [list(self._outputs[row[-1]]) for row in input_ids.rows]
        max_out = max(len(c) for c in raw_continuations)
        pad_id = kwargs.get("pad_token_id", 99)
        rows = [
            row + cont + ([pad_id] * (max_out - len(cont)))
            for row, cont in zip(input_ids.rows, raw_continuations, strict=True)
        ]
        return FakeTensor(rows)


class FakeCuda:
    OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})

    def __init__(self) -> None:
        self.empty_cache_calls = 0

    def reset_peak_memory_stats(self, device: str) -> None:
        return None

    def synchronize(self, device: str) -> None:
        return None

    @staticmethod
    def max_memory_allocated(device: str) -> int:
        return 1_000

    @staticmethod
    def max_memory_reserved(device: str) -> int:
        return 2_000

    def empty_cache(self) -> None:
        self.empty_cache_calls += 1


class FakeTorch:
    def __init__(self) -> None:
        self.cuda = FakeCuda()

    @staticmethod
    def inference_mode():  # type: ignore[no-untyped-def]
        return nullcontext()


def _make_adapter(
    model: FakeBatchModel,
    tokenizer: FakeBatchTokenizer,
    *,
    context_window_tokens: int = 12,
    max_new_tokens: int = 4,
) -> tuple[TransformersLLMAdapter, FakeTorch]:
    torch = FakeTorch()
    manager = SimpleNamespace(model=model, tokenizer=tokenizer)
    adapter = TransformersLLMAdapter(
        manager,  # type: ignore[arg-type]
        context_window_tokens=context_window_tokens,
        max_new_tokens=max_new_tokens,
        torch_module=torch,
    )
    return adapter, torch


def test_generate_batch_left_pads_preserves_order_and_trims_after_eos() -> None:
    tokenizer = FakeBatchTokenizer(
        prompt_tokens={
            "cv_long": [1, 2, 3, 4, 10],
            "cv_short": [1, 20],
            "cv_mid": [1, 2, 30],
        },
        decoded_map={
            (101, 99): '{"id":"long"}',
            (201, 202, 203, 99): '{"id":"short"}',
            (301, 302, 99): '{"id":"mid"}',
        },
    )
    model = FakeBatchModel(
        outputs_by_last_input_token={
            10: [101, 99],
            20: [201, 202, 203, 99],
            30: [301, 302, 99],
        }
    )
    adapter, _ = _make_adapter(model, tokenizer, context_window_tokens=16, max_new_tokens=4)

    results = adapter.generate_batch(
        [
            (ChatMessage(MessageRole.USER, "cv_long"),),
            (ChatMessage(MessageRole.USER, "cv_short"),),
            (ChatMessage(MessageRole.USER, "cv_mid"),),
        ],
        max_concurrency=3,
    )

    assert [r.raw_text for r in results] == [
        '{"id":"long"}',
        '{"id":"short"}',
        '{"id":"mid"}',
    ]
    assert [r.input_tokens for r in results] == [5, 2, 3]
    assert [r.output_tokens for r in results] == [2, 4, 3]
    assert all(r.completion_status is CompletionStatus.COMPLETED for r in results)
    # Sorted by input length inside micro-batch, and tokenizer state restored afterward.
    assert tokenizer.batch_calls[0][0] == ["cv_short", "cv_mid", "cv_long"]
    assert tokenizer.batch_calls[0][1] == "left"
    assert tokenizer.padding_side == "right"
    assert tokenizer.pad_token_id is None


def test_generate_batch_isolates_context_overflow_from_other_items() -> None:
    tokenizer = FakeBatchTokenizer(
        prompt_tokens={
            "cv_ok_1": [1, 10],
            "cv_too_long": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "cv_ok_2": [1, 2, 20],
        },
        decoded_map={
            (101, 99): '{"ok":1}',
            (201, 99): '{"ok":2}',
        },
    )
    model = FakeBatchModel(
        outputs_by_last_input_token={
            10: [101, 99],
            20: [201, 99],
        }
    )
    adapter, _ = _make_adapter(model, tokenizer, context_window_tokens=12, max_new_tokens=4)

    results = adapter.generate_batch(
        [
            (ChatMessage(MessageRole.USER, "cv_ok_1"),),
            (ChatMessage(MessageRole.USER, "cv_too_long"),),
            (ChatMessage(MessageRole.USER, "cv_ok_2"),),
        ],
        max_concurrency=3,
    )

    assert results[0].completion_status is CompletionStatus.COMPLETED
    assert results[0].raw_text == '{"ok":1}'
    assert results[1].completion_status is CompletionStatus.FAILED
    assert results[1].error_code == "CONTEXT_LIMIT_EXCEEDED"
    assert results[2].completion_status is CompletionStatus.COMPLETED
    assert results[2].raw_text == '{"ok":2}'
    assert model.batch_sizes_seen == [2]


def test_generate_batch_splits_micro_batch_on_cuda_oom() -> None:
    tokenizer = FakeBatchTokenizer(
        prompt_tokens={
            "cv_1": [1, 10],
            "cv_2": [1, 20],
            "cv_3": [1, 30],
            "cv_4": [1, 40],
        },
        decoded_map={
            (101, 99): '{"id":1}',
            (201, 99): '{"id":2}',
            (301, 99): '{"id":3}',
            (401, 99): '{"id":4}',
        },
    )
    model = FakeBatchModel(
        outputs_by_last_input_token={
            10: [101, 99],
            20: [201, 99],
            30: [301, 99],
            40: [401, 99],
        },
        oom_above_batch_size=2,
    )
    adapter, torch = _make_adapter(model, tokenizer, context_window_tokens=16, max_new_tokens=4)

    results = adapter.generate_batch(
        [
            (ChatMessage(MessageRole.USER, "cv_1"),),
            (ChatMessage(MessageRole.USER, "cv_2"),),
            (ChatMessage(MessageRole.USER, "cv_3"),),
            (ChatMessage(MessageRole.USER, "cv_4"),),
        ],
        max_concurrency=4,
    )

    assert [r.raw_text for r in results] == ['{"id":1}', '{"id":2}', '{"id":3}', '{"id":4}']
    assert model.batch_sizes_seen == [4, 2, 2]
    assert torch.cuda.empty_cache_calls == 1


def test_generate_batch_rejects_invalid_max_concurrency() -> None:
    tokenizer = FakeBatchTokenizer(prompt_tokens={}, decoded_map={})
    model = FakeBatchModel(outputs_by_last_input_token={})
    adapter, _ = _make_adapter(model, tokenizer)

    with pytest.raises(ValueError, match="max_concurrency must be >= 1"):
        adapter.generate_batch([], max_concurrency=0)
