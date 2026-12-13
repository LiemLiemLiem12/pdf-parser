"""Outbound port for LLM text generation."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: MessageRole
    content: str


class CompletionStatus(StrEnum):
    COMPLETED = "completed"
    TRUNCATED = "truncated"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class GenerationResult:
    raw_text: str
    completion_status: CompletionStatus
    input_tokens: int | None = None
    output_tokens: int | None = None
    generation_ms: float | None = None
    peak_allocated_vram_bytes: int | None = None
    peak_reserved_vram_bytes: int | None = None
    error_code: str | None = None
    error_message: str | None = None


class ILLMGeneratorPort(ABC):
    """Outbound port abstracting LLM inference (Mock, Transformers, or vLLM)."""

    @abstractmethod
    def generate(self, messages: Sequence[ChatMessage]) -> GenerationResult:
        """Generate one response for the supplied ordered chat messages."""

    def generate_batch(
        self,
        batch_messages: Sequence[Sequence[ChatMessage]],
        *,
        max_concurrency: int = 1,
    ) -> list[GenerationResult]:
        """Generate responses for multiple message sequences with concurrency up to max_concurrency."""
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        return [self.generate(messages) for messages in batch_messages]
