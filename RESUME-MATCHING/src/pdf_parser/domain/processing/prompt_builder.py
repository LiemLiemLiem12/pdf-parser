"""Deterministic construction of trusted instructions and untrusted CV data."""

import json
from collections.abc import Sequence

from pydantic import BaseModel

from pdf_parser.domain.entities.resume_profile import ResumeProfile
from pdf_parser.ports.outbound.llm_generator_port import ChatMessage, MessageRole

DEFAULT_PROMPT_VERSION = "v2"


class PromptBuilder:
    """Build system/user chat messages and bounded correction turns."""

    def __init__(self, instructions: str, *, version: str = DEFAULT_PROMPT_VERSION) -> None:
        cleaned = instructions.strip()
        if not cleaned:
            raise ValueError("Prompt instructions must not be empty")
        self._instructions = cleaned
        self._version = version

    @property
    def version(self) -> str:
        return self._version

    def build(
        self,
        text: str,
        schema: type[BaseModel] = ResumeProfile,
    ) -> tuple[ChatMessage, ...]:
        schema_json = json.dumps(
            schema.model_json_schema(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        system_content = f"{self._instructions}\n\nJSON Schema:\n{schema_json}"
        user_content = f"RESUME_TEXT_BEGIN\n{text}\nRESUME_TEXT_END"
        return (
            ChatMessage(role=MessageRole.SYSTEM, content=system_content),
            ChatMessage(role=MessageRole.USER, content=user_content),
        )

    def build_correction(
        self,
        messages: Sequence[ChatMessage],
        raw_output: str,
        error_code: str,
    ) -> tuple[ChatMessage, ...]:
        """Add one bounded correction turn while preserving the original prompt."""

        correction = (
            f"The previous output was rejected with {error_code}. "
            "Return a corrected single JSON object only in English matching the schema. "
            "Do not add commentary."
        )
        return (
            *messages,
            ChatMessage(role=MessageRole.ASSISTANT, content=raw_output),
            ChatMessage(role=MessageRole.USER, content=correction),
        )
