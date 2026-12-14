"""Deterministic construction of trusted instructions and untrusted JD data."""

import json
from collections.abc import Sequence

from pydantic import BaseModel

from jd_parser.domain.entities.jd_profile import JDProfile
from jd_parser.ports.outbound.llm_generator_port import ChatMessage, MessageRole

DEFAULT_PROMPT_VERSION = "v1"

_COMPACT_JD_PROFILE_SCHEMA = json.dumps(
    {
        "role_title": "string",
        "company_name": "string|null",
        "location": "string|null",
        "employment_type": "string|null",
        "summary": "string|null",
        "responsibilities": ["string"],
        "must_have_skills": ["string"],
        "nice_to_have_skills": ["string"],
        "min_experience_years": 0.0,
        "education_level": "High School|Associate|Bachelor|Master|PhD|null",
        "benefits": ["string"],
        "matching_jd": {
            "role_title": "string",
            "must_have_skills": ["string"],
            "nice_to_have_skills": ["string"],
            "min_experience_years": 0.0,
            "education_level": "High School|Associate|Bachelor|Master|PhD|null",
            "experience_requirements": "string",
        },
    },
    ensure_ascii=False,
    separators=(",", ":"),
)


class PromptBuilder:
    """Build system/user chat messages and bounded correction turns for JD extraction."""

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
        schema: type[BaseModel] = JDProfile,
    ) -> tuple[ChatMessage, ...]:
        schema_json = (
            _COMPACT_JD_PROFILE_SCHEMA
            if schema is JDProfile
            else json.dumps(
                schema.model_json_schema(),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        system_content = f"{self._instructions}\n\nJSON Schema:\n{schema_json}"
        user_content = f"JD_TEXT_BEGIN\n{text}\nJD_TEXT_END"
        return (
            ChatMessage(role=MessageRole.SYSTEM, content=system_content),
            ChatMessage(role=MessageRole.USER, content=user_content),
        )

    def build_correction(
        self,
        messages: Sequence[ChatMessage],
        raw_output: str,
        error_code: str,
        *,
        non_english_fields: Sequence[str] = (),
        validation_errors: Sequence[str] = (),
    ) -> tuple[ChatMessage, ...]:
        """Add one bounded correction turn while preserving the original prompt."""

        if error_code == "NON_ENGLISH_OUTPUT" and non_english_fields:
            fields_list = ", ".join(non_english_fields)
            correction = (
                "The previous JSON output still contains non-English text in these fields: "
                f"{fields_list}. "
                "Translate all of those fields into clear, standard English while keeping "
                "proper nouns (company name, location) intact. "
                "Return a single valid JSON object matching the schema without commentary."
            )
        elif error_code == "INVALID_JD_SCHEMA" and validation_errors:
            details = "\n".join(f"- {item}" for item in validation_errors)
            correction = (
                "The previous JSON output failed schema validation with these errors:\n"
                f"{details}\n"
                "Fix these exact fields (remove any extra keys not in the schema) and return "
                "one valid JSON object in English matching the schema. Do not add commentary."
            )
        else:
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
