"""Deterministic construction of trusted instructions and untrusted CV data."""

import json
from collections.abc import Sequence

from pydantic import BaseModel

from pdf_parser.domain.entities.resume_profile import ResumeProfile
from pdf_parser.ports.outbound.llm_generator_port import ChatMessage, MessageRole

DEFAULT_PROMPT_VERSION = "v3"

_COMPACT_RESUME_PROFILE_SCHEMA = json.dumps(
    {
        "personal_info": {
            "full_name": "string|null",
            "email": "string|null",
            "phone": "string|null",
            "location": "string|null",
        },
        "summary": "string|null",
        "work_experience": [
            {
                "company": "string|null",
                "job_title": "string|null",
                "start_date": "string|null",
                "end_date": "string|null",
                "description": ["string"],
            }
        ],
        "education": [
            {
                "institution": "string|null",
                "degree": "string|null",
                "major": "string|null",
                "graduation_year": "string|null",
            }
        ],
        "skills": ["string"],
        "certifications": ["string"],
        "languages": ["string"],
        "matching_profile": {
            "role_title": "string",
            "skills": ["string"],
            "experience_years": 0.0,
            "education_level": "High School|Associate|Bachelor|Master|PhD|null",
            "experience_summary": "string",
        },
    },
    ensure_ascii=False,
    separators=(",", ":"),
)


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
        schema_json = (
            _COMPACT_RESUME_PROFILE_SCHEMA
            if schema is ResumeProfile
            else json.dumps(
                schema.model_json_schema(),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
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
        *,
        non_english_fields: Sequence[str] = (),
    ) -> tuple[ChatMessage, ...]:
        """Add one bounded correction turn while preserving the original prompt."""

        if error_code == "NON_ENGLISH_OUTPUT" and non_english_fields:
            fields_list = ", ".join(non_english_fields)
            correction = (
                "The previous JSON output still contains non-English text in these fields: "
                f"{fields_list}. "
                "Translate all of those fields into clear, standard English while keeping "
                "proper nouns (candidate name, location, company names) intact. "
                "Return a single valid JSON object matching the schema without commentary."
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
