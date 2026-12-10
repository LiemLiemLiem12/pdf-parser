"""Deterministic mock LLM adapter implementing ILLMGeneratorPort."""

import json
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum

from pdf_parser.ports.outbound.llm_generator_port import (
    ChatMessage,
    CompletionStatus,
    GenerationResult,
    ILLMGeneratorPort,
)


class MockScenario(StrEnum):
    VALID = "valid"
    MALFORMED_JSON = "malformed_json"
    INCORRECT_SCHEMA = "incorrect_schema"
    TRUNCATED = "truncated"
    FAILURE = "failure"


_VALID_PROFILE_V2 = {
    "personal_info": {
        "full_name": "Nguyen Van A",
        "email": None,
        "phone": None,
        "location": None,
    },
    "summary": "Backend engineer experienced in Python and distributed systems.",
    "work_experience": [
        {
            "company": "Tech Corp",
            "job_title": "Backend Developer",
            "start_date": "2022-01",
            "end_date": "2025-01",
            "description": ["Developed REST APIs with Python and PostgreSQL."],
        }
    ],
    "education": [
        {
            "institution": "University of Technology",
            "degree": "Bachelor of Engineering",
            "major": "Computer Science",
            "graduation_year": "2021",
        }
    ],
    "skills": ["Python", "PostgreSQL", "Docker"],
    "certifications": [],
    "languages": ["English", "Vietnamese"],
    "matching_profile": {
        "role_title": "Backend Developer",
        "skills": ["Python", "PostgreSQL", "Docker"],
        "experience_years": 3.0,
        "education_level": "Bachelor",
        "experience_summary": (
            "3.0 years of experience as a Backend Developer building REST APIs "
            "with Python, PostgreSQL, and Docker."
        ),
    },
}


class MockLLMAdapter(ILLMGeneratorPort):
    """Stable test double for CPU-only development and automated tests."""

    def __init__(self, scenario: MockScenario = MockScenario.VALID) -> None:
        self.scenario = scenario
        self.call_count = 0
        self.last_messages: tuple[ChatMessage, ...] = ()
        self._lock = threading.Lock()

    def generate(self, messages: Sequence[ChatMessage]) -> GenerationResult:
        with self._lock:
            self.call_count += 1
            self.last_messages = tuple(messages)

        if self.scenario is MockScenario.VALID:
            return GenerationResult(
                raw_text=json.dumps(_VALID_PROFILE_V2, ensure_ascii=False),
                completion_status=CompletionStatus.COMPLETED,
            )
        if self.scenario is MockScenario.MALFORMED_JSON:
            return GenerationResult(
                raw_text='{"personal_info":',
                completion_status=CompletionStatus.COMPLETED,
            )
        if self.scenario is MockScenario.INCORRECT_SCHEMA:
            return GenerationResult(
                raw_text='{"personal_info": {}}',
                completion_status=CompletionStatus.COMPLETED,
            )
        if self.scenario is MockScenario.TRUNCATED:
            return GenerationResult(
                raw_text='{"personal_info":',
                completion_status=CompletionStatus.TRUNCATED,
                error_code="MAX_NEW_TOKENS",
                error_message="Generation reached its output token limit",
            )
        return GenerationResult(
            raw_text="",
            completion_status=CompletionStatus.FAILED,
            error_code="MOCK_GENERATION_FAILURE",
            error_message="Deterministic mock generation failure",
        )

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

        workers = min(max_concurrency, len(batch_messages))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            return list(executor.map(self.generate, batch_messages))
