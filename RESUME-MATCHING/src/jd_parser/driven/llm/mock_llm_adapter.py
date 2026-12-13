"""Deterministic mock LLM adapter implementing ILLMGeneratorPort for jd_parser."""

import json
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum

from jd_parser.ports.outbound.llm_generator_port import (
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


_VALID_JD_PROFILE_V1 = {
    "role_title": "Senior Backend Engineer",
    "company_name": "Tech Corp",
    "location": "Ho Chi Minh City",
    "employment_type": "Full-time",
    "summary": "Build and scale backend microservices and data APIs.",
    "responsibilities": [
        "Design and maintain REST APIs using Python and FastAPI.",
        "Optimize PostgreSQL queries and manage Dockerized deployments.",
    ],
    "must_have_skills": ["Python", "FastAPI", "PostgreSQL", "Docker"],
    "nice_to_have_skills": ["Redis", "Kubernetes", "AWS"],
    "min_experience_years": 3.0,
    "education_level": "Bachelor",
    "benefits": ["Competitive salary", "Health insurance"],
    "matching_jd": {
        "role_title": "Senior Backend Engineer",
        "must_have_skills": ["Python", "FastAPI", "PostgreSQL", "Docker"],
        "nice_to_have_skills": ["Redis", "Kubernetes", "AWS"],
        "min_experience_years": 3.0,
        "education_level": "Bachelor",
        "experience_requirements": (
            "Design and operate scalable Python microservices and REST APIs with FastAPI, "
            "optimize relational queries in PostgreSQL, and containerize production services with Docker."
        ),
    },
}


class MockJDLLMAdapter(ILLMGeneratorPort):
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
                raw_text=json.dumps(_VALID_JD_PROFILE_V1, ensure_ascii=False),
                completion_status=CompletionStatus.COMPLETED,
            )
        if self.scenario is MockScenario.MALFORMED_JSON:
            return GenerationResult(
                raw_text='{"role_title":',
                completion_status=CompletionStatus.COMPLETED,
            )
        if self.scenario is MockScenario.INCORRECT_SCHEMA:
            return GenerationResult(
                raw_text='{"role_title": "Backend Engineer"}',
                completion_status=CompletionStatus.COMPLETED,
            )
        if self.scenario is MockScenario.TRUNCATED:
            return GenerationResult(
                raw_text='{"role_title":',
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
