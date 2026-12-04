"""Driven ML Adapter implementing IRerankerPort with CrossEncoder (BAAI/bge-reranker-v2-m3)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from threading import RLock
from typing import Any

from matching_engine.domain.entities.candidate import CVProfile
from matching_engine.domain.entities.job_description import JobDescription
from matching_engine.driven.ml.text_builders import format_rerank_pair
from matching_engine.ports.outbound.reranker_port import IRerankerPort

DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class BgeRerankerAdapter(IRerankerPort):
    """Cross-Encoder runtime wrapper using `sentence-transformers` (lazy-loaded)."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        device: str | None = None,
        batch_size: int = 16,
        *,
        _model_instance: Any = None,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._batch_size = batch_size
        self._model: Any = _model_instance
        self._lock = RLock()

    @property
    def model_name(self) -> str:
        return self._model_name

    def rerank(
        self,
        jd: JobDescription,
        candidates: Sequence[CVProfile],
    ) -> list[float]:
        if not candidates:
            return []

        pairs = [format_rerank_pair(jd, cv) for cv in candidates]
        model = self._ensure_model()
        raw_scores = model.predict(
            pairs,
            batch_size=self._batch_size,
            show_progress_bar=False,
        )
        values = (
            raw_scores.tolist()
            if hasattr(raw_scores, "tolist")
            else [float(s) for s in raw_scores]
        )
        return [_sigmoid(float(score)) for score in values]

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import CrossEncoder  # type: ignore[import-untyped]
                except ImportError as exc:
                    raise RuntimeError(
                        "Thư viện 'sentence-transformers' chưa được cài đặt để chạy Cross-Encoder "
                        f"'{self._model_name}'. Chạy lệnh: pip install sentence-transformers"
                    ) from exc
                self._model = CrossEncoder(self._model_name, device=self._device)
        return self._model
