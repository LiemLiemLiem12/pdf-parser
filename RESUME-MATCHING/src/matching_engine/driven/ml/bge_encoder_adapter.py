"""Driven ML Adapter implementing ITextEncoderPort with SentenceTransformers (BAAI/bge-m3)."""

from __future__ import annotations

from collections.abc import Sequence
from threading import RLock
from typing import Any

from matching_engine.domain.entities.candidate import CVProfile, MultiVector
from matching_engine.domain.entities.job_description import JobDescription
from matching_engine.driven.ml.text_builders import format_cv_triplet, format_jd_triplet
from matching_engine.ports.outbound.encoder_port import ITextEncoderPort

DEFAULT_ENCODER_MODEL = "BAAI/bge-m3"
DEFAULT_BGE_DIMENSION = 1024


class BgeM3EncoderAdapter(ITextEncoderPort):
    """Bi-Encoder runtime wrapper using `sentence-transformers` (lazy-loaded)."""

    def __init__(
        self,
        model_name: str = DEFAULT_ENCODER_MODEL,
        dimension: int = DEFAULT_BGE_DIMENSION,
        device: str | None = None,
        batch_size: int = 32,
        *,
        _model_instance: Any = None,
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive.")
        self._model_name = model_name
        self._dimension = dimension
        self._device = device
        self._batch_size = batch_size
        self._model: Any = _model_instance
        self._lock = RLock()

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    def encode_cv(self, cv: CVProfile) -> MultiVector:
        return self.encode_cv_batch((cv,))[0]

    def encode_cv_batch(self, cvs: Sequence[CVProfile]) -> list[MultiVector]:
        if not cvs:
            return []

        flat_texts: list[str] = []
        for cv in cvs:
            s_txt, e_txt, r_txt = format_cv_triplet(cv)
            flat_texts.extend((s_txt, e_txt, r_txt))

        embeddings = self._encode_texts(flat_texts)
        results: list[MultiVector] = []
        for idx in range(len(cvs)):
            base = idx * 3
            results.append(
                MultiVector.from_sequences(
                    skills=embeddings[base],
                    experience=embeddings[base + 1],
                    role=embeddings[base + 2],
                )
            )
        return results

    def encode_jd(self, jd: JobDescription) -> MultiVector:
        s_txt, e_txt, r_txt = format_jd_triplet(jd)
        embeddings = self._encode_texts([s_txt, e_txt, r_txt])
        return MultiVector.from_sequences(
            skills=embeddings[0],
            experience=embeddings[1],
            role=embeddings[2],
        )

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import SentenceTransformer  # type: ignore[import-untyped]
                except ImportError as exc:
                    raise RuntimeError(
                        "Thư viện 'sentence-transformers' chưa được cài đặt để chạy mô hình "
                        f"'{self._model_name}'. Chạy lệnh: pip install sentence-transformers "
                        "(hoặc dùng `--encoder hashing` khi chạy thử nghiệm nhẹ offline)."
                    ) from exc
                self._model = SentenceTransformer(self._model_name, device=self._device)
        return self._model

    def _encode_texts(self, texts: list[str]) -> list[list[float]]:
        model = self._ensure_model()
        matrix = model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        rows = matrix.tolist() if hasattr(matrix, "tolist") else [list(r) for r in matrix]
        if rows and len(rows[0]) != self._dimension:
            raise ValueError(
                f"Model '{self._model_name}' sinh vector {len(rows[0])} chiều, "
                f"nhưng cấu hình yêu cầu {self._dimension} chiều."
            )
        return rows
