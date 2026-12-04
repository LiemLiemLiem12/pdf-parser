"""Lightweight deterministic feature-hashing encoder (Pure Python, zero GPU/weights needed)."""

import hashlib
import math
import re
from collections.abc import Sequence

from matching_engine.domain.entities.candidate import CVProfile, MultiVector
from matching_engine.domain.entities.job_description import JobDescription
from matching_engine.driven.ml.text_builders import format_cv_triplet, format_jd_triplet
from matching_engine.ports.outbound.encoder_port import ITextEncoderPort

_TOKEN_RE = re.compile(r"[\w+#.-]+", flags=re.UNICODE)


class HashingEncoderAdapter(ITextEncoderPort):
    """Pure-Python n-gram feature hashing encoder producing L2-normalized vectors.

    Useful for fast local CLI smoke runs, CI pipelines, and unit/integration testing
    before downloading the multi-GB `BAAI/bge-m3` Transformer weights.
    """

    def __init__(self, dimension: int = 1024) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive.")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode_cv(self, cv: CVProfile) -> MultiVector:
        s_txt, e_txt, r_txt = format_cv_triplet(cv)
        return MultiVector(
            skills=self._hash_text(s_txt),
            experience=self._hash_text(e_txt),
            role=self._hash_text(r_txt),
        )

    def encode_cv_batch(self, cvs: Sequence[CVProfile]) -> list[MultiVector]:
        return [self.encode_cv(cv) for cv in cvs]

    def encode_jd(self, jd: JobDescription) -> MultiVector:
        s_txt, e_txt, r_txt = format_jd_triplet(jd)
        return MultiVector(
            skills=self._hash_text(s_txt),
            experience=self._hash_text(e_txt),
            role=self._hash_text(r_txt),
        )

    def _hash_text(self, text: str) -> tuple[float, ...]:
        vec = [0.0] * self._dimension
        tokens = [tok.casefold() for tok in _TOKEN_RE.findall(text) if tok]
        if not tokens:
            vec[0] = 1.0
            return tuple(vec)

        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 1.0))
            if len(tok) >= 4:
                for i in range(len(tok) - 3):
                    features.append((f"c4:{tok[i:i+4]}", 0.35))
        for i in range(len(tokens) - 1):
            features.append((f"bi:{tokens[i]}_{tokens[i+1]}", 0.75))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw = int.from_bytes(digest, "little")
            bucket = raw % self._dimension
            sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
            vec[bucket] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 1e-12:
            vec = [v / norm for v in vec]
        return tuple(vec)
