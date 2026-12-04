"""Outbound Port for multi-field semantic text encoding (Bi-Encoder)."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from matching_engine.domain.entities.candidate import CVProfile, MultiVector
from matching_engine.domain.entities.job_description import JobDescription


class ITextEncoderPort(ABC):
    """Contract abstracting embedding model runtime (e.g., BAAI/bge-m3, ONNX, API)."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Vector dimensionality of each individual field embedding."""

    @abstractmethod
    def encode_cv(self, cv: CVProfile) -> MultiVector:
        """Encode a single normalized CVProfile into (skills, experience, role) vectors."""

    @abstractmethod
    def encode_cv_batch(self, cvs: Sequence[CVProfile]) -> list[MultiVector]:
        """Batch-encode multiple CVProfiles into MultiVectors."""

    @abstractmethod
    def encode_jd(self, jd: JobDescription) -> MultiVector:
        """Encode a normalized JobDescription into (skills, experience, role) vectors."""
