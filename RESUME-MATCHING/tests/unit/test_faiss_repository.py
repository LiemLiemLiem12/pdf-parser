"""Unit tests verifying FaissCandidateRepository, pre-wired instance, and disk persistence."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from matching_engine.container import (  # noqa: E402
    DEFAULT_FAISS_INDEX_PATH,
    DEFAULT_VECTOR_DIMENSION,
    faiss_candidate_repository,
    get_candidate_repository,
)
from matching_engine.domain.entities.candidate import (  # noqa: E402
    CandidateRecord,
    CVProfile,
    MultiVector,
    SearchWeights,
)
from matching_engine.driven.repositories.faiss_repository import (  # noqa: E402
    FaissCandidateRepository,
)
from matching_engine.ports.outbound.candidate_repository import ICandidateRepository  # noqa: E402


# ---------------------------------------------------------------------------
# Lightweight stub of numpy & faiss for environments where C++ wheels are not
# yet installed; if real numpy + faiss are installed, tests run against BOTH!
# ---------------------------------------------------------------------------


class _ArrayStub(list):
    @property
    def shape(self) -> tuple[int, ...]:
        if self and isinstance(self[0], list):
            return (len(self), len(self[0]))
        return (len(self),)

    def astype(self, _dtype: object, copy: bool = True) -> "_ArrayStub":
        if not copy:
            return self
        if self and isinstance(self[0], list):
            return _ArrayStub([list(row) for row in self])
        return _ArrayStub(list(self))

    def __truediv__(self, scalar: float) -> "_ArrayStub":
        return _ArrayStub([float(x) / scalar for x in self])

    def __mul__(self, scalar: float) -> "_ArrayStub":
        return _ArrayStub([float(x) * scalar for x in self])

    def reshape(self, rows: int, cols: int) -> "_ArrayStub":
        flat = list(self)
        if cols == -1:
            cols = len(flat) // rows
        return _ArrayStub([flat[i * cols : (i + 1) * cols] for i in range(rows)])

    def tobytes(self) -> bytes:
        return bytes(self)


class _LinalgStub:
    @staticmethod
    def norm(arr: list[float]) -> float:
        return math.sqrt(sum(float(x) * float(x) for x in arr))


class _NumpyStub:
    float32 = float
    int64 = int
    uint8 = int
    linalg = _LinalgStub()

    @staticmethod
    def asarray(values: object, dtype: object = float) -> _ArrayStub:
        conv = int if dtype is int else float
        return _ArrayStub([conv(x) for x in values])  # type: ignore[attr-defined]

    @staticmethod
    def concatenate(parts: tuple[list[float], ...]) -> _ArrayStub:
        merged: list[float] = []
        for p in parts:
            merged.extend(float(x) for x in p)
        return _ArrayStub(merged)

    @staticmethod
    def vstack(rows: list[list[float]]) -> _ArrayStub:
        return _ArrayStub([list(r) for r in rows])

    @staticmethod
    def frombuffer(raw: bytes, dtype: object = int) -> bytes:
        _ = dtype
        return raw


class _IndexFlatIPStub:
    def __init__(self, d: int) -> None:
        self.d = d


class _IndexIDMap2Stub:
    def __init__(self, base: _IndexFlatIPStub) -> None:
        self.d = base.d
        self._vectors: dict[int, list[float]] = {}

    @property
    def ntotal(self) -> int:
        return len(self._vectors)

    def add_with_ids(self, matrix: list[list[float]], ids: list[int]) -> None:
        for row, idx in zip(matrix, ids, strict=True):
            self._vectors[int(idx)] = [float(v) for v in row]

    def remove_ids(self, ids: list[int]) -> int:
        removed = 0
        for idx in ids:
            if int(idx) in self._vectors:
                del self._vectors[int(idx)]
                removed += 1
        return removed

    def reconstruct(self, idx: int) -> list[float]:
        if idx not in self._vectors:
            raise KeyError(idx)
        return list(self._vectors[idx])

    def search(
        self, query_matrix: list[list[float]], k: int
    ) -> tuple[list[list[float]], list[list[int]]]:
        q = query_matrix[0]
        scored = [
            (sum(a * b for a, b in zip(q, vec, strict=True)), idx)
            for idx, vec in self._vectors.items()
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        top = scored[:k]
        return ([[s for s, _ in top]], [[i for _, i in top]])


class _FaissStub:
    IndexFlatIP = _IndexFlatIPStub
    IndexIDMap2 = _IndexIDMap2Stub

    @staticmethod
    def serialize_index(index: _IndexIDMap2Stub) -> _ArrayStub:
        payload = json.dumps({"d": index.d, "vectors": index._vectors}).encode("utf-8")
        return _ArrayStub(list(payload))

    @staticmethod
    def deserialize_index(buf: bytes) -> _IndexIDMap2Stub:
        data = json.loads(bytes(buf).decode("utf-8"))
        idx = _IndexIDMap2Stub(_IndexFlatIPStub(int(data["d"])))
        idx._vectors = {
            int(k): [float(x) for x in v] for k, v in data["vectors"].items()
        }
        return idx


class FaissCandidateRepositoryTests(unittest.TestCase):
    def _make_repo(self, index_path: Path, dim: int = 4) -> FaissCandidateRepository:
        return FaissCandidateRepository(
            index_path=index_path,
            dimension=dim,
            _faiss_module=_FaissStub,
            _np_module=_NumpyStub,
        )

    def test_prewired_singleton_implements_outbound_port(self) -> None:
        self.assertIsInstance(faiss_candidate_repository, ICandidateRepository)
        self.assertIs(get_candidate_repository(), faiss_candidate_repository)
        self.assertEqual(
            DEFAULT_FAISS_INDEX_PATH,
            PROJECT_ROOT / "data" / "storage" / "candidates.faiss",
        )
        self.assertEqual(DEFAULT_VECTOR_DIMENSION, 1024)

    def test_save_persist_reload_and_weighted_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            faiss_file = Path(tmp_dir) / "candidates.faiss"
            repo = self._make_repo(faiss_file, dim=4)

            backend_cv = CandidateRecord(
                profile=CVProfile(
                    cv_id="CV_001",
                    role_title="Senior Backend Developer",
                    skills=("Python", "PostgreSQL", "Docker"),
                    experience_years=4.0,
                    education_level="Bachelor",
                    experience_summary="4 years backend microservices",
                ),
                vectors=MultiVector.from_sequences(
                    skills=[1.0, 0.0, 0.0, 0.0],
                    experience=[1.0, 0.0, 0.0, 0.0],
                    role=[1.0, 0.0, 0.0, 0.0],
                ),
            )
            frontend_cv = CandidateRecord(
                profile=CVProfile(
                    cv_id="CV_002",
                    role_title="Frontend Developer",
                    skills=("React", "TypeScript"),
                    experience_years=2.0,
                    education_level="Bachelor",
                    experience_summary="2 years SPA development",
                ),
                vectors=MultiVector.from_sequences(
                    skills=[0.0, 1.0, 0.0, 0.0],
                    experience=[0.0, 1.0, 0.0, 0.0],
                    role=[0.0, 1.0, 0.0, 0.0],
                ),
            )

            saved = repo.save_batch([backend_cv, frontend_cv])
            self.assertEqual(saved, 2)
            self.assertTrue(faiss_file.exists())
            self.assertTrue(repo.meta_path.exists())
            self.assertEqual(repo.count(), 2)

            # Khởi tạo một instance mới đọc trực tiếp lại từ file .faiss trên ổ cứng
            reloaded_repo = self._make_repo(faiss_file, dim=4)
            self.assertEqual(reloaded_repo.count(), 2)

            jd_query = MultiVector.from_sequences(
                skills=[1.0, 0.0, 0.0, 0.0],
                experience=[1.0, 0.0, 0.0, 0.0],
                role=[1.0, 0.0, 0.0, 0.0],
            )
            matches = reloaded_repo.search_similar(
                jd_query,
                top_k=2,
                weights=SearchWeights(skills=0.45, experience=0.35, role=0.20),
            )
            self.assertEqual(len(matches), 2)
            self.assertEqual(matches[0].profile.cv_id, "CV_001")
            self.assertAlmostEqual(matches[0].coarse_score, 1.0, places=5)
            self.assertEqual(matches[1].profile.cv_id, "CV_002")
            self.assertAlmostEqual(matches[1].coarse_score, 0.0, places=5)

    def test_upsert_and_delete_keep_faiss_and_meta_consistent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            faiss_file = Path(tmp_dir) / "candidates.faiss"
            repo = self._make_repo(faiss_file, dim=3)

            original = CandidateRecord(
                profile=CVProfile(
                    cv_id="CV_999",
                    role_title="Junior Dev",
                    skills=("Python",),
                    experience_years=1.0,
                ),
                vectors=MultiVector.from_sequences([1, 0, 0], [1, 0, 0], [1, 0, 0]),
            )
            repo.save(original)
            self.assertEqual(repo.count(), 1)

            # Upsert cùng cv_id với dữ liệu mới -> không bị nhân đôi bản ghi
            updated = CandidateRecord(
                profile=CVProfile(
                    cv_id="CV_999",
                    role_title="Senior Python Engineer",
                    skills=("Python", "FastAPI"),
                    experience_years=5.0,
                ),
                vectors=MultiVector.from_sequences([0, 1, 0], [0, 1, 0], [0, 1, 0]),
            )
            repo.save(updated)
            self.assertEqual(repo.count(), 1)

            fetched = repo.get_by_id("CV_999")
            self.assertIsNotNone(fetched)
            assert fetched is not None
            self.assertEqual(fetched.profile.role_title, "Senior Python Engineer")
            self.assertEqual(fetched.vectors.skills, (0.0, 1.0, 0.0))

            self.assertTrue(repo.delete("CV_999"))
            self.assertFalse(repo.delete("CV_999"))
            self.assertEqual(repo.count(), 0)
            self.assertIsNone(repo.get_by_id("CV_999"))

    def test_with_real_faiss_wheel_when_installed(self) -> None:
        try:
            import faiss  # noqa: F401
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("faiss-cpu / numpy chưa được cài trong môi trường hiện tại")

        with tempfile.TemporaryDirectory() as tmp_dir:
            faiss_file = Path(tmp_dir) / "real_candidates.faiss"
            repo = FaissCandidateRepository(index_path=faiss_file, dimension=4)
            rec = CandidateRecord(
                profile=CVProfile(
                    cv_id="CV_REAL_1",
                    role_title="AI Engineer",
                    skills=("PyTorch", "FAISS"),
                    experience_years=3.0,
                ),
                vectors=MultiVector.from_sequences(
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                ),
            )
            repo.save(rec)
            reloaded = FaissCandidateRepository(index_path=faiss_file, dimension=4)
            hits = reloaded.search_similar(rec.vectors, top_k=1)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].profile.cv_id, "CV_REAL_1")
            self.assertAlmostEqual(hits[0].coarse_score, 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
