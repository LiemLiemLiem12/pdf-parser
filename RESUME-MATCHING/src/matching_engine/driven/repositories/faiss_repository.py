"""FAISS disk-backed implementation of ICandidateRepository (.faiss + .meta.json)."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from threading import RLock
from typing import Any

from matching_engine.domain.entities.candidate import (
    CandidateRecord,
    CVProfile,
    MultiVector,
    RetrievedCandidate,
    SearchWeights,
)
from matching_engine.ports.outbound.candidate_repository import ICandidateRepository

# Thư mục gốc của module RESUME-MATCHING: .../RESUME-MATCHING/
PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_FAISS_INDEX_PATH = PROJECT_ROOT / "data" / "storage" / "candidates.faiss"
DEFAULT_VECTOR_DIMENSION = 1024  # Số chiều mặc định của BAAI/bge-m3
_SUBVECTOR_COUNT = 3  # (skills, experience, role)


def _load_faiss_and_numpy(faiss_module: Any = None, np_module: Any = None) -> tuple[Any, Any]:
    """Import faiss & numpy lazily so Domain/Port imports remain zero-overhead."""
    if faiss_module is not None and np_module is not None:
        return faiss_module, np_module
    try:
        import faiss  # type: ignore[import-untyped]
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Cần cài đặt 'faiss-cpu' và 'numpy' để sử dụng FaissCandidateRepository. "
            "Chạy lệnh: pip install faiss-cpu numpy"
        ) from exc
    return faiss, np


class FaissCandidateRepository(ICandidateRepository):
    """Driven Adapter lưu trực tiếp Multi-Vector xuống file `.faiss` trên ổ cứng.

    Cơ chế biểu diễn Multi-Vector trong 1 file `.faiss` duy nhất:
    - Mỗi vector thành phần (skills, experience, role) có chiều `D` (mặc định 1024) được
      chuẩn hóa L2 độc lập thành vector đơn vị rồi nối tiếp thành 1 vector `3*D` (3072 chiều):
          V_cv = [norm(v_skills) || norm(v_exp) || norm(v_role)]
    - Khi truy vấn JD với trọng số (w1, w2, w3), vector truy vấn được tạo thành:
          Q_jd = [w1 * norm(u_skills) || w2 * norm(u_exp) || w3 * norm(u_role)]
    - Tích vô hướng (IndexFlatIP) giữa Q_jd và V_cv bằng chính xác tổng Cosine có trọng số:
          <Q_jd, V_cv> = w1*cos(skills) + w2*cos(exp) + w3*cos(role)
      nhờ đó thay đổi (w1, w2, w3) lúc truy vấn không cần index lại kho CV.
    - Thông tin cấu trúc của CV (`CVProfile` và ánh xạ `cv_id <-> int_id`) được lưu tự động
      ở file JSON đi kèm cạnh file `.faiss` (ví dụ `candidates.meta.json`).
    """

    def __init__(
        self,
        index_path: str | Path = DEFAULT_FAISS_INDEX_PATH,
        meta_path: str | Path | None = None,
        dimension: int = DEFAULT_VECTOR_DIMENSION,
        *,
        _faiss_module: Any = None,
        _np_module: Any = None,
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be a positive integer.")

        self._index_path = Path(index_path)
        self._meta_path = (
            Path(meta_path)
            if meta_path is not None
            else self._index_path.with_suffix(".meta.json")
        )
        self._dimension = dimension
        self._flat_dimension = dimension * _SUBVECTOR_COUNT

        self._injected_faiss = _faiss_module
        self._injected_np = _np_module
        self._faiss: Any = None
        self._np: Any = None
        self._index: Any = None

        self._next_int_id: int = 1
        self._cv_id_to_int_id: dict[str, int] = {}
        self._int_id_to_profile: dict[int, CVProfile] = {}
        self._lock = RLock()

    @property
    def index_path(self) -> Path:
        return self._index_path

    @property
    def meta_path(self) -> Path:
        return self._meta_path

    @property
    def dimension(self) -> int:
        return self._dimension

    # ------------------------------------------------------------------
    # ICandidateRepository contract implementation
    # ------------------------------------------------------------------

    def save(self, record: CandidateRecord) -> None:
        self.save_batch((record,))

    def save_batch(self, records: Sequence[CandidateRecord]) -> int:
        if not records:
            return 0

        for rec in records:
            self._validate_dimension(rec.vectors)

        with self._lock:
            self._ensure_loaded()
            np = self._np

            # Khử trùng lặp ngay trong cùng 1 batch (bản ghi sau cùng của cùng cv_id được giữ)
            deduped_by_cv_id: dict[str, CandidateRecord] = {}
            for rec in records:
                deduped_by_cv_id[rec.profile.cv_id] = rec
            unique_records = list(deduped_by_cv_id.values())

            existing_ids_to_remove: list[int] = []
            assigned_ids: list[int] = []
            packed_vectors: list[Any] = []

            for rec in unique_records:
                cv_id = rec.profile.cv_id
                if cv_id in self._cv_id_to_int_id:
                    int_id = self._cv_id_to_int_id[cv_id]
                    existing_ids_to_remove.append(int_id)
                else:
                    int_id = self._next_int_id
                    self._next_int_id += 1
                    self._cv_id_to_int_id[cv_id] = int_id

                self._int_id_to_profile[int_id] = rec.profile
                assigned_ids.append(int_id)
                packed_vectors.append(self._pack_document_vectors(rec.vectors))

            if existing_ids_to_remove:
                remove_arr = np.asarray(existing_ids_to_remove, dtype=np.int64)
                self._index.remove_ids(remove_arr)

            matrix = np.vstack(packed_vectors).astype(np.float32, copy=False)
            id_array = np.asarray(assigned_ids, dtype=np.int64)
            self._index.add_with_ids(matrix, id_array)

            self._persist_to_disk()
            return len(unique_records)

    def search_similar(
        self,
        query_vectors: MultiVector,
        top_k: int = 50,
        weights: SearchWeights = SearchWeights(),
    ) -> list[RetrievedCandidate]:
        if top_k <= 0:
            return []
        self._validate_dimension(query_vectors)

        with self._lock:
            self._ensure_loaded()
            total = int(self._index.ntotal)
            if total == 0:
                return []

            k = min(top_k, total)
            query_vec = self._pack_query_vectors(query_vectors, weights).reshape(1, -1)
            scores, ids = self._index.search(query_vec, k)

            results: list[RetrievedCandidate] = []
            for raw_score, raw_id in zip(scores[0], ids[0], strict=False):
                int_id = int(raw_id)
                if int_id < 0:
                    continue
                profile = self._int_id_to_profile.get(int_id)
                if profile is None:
                    continue
                reconstructed = self._reconstruct_multi_vector(int_id)
                results.append(
                    RetrievedCandidate(
                        profile=profile,
                        vectors=reconstructed,
                        coarse_score=float(raw_score),
                    )
                )
            return results

    def get_by_id(self, cv_id: str) -> CandidateRecord | None:
        with self._lock:
            self._ensure_loaded()
            int_id = self._cv_id_to_int_id.get(cv_id)
            if int_id is None:
                return None
            profile = self._int_id_to_profile.get(int_id)
            if profile is None:
                return None
            vectors = self._reconstruct_multi_vector(int_id)
            return CandidateRecord(profile=profile, vectors=vectors)

    def delete(self, cv_id: str) -> bool:
        with self._lock:
            self._ensure_loaded()
            int_id = self._cv_id_to_int_id.pop(cv_id, None)
            if int_id is None:
                return False

            self._int_id_to_profile.pop(int_id, None)
            remove_arr = self._np.asarray([int_id], dtype=self._np.int64)
            self._index.remove_ids(remove_arr)
            self._persist_to_disk()
            return True

    def count(self) -> int:
        with self._lock:
            self._ensure_loaded()
            return int(self._index.ntotal)

    # ------------------------------------------------------------------
    # Internal helpers (FAISS initialization, vector packing, atomic I/O)
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        if self._index is not None:
            return

        self._faiss, self._np = _load_faiss_and_numpy(
            self._injected_faiss, self._injected_np
        )
        faiss = self._faiss
        np = self._np

        if self._index_path.exists() and self._meta_path.exists():
            raw_bytes = self._index_path.read_bytes()
            buf = np.frombuffer(raw_bytes, dtype=np.uint8)
            loaded_index = faiss.deserialize_index(buf)
            if int(loaded_index.d) != self._flat_dimension:
                raise ValueError(
                    f"Kích thước vector trong file '{self._index_path}' ({loaded_index.d}) "
                    f"không khớp với cấu hình hiện tại ({self._flat_dimension} = 3 x {self._dimension})."
                )

            meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
            self._next_int_id = int(meta.get("next_int_id", 1))
            self._cv_id_to_int_id = {
                str(cv_id): int(int_id)
                for cv_id, int_id in meta.get("cv_id_to_int_id", {}).items()
            }
            self._int_id_to_profile = {
                int(int_id_str): CVProfile.from_dict(profile_dict)
                for int_id_str, profile_dict in meta.get("profiles", {}).items()
            }
            self._index = loaded_index
        elif self._index_path.exists() ^ self._meta_path.exists():
            raise RuntimeError(
                f"Trạng thái lưu trữ không đồng nhất: cần tồn tại đồng thời cả "
                f"'{self._index_path}' và '{self._meta_path}'."
            )
        else:
            base_index = faiss.IndexFlatIP(self._flat_dimension)
            self._index = faiss.IndexIDMap2(base_index)

    def _persist_to_disk(self) -> None:
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        self._meta_path.parent.mkdir(parents=True, exist_ok=True)

        # Ghi theo cơ chế atomic (file tạm -> os.replace) để tránh hỏng file .faiss khi ngắt đột ngột
        tmp_index_path = self._index_path.with_name(f"{self._index_path.name}.tmp")
        tmp_meta_path = self._meta_path.with_name(f"{self._meta_path.name}.tmp")

        serialized_bytes = self._faiss.serialize_index(self._index).tobytes()
        tmp_index_path.write_bytes(serialized_bytes)

        meta_payload = {
            "dimension": self._dimension,
            "next_int_id": self._next_int_id,
            "cv_id_to_int_id": self._cv_id_to_int_id,
            "profiles": {
                str(int_id): profile.to_dict()
                for int_id, profile in self._int_id_to_profile.items()
            },
        }
        tmp_meta_path.write_text(
            json.dumps(meta_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        os.replace(tmp_index_path, self._index_path)
        os.replace(tmp_meta_path, self._meta_path)

    def _validate_dimension(self, vectors: MultiVector) -> None:
        if vectors.dimension != self._dimension:
            raise ValueError(
                f"Chiều vector không khớp: mong đợi {self._dimension}, "
                f"nhận được {vectors.dimension}."
            )

    def _normalize_subvector(self, values: Sequence[float]) -> Any:
        np = self._np
        arr = np.asarray(values, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 1e-12:
            arr = arr / norm
        return arr

    def _pack_document_vectors(self, vectors: MultiVector) -> Any:
        np = self._np
        v_skills = self._normalize_subvector(vectors.skills)
        v_exp = self._normalize_subvector(vectors.experience)
        v_role = self._normalize_subvector(vectors.role)
        return np.concatenate((v_skills, v_exp, v_role)).astype(np.float32, copy=False)

    def _pack_query_vectors(self, vectors: MultiVector, weights: SearchWeights) -> Any:
        np = self._np
        q_skills = self._normalize_subvector(vectors.skills) * float(weights.skills)
        q_exp = self._normalize_subvector(vectors.experience) * float(weights.experience)
        q_role = self._normalize_subvector(vectors.role) * float(weights.role)
        return np.concatenate((q_skills, q_exp, q_role)).astype(np.float32, copy=False)

    def _reconstruct_multi_vector(self, int_id: int) -> MultiVector:
        flat_vec = self._index.reconstruct(int(int_id))
        d = self._dimension
        return MultiVector(
            skills=tuple(float(x) for x in flat_vec[0:d]),
            experience=tuple(float(x) for x in flat_vec[d : 2 * d]),
            role=tuple(float(x) for x in flat_vec[2 * d : 3 * d]),
        )


def create_faiss_repository(
    index_path: str | Path = DEFAULT_FAISS_INDEX_PATH,
    dimension: int = DEFAULT_VECTOR_DIMENSION,
) -> FaissCandidateRepository:
    """Factory khởi tạo FaissCandidateRepository trỏ tới đường dẫn file `.faiss` chỉ định."""
    return FaissCandidateRepository(index_path=index_path, dimension=dimension)


# Instance tạo sẵn cho giai đoạn đầu: lưu trực tiếp vào `data/storage/candidates.faiss`
faiss_candidate_repository: ICandidateRepository = create_faiss_repository()
