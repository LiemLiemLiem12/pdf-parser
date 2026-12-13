"""Deterministic cv_id resolution and SHA-256 helpers for Upsert semantics."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")


def compute_sha256(data: bytes) -> str:
    """Return hex SHA-256 digest of uploaded file bytes."""
    return hashlib.sha256(data).hexdigest()


def resolve_upsert_cv_id(
    *,
    explicit_cv_id: str | None,
    filename: str | None,
    file_bytes: bytes,
) -> str:
    """Resolve a stable `cv_id` for Upsert.

    - If `explicit_cv_id` is provided, use it (after stripping).
    - Else derive from filename stem (`CV_{safe_stem}`) WITHOUT content hash so
      re-uploading an edited CV with the same filename overwrites the prior entry.
    - Fallback to `CV_{sha256[:12]}` only when no filename is available.
    """
    if explicit_cv_id is not None and explicit_cv_id.strip():
        return explicit_cv_id.strip()

    if filename:
        stem = Path(filename).stem
        safe_stem = _SAFE_STEM_RE.sub("_", stem).strip("._-")
        if safe_stem:
            candidate = f"CV_{safe_stem}"
            return candidate[:128]

    return f"CV_{compute_sha256(file_bytes)[:12]}"
