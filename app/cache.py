"""Artifact and slide-analysis caching (no handwriting glyph caching)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional


CACHE_ROOT = Path(__file__).resolve().parent.parent / "jobs" / "_cache"


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_cached_slide_analysis(image_path: str, model_name: str) -> Optional[Dict[str, Any]]:
    """Return cached slide_analysis dict if present for (image_hash, model_name)."""
    key = hashlib.sha256(f"{file_sha256(image_path)}:{model_name}".encode("utf-8")).hexdigest()[:24]
    cache_file = CACHE_ROOT / f"slide_{key}.json"
    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def save_cached_slide_analysis(image_path: str, model_name: str, data: Dict[str, Any]) -> None:
    """Persist slide_analysis dict for reuse across jobs/retries."""
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{file_sha256(image_path)}:{model_name}".encode("utf-8")).hexdigest()[:24]
    cache_file = CACHE_ROOT / f"slide_{key}.json"
    cache_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
