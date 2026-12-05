"""Stage 1: One-time multimodal slide analysis using Gemini."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

from app.cache import get_cached_slide_analysis, save_cached_slide_analysis


class SlideRegion(BaseModel):
    id: str = Field(description="Short identifier, e.g. 'question', 'option_a', 'diagram', 'solution_area'")
    type: str = Field(description="One of: text, equation, option, diagram, empty_space, logo")
    text: str = Field(default="", description="Text or math content inside this region, if any")
    bbox: List[int] = Field(description="Normalized [x1, y1, x2, y2] in [0, 1000]")


class SlideAnalysis(BaseModel):
    question: str = Field(description="Full question statement extracted from the slide")
    expressions: List[str] = Field(default_factory=list, description="Key mathematical expressions on the slide")
    regions: List[SlideRegion] = Field(default_factory=list, description="Detected regions and empty writing areas")


ANALYZER_PROMPT = """Analyze this educational question slide once so downstream planning does not need the image.
All bbox coordinates MUST be normalized integers [x1, y1, x2, y2] in [0, 1000] ((0,0)=top-left, (1000,1000)=bottom-right).
Extract:
1. Full question text.
2. Key mathematical expressions on the slide.
3. Regions with accurate bboxes:
   - Printed question / given values (type: "text" or "equation")
   - Each multiple-choice option individually if present (id: "option_a", "option_b", etc., type: "option")
   - Any diagrams/figures (type: "diagram")
   - Any logos/watermarks to avoid (type: "logo")
   - Available blank writing space(s) for step-by-step solution (id: "solution_area", type: "empty_space")
Return ONLY valid JSON matching the schema."""


def get_configured_model(override: Optional[str] = None) -> str:
    load_dotenv()
    if override and override.strip():
        return override.strip()
    return os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash"


def generate_with_fallback(
    client: genai.Client,
    primary_model: str,
    contents: Any,
    config: types.GenerateContentConfig,
) -> Tuple[Any, str]:
    """Call Gemini with bounded timeout and automatic fallback on 503/429/transient errors."""
    fallbacks = [primary_model, "gemini-3-flash-preview", "gemini-3.5-flash", "gemini-flash-latest"]
    seen = set()
    candidates = [m for m in fallbacks if not (m in seen or seen.add(m))]

    last_err: Optional[Exception] = None
    for idx, model in enumerate(candidates):
        try:
            resp = client.models.generate_content(model=model, contents=contents, config=config)
            return resp, model
        except Exception as exc:
            last_err = exc
            msg = str(exc)
            is_transient = any(
                code in msg
                for code in ("503", "504", "500", "UNAVAILABLE", "DEADLINE_EXCEEDED", "INTERNAL", "429", "RESOURCE_EXHAUSTED", "timed out", "Timeout")
            )
            if not is_transient or idx == len(candidates) - 1:
                raise
    raise last_err  # type: ignore[misc]


def _extract_usage(resp: Any, latency_s: float) -> Dict[str, Any]:
    um = getattr(resp, "usage_metadata", None)
    prompt_tok = int(getattr(um, "prompt_token_count", 0) or 0)
    cand_tok = int(getattr(um, "candidates_token_count", 0) or 0)
    think_tok = int(getattr(um, "thoughts_token_count", 0) or 0)
    total_tok = int(getattr(um, "total_token_count", 0) or (prompt_tok + cand_tok + think_tok))
    return {
        "prompt_tokens": prompt_tok,
        "output_tokens": cand_tok,
        "thinking_tokens": think_tok,
        "total_tokens": total_tok,
        "latency_s": round(latency_s, 3),
        "requests": 1,
    }


def analyze_slide(
    image_path: str,
    out_json_path: str,
    model_name: Optional[str] = None,
    use_cache: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Analyze slide once with Gemini (or reuse cached analysis).

    Returns (slide_analysis_dict, token_usage_dict).
    """
    load_dotenv()
    model = get_configured_model(model_name)

    if use_cache:
        cached = get_cached_slide_analysis(image_path, model)
        if cached is not None:
            with open(out_json_path, "w", encoding="utf-8") as f:
                json.dump(cached, f, indent=2)
            return cached, {
                "prompt_tokens": 0,
                "output_tokens": 0,
                "thinking_tokens": 0,
                "total_tokens": 0,
                "latency_s": 0.0,
                "requests": 0,
                "cached": True,
            }

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found in environment or .env file.")

    retry_opts = types.HttpRetryOptions(attempts=1) if hasattr(types, "HttpRetryOptions") else None
    http_opts = types.HttpOptions(timeout=20000, retry_options=retry_opts) if retry_opts else types.HttpOptions(timeout=20000)
    client = genai.Client(api_key=api_key, http_options=http_opts)
    img = Image.open(image_path).convert("RGB")
    img.thumbnail((896, 504), Image.Resampling.LANCZOS)

    cfg_kwargs: Dict[str, Any] = {
        "response_mime_type": "application/json",
        "response_schema": SlideAnalysis,
        "temperature": 0.1,
        "max_output_tokens": 4096,
    }
    if hasattr(types, "ThinkingConfig"):
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=256)

    t0 = time.perf_counter()
    response, used_model = generate_with_fallback(
        client=client,
        primary_model=model,
        contents=[img, ANALYZER_PROMPT],
        config=types.GenerateContentConfig(**cfg_kwargs),
    )
    latency = time.perf_counter() - t0
    usage = _extract_usage(response, latency)
    usage["cached"] = False
    usage["model"] = used_model

    data = json.loads(response.text.strip())
    # Clamp region bboxes
    for reg in data.get("regions", []):
        bbox = reg.get("bbox", [0, 0, 0, 0])
        if len(bbox) == 4:
            reg["bbox"] = [int(max(0, min(1000, round(v)))) for v in bbox]

    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    if use_cache:
        save_cached_slide_analysis(image_path, model, data)

    return data, usage
