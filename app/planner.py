"""Stage 3: Gemini-powered annotation planning using slide analysis and segmented transcript."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from app.slide_analyzer import _extract_usage, generate_with_fallback, get_configured_model


class PlannedAction(BaseModel):
    t: float = Field(description="Start time in seconds")
    end_t: Optional[float] = Field(default=None, description="End time in seconds")
    op: str = Field(description="One of: write, underline, highlight, circle, box, arrow, tick, freehand")
    text: Optional[str] = Field(default=None, description="Text or math for write op")
    target: Optional[str] = Field(default=None, description="Optional region id or printed text from slide_analysis")
    x: Optional[int] = Field(default=None, description="Normalized x [0,1000]")
    y: Optional[int] = Field(default=None, description="Normalized y [0,1000]")
    x1: Optional[int] = Field(default=None, description="Normalized x1 [0,1000]")
    y1: Optional[int] = Field(default=None, description="Normalized y1 [0,1000]")
    x2: Optional[int] = Field(default=None, description="Normalized x2 [0,1000]")
    y2: Optional[int] = Field(default=None, description="Normalized y2 [0,1000]")
    cx: Optional[int] = Field(default=None, description="Normalized center x [0,1000]")
    cy: Optional[int] = Field(default=None, description="Normalized center y [0,1000]")
    rx: Optional[int] = Field(default=None, description="Normalized radius x")
    ry: Optional[int] = Field(default=None, description="Normalized radius y")
    points: Optional[List[List[int]]] = Field(default=None, description="Normalized [[x,y],...] for arrow/freehand")
    color: Optional[str] = Field(default="#111827", description="Hex color")
    font_size: Optional[int] = Field(default=28, description="Font size for write")
    boxed: Optional[bool] = Field(default=False, description="True to box the final answer write step")
    box_color: Optional[str] = Field(default="#16A34A")
    box_start_time: Optional[float] = Field(default=None)
    box_end_time: Optional[float] = Field(default=None)


class AnnotationPlanSchema(BaseModel):
    actions: List[PlannedAction]


PLANNER_SYSTEM_PROMPT = """Plan live educational annotations synced to a teacher's narration, using the provided slide analysis and segmented transcript.

COORDINATES: Normalized [0, 1000] ((0,0)=top-left, (1000,1000)=bottom-right).
Use `regions` from slide_analysis:
- Place `write` steps inside `empty_space` regions (keep x >= 280 if options are on the left), <= 34 chars per line, spaced vertically by ~85-95 units (more for \\frac).
- For `underline` or `highlight`: ONLY mark specific key phrases, numbers, or variables inside the question (NEVER box, circle, or underline the entire question text).
- For `tick`: mark the correct MCQ option at the end when announced.
- Math syntax in `write`: ^2, _1, \\sqrt{expr}, \\frac{num}{den}, ⇒, →, ×, ÷, ±, π, θ, α, β.
- Set `boxed: true` on the final answer `write` step (do not emit a separate `box` for a `write` line).

TIMING & FIDELITY:
- Start each `write` at the exact timestamp the teacher begins speaking that step, and end it when they finish speaking it.
- Only write steps/equations the teacher actually states in the narration; do NOT invent extra setup lines unless spoken.
- Ensure 0 <= t < end_t <= duration.
- Return ONLY compact JSON matching the schema."""


def generate_annotation_plan(
    slide_analysis: Dict[str, Any],
    segmented_transcript_text: str,
    duration: float,
    model_name: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Generate compact annotation plan JSON from slide_analysis + segmented transcript.

    Does NOT re-send the slide image, saving vision tokens.
    Returns (raw_plan_dict, token_usage_dict).
    """
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found in environment or .env file.")

    model = get_configured_model(model_name)
    retry_opts = types.HttpRetryOptions(attempts=1) if hasattr(types, "HttpRetryOptions") else None
    http_opts = types.HttpOptions(timeout=25000, retry_options=retry_opts) if retry_opts else types.HttpOptions(timeout=25000)
    client = genai.Client(api_key=api_key, http_options=http_opts)

    compact_slide = json.dumps(slide_analysis, separators=(",", ":"))
    user_prompt = (
        f"Duration: {duration:.1f}s\n"
        f"SlideAnalysis: {compact_slide}\n"
        f"TranscriptSegments:\n{segmented_transcript_text}"
    )

    # Estimate input tokens before calling generate_content
    estimated_input_tokens = 0
    try:
        cnt = client.models.count_tokens(
            model=model,
            contents=[PLANNER_SYSTEM_PROMPT, user_prompt],
        )
        estimated_input_tokens = int(getattr(cnt, "total_tokens", 0) or 0)
    except Exception:
        pass

    config_kwargs: Dict[str, Any] = {
        "system_instruction": PLANNER_SYSTEM_PROMPT,
        "response_mime_type": "application/json",
        "response_schema": AnnotationPlanSchema,
        "temperature": 0.15,
        "max_output_tokens": 8192,
    }
    if hasattr(types, "ThinkingConfig"):
        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=512)

    t0 = time.perf_counter()
    response, used_model = generate_with_fallback(
        client=client,
        primary_model=model,
        contents=user_prompt,
        config=types.GenerateContentConfig(**config_kwargs),
    )
    latency = time.perf_counter() - t0
    usage = _extract_usage(response, latency)
    usage["estimated_input_tokens"] = estimated_input_tokens
    usage["model"] = used_model

    raw_plan = json.loads(response.text.strip())
    return raw_plan, usage
