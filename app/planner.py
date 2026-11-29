"""Gemini multimodal annotation timeline planner."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image


SYSTEM_PROMPT = """You are an expert educational video director and math/science teacher.
Your job is to design a natural, live-handwritten annotation timeline synced to a teacher's audio narration, overlaid on a static question slide image.

You will be given:
1. The static background slide image (with the question, options, and any diagram/blank space).
2. The exact word-level timestamped transcript of the teacher's explanation, plus total audio duration.

COORDINATE SYSTEM:
- All coordinates MUST be normalized integers in [0, 1000] where (0, 0) is top-left and (1000, 1000) is bottom-right.
- Carefully inspect the image to locate:
  a) Existing question text, equations, diagrams, and multiple-choice options (so `underline`, `highlight`, `circle`, and `tick` align accurately with what is actually on the slide!).
  b) The blank/white workspace area (usually the right half or bottom area, avoiding any logos or question text) where handwritten solution steps should be written.

AVAILABLE ANNOTATION ACTIONS (JSON objects in a list under key "annotations"):
1. "underline":
   {"type": "underline", "x1": int, "y1": int, "x2": int, "y2": int, "color": "#DC2626", "stroke_width": 3, "start_time": float, "end_time": float}
2. "highlight":
   {"type": "highlight", "x1": int, "y1": int, "x2": int, "y2": int, "color": "#FACC15", "start_time": float, "end_time": float}
3. "circle":
   {"type": "circle", "cx": int, "cy": int, "rx": int, "ry": int, "color": "#1D4ED8", "stroke_width": 3, "start_time": float, "end_time": float}
4. "box":
   {"type": "box", "x1": int, "y1": int, "x2": int, "y2": int, "color": "#16A34A", "stroke_width": 3, "start_time": float, "end_time": float}
5. "arrow":
   {"type": "arrow", "points": [[x1, y1], [x2, y2], ...], "color": "#111827", "stroke_width": 3, "start_time": float, "end_time": float}
6. "tick":
   {"type": "tick", "x": int, "y": int, "size": 24, "color": "#16A34A", "stroke_width": 4, "start_time": float, "end_time": float}
7. "write":
   {"type": "write", "x": int, "y": int, "text": "...", "font_size": 28, "color": "#111827", "start_time": float, "end_time": float, "boxed": false}
   - Rendered as live stroke-by-stroke stylus handwriting!
   - Supports clean math syntax: ^2 or ² for powers, _1 or ₁ for subscripts, \\sqrt{expr} for square roots, \\frac{num}{den} for stacked fractions, and symbols ⇒, →, ×, ÷, ±, π, θ, α, β.
   - Keep each "write" item to ONE concise step (typically <= 34 chars) so it fits cleanly inside the blank workspace.
   - Space consecutive "write" lines vertically by ~85-95 units in normalized y (or more if it contains \\frac) so lines NEVER overlap.
   - To draw a box around the final answer step, set "boxed": true, "box_color": "#16A34A", "box_start_time": float, "box_end_time": float on that "write" item (DO NOT emit a separate "box" item for a "write" line — "boxed": true wraps the exact rendered strokes automatically!).
8. "freehand":
   {"type": "freehand", "points": [[x1, y1], [x2, y2], ...], "color": "#111827", "stroke_width": 3, "start_time": float, "end_time": float}

TIMING & NATURALNESS RULES:
- Sync every annotation tightly to the word timestamps when the teacher mentions that part.
- Annotations should persist on screen once drawn (just like a teacher writing on a board).
- Use `underline`, `highlight`, `circle`, and `tick` ONLY on elements already printed on the slide image (question text, given values, diagram parts, or MCQ options).
- Write out formulas, substitutions, intermediate calculations, and the final answer step-by-step in the blank workspace as the teacher speaks them.
- Use `"boxed": true` on the final answer `write` step and `tick` next to the correct MCQ option at the end when the teacher announces the answer.
- Ensure `0 <= start_time < end_time <= total_duration` for every item.
- Return ONLY valid JSON with shape:
  {"workspace_region": {"x1": int, "y1": int, "x2": int, "y2": int}, "annotations": [...]}
"""


def generate_annotation_plan(
    image_path: str,
    transcript_text: str,
    duration: float,
    model_name: str = "gemini-3.8-flash",
) -> Dict[str, Any]:
    """Call Gemini multimodal to generate a synced annotation timeline JSON."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found in environment or .env file.")

    client = genai.Client(api_key=api_key)
    img = Image.open(image_path).convert("RGB")

    user_prompt = (
        f"Total audio duration: {duration:.2f} seconds.\n"
        f"Slide image dimensions: {img.width}x{img.height}.\n\n"
        f"Timestamped teacher narration:\n{transcript_text}\n\n"
        "Generate the complete annotation timeline JSON."
    )

    response = client.models.generate_content(
        model=model_name,
        contents=[img, user_prompt],
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )

    raw = response.text.strip()
    plan = json.loads(raw)
    plan["annotations"] = _sanitize_annotations(plan.get("annotations", []), duration)
    return plan


def _sanitize_annotations(items: List[Dict[str, Any]], duration: float) -> List[Dict[str, Any]]:
    """Clamp coordinates and timestamps to valid ranges and sort by start_time."""
    cleaned: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict) or "type" not in item:
            continue
        start = max(0.0, float(item.get("start_time", 0.0)))
        end = min(duration, float(item.get("end_time", start + 0.8)))
        if end <= start:
            end = min(duration, start + 0.4)
        if start >= duration:
            continue
        item["start_time"] = round(start, 3)
        item["end_time"] = round(end, 3)

        # Clamp normalized coordinates [0, 1000]
        for k in ("x", "y", "x1", "y1", "x2", "y2", "cx", "cy"):
            if k in item and isinstance(item[k], (int, float)):
                item[k] = int(max(0, min(1000, round(item[k]))))
        if "points" in item and isinstance(item["points"], list):
            item["points"] = [
                [int(max(0, min(1000, round(pt[0])))), int(max(0, min(1000, round(pt[1]))))]
                for pt in item["points"]
                if isinstance(pt, (list, tuple)) and len(pt) >= 2
            ]
        cleaned.append(item)

    cleaned.sort(key=lambda a: a["start_time"])
    return cleaned
