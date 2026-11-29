"""Gemini multimodal annotation timeline planner."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image


SYSTEM_PROMPT = """Design a natural, live-handwritten annotation timeline synced to a teacher's narration on a question slide.

COORDINATES: Normalized integers [0, 1000] ((0,0)=top-left, (1000,1000)=bottom-right).
Inspect the slide to align slide-anchored marks (underline/highlight/circle/tick) with printed text/options/diagrams, and place handwritten steps (`write`) in the blank workspace without overlapping logos or text.

ACTIONS (JSON list under "annotations"):
- underline: {"type":"underline","x1":int,"y1":int,"x2":int,"y2":int,"color":"#DC2626","stroke_width":3,"start_time":float,"end_time":float}
- highlight: {"type":"highlight","x1":int,"y1":int,"x2":int,"y2":int,"color":"#FACC15","start_time":float,"end_time":float}
- circle: {"type":"circle","cx":int,"cy":int,"rx":int,"ry":int,"color":"#1D4ED8","stroke_width":3,"start_time":float,"end_time":float}
- box: {"type":"box","x1":int,"y1":int,"x2":int,"y2":int,"color":"#16A34A","stroke_width":3,"start_time":float,"end_time":float}
- arrow: {"type":"arrow","points":[[x,y],...],"color":"#111827","stroke_width":3,"start_time":float,"end_time":float}
- tick: {"type":"tick","x":int,"y":int,"size":24,"color":"#16A34A","stroke_width":4,"start_time":float,"end_time":float}
- freehand: {"type":"freehand","points":[[x,y],...],"color":"#111827","stroke_width":3,"start_time":float,"end_time":float}
- write: {"type":"write","x":int,"y":int,"text":"...","font_size":28,"color":"#111827","start_time":float,"end_time":float,"boxed":false}
  * Supports ^2, _1, \\sqrt{expr}, \\frac{num}{den}, ⇒, →, ×, ÷, ±, π, θ, α, β.
  * Keep each line <= 34 chars; space consecutive lines vertically by ~85-95 units (more with \\frac).
  * To box the final answer, set "boxed":true,"box_color":"#16A34A","box_start_time":float,"box_end_time":float on that `write` item (do NOT emit a separate `box` for a `write` line).

RULES:
- Sync tightly to word@time timestamps; annotations persist once drawn.
- Ensure 0 <= start_time < end_time <= total_duration.
- Return ONLY JSON: {"annotations": [...]}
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
    # Downscale image copy sent to VLM to reduce vision tokens while keeping text crisp
    img.thumbnail((896, 504), Image.Resampling.LANCZOS)

    user_prompt = (
        f"Duration: {duration:.1f}s\n"
        f"Transcript:\n{transcript_text}"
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
