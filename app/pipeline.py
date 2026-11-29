"""End-to-end automated annotation pipeline orchestrator."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from app.planner import generate_annotation_plan
from app.renderer import render_annotated_video
from app.slide_loader import load_background_image
from app.transcriber import format_transcript_for_llm, transcribe_audio


ProgressCallback = Optional[Callable[[str, int], None]]


def run_pipeline(
    slide_path: str,
    audio_path: str,
    output_dir: str,
    whisper_model: str = "base",
    gemini_model: str = "gemini-3.8-flash",
    on_progress: ProgressCallback = None,
) -> Dict[str, Any]:
    """Run the 4-stage automated annotation pipeline and return output paths & metadata."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    def notify(msg: str, pct: int) -> None:
        if on_progress:
            on_progress(msg, pct)

    notify("Converting slide / loading background image...", 10)
    bg_png = str(out_root / "background.png")
    bg_png, width, height = load_background_image(slide_path, bg_png)

    notify("Transcribing teacher narration with word timestamps...", 30)
    segments, duration = transcribe_audio(audio_path, str(out_root), model_size=whisper_model)
    transcript_text = format_transcript_for_llm(segments)
    with open(out_root / "transcript.txt", "w", encoding="utf-8") as f:
        f.write(transcript_text)

    notify("Planning synced annotations with Gemini Vision...", 60)
    plan = generate_annotation_plan(
        image_path=bg_png,
        transcript_text=transcript_text,
        duration=duration,
        model_name=gemini_model,
    )
    with open(out_root / "plan.json", "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)

    notify("Rendering progressive strokes and muxing video...", 80)
    output_mp4 = str(out_root / "annotated_output.mp4")
    render_annotated_video(
        background_png=bg_png,
        audio_path=audio_path,
        plan=plan,
        duration=duration,
        output_mp4=output_mp4,
    )

    notify("Done!", 100)
    return {
        "video_path": output_mp4,
        "background_path": bg_png,
        "plan_path": str(out_root / "plan.json"),
        "transcript_path": str(out_root / "transcript.txt"),
        "duration": round(duration, 2),
        "resolution": f"{width}x{height}",
        "annotation_count": len(plan.get("annotations", [])),
        "transcript": transcript_text,
        "plan": plan,
    }
