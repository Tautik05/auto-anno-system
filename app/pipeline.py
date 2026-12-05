"""End-to-end automated annotation pipeline orchestrator (Stages 0-5)."""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from app.planner import generate_annotation_plan
from app.renderer import FPS, render_annotated_video
from app.slide_analyzer import analyze_slide, get_configured_model
from app.slide_loader import load_background_image
from app.transcriber import (
    format_segments_for_llm,
    save_transcript_artifacts,
    segment_transcript,
    transcribe_audio,
)
from app.validator import validate_and_normalize_plan


logger = logging.getLogger("auto_anno.pipeline")
ProgressCallback = Optional[Callable[[str, int], None]]


def run_pipeline(
    slide_path: str,
    audio_path: str,
    output_dir: str,
    whisper_model: str = "base",
    gemini_model: Optional[str] = None,
    fps: int = FPS,
    on_progress: ProgressCallback = None,
) -> Dict[str, Any]:
    """Run the 6-stage hybrid AI + deterministic annotation pipeline."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    model_name = get_configured_model(gemini_model)

    def notify(msg: str, pct: int) -> None:
        if on_progress:
            on_progress(msg, pct)

    total_t0 = time.perf_counter()
    timings: Dict[str, float] = {}

    # Stage 0: Run slide normalization and audio transcription concurrently
    notify("Stage 0: Processing slide & transcribing audio concurrently...", 15)
    bg_png = str(out_root / "background.png")

    def _run_slide() -> tuple[str, int, int, float]:
        t0 = time.perf_counter()
        res = load_background_image(slide_path, bg_png)
        return res[0], res[1], res[2], round(time.perf_counter() - t0, 3)

    def _run_audio() -> tuple[Any, float, float]:
        t0 = time.perf_counter()
        segs, dur = transcribe_audio(audio_path, str(out_root), model_size=whisper_model)
        return segs, dur, round(time.perf_counter() - t0, 3)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_slide = pool.submit(_run_slide)
        f_audio = pool.submit(_run_audio)
        bg_png, width, height, timings["slide_normalization_s"] = f_slide.result()
        raw_segments, duration, timings["audio_transcription_s"] = f_audio.result()

    # Stage 1: One-time Slide Analysis (cached by image hash + model)
    notify("Stage 1: Analyzing slide layout & regions...", 40)
    t0 = time.perf_counter()
    slide_analysis_path = str(out_root / "slide_analysis.json")
    slide_analysis, stage1_usage = analyze_slide(bg_png, slide_analysis_path, model_name=model_name)
    timings["slide_analysis_s"] = round(time.perf_counter() - t0, 3)

    # Stage 2: Transcript Segmentation (preserving word timestamps locally)
    notify("Stage 2: Segmenting transcript into explanation blocks...", 52)
    t0 = time.perf_counter()
    sentence_segments = segment_transcript(raw_segments)
    txt_path, seg_path = save_transcript_artifacts(raw_segments, sentence_segments, str(out_root))
    segmented_text = format_segments_for_llm(sentence_segments)
    timings["transcript_segmentation_s"] = round(time.perf_counter() - t0, 3)

    # Stage 3: Gemini Annotation Planning (text-only: slide_analysis + segments)
    # Reuse the working model from Stage 1 if Stage 1 had to fall back from an overloaded model.
    stage3_model = stage1_usage.get("model") or model_name
    notify("Stage 3: Planning synced annotations with Gemini...", 65)
    t0 = time.perf_counter()
    raw_plan, stage3_usage = generate_annotation_plan(
        slide_analysis=slide_analysis,
        segmented_transcript_text=segmented_text,
        duration=duration,
        model_name=stage3_model,
    )
    timings["gemini_annotation_plan_s"] = round(time.perf_counter() - t0, 3)

    # Stage 4: Deterministic Plan Validation
    notify("Stage 4: Validating annotation schema, timing & coordinates...", 76)
    t0 = time.perf_counter()
    validated_plan = validate_and_normalize_plan(
        raw_plan,
        duration=duration,
        slide_analysis=slide_analysis,
        word_segments=raw_segments,
    )
    plan_path = out_root / "plan.json"
    plan_path.write_text(json.dumps(validated_plan, indent=2), encoding="utf-8")
    timings["plan_validation_s"] = round(time.perf_counter() - t0, 3)

    # Stage 5: Incremental Vector Handwriting & Video Rendering
    notify("Stage 5: Rendering progressive pen strokes & muxing MP4...", 84)
    t0 = time.perf_counter()
    output_mp4 = str(out_root / "annotated_output.mp4")
    render_annotated_video(
        background_png=bg_png,
        audio_path=audio_path,
        plan=validated_plan,
        duration=duration,
        output_mp4=output_mp4,
        fps=fps,
    )
    timings["video_rendering_s"] = round(time.perf_counter() - t0, 3)
    timings["total_s"] = round(time.perf_counter() - total_t0, 3)

    token_usage = {
        "input_tokens": stage1_usage["prompt_tokens"] + stage3_usage["prompt_tokens"],
        "output_tokens": stage1_usage["output_tokens"] + stage3_usage["output_tokens"],
        "thinking_tokens": stage1_usage["thinking_tokens"] + stage3_usage["thinking_tokens"],
        "total_tokens": stage1_usage["total_tokens"] + stage3_usage["total_tokens"],
        "requests": stage1_usage["requests"] + stage3_usage["requests"],
        "stage1_cached": bool(stage1_usage.get("cached", False)),
        "stage3_estimated_input_tokens": stage3_usage.get("estimated_input_tokens", 0),
        "model": model_name,
    }

    _log_metrics(out_root.parent.name, timings, token_usage)
    notify("Done!", 100)

    return {
        "video_path": output_mp4,
        "background_path": bg_png,
        "slide_analysis_path": slide_analysis_path,
        "plan_path": str(plan_path),
        "transcript_path": txt_path,
        "segments_path": seg_path,
        "duration": round(duration, 2),
        "resolution": f"{width}x{height}",
        "annotation_count": len(validated_plan.get("annotations", [])),
        "transcript": Path(txt_path).read_text(encoding="utf-8"),
        "plan": validated_plan,
        "timings": timings,
        "token_usage": token_usage,
    }


def _log_metrics(job_id: str, timings: Dict[str, float], token_usage: Dict[str, Any]) -> None:
    report = (
        f"\nJOB: {job_id}\n"
        f"Slide normalization:      {timings.get('slide_normalization_s', 0):.2f}s\n"
        f"Audio transcription:      {timings.get('audio_transcription_s', 0):.2f}s\n"
        f"Slide analysis:           {timings.get('slide_analysis_s', 0):.2f}s (cached={token_usage.get('stage1_cached')})\n"
        f"Transcript segmentation:  {timings.get('transcript_segmentation_s', 0):.2f}s\n"
        f"Gemini annotation plan:   {timings.get('gemini_annotation_plan_s', 0):.2f}s\n"
        f"Plan validation:          {timings.get('plan_validation_s', 0):.2f}s\n"
        f"Video rendering:          {timings.get('video_rendering_s', 0):.2f}s\n"
        f"Total processing time:    {timings.get('total_s', 0):.2f}s\n"
        f"Gemini Input Tokens:      {token_usage['input_tokens']}\n"
        f"Gemini Output Tokens:     {token_usage['output_tokens']}\n"
        f"Gemini Thinking Tokens:   {token_usage['thinking_tokens']}\n"
        f"Gemini Total Tokens:      {token_usage['total_tokens']}\n"
        f"Number of Gemini Requests:{token_usage['requests']}\n"
    )
    print(report, flush=True)
    logger.info(report)
