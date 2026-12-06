# Automated Annotation System

A general-purpose hybrid AI + deterministic pipeline and FastAPI web application that takes any static question slide (`.pptx`, `.pdf`, `.png`, `.jpg`) and teacher audio narration (`.mpeg`, `.mp3`, `.wav`, `.m4a`) and automatically produces a synchronized, handwritten-style annotation video (`.mp4`).

## 6-Stage Hybrid Architecture

0. **Concurrent Input Processing** (`app/slide_loader.py`, `app/transcriber.py`):
   - Normalizes the slide into a `1280x720` RGB PNG while concurrently converting the audio to `16 kHz` mono WAV and running Faster-Whisper (`word_timestamps=True`, `vad_filter=True`).
1. **One-Time Slide Analysis & Caching** (`app/slide_analyzer.py`, `app/cache.py`):
   - Extracts question text, math expressions, printed regions/options, and empty writing areas into `out/slide_analysis.json` using Gemini structured output (`SlideAnalysis`). Results are cached by `(image_sha256, model)` so repeated runs skip redundant vision calls.
2. **Transcript Segmentation** (`app/transcriber.py`):
   - Preserves word-level timestamps locally in `out/segments.json` (`word_segments`) for fine synchronization, while grouping words into concise sentence/explanation segments (`segments` + `out/transcript.txt`) to reduce LLM input tokens.
3. **Annotation Planning & Token Tracking** (`app/planner.py`):
   - Generates a compact JSON action timeline (`AnnotationPlanSchema`) from `slide_analysis.json` + segmented transcript without re-sending the slide image. Includes `count_tokens` estimation, thinking/output limits, automatic `503`/`504`/`429` model fallback, and usage/latency logging.
4. **Deterministic Plan Validation & Sync Alignment** (`app/validator.py`):
   - Validates schema, operations, coordinate bounds, math braces, and chronological order using Pydantic; filters invalid full-question boxes; prevents vertical `write` overlaps; aligns actions to local word timestamps; and enforces natural human-paced durations.
5. **Vector Pen-Stroke Handwriting & Video Rendering** (`app/handwriting.py`, `app/renderer.py`):
   - Converts text and math (`^`, `_`, `\frac{a}{b}`, `\sqrt{...}`, symbols) into progressive vector pen strokes with smoothstep easing and exact answer boxing. Uses an incremental `settled_canvas` and idle-frame reuse at `24 fps`, piped directly to FFmpeg (`libx264`, `-tune stillimage`, `yuv420p`, `aac`).

## Project Structure

```text
auto-anno-system/
├── .env                  # GEMINI_API_KEY and optional GEMINI_MODEL (git-ignored)
├── .gitignore
├── README.md
├── requirements.txt
├── jobs/                 # Per-job inputs & outputs (git-ignored)
└── app/
    ├── __init__.py
    ├── main.py           # FastAPI endpoints, background execution, Whisper warm-up
    ├── pipeline.py       # 6-stage orchestrator + stage timing & token metrics
    ├── slide_loader.py   # PPTX / PDF / Image -> 1280x720 PNG
    ├── slide_analyzer.py # Stage 1 Gemini slide analysis + fallback helper
    ├── cache.py          # Slide analysis artifact cache
    ├── transcriber.py    # Faster-Whisper transcription + sentence segmentation
    ├── planner.py        # Stage 3 Gemini annotation planner
    ├── validator.py      # Stage 4 Pydantic validator + word-timestamp sync
    ├── handwriting.py    # Vector pen-stroke & math layout engine
    ├── renderer.py       # Incremental canvas renderer + FFmpeg muxer
    └── static/
        ├── index.html
        ├── style.css
        └── script.js
```

## Setup & Run

1. Configure `.env`:
   ```env
   GEMINI_API_KEY=your_api_key_here
   GEMINI_MODEL=gemini-3-flash-preview
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start the server:
   ```bash
   uvicorn app.main:app --host 127.0.0.1 --port 8001
   ```
4. Open `http://127.0.0.1:8001` in your browser.

## API Endpoints

- `POST /api/generate` — Upload slide and audio to start an annotation job
- `GET /api/jobs/{job_id}` — Retrieve job status, progress, timings, and token usage
- `GET /api/jobs/{job_id}/video` — Download/stream generated MP4
- `GET /api/jobs/{job_id}/transcript` — Retrieve segmented transcript
- `GET /api/jobs/{job_id}/plan` — Retrieve validated annotation plan JSON
