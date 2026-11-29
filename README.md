# Automated Annotation System

A general-purpose pipeline and FastAPI web application that takes a static question slide (`.pptx`, `.pdf`, or image) and a teacher's audio narration (`.mpeg`, `.mp3`, `.wav`, `.m4a`) and automatically produces a synced, handwritten-style annotation video (`.mp4`).

## Pipeline
1. **Slide Loader** (`app/slide_loader.py`): Normalizes `.pptx`, `.pdf`, or images to a `1280x720` PNG.
2. **Audio Transcriber** (`app/transcriber.py`): Normalizes audio with `ffmpeg` and extracts word-level timestamps using `faster-whisper`.
3. **Annotation Planner** (`app/planner.py`): Uses Gemini multimodal vision to align slide elements and blank workspace steps to the word-timestamped transcript.
4. **Vector Pen-Stroke Renderer** (`app/handwriting.py`, `app/renderer.py`): Renders progressive stroke-by-stroke handwriting, math expressions (`\frac`, `\sqrt`, superscripts/subscripts), highlights, underlines, circles, ticks, and exact answer boxes, piped directly to `ffmpeg`.

## Setup & Run
1. Add your Gemini API key to `.env`:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start the web app:
   ```bash
   uvicorn app.main:app --host 127.0.0.1 --port 8001
   ```
4. Open `http://127.0.0.1:8001` in your browser.
