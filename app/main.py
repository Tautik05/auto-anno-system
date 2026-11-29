"""FastAPI web server for the Automated Annotation System."""

from __future__ import annotations

import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.pipeline import run_pipeline
from app.transcriber import _get_whisper_model

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
JOBS_DIR = BASE_DIR / "jobs"
STATIC_DIR = Path(__file__).resolve().parent / "static"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Automated Annotation System")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

JOBS: Dict[str, Dict[str, Any]] = {}


@app.on_event("startup")
def _warm_models() -> None:
    threading.Thread(target=lambda: _get_whisper_model("base"), daemon=True).start()


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.post("/api/generate")
async def generate(
    slide: UploadFile = File(...),
    audio: UploadFile = File(...),
    whisper_model: str = Form("base"),
    gemini_model: str = Form("gemini-3.8-flash"),
) -> Dict[str, str]:
    job_id = uuid.uuid4().hex[:10]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    slide_ext = Path(slide.filename or "slide.png").suffix or ".png"
    audio_ext = Path(audio.filename or "audio.mpeg").suffix or ".mpeg"
    slide_path = job_dir / f"input_slide{slide_ext}"
    audio_path = job_dir / f"input_audio{audio_ext}"

    with open(slide_path, "wb") as f:
        shutil.copyfileobj(slide.file, f)
    with open(audio_path, "wb") as f:
        shutil.copyfileobj(audio.file, f)

    JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "progress": 5,
        "message": "Queued...",
        "result": None,
        "error": None,
    }

    def _worker() -> None:
        JOBS[job_id]["status"] = "running"
        try:
            def on_progress(msg: str, pct: int) -> None:
                JOBS[job_id]["message"] = msg
                JOBS[job_id]["progress"] = pct

            result = run_pipeline(
                slide_path=str(slide_path),
                audio_path=str(audio_path),
                output_dir=str(job_dir / "out"),
                whisper_model=whisper_model,
                gemini_model=gemini_model,
                on_progress=on_progress,
            )
            JOBS[job_id]["status"] = "completed"
            JOBS[job_id]["progress"] = 100
            JOBS[job_id]["message"] = "Completed"
            JOBS[job_id]["result"] = {
                "duration": result["duration"],
                "resolution": result["resolution"],
                "annotation_count": result["annotation_count"],
                "transcript": result["transcript"],
                "plan": result["plan"],
                "video_url": f"/api/jobs/{job_id}/video",
                "background_url": f"/api/jobs/{job_id}/background",
            }
        except Exception as exc:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["error"] = str(exc)
            JOBS[job_id]["message"] = f"Failed: {exc}"

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> Dict[str, Any]:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/api/jobs/{job_id}/video")
async def get_video(job_id: str) -> FileResponse:
    video_path = JOBS_DIR / job_id / "out" / "annotated_output.mp4"
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video not ready")
    return FileResponse(str(video_path), media_type="video/mp4", filename=f"annotated_{job_id}.mp4")


@app.get("/api/jobs/{job_id}/background")
async def get_background(job_id: str) -> FileResponse:
    bg_path = JOBS_DIR / job_id / "out" / "background.png"
    if not bg_path.exists():
        raise HTTPException(status_code=404, detail="Background not ready")
    return FileResponse(str(bg_path), media_type="image/png")
