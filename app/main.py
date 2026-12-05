"""FastAPI web server for the Automated Annotation System."""

from __future__ import annotations

import json
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.pipeline import run_pipeline
from app.slide_analyzer import get_configured_model
from app.transcriber import _get_whisper_model

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
JOBS_DIR = BASE_DIR / "jobs"
STATIC_DIR = Path(__file__).resolve().parent / "static"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_SLIDE_EXTS = {".pptx", ".ppt", ".pdf", ".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_AUDIO_EXTS = {".mp3", ".mpeg", ".mpg", ".wav", ".m4a", ".ogg", ".aac"}

app = FastAPI(title="Automated Annotation System")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

JOBS: Dict[str, Dict[str, Any]] = {}
EXECUTOR = ThreadPoolExecutor(max_workers=2)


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
    gemini_model: Optional[str] = Form(None),
) -> Dict[str, str]:
    slide_ext = (Path(slide.filename or "").suffix or "").lower()
    audio_ext = (Path(audio.filename or "").suffix or "").lower()

    if slide_ext not in ALLOWED_SLIDE_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported slide format: {slide_ext}")
    if audio_ext not in ALLOWED_AUDIO_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported audio format: {audio_ext}")

    job_id = uuid.uuid4().hex[:10]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    slide_path = job_dir / f"input_slide{slide_ext}"
    audio_path = job_dir / f"input_audio{audio_ext}"

    with open(slide_path, "wb") as f:
        shutil.copyfileobj(slide.file, f)
    with open(audio_path, "wb") as f:
        shutil.copyfileobj(audio.file, f)

    selected_model = get_configured_model(gemini_model)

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
                gemini_model=selected_model,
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
                "timings": result["timings"],
                "token_usage": result["token_usage"],
                "video_url": f"/api/jobs/{job_id}/video",
                "background_url": f"/api/jobs/{job_id}/background",
                "transcript_url": f"/api/jobs/{job_id}/transcript",
                "plan_url": f"/api/jobs/{job_id}/plan",
            }
        except Exception as exc:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["error"] = str(exc)
            JOBS[job_id]["message"] = f"Failed: {exc}"

    EXECUTOR.submit(_worker)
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


@app.get("/api/jobs/{job_id}/transcript")
async def get_transcript(job_id: str) -> JSONResponse:
    seg_path = JOBS_DIR / job_id / "out" / "segments.json"
    txt_path = JOBS_DIR / job_id / "out" / "transcript.txt"
    if not txt_path.exists():
        raise HTTPException(status_code=404, detail="Transcript not ready")
    data: Dict[str, Any] = {"transcript": txt_path.read_text(encoding="utf-8")}
    if seg_path.exists():
        data["segments"] = json.loads(seg_path.read_text(encoding="utf-8")).get("segments", [])
    return JSONResponse(data)


@app.get("/api/jobs/{job_id}/plan")
async def get_plan(job_id: str) -> JSONResponse:
    plan_path = JOBS_DIR / job_id / "out" / "plan.json"
    if not plan_path.exists():
        raise HTTPException(status_code=404, detail="Plan not ready")
    return JSONResponse(json.loads(plan_path.read_text(encoding="utf-8")))
