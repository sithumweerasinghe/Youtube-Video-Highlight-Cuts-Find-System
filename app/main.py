"""FastAPI backend server and Studio UI host for Video AutoCut."""

from __future__ import annotations

import json
import logging
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import database as db
from app.config import settings
from app.models import (
    AnalyzeVideoRequest,
    PlanBrollRequest,
    PreviewFrameRequest,
    RenderClipsRequest,
    UpdateHookRequest,
)
from app.services.audio_service import ensure_audio_assets, list_available_audio_library, resolve_bg_music_path
from app.services.broll_service import plan_broll_moments
from app.services.caption_renderer import is_raqm_enabled
from app.services.pipeline import (
    analyze_youtube_video_pipeline,
    merge_clips_highlight_reel,
    render_selected_clips_pipeline,
)
from app.services.transcriber import slice_transcript_to_cues
from app.services.video_editor import generate_live_preview_png

STATIC_DIR = Path(__file__).resolve().parent / "static"
logger = logging.getLogger("video_autocut")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        db.init_db()
    except Exception as exc:
        logger.warning("MySQL database initialization skipped on startup: %s", exc)
    yield


app = FastAPI(
    title="Video AutoCut Studio",
    description="AI Viral Hook Extractor, Partial Section Downloader & Sinhala/English Bounce Caption Editor",
    version="1.0.0",
    lifespan=lifespan,
    telemetry={"tracing": False, "metrics": False, "logs": False, "operation_spans": False},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class MergeReelRequest(BaseModel):
    clip_ids: list[int] = Field(..., min_length=2)


@app.get("/", response_class=HTMLResponse)
def serve_frontend() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    db_ok = False
    db_error = ""
    try:
        with db.get_connection(use_database=True) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 AS ok")
                db_ok = True
    except Exception as exc:
        db_error = str(exc)

    return {
        "status": "ok" if db_ok else "degraded",
        "mysql_connected": db_ok,
        "mysql_database": settings.mysql_database,
        "mysql_error": db_error,
        "gemini_configured": bool(settings.gemini_api_key),
        "gemini_model": settings.gemini_model,
        "sinhala_raqm_enabled": is_raqm_enabled(),
        "ffmpeg_bin": settings.ffmpeg_bin,
        "yt_dlp_bin": settings.yt_dlp_bin,
    }


@app.post("/api/analyze")
def start_analyze_video(req: AnalyzeVideoRequest, background_tasks: BackgroundTasks) -> dict[str, Any]:
    job_id = f"analyze_{uuid.uuid4().hex[:12]}"
    db.init_db()
    db.create_job(job_id, "analyze", message="Starting YouTube metadata & caption extraction...")

    def _run() -> None:
        try:
            def _cb(pct: int, msg: str) -> None:
                db.update_job(job_id, progress=pct, message=msg)

            res = analyze_youtube_video_pipeline(
                video_url=req.video_url,
                min_seconds=req.min_seconds,
                max_hooks=req.max_hooks,
                use_whisper_fallback=req.use_whisper_fallback,
                progress_cb=_cb,
            )
            db.update_job(
                job_id,
                status="completed",
                progress=100,
                message="Wow hooks extracted, saved to JSON and MySQL!",
                video_id=res["video_id"],
                result={"video_id": res["video_id"], "youtube_id": res["youtube_id"], "hooks_json_path": res["hooks_json_path"]},
            )
        except Exception as exc:
            db.update_job(
                job_id,
                status="failed",
                message="Analysis failed",
                error_message=str(exc),
            )

    threading.Thread(target=_run, daemon=True).start()
    return {"job_id": job_id, "status": "running"}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> dict[str, Any]:
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.get("job_type") == "render":
        job["clips"] = db.list_clips_for_job(job_id)
    return job


@app.get("/api/videos")
def list_analyzed_videos() -> dict[str, Any]:
    db.init_db()
    return {"videos": db.list_videos()}


@app.get("/api/videos/{video_id}")
def get_video_details(video_id: int) -> dict[str, Any]:
    video = db.get_video(video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    return video


@app.delete("/api/videos/{video_id}")
def delete_video_endpoint(video_id: int) -> dict[str, Any]:
    deleted = db.delete_video(video_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Video not found")
    return {"deleted": True, "video_id": video_id}


@app.get("/api/videos/{video_id}/hooks-json")
def download_hooks_json(video_id: int) -> FileResponse:
    video = db.get_video(video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    json_path = Path(video.get("hooks_json_path") or "")
    if not json_path.exists():
        # Reconstruct from DB if needed
        fallback_path = settings.hooks_dir / f"{video['youtube_id']}_hooks.json"
        if video.get("raw_hooks_json"):
            fallback_path.write_text(video["raw_hooks_json"], encoding="utf-8")
        else:
            payload = {
                "video_url": video["video_url"],
                "min_clip_seconds": 10,
                "wow_hooks": [
                    {
                        "id": h["hook_index"],
                        "start": h["start_time"],
                        "end": h["end_time"],
                        "duration_seconds": h["duration_seconds"],
                        "wow_factor_en": h["wow_factor_en"],
                        "wow_factor_si": h["wow_factor_si"],
                        "hook_en": h["hook_en"],
                        "hook_si": h["hook_si"],
                        "summary_en": h["summary_en"],
                        "summary_si": h["summary_si"],
                        "caption_en": h["caption_en"],
                        "caption_si": h["caption_si"],
                        "confidence": h["confidence"],
                    }
                    for h in video.get("hooks", [])
                ],
            }
            fallback_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        json_path = fallback_path

    return FileResponse(
        path=str(json_path),
        media_type="application/json",
        filename=json_path.name,
    )


@app.patch("/api/hooks/{hook_id}")
def update_hook_endpoint(hook_id: int, req: UpdateHookRequest) -> dict[str, Any]:
    updated = db.update_hook(hook_id, req.model_dump())
    if not updated:
        raise HTTPException(status_code=404, detail="Hook not found")
    return {"hook": updated}


@app.post("/api/render")
def start_render_clips(req: RenderClipsRequest) -> dict[str, Any]:
    video = db.get_video(req.video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")

    job_id = f"render_{uuid.uuid4().hex[:12]}"
    db.create_job(
        job_id,
        "render",
        video_id=req.video_id,
        message=f"Queued {len(req.hook_ids)} clip(s) for partial download & editing...",
    )

    def _run() -> None:
        try:
            res = render_selected_clips_pipeline(req, job_id=job_id)
            db.update_job(
                job_id,
                status="completed",
                progress=100,
                message=f"Finished {res['completed_count']} clip(s)!",
                result=res,
            )
        except Exception as exc:
            db.update_job(
                job_id,
                status="failed",
                message="Clip rendering failed",
                error_message=str(exc),
            )

    threading.Thread(target=_run, daemon=True).start()
    return {"job_id": job_id, "status": "running"}


@app.post("/api/preview-frame")
def render_preview_frame_endpoint(req: PreviewFrameRequest) -> FileResponse:
    """Render an instant WYSIWYG PNG frame using the real framing and Sinhala caption engines."""
    import cv2
    import numpy as np
    import requests

    video = db.get_video(req.video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")

    hooks = video.get("hooks") or []
    hook_data: dict[str, Any] = {}
    if req.hook_id:
        hook_data = next((h for h in hooks if int(h["id"]) == int(req.hook_id)), {})
    if not hook_data and hooks:
        hook_data = hooks[0]

    # Use a real video frame from a downloaded clip if available, otherwise fetch YouTube thumbnail
    frame_bgr = None
    for c in video.get("clips") or []:
        raw_p = Path(c.get("raw_clip_path") or "")
        if raw_p.exists():
            cap = cv2.VideoCapture(str(raw_p))
            cap.set(cv2.CAP_PROP_POS_MSEC, 1500)
            ok, frm = cap.read()
            cap.release()
            if ok and frm is not None:
                frame_bgr = frm
                break

    if frame_bgr is None and video.get("thumbnail_url"):
        try:
            r = requests.get(video["thumbnail_url"], timeout=6)
            if r.ok:
                arr = np.frombuffer(r.content, dtype=np.uint8)
                frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception:
            frame_bgr = None

    if frame_bgr is None:
        frame_bgr = np.full((720, 1280, 3), (24, 32, 52), dtype=np.uint8)

    preview_path = settings.temp_dir / f"preview_{req.video_id}_{uuid.uuid4().hex[:8]}.png"
    generate_live_preview_png(
        frame_bgr,
        preview_path,
        hook_data=hook_data,
        aspect_ratio=req.aspect_ratio.value,
        crop_mode=req.crop_mode.value,
        caption_language=req.caption_language.value,
        caption_style=req.caption_style.value,
        caption_font=req.caption_font.value,
        caption_scale=req.caption_scale,
        caption_position=req.caption_position.value,
        bounce_animation=req.bounce_animation,
        show_hook_banner=req.show_hook_banner,
        show_wow_badge=req.show_wow_badge,
    )
    return FileResponse(path=str(preview_path), media_type="image/png")


@app.post("/api/clips/merge")
def merge_clips_endpoint(req: MergeReelRequest) -> dict[str, Any]:
    try:
        return merge_clips_highlight_reel(req.clip_ids)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/clips/{clip_id}/stream")
def stream_clip(clip_id: int) -> FileResponse:
    clip = db.get_clip(clip_id)
    if not clip or not clip.get("edited_clip_path"):
        raise HTTPException(status_code=404, detail="Rendered clip not found")
    path = Path(clip["edited_clip_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Clip file missing on disk")
    return FileResponse(path=str(path), media_type="video/mp4")


@app.get("/api/clips/{clip_id}/download")
def download_clip(clip_id: int) -> FileResponse:
    clip = db.get_clip(clip_id)
    if not clip or not clip.get("edited_clip_path"):
        raise HTTPException(status_code=404, detail="Rendered clip not found")
    path = Path(clip["edited_clip_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Clip file missing on disk")
    return FileResponse(path=str(path), media_type="video/mp4", filename=path.name)


@app.get("/api/outputs/{filename}")
def download_output_file(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    path = settings.outputs_dir / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Output file not found")
    return FileResponse(path=str(path), media_type="video/mp4", filename=safe_name)


@app.get("/api/audio/library")
def get_audio_library() -> dict[str, Any]:
    return list_available_audio_library()


@app.post("/api/audio/upload-music")
async def upload_bg_music(file: UploadFile = File(...)) -> dict[str, Any]:
    raw_name = Path(file.filename or "custom_bg.mp3").name
    safe_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in raw_name)
    if Path(safe_name).suffix.lower() not in {".mp3", ".wav", ".m4a", ".aac", ".ogg"}:
        raise HTTPException(status_code=400, detail="Unsupported audio format. Use MP3, WAV, M4A, AAC, or OGG.")
    uploads_dir = settings.audio_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    dest = uploads_dir / safe_name
    content = await file.read()
    if len(content) > 40 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Audio file too large (max 40 MB).")
    dest.write_bytes(content)
    return {"id": safe_name, "label": f"Uploaded: {safe_name}"}


@app.get("/api/audio/preview/{kind}/{item_id}")
def preview_audio_asset(kind: str, item_id: str) -> FileResponse:
    assets = ensure_audio_assets()
    safe_id = Path(item_id).name
    if kind == "sfx":
        path = assets.get(safe_id)
        if not path or not path.exists():
            raise HTTPException(status_code=404, detail="SFX not found")
        return FileResponse(path=str(path), media_type="audio/wav")
    if kind == "music":
        path = resolve_bg_music_path(safe_id)
        if not path or not path.exists():
            raise HTTPException(status_code=404, detail="Music track not found")
        return FileResponse(path=str(path))
    raise HTTPException(status_code=400, detail="Invalid audio preview kind")


@app.post("/api/broll/plan")
def plan_broll_endpoint(req: PlanBrollRequest) -> dict[str, Any]:
    """Use Gemini to plan context-aware AI B-roll cutaways & Google Flow prompts for a hook."""
    video = db.get_video(req.video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    hook = next((h for h in video.get("hooks", []) if int(h["id"]) == int(req.hook_id)), None)
    if not hook:
        raise HTTPException(status_code=404, detail="Hook not found")

    dur = float(max(5, int(hook.get("duration_seconds") or 15)))
    cues = slice_transcript_to_cues(
        video.get("transcript_text") or "",
        int(hook.get("start_seconds") or 0),
        int(hook.get("end_seconds") or 0),
        dur,
    )
    if not cues:
        cues = [
            {
                "start": 0.5,
                "end": dur - 0.5,
                "primary_text": hook.get("summary_si") or hook.get("hook_si") or "",
                "secondary_text": hook.get("summary_en") or hook.get("hook_en") or "",
            }
        ]
    moments = plan_broll_moments(
        cues=cues,
        clip_duration=dur,
        hook_en=hook.get("hook_en", ""),
        hook_si=hook.get("hook_si", ""),
        max_moments=req.max_moments,
    )
    return {"video_id": req.video_id, "hook_id": req.hook_id, "broll_moments": moments}


@app.post("/api/broll/upload")
async def upload_broll_media(file: UploadFile = File(...)) -> dict[str, Any]:
    """Upload a Google Flow .mp4 video or custom image to attach to a B-roll cutaway moment."""
    raw_name = Path(file.filename or "flow_broll.mp4").name
    safe_name = f"{uuid.uuid4().hex[:6]}_" + "".join(c if c.isalnum() or c in "._-" else "_" for c in raw_name)
    ext = Path(safe_name).suffix.lower()
    if ext not in {".mp4", ".mov", ".webm", ".mkv", ".jpg", ".jpeg", ".png", ".webp"}:
        raise HTTPException(status_code=400, detail="Unsupported format. Upload MP4/MOV/WebM or JPG/PNG/WebP.")
    dest = settings.broll_custom_dir / safe_name
    content = await file.read()
    if len(content) > 80 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large (max 80 MB).")
    dest.write_bytes(content)
    return {"filename": safe_name, "is_video": ext in {".mp4", ".mov", ".webm", ".mkv"}}
