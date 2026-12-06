"""End-to-end orchestration pipeline for hook analysis, partial downloading, and clip editing."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from moviepy import VideoFileClip, concatenate_videoclips, vfx

from app import database as db
from app.config import settings
from app.models import RenderClipsRequest
from app.services.gemini_service import extract_wow_hooks, save_hooks_json
from app.services.transcriber import transcribe_audio_for_hooks
from app.services.video_editor import edit_and_export_clip
from app.services.youtube_service import (
    download_clip_section,
    download_full_video,
    fetch_video_metadata_and_transcript,
)


def analyze_youtube_video_pipeline(
    *,
    video_url: str,
    min_seconds: int = 10,
    max_hooks: int = 10,
    use_whisper_fallback: bool = True,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> dict[str, Any]:
    """
    1. Fetch metadata & transcript WITHOUT downloading the full video
    2. Fallback to audio-only + faster-whisper if YouTube has no captions
    3. Run Gemini `extract_wow_hooks` (Sinhala + English)
    4. Save JSON file to `data/hooks/<youtube_id>_hooks.json`
    5. Store video & hooks in MySQL (`video auto`)
    """
    db.init_db()

    meta = fetch_video_metadata_and_transcript(
        video_url,
        use_whisper_fallback=use_whisper_fallback,
        progress_cb=progress_cb,
    )

    transcript_text = meta.transcript_text
    transcript_language = meta.transcript_language
    transcript_source = meta.transcript_source

    if not transcript_text.strip() and meta.audio_fallback_path:
        if progress_cb:
            progress_cb(45, "Transcribing audio-only stream with faster-whisper...")
        transcript_text, detected_lang = transcribe_audio_for_hooks(meta.audio_fallback_path)
        transcript_language = detected_lang
        transcript_source = "faster_whisper_audio"
        Path(meta.audio_fallback_path).unlink(missing_ok=True)

    if not transcript_text.strip():
        raise RuntimeError(
            "No subtitles/captions or spoken transcript could be extracted for this video."
        )

    if progress_cb:
        progress_cb(68, f"Analyzing transcript with {settings.gemini_model} for viral wow hooks...")

    hooks_payload = extract_wow_hooks(
        video_url=meta.video_url,
        video_title=meta.title,
        duration_seconds=meta.duration_seconds,
        transcript_text=transcript_text,
        min_seconds=min_seconds,
        max_hooks=max_hooks,
    )

    if progress_cb:
        progress_cb(86, "Saving hooks JSON file and storing records in MySQL...")

    json_path = save_hooks_json(meta.youtube_id, hooks_payload)

    video_id = db.save_video_analysis(
        youtube_id=meta.youtube_id,
        video_url=meta.video_url,
        title=meta.title,
        channel=meta.channel,
        duration_seconds=meta.duration_seconds,
        thumbnail_url=meta.thumbnail_url,
        transcript_language=transcript_language,
        transcript_source=transcript_source,
        transcript_text=transcript_text,
        hooks_json_path=str(json_path),
        hooks_payload=hooks_payload,
    )

    if progress_cb:
        progress_cb(100, "Analysis complete!")

    return {
        "video_id": video_id,
        "youtube_id": meta.youtube_id,
        "hooks_json_path": str(json_path),
        "video": db.get_video(video_id),
    }


def render_selected_clips_pipeline(
    req: RenderClipsRequest,
    *,
    job_id: str,
) -> dict[str, Any]:
    """
    Download ONLY selected hook sections (default) and render edited MP4 clips
    with chosen aspect ratio, Sinhala/EN bounce captions, hook banner, and auto-cuts.
    """
    db.init_db()
    video = db.get_video(req.video_id)
    if not video:
        raise ValueError(f"Video ID {req.video_id} not found in database.")

    hooks = db.get_hooks_by_ids(req.hook_ids)
    hooks = [h for h in hooks if int(h["video_id"]) == int(req.video_id)]
    if not hooks:
        raise ValueError("No valid hooks selected for this video.")

    full_video_path: Optional[str] = video.get("full_video_path") or None
    if req.download_full_video and (not full_video_path or not Path(full_video_path).exists()):
        db.update_job(job_id, progress=8, message="Downloading full source video as requested...")
        dl_full = download_full_video(
            video["video_url"],
            video["youtube_id"],
            quality_height=req.quality_height,
        )
        full_video_path = str(dl_full)
        db.update_video_full_path(req.video_id, full_video_path)

    clip_records: list[dict[str, Any]] = []
    for h in hooks:
        clip_id = db.create_rendered_clip(
            video_id=req.video_id,
            hook_id=int(h["id"]),
            job_id=job_id,
            aspect_ratio=req.aspect_ratio.value,
            crop_mode=req.crop_mode.value,
            caption_language=req.caption_language.value,
            caption_style=req.caption_style.value,
            caption_font=req.caption_font.value,
            bounce_animation=req.bounce_animation,
            show_hook_banner=req.show_hook_banner,
            auto_cut_silence=req.auto_cut_silence,
            scene_detect=req.scene_detect,
            settings_dict=req.model_dump(mode="json"),
        )
        clip_records.append({"clip_id": clip_id, "hook": h})

    total_clips = len(clip_records)
    completed_paths: list[Path] = []
    errors: list[str] = []

    for idx, item in enumerate(clip_records):
        clip_id = item["clip_id"]
        hook = item["hook"]
        hook_idx = int(hook["hook_index"])
        base_pct = int((idx / total_clips) * 95)

        def _clip_progress(pct: int, msg: str) -> None:
            db.update_rendered_clip(clip_id, progress=pct, status_message=msg, status="processing")
            overall = min(98, base_pct + int((pct / 100.0) * (95.0 / total_clips)))
            db.update_job(
                job_id,
                progress=overall,
                message=f"Clip {idx + 1}/{total_clips} (Hook #{hook_idx}): {msg}",
            )

        try:
            _clip_progress(10, "Downloading selected section only (yt-dlp --download-sections)...")
            raw_path = download_clip_section(
                video["video_url"],
                video["youtube_id"],
                hook_idx,
                int(hook["start_seconds"]),
                int(hook["end_seconds"]),
                quality_height=req.quality_height,
                full_video_path=full_video_path if req.download_full_video else None,
                extra_tail_seconds=5 if req.smart_end_snap else 0,
            )
            db.update_rendered_clip(clip_id, raw_clip_path=str(raw_path))

            ar_tag = req.aspect_ratio.value.replace(":", "x")
            out_name = (
                f"{video['youtube_id']}_hook{hook_idx}_{ar_tag}_{req.caption_style.value}_{clip_id}.mp4"
            )
            out_path = settings.outputs_dir / out_name

            stats = edit_and_export_clip(
                raw_path,
                out_path,
                hook_data=hook,
                transcript_text=video.get("transcript_text") or "",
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
                transitions=req.transitions,
                auto_cut_silence=req.auto_cut_silence,
                scene_detect=req.scene_detect,
                smart_end_snap=req.smart_end_snap,
                voice_enhance=req.voice_enhance,
                bg_music=req.bg_music,
                bg_music_volume=req.bg_music_volume,
                sfx_enabled=req.sfx_enabled,
                sfx_intro_whoosh=req.sfx_intro_whoosh,
                sfx_transition_whoosh=req.sfx_transition_whoosh,
                sfx_caption_pop=req.sfx_caption_pop,
                sfx_hook_chime=req.sfx_hook_chime,
                sfx_volume=req.sfx_volume,
                auto_broll=req.auto_broll,
                broll_style=req.broll_style.value,
                broll_moments=[m.model_dump() for m in req.broll_moments] if req.broll_moments else None,
                progress_cb=_clip_progress,
            )

            db.update_rendered_clip(
                clip_id,
                edited_clip_path=stats["output_path"],
                duration_seconds=stats["duration_seconds"],
                file_size_bytes=stats["file_size_bytes"],
                status="completed",
                progress=100,
                status_message="Completed!",
            )
            completed_paths.append(Path(stats["output_path"]))
        except Exception as exc:
            err_text = str(exc)
            errors.append(f"Hook #{hook_idx}: {err_text}")
            db.update_rendered_clip(
                clip_id,
                status="failed",
                status_message="Failed",
                error_message=err_text,
            )

    clips_out = db.list_clips_for_job(job_id)
    if errors and not completed_paths:
        raise RuntimeError(" | ".join(errors))

    return {
        "video_id": req.video_id,
        "clips": clips_out,
        "completed_count": len(completed_paths),
        "failed_count": len(errors),
        "errors": errors,
    }


def merge_clips_highlight_reel(clip_ids: list[int], output_name: Optional[str] = None) -> dict[str, Any]:
    """Use MoviePy 2.x to stitch selected rendered clips into a single combined highlight reel."""
    clips_meta = [db.get_clip(cid) for cid in clip_ids]
    valid_paths = [
        Path(c["edited_clip_path"])
        for c in clips_meta
        if c and c.get("edited_clip_path") and Path(c["edited_clip_path"]).exists()
    ]
    if len(valid_paths) < 2:
        raise ValueError("Select at least 2 completed clips to merge into a highlight reel.")

    loaded: list[VideoFileClip] = []
    try:
        for idx, p in enumerate(valid_paths):
            vc = VideoFileClip(str(p))
            fade_dur = min(0.4, max(0.15, (vc.duration or 2.0) * 0.12))
            if idx > 0:
                vc = vc.with_effects([vfx.CrossFadeIn(fade_dur)])
            loaded.append(vc)
        final_clip = concatenate_videoclips(loaded, method="compose", padding=-0.35)
        out_file = settings.outputs_dir / (output_name or f"highlight_reel_{uuid.uuid4().hex[:8]}.mp4")
        final_clip.write_videofile(
            str(out_file),
            codec="libx264",
            audio_codec="aac",
            fps=loaded[0].fps or 30,
            preset="fast",
            logger=None,
        )
        final_clip.close()
        return {
            "reel_path": str(out_file),
            "filename": out_file.name,
            "file_size_bytes": out_file.stat().st_size if out_file.exists() else 0,
            "clip_count": len(valid_paths),
        }
    finally:
        for vc in loaded:
            try:
                vc.close()
            except Exception:
                pass
