"""Advanced video editing pipeline: auto-editor, PySceneDetect, OpenCV smart tracking, MoviePy/FFmpeg."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
from PIL import Image
from scenedetect import ContentDetector, detect

from app.config import settings
from app.services.caption_renderer import (
    build_progress_overlay_only,
    render_caption_overlay_rgba,
    render_hook_banner_rgba,
)
from app.services.transcriber import build_clip_captions

ASPECT_DIMENSIONS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
}


def probe_video_info(video_path: Path) -> dict[str, Any]:
    """Read width, height, fps, and duration via OpenCV."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0 or fps > 120:
            fps = 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = frame_count / fps if frame_count > 0 else 0.0
        return {"width": width, "height": height, "fps": fps, "frame_count": frame_count, "duration": duration}
    finally:
        cap.release()


def run_auto_editor_silence_cut(input_path: Path, output_path: Path) -> Path:
    """
    Use `auto-editor` to remove awkward silent pauses for higher short-form retention.
    Falls back safely to the original clip if auto-editor fails or cuts too aggressively.
    """
    auto_editor_bin = shutil.which("auto-editor") or str(Path(settings.ffmpeg_bin).parent / "auto-editor")
    venv_ae = Path(__file__).resolve().parent.parent.parent / ".venv" / "bin" / "auto-editor"
    if venv_ae.exists():
        auto_editor_bin = str(venv_ae)

    cmd = [
        auto_editor_bin,
        str(input_path),
        "--margin",
        "0.22sec",
        "--edit",
        "audio:threshold=0.035",
        "--output",
        str(output_path),
        "--no-open",
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180)
        if proc.returncode == 0 and output_path.exists() and output_path.stat().st_size > 20_000:
            orig_info = probe_video_info(input_path)
            new_info = probe_video_info(output_path)
            # Guard against cutting away most of the clip if audio is quiet/music
            if new_info["duration"] >= max(3.0, orig_info["duration"] * 0.4):
                return output_path
    except Exception:
        pass

    shutil.copy2(input_path, output_path)
    return output_path


def detect_scene_cut_times(video_path: Path) -> list[float]:
    """Use PySceneDetect ContentDetector to identify scene transition timestamps."""
    try:
        scene_list = detect(str(video_path), ContentDetector(threshold=27.0))
        return [float(start.get_seconds()) for start, _end in scene_list]
    except Exception:
        return []


def compute_smart_face_centers(video_path: Path, src_w: int, src_h: int, fps: float, total_frames: int) -> list[float]:
    """
    Use OpenCV Haar Cascade face detection sampled across the clip and smoothed via EMA
    to keep the speaker centered when cropping horizontal footage into 9:16 or 1:1.
    """
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path)) if cascade_path.exists() else None
    default_cx = src_w / 2.0
    if detector is None or detector.empty() or total_frames <= 0:
        return [default_cx] * max(1, total_frames)

    cap = cv2.VideoCapture(str(video_path))
    sample_stride = max(1, int(round(fps / 4.0)))  # ~4 samples/sec
    sampled: dict[int, float] = {}
    last_cx = default_cx

    try:
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % sample_stride == 0:
                small_w = 320
                scale = small_w / float(src_w)
                small_h = max(1, int(src_h * scale))
                small = cv2.resize(frame, (small_w, small_h))
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                faces = detector.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(24, 24))
                if len(faces) > 0:
                    # Pick the largest prominent face
                    fx, _fy, fw, _fh = max(faces, key=lambda f: f[2] * f[3])
                    detected_cx = (fx + fw / 2.0) / scale
                    last_cx = 0.72 * last_cx + 0.28 * detected_cx
                sampled[idx] = last_cx
            idx += 1
    finally:
        cap.release()

    # Interpolate smooth per-frame X center
    centers: list[float] = []
    cur = default_cx
    for f_idx in range(max(1, total_frames)):
        if f_idx in sampled:
            cur = 0.85 * cur + 0.15 * sampled[f_idx]
        centers.append(cur)
    return centers


def _frame_to_aspect(
    frame_bgr: np.ndarray,
    target_w: int,
    target_h: int,
    *,
    crop_mode: str,
    center_x: float,
    zoom_factor: float = 1.0,
) -> np.ndarray:
    """Convert a BGR frame into target aspect ratio via smart crop, center crop, or blur fit."""
    src_h, src_w = frame_bgr.shape[:2]

    if crop_mode == "blur_fit":
        # Background: cover fill + heavy blur + dark vignette
        bg_scale = max(target_w / src_w, target_h / src_h) * 1.08
        bg_w, bg_h = int(src_w * bg_scale), int(src_h * bg_scale)
        bg = cv2.resize(frame_bgr, (bg_w, bg_h), interpolation=cv2.INTER_LINEAR)
        bx0 = max(0, (bg_w - target_w) // 2)
        by0 = max(0, (bg_h - target_h) // 2)
        bg = bg[by0 : by0 + target_h, bx0 : bx0 + target_w]
        bg = cv2.GaussianBlur(bg, (45, 45), 0)
        bg = (bg.astype(np.float32) * 0.42).astype(np.uint8)

        # Foreground: contain inside target canvas with optional zoom punch
        fg_scale = min(target_w / src_w, target_h / src_h) * zoom_factor
        fg_w = min(target_w, max(2, int(src_w * fg_scale)))
        fg_h = min(target_h, max(2, int(src_h * fg_scale)))
        fg = cv2.resize(frame_bgr, (fg_w, fg_h), interpolation=cv2.INTER_LANCZOS4)
        fx0 = (target_w - fg_w) // 2
        fy0 = (target_h - fg_h) // 2
        bg[fy0 : fy0 + fg_h, fx0 : fx0 + fg_w] = fg
        return bg

    # Crop-fill (smart_face or center_crop)
    scale = max(target_w / src_w, target_h / src_h) * zoom_factor
    scaled_w = max(target_w, int(round(src_w * scale)))
    scaled_h = max(target_h, int(round(src_h * scale)))
    resized = cv2.resize(frame_bgr, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)

    cx_scaled = (center_x if crop_mode == "smart_face" else src_w / 2.0) * scale
    x0 = int(round(cx_scaled - target_w / 2.0))
    x0 = max(0, min(scaled_w - target_w, x0))
    y0 = max(0, (scaled_h - target_h) // 2)
    return resized[y0 : y0 + target_h, x0 : x0 + target_w]


def _alpha_composite_rgba_onto_bgr(frame_bgr: np.ndarray, overlay_rgba: np.ndarray) -> np.ndarray:
    """Fast vectorized alpha compositing of an RGBA overlay array onto a BGR frame."""
    alpha = overlay_rgba[:, :, 3:4].astype(np.float32) / 255.0
    if np.max(alpha) <= 0.0:
        return frame_bgr
    overlay_bgr = overlay_rgba[:, :, 2::-1].astype(np.float32)
    base = frame_bgr.astype(np.float32)
    blended = base * (1.0 - alpha) + overlay_bgr * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def _find_active_cue_and_word(
    cues: list[dict[str, Any]], t: float
) -> tuple[Optional[int], Optional[dict[str, Any]], int, float]:
    for c_idx, cue in enumerate(cues):
        if cue["start"] <= t <= cue["end"]:
            words = cue.get("words") or []
            active_w_idx = 0
            word_elapsed = 0.0
            for w_idx, w in enumerate(words):
                if w["start"] <= t <= w["end"]:
                    active_w_idx = w_idx
                    word_elapsed = t - float(w["start"])
                    break
                if t > w["end"]:
                    active_w_idx = w_idx
                    word_elapsed = t - float(w["start"])
            return c_idx, cue, active_w_idx, word_elapsed
    return None, None, -1, 0.0


def edit_and_export_clip(
    raw_clip_path: Path,
    output_clip_path: Path,
    *,
    hook_data: dict[str, Any],
    aspect_ratio: str = "9:16",
    crop_mode: str = "smart_face",
    caption_language: str = "bilingual",
    caption_style: str = "bounce_pop",
    bounce_animation: bool = True,
    show_hook_banner: bool = True,
    show_wow_badge: bool = True,
    auto_cut_silence: bool = True,
    scene_detect: bool = True,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> dict[str, Any]:
    """
    Full automated short-form clip editing pipeline:
    1. Optional silence trimming via `auto-editor`
    2. Scene cut detection via `PySceneDetect`
    3. Word-level ASR via `faster-whisper` + Gemini Sinhala/EN caption enrichment
    4. Smart speaker tracking via `OpenCV` + aspect ratio formatting (9:16 / 16:9 / 1:1)
    5. Bounce caption & Hook banner compositing via `Pillow` + `libraqm`
    6. High-quality H.264/AAC encoding with audio loudness normalization via `FFmpeg`
    """
    work_clip = raw_clip_path
    if auto_cut_silence:
        if progress_cb:
            progress_cb(35, "Removing dead pauses with auto-editor...")
        ae_out = settings.temp_dir / f"{raw_clip_path.stem}_autocut.mp4"
        work_clip = run_auto_editor_silence_cut(raw_clip_path, ae_out)

    info = probe_video_info(work_clip)
    src_w, src_h = info["width"], info["height"]
    fps = info["fps"]
    duration = max(1.0, info["duration"])
    total_frames = max(1, info["frame_count"])

    if aspect_ratio in ASPECT_DIMENSIONS:
        target_w, target_h = ASPECT_DIMENSIONS[aspect_ratio]
    else:
        # Ensure even dimensions for H.264 yuv420p
        target_w = src_w - (src_w % 2)
        target_h = src_h - (src_h % 2)

    if progress_cb:
        progress_cb(48, "Transcribing & generating Sinhala/English bounce captions...")

    cues = build_clip_captions(
        work_clip,
        caption_language=caption_language,
        hook_en=hook_data.get("hook_en", ""),
        hook_si=hook_data.get("hook_si", ""),
        fallback_caption_en=hook_data.get("caption_en", ""),
        fallback_caption_si=hook_data.get("caption_si", ""),
        clip_duration=duration,
    )

    scene_times = detect_scene_cut_times(work_clip) if scene_detect else []

    centers: list[float]
    if crop_mode == "smart_face" and aspect_ratio != "original":
        if progress_cb:
            progress_cb(62, "Tracking speaker face with OpenCV for smart portrait framing...")
        centers = compute_smart_face_centers(work_clip, src_w, src_h, fps, total_frames)
    else:
        centers = [src_w / 2.0] * total_frames

    if progress_cb:
        progress_cb(72, "Compositing bounce captions, hook banner, and rendering MP4...")

    # Pre-cache static hook banner after entrance animation completes
    hook_banner_duration = min(4.5, duration * 0.55)
    static_banner_rgba = np.array(
        render_hook_banner_rgba(
            target_w,
            target_h,
            hook_en=hook_data.get("hook_en", ""),
            hook_si=hook_data.get("hook_si", ""),
            wow_factor_en=hook_data.get("wow_factor_en", ""),
            wow_factor_si=hook_data.get("wow_factor_si", ""),
            caption_language=caption_language,
            bounce_animation=bounce_animation,
            elapsed=1.0,
        )
    )

    # Cache caption overlays by (cue_idx, active_word_idx, bounce_step, progress_bucket)
    overlay_cache: dict[tuple[int, int, int, int], np.ndarray] = {}

    temp_silent_mp4 = settings.temp_dir / f"{output_clip_path.stem}_silent.mp4"

    # Pipe raw BGR frames directly into FFmpeg for fast, crisp H.264 encoding
    encode_cmd = [
        settings.ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{target_w}x{target_h}",
        "-r",
        f"{fps:.4f}",
        "-i",
        "-",
        "-i",
        str(work_clip),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-af",
        "loudnorm=I=-14:TP=-1.5:LRA=11",
        "-shortest",
        "-movflags",
        "+faststart",
        str(output_clip_path),
    ]

    cap = cv2.VideoCapture(str(work_clip))
    proc = subprocess.Popen(
        encode_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    frame_idx = 0
    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            t = frame_idx / fps
            cx = centers[min(frame_idx, len(centers) - 1)]

            # Subtle dynamic punch-in zoom on opening hook + detected scene transitions
            zoom_factor = 1.0
            if scene_detect:
                if t < 1.2:
                    zoom_factor = 1.0 + 0.04 * (1.0 - t / 1.2)
                else:
                    for st in scene_times:
                        if 0.0 <= t - st <= 0.65:
                            zoom_factor = 1.04
                            break

            composed = _frame_to_aspect(
                frame_bgr,
                target_w,
                target_h,
                crop_mode=crop_mode,
                center_x=cx,
                zoom_factor=zoom_factor,
            )

            # Hook Title Banner (spring bounce entrance during first 0.42s, cached afterwards)
            if show_hook_banner and t <= hook_banner_duration:
                if bounce_animation and t < 0.42:
                    banner_rgba = np.array(
                        render_hook_banner_rgba(
                            target_w,
                            target_h,
                            hook_en=hook_data.get("hook_en", ""),
                            hook_si=hook_data.get("hook_si", ""),
                            wow_factor_en=hook_data.get("wow_factor_en", ""),
                            wow_factor_si=hook_data.get("wow_factor_si", ""),
                            caption_language=caption_language,
                            bounce_animation=True,
                            elapsed=t,
                        )
                    )
                else:
                    banner_rgba = static_banner_rgba
                composed = _alpha_composite_rgba_onto_bgr(composed, banner_rgba)

            # Animated Sinhala / English Bounce Captions + Bottom Progress Bar
            c_idx, active_cue, w_idx, w_elapsed = _find_active_cue_and_word(cues, t)
            prog_bucket = int(min(100, (t / duration) * 100))

            if active_cue is not None and c_idx is not None:
                bounce_step = min(4, int(max(0.0, w_elapsed) / 0.04)) if bounce_animation else 4
                cache_key = (c_idx, w_idx, bounce_step, prog_bucket if show_wow_badge else 0)
                if cache_key not in overlay_cache:
                    overlay_rgba = np.array(
                        render_caption_overlay_rgba(
                            target_w,
                            target_h,
                            cue=active_cue,
                            active_word_idx=w_idx,
                            word_elapsed=w_elapsed,
                            caption_style=caption_style,
                            bounce_animation=bounce_animation,
                            show_wow_badge=show_wow_badge,
                            progress_ratio=t / duration,
                        )
                    )
                    if len(overlay_cache) > 256:
                        overlay_cache.clear()
                    overlay_cache[cache_key] = overlay_rgba
                composed = _alpha_composite_rgba_onto_bgr(composed, overlay_cache[cache_key])
            elif show_wow_badge:
                bar_key = (-1, -1, 0, prog_bucket)
                if bar_key not in overlay_cache:
                    overlay_cache[bar_key] = np.array(
                        build_progress_overlay_only(target_w, target_h, t / duration)
                    )
                composed = _alpha_composite_rgba_onto_bgr(composed, overlay_cache[bar_key])

            if proc.stdin:
                proc.stdin.write(composed.tobytes())

            if progress_cb and frame_idx % max(1, int(fps * 2)) == 0:
                pct = 72 + int(25 * (frame_idx / total_frames))
                progress_cb(min(97, pct), f"Rendering edited frames ({min(100, int(100 * frame_idx / total_frames))}%)...")

            frame_idx += 1
    finally:
        cap.release()
        if proc.stdin:
            proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        retcode = proc.wait()
        temp_silent_mp4.unlink(missing_ok=True)
        if work_clip != raw_clip_path and work_clip.exists():
            work_clip.unlink(missing_ok=True)
        if retcode != 0:
            raise RuntimeError(f"FFmpeg render failed (code {retcode}): {stderr_out[-800:]}")

    final_info = probe_video_info(output_clip_path)
    return {
        "output_path": str(output_clip_path),
        "duration_seconds": round(final_info["duration"], 2),
        "file_size_bytes": output_clip_path.stat().st_size if output_clip_path.exists() else 0,
        "width": target_w,
        "height": target_h,
        "cues_count": len(cues),
        "scenes_detected": len(scene_times),
    }
