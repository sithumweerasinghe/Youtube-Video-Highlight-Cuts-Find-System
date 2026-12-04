"""Advanced video editing pipeline: cinema framing, smooth OpenCV tracking, transitions, and FFmpeg."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw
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
    Use `auto-editor` to remove long awkward pauses while preserving natural speech continuity.
    """
    auto_editor_bin = shutil.which("auto-editor") or str(Path(settings.ffmpeg_bin).parent / "auto-editor")
    venv_ae = Path(__file__).resolve().parent.parent.parent / ".venv" / "bin" / "auto-editor"
    if venv_ae.exists():
        auto_editor_bin = str(venv_ae)

    cmd = [
        auto_editor_bin,
        str(input_path),
        "--margin",
        "0.28sec",
        "--edit",
        "audio:threshold=0.025",
        "--output",
        str(output_path),
        "--no-open",
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180)
        if proc.returncode == 0 and output_path.exists() and output_path.stat().st_size > 20_000:
            orig_info = probe_video_info(input_path)
            new_info = probe_video_info(output_path)
            if new_info["duration"] >= max(3.5, orig_info["duration"] * 0.55):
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


def _smooth_centers(raw_samples: list[tuple[int, float]], total_frames: int, fps: float, default_cx: float) -> list[float]:
    if not raw_samples:
        return [default_cx] * max(1, total_frames)
    sample_indices = np.array([s[0] for s in raw_samples], dtype=np.float64)
    sample_vals = np.array([s[1] for s in raw_samples], dtype=np.float64)
    frame_indices = np.arange(max(1, total_frames), dtype=np.float64)
    interp = np.interp(frame_indices, sample_indices, sample_vals)

    win = max(5, int(round(fps * 1.1)))
    if win % 2 == 0:
        win += 1
    sigma = max(1.5, win / 4.0)
    kx = np.arange(-(win // 2), win // 2 + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (kx / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(interp, win // 2, mode="edge")
    return np.convolve(padded, kernel, mode="valid").tolist()


def _detect_subject_center_motion_skin(
    small_bgr: np.ndarray,
    prev_gray: Optional[np.ndarray],
) -> tuple[Optional[float], np.ndarray]:
    """
    OpenCV-version-independent subject center estimator combining frame motion
    and upper-frame skin-tone saliency (no Haar XML required).
    """
    h, w = small_bgr.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY), (7, 7), 0)

    # Focus on upper 70% of frame where speaker head/torso typically sits
    upper_h = max(1, int(h * 0.72))
    ycrcb = cv2.cvtColor(small_bgr[:upper_h], cv2.COLOR_BGR2YCrCb)
    skin_mask = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127])).astype(np.float32)

    score_map = skin_mask * 0.65
    if prev_gray is not None:
        diff = cv2.absdiff(gray[:upper_h], prev_gray[:upper_h]).astype(np.float32)
        _, motion_mask = cv2.threshold(diff, 16.0, 255.0, cv2.THRESH_BINARY)
        score_map = score_map + motion_mask * 1.0

    col_weights = score_map.sum(axis=0)
    total_w = float(col_weights.sum())
    if total_w < 2500.0:
        return None, gray
    xs = np.arange(w, dtype=np.float32)
    cx = float((col_weights * xs).sum() / total_w)
    return cx, gray


def compute_smart_face_centers(video_path: Path, src_w: int, src_h: int, fps: float, total_frames: int) -> list[float]:
    """
    Gimbal-smooth speaker center tracking compatible with both OpenCV 5.x (FaceDetectorYN / motion+skin)
    and OpenCV 4.x (CascadeClassifier), using dead-zone hysteresis and Gaussian smoothing.
    """
    default_cx = src_w / 2.0
    if total_frames <= 0:
        return [default_cx]

    # Try OpenCV 4 CascadeClassifier if present, else OpenCV 5 FaceDetectorYN if model exists,
    # otherwise seamlessly use motion + skin saliency tracking.
    frontal = None
    profile = None
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        try:
            haar_dir = Path(cv2.data.haarcascades)
            f_path = haar_dir / "haarcascade_frontalface_default.xml"
            p_path = haar_dir / "haarcascade_profileface.xml"
            if f_path.exists():
                frontal = cv2.CascadeClassifier(str(f_path))
                if frontal.empty():
                    frontal = None
            if p_path.exists():
                profile = cv2.CascadeClassifier(str(p_path))
                if profile.empty():
                    profile = None
        except Exception:
            frontal = None
            profile = None

    yunet = None
    yunet_model = settings.data_dir / "models" / "face_detection_yunet_2023mar.onnx"
    if frontal is None and hasattr(cv2, "FaceDetectorYN"):
        if not yunet_model.exists():
            try:
                import urllib.request
                yunet_model.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(
                    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                    str(yunet_model),
                )
            except Exception:
                pass
        if yunet_model.exists() and yunet_model.stat().st_size > 50_000:
            try:
                small_w = 360
                small_h = max(1, int(src_h * (small_w / float(src_w))))
                yunet = cv2.FaceDetectorYN.create(str(yunet_model), "", (small_w, small_h), 0.65, 0.3, 10)
            except Exception:
                yunet = None

    cap = cv2.VideoCapture(str(video_path))
    sample_stride = max(1, int(round(fps / 5.0)))
    raw_samples: list[tuple[int, float]] = []
    last_cx = default_cx
    deadzone_px = src_w * 0.045
    prev_gray: Optional[np.ndarray] = None

    try:
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % sample_stride == 0:
                small_w = 360
                scale = small_w / float(src_w)
                small_h = max(1, int(src_h * scale))
                small = cv2.resize(frame, (small_w, small_h))

                detected_cx: Optional[float] = None

                if yunet is not None:
                    yunet.setInputSize((small_w, small_h))
                    _ok, faces = yunet.detect(small)
                    if faces is not None and len(faces) > 0:
                        sorted_f = sorted(faces, key=lambda f: float(f[2] * f[3]), reverse=True)[:2]
                        detected_cx = sum((float(f[0]) + float(f[2]) / 2.0) / scale for f in sorted_f) / len(sorted_f)
                elif frontal is not None:
                    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                    faces = frontal.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(22, 22))
                    if len(faces) == 0 and profile is not None:
                        faces = profile.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(22, 22))
                    if len(faces) > 0:
                        sorted_f = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[:2]
                        detected_cx = sum((f[0] + f[2] / 2.0) / scale for f in sorted_f) / len(sorted_f)

                if detected_cx is None:
                    small_cx, prev_gray = _detect_subject_center_motion_skin(small, prev_gray)
                    if small_cx is not None:
                        detected_cx = small_cx / scale

                if detected_cx is not None and abs(detected_cx - last_cx) > deadzone_px:
                    last_cx = 0.78 * last_cx + 0.22 * detected_cx

                raw_samples.append((idx, last_cx))
            idx += 1
    finally:
        cap.release()

    return _smooth_centers(raw_samples, total_frames, fps, default_cx)


@lru_cache(maxsize=16)
def _rounded_card_mask(w: int, h: int, radius: int) -> np.ndarray:
    """Cached soft rounded-rectangle alpha mask (float32 0..1) for Cinema Fit floating cards."""
    mask_img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask_img)
    draw.rounded_rectangle([(0, 0), (w - 1, h - 1)], radius=radius, fill=255)
    return (np.array(mask_img, dtype=np.float32) / 255.0)[:, :, None]


def _make_blurred_backdrop(frame_bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Fast ambient blurred backdrop (downscale -> blur -> upscale) for Cinema Fit & Blur Fit."""
    src_h, src_w = frame_bgr.shape[:2]
    bg_scale = max(target_w / src_w, target_h / src_h) * 1.06
    small_w = max(48, int(target_w / 6))
    small_h = max(48, int(target_h / 6))
    # Crop-fill into small canvas first, blur fast at low res, then resize cleanly
    crop_w = max(2, int(target_w / bg_scale))
    crop_h = max(2, int(target_h / bg_scale))
    x0 = max(0, (src_w - crop_w) // 2)
    y0 = max(0, (src_h - crop_h) // 2)
    cropped = frame_bgr[y0 : y0 + crop_h, x0 : x0 + crop_w]
    small = cv2.resize(cropped, (small_w, small_h), interpolation=cv2.INTER_AREA)
    blurred_small = cv2.GaussianBlur(small, (25, 25), 0)
    bg = cv2.resize(blurred_small, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return (bg.astype(np.float32) * 0.34).astype(np.uint8)


def _frame_to_aspect(
    frame_bgr: np.ndarray,
    target_w: int,
    target_h: int,
    *,
    crop_mode: str,
    center_x: float,
    zoom_factor: float = 1.0,
) -> np.ndarray:
    """
    Convert a BGR frame into target aspect ratio:
    - `cinema_fit`: Full uncropped frame inside a floating rounded card over blurred ambient backdrop (never crops sides!)
    - `blur_fit`: Full uncropped frame edge-to-edge over blurred ambient backdrop
    - `smart_face`: Smooth speaker-tracked full-bleed crop
    - `center_crop`: Centered full-bleed crop
    """
    src_h, src_w = frame_bgr.shape[:2]

    if crop_mode == "cinema_fit" and (src_w / max(1, src_h)) > (target_w / max(1, target_h)) * 1.08:
        bg = _make_blurred_backdrop(frame_bgr, target_w, target_h)
        margin_x = int(target_w * 0.04)
        max_fg_w = target_w - margin_x * 2
        max_fg_h = int(target_h * 0.54)

        fg_scale = min(max_fg_w / src_w, max_fg_h / src_h) * zoom_factor
        fg_w = min(max_fg_w, max(4, int(round(src_w * fg_scale))))
        fg_h = min(max_fg_h, max(4, int(round(src_h * fg_scale))))
        fg = cv2.resize(frame_bgr, (fg_w, fg_h), interpolation=cv2.INTER_LANCZOS4)

        # Center slightly above mid-screen so Hook Banner sits above and Captions sit below
        fx0 = (target_w - fg_w) // 2
        fy0 = max(int(target_h * 0.19), (target_h - fg_h) // 2 - int(target_h * 0.03))
        fy0 = min(target_h - fg_h - 10, fy0)

        # Subtle soft shadow around the floating video frame
        pad = 14
        sx0 = max(0, fx0 - pad)
        sy0 = max(0, fy0 - pad)
        sx1 = min(target_w, fx0 + fg_w + pad)
        sy1 = min(target_h, fy0 + fg_h + pad)
        bg[sy0:sy1, sx0:sx1] = (bg[sy0:sy1, sx0:sx1].astype(np.float32) * 0.55).astype(np.uint8)

        radius = min(28, fg_w // 12, fg_h // 12)
        mask = _rounded_card_mask(fg_w, fg_h, radius)
        roi = bg[fy0 : fy0 + fg_h, fx0 : fx0 + fg_w].astype(np.float32)
        blended = roi * (1.0 - mask) + fg.astype(np.float32) * mask
        bg[fy0 : fy0 + fg_h, fx0 : fx0 + fg_w] = np.clip(blended, 0, 255).astype(np.uint8)

        # Crisp subtle studio border around card
        cv2.rectangle(bg, (fx0, fy0), (fx0 + fg_w - 1, fy0 + fg_h - 1), (95, 115, 150), 1, cv2.LINE_AA)
        return bg

    if crop_mode in ("blur_fit", "cinema_fit"):
        bg = _make_blurred_backdrop(frame_bgr, target_w, target_h)
        fg_scale = min(target_w / src_w, target_h / src_h) * zoom_factor
        fg_w = min(target_w, max(2, int(src_w * fg_scale)))
        fg_h = min(target_h, max(2, int(src_h * fg_scale)))
        fg = cv2.resize(frame_bgr, (fg_w, fg_h), interpolation=cv2.INTER_LANCZOS4)
        fx0 = (target_w - fg_w) // 2
        fy0 = (target_h - fg_h) // 2
        bg[fy0 : fy0 + fg_h, fx0 : fx0 + fg_w] = fg
        return bg

    # Full-bleed crop (`smart_face` or `center_crop`)
    scale = max(target_w / src_w, target_h / src_h) * zoom_factor
    scaled_w = max(target_w, int(round(src_w * scale)))
    scaled_h = max(target_h, int(round(src_h * scale)))
    resized = cv2.resize(frame_bgr, (scaled_w, scaled_h), interpolation=cv2.INTER_LANCZOS4)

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


def _compute_smooth_transition_effects(
    t: float,
    duration: float,
    scene_times: list[float],
    *,
    transitions: bool,
    scene_detect: bool,
) -> tuple[float, float]:
    """
    Compute (zoom_factor, brightness_multiplier) with cosine easing for silky-smooth
    intro, scene transitions, and outro fades.
    """
    zoom = 1.0
    brightness = 1.0

    if transitions:
        intro_dur = min(0.40, duration * 0.15)
        outro_dur = min(0.35, duration * 0.15)
        if t < intro_dur and intro_dur > 0:
            p = t / intro_dur
            eased = 0.5 * (1.0 - math.cos(math.pi * p))
            brightness *= 0.2 + 0.8 * eased
            zoom = max(zoom, 1.0 + 0.035 * (1.0 - eased))
        elif duration - t < outro_dur and outro_dur > 0:
            p = max(0.0, (duration - t) / outro_dur)
            eased = 0.5 * (1.0 - math.cos(math.pi * p))
            brightness *= 0.25 + 0.75 * eased

    if scene_detect and scene_times:
        for st in scene_times:
            if st < 0.5:
                continue
            dt = t - st
            if 0.0 <= dt <= 0.55:
                # Smooth cosine pulse & gentle zoom settle across scene cut
                pulse = math.sin(math.pi * (dt / 0.55))
                zoom = max(zoom, 1.0 + 0.028 * pulse)
                if transitions and dt <= 0.18:
                    brightness *= 0.84 + 0.16 * (dt / 0.18)
                break

    return zoom, brightness


def edit_and_export_clip(
    raw_clip_path: Path,
    output_clip_path: Path,
    *,
    hook_data: dict[str, Any],
    transcript_text: str = "",
    aspect_ratio: str = "9:16",
    crop_mode: str = "cinema_fit",
    caption_language: str = "bilingual",
    caption_style: str = "bounce_pop",
    caption_scale: float = 1.0,
    caption_position: str = "bottom",
    bounce_animation: bool = True,
    show_hook_banner: bool = True,
    show_wow_badge: bool = True,
    transitions: bool = True,
    auto_cut_silence: bool = True,
    scene_detect: bool = True,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> dict[str, Any]:
    """
    Full studio editing pipeline:
    1. Optional silence trimming via `auto-editor`
    2. Scene cut detection via `PySceneDetect`
    3. Full-clip speech/transcript alignment via `faster-whisper` + YouTube transcript + Gemini
    4. `cinema_fit` (uncropped rounded card over blur) or gimbal-smooth `smart_face` tracking via `OpenCV`
    5. Animated Sinhala/English bounce captions, smooth transitions, and Hook Banner via `Pillow` + `libraqm`
    6. High-quality H.264/AAC encoding with audio loudness normalization & smooth audio fades via `FFmpeg`
    """
    work_clip = raw_clip_path
    if auto_cut_silence:
        if progress_cb:
            progress_cb(35, "Tightening silences with auto-editor...")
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
        target_w = src_w - (src_w % 2)
        target_h = src_h - (src_h % 2)

    if progress_cb:
        progress_cb(48, "Generating full-clip Sinhala & English spoken captions...")

    cues = build_clip_captions(
        work_clip,
        caption_language=caption_language,
        hook_en=hook_data.get("hook_en", ""),
        hook_si=hook_data.get("hook_si", ""),
        summary_en=hook_data.get("summary_en", ""),
        summary_si=hook_data.get("summary_si", ""),
        fallback_caption_en=hook_data.get("caption_en", ""),
        fallback_caption_si=hook_data.get("caption_si", ""),
        transcript_text=transcript_text,
        hook_start_sec=int(hook_data.get("start_seconds") or 0),
        hook_end_sec=int(hook_data.get("end_seconds") or 0),
        clip_duration=duration,
    )

    scene_times = detect_scene_cut_times(work_clip) if scene_detect else []

    if crop_mode == "smart_face" and aspect_ratio != "original":
        if progress_cb:
            progress_cb(62, "Tracking speaker smoothly with OpenCV...")
        centers = compute_smart_face_centers(work_clip, src_w, src_h, fps, total_frames)
    else:
        centers = [src_w / 2.0] * total_frames

    if progress_cb:
        progress_cb(72, "Rendering transitions, Sinhala bounce captions & studio framing...")

    hook_banner_duration = min(4.8, duration * 0.55)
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
            opacity=1.0,
        )
    )

    overlay_cache: dict[tuple[int, int, int, int], np.ndarray] = {}

    af_chain = "loudnorm=I=-14:TP=-1.5:LRA=11"
    if transitions and duration > 1.2:
        fade_out_start = max(0.3, duration - 0.32)
        af_chain += f",afade=t=in:st=0:d=0.22,afade=t=out:st={fade_out_start:.2f}:d=0.30"

    encode_cmd = [
        settings.ffmpeg_bin,
        "-y",
        "-nostats",
        "-loglevel",
        "error",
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
        af_chain,
        "-shortest",
        "-movflags",
        "+faststart",
        str(output_clip_path),
    ]

    ffmpeg_err_log = settings.temp_dir / f"{output_clip_path.stem}_ffmpeg.log"
    cap = cv2.VideoCapture(str(work_clip))
    err_fh = ffmpeg_err_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        encode_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=err_fh,
    )

    frame_idx = 0
    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            t = frame_idx / fps
            cx = centers[min(frame_idx, len(centers) - 1)]

            zoom_factor, brightness = _compute_smooth_transition_effects(
                t,
                duration,
                scene_times,
                transitions=transitions,
                scene_detect=scene_detect,
            )

            composed = _frame_to_aspect(
                frame_bgr,
                target_w,
                target_h,
                crop_mode=crop_mode,
                center_x=cx,
                zoom_factor=zoom_factor,
            )

            if brightness < 0.995:
                composed = np.clip(composed.astype(np.float32) * brightness, 0, 255).astype(np.uint8)

            # Hook Banner with bounce entrance and smooth fade-out exit
            if show_hook_banner and t <= hook_banner_duration:
                fade_tail = hook_banner_duration - t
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
                            opacity=1.0,
                        )
                    )
                elif transitions and fade_tail < 0.36:
                    op = max(0.0, min(1.0, fade_tail / 0.36))
                    banner_rgba = np.array(
                        render_hook_banner_rgba(
                            target_w,
                            target_h,
                            hook_en=hook_data.get("hook_en", ""),
                            hook_si=hook_data.get("hook_si", ""),
                            wow_factor_en=hook_data.get("wow_factor_en", ""),
                            wow_factor_si=hook_data.get("wow_factor_si", ""),
                            caption_language=caption_language,
                            bounce_animation=False,
                            elapsed=1.0,
                            opacity=op,
                        )
                    )
                else:
                    banner_rgba = static_banner_rgba
                composed = _alpha_composite_rgba_onto_bgr(composed, banner_rgba)

            # Full-clip Animated Sinhala / English Bounce Captions + Retention Progress Bar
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
                            caption_scale=caption_scale,
                            caption_position=caption_position,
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
        retcode = proc.wait()
        err_fh.close()
        stderr_out = ffmpeg_err_log.read_text(encoding="utf-8", errors="replace") if ffmpeg_err_log.exists() else ""
        ffmpeg_err_log.unlink(missing_ok=True)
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


def generate_live_preview_png(
    source_image_bgr: np.ndarray,
    output_png_path: Path,
    *,
    hook_data: dict[str, Any],
    aspect_ratio: str = "9:16",
    crop_mode: str = "cinema_fit",
    caption_language: str = "bilingual",
    caption_style: str = "bounce_pop",
    caption_scale: float = 1.0,
    caption_position: str = "bottom",
    bounce_animation: bool = True,
    show_hook_banner: bool = True,
    show_wow_badge: bool = True,
) -> Path:
    """Render an authentic WYSIWYG PNG frame using the exact framing and caption engines."""
    src_h, src_w = source_image_bgr.shape[:2]
    if aspect_ratio in ASPECT_DIMENSIONS:
        full_w, full_h = ASPECT_DIMENSIONS[aspect_ratio]
    else:
        full_w, full_h = src_w - (src_w % 2), src_h - (src_h % 2)

    composed = _frame_to_aspect(
        source_image_bgr,
        full_w,
        full_h,
        crop_mode=crop_mode,
        center_x=src_w / 2.0,
        zoom_factor=1.0,
    )

    if show_hook_banner:
        banner = np.array(
            render_hook_banner_rgba(
                full_w,
                full_h,
                hook_en=hook_data.get("hook_en", "This changes everything!"),
                hook_si=hook_data.get("hook_si", "මේක හැමදේම වෙනස් කරනවා!"),
                wow_factor_en=hook_data.get("wow_factor_en", ""),
                wow_factor_si=hook_data.get("wow_factor_si", ""),
                caption_language=caption_language,
                bounce_animation=bounce_animation,
                elapsed=0.6,
            )
        )
        composed = _alpha_composite_rgba_onto_bgr(composed, banner)

    sample_en = re.sub(r"\s*#\S+", "", hook_data.get("caption_en") or "Stop scrolling and watch this right now!").strip()
    sample_si = re.sub(r"\s*#\S+", "", hook_data.get("caption_si") or "මෙම සුපිරි කොටස දැන්ම බලන්න!").strip()
    if caption_language == "sinhala":
        p_txt, s_txt = sample_si, ""
    elif caption_language == "bilingual":
        p_txt, s_txt = sample_si, sample_en
    else:
        p_txt, s_txt = sample_en, ""

    p_words = [{"word": w} for w in p_txt.split()[:6]]
    cue = {
        "primary_text": " ".join(w["word"] for w in p_words),
        "secondary_text": " ".join(s_txt.split()[:8]),
        "words": p_words,
    }
    cap_rgba = np.array(
        render_caption_overlay_rgba(
            full_w,
            full_h,
            cue=cue,
            active_word_idx=min(1, max(0, len(p_words) - 1)),
            word_elapsed=0.06,
            caption_style=caption_style,
            caption_scale=caption_scale,
            caption_position=caption_position,
            bounce_animation=bounce_animation,
            show_wow_badge=show_wow_badge,
            progress_ratio=0.42,
        )
    )
    composed = _alpha_composite_rgba_onto_bgr(composed, cap_rgba)

    # Scale preview down cleanly to max 720px height for snappy web UI loading
    scale_out = min(1.0, 720.0 / max(1, full_h))
    if scale_out < 1.0:
        composed = cv2.resize(
            composed,
            (max(2, int(full_w * scale_out)), max(2, int(full_h * scale_out))),
            interpolation=cv2.INTER_AREA,
        )
    cv2.imwrite(str(output_png_path), composed)
    return output_png_path
