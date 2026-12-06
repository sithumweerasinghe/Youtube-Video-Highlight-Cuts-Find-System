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
from app.services.audio_service import build_studio_audio_mix
from app.services.broll_service import (
    BrollClipPlayer,
    composite_broll_onto_frame,
    plan_broll_moments,
    resolve_broll_asset,
)
from app.services.caption_renderer import (
    build_progress_overlay_only,
    render_caption_overlay_rgba,
    render_hook_banner_rgba,
)
from app.services.transcriber import build_clip_captions, extract_wav_audio, get_whisper_model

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
        "0.32sec",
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


def _find_rms_pause_after(wav_path: Path, nominal_duration: float, total_duration: float) -> Optional[float]:
    """Fallback pause detector: find first quiet vocal valley after nominal_duration - 0.3s."""
    import wave

    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        win = max(1, int(sr * 0.05))  # 50ms chunks
        n_chunks = len(samples) // win
        if n_chunks < 10:
            return None
        rms = np.sqrt(np.mean(samples[: n_chunks * win].reshape(n_chunks, win) ** 2, axis=1))
        med = float(np.median(rms[rms > 0.005])) if np.any(rms > 0.005) else float(np.mean(rms))
        thresh = max(0.008, med * 0.28)
        start_chunk = max(0, int((nominal_duration - 0.3) / 0.05))
        quiet_run = 0
        for c_idx in range(start_chunk, n_chunks):
            if rms[c_idx] <= thresh:
                quiet_run += 1
                if quiet_run >= 4:  # >= 200ms pause
                    return min(total_duration, (c_idx - 2) * 0.05 + 0.25)
            else:
                quiet_run = 0
    except Exception:
        return None
    return None


def snap_clip_to_complete_sentence_end(
    raw_clip_path: Path,
    nominal_duration: float,
    output_path: Path,
) -> Path:
    """
    Prevent clips from cutting off mid-sentence: inspect the trailing audio around
    `nominal_duration` (+5s safety tail) and trim right after the speaker completes
    their final sentence or reaches a natural speech pause.
    """
    info = probe_video_info(raw_clip_path)
    total_dur = float(info["duration"] or 0.0)
    if total_dur <= nominal_duration + 0.35 or nominal_duration < 4.0:
        shutil.copy2(raw_clip_path, output_path)
        return output_path

    snapped_end = nominal_duration
    tail_wav = settings.temp_dir / f"{raw_clip_path.stem}_tail16k.wav"
    try:
        extract_wav_audio(raw_clip_path, tail_wav, normalize=True)
        chosen: Optional[float] = None

        try:
            model = get_whisper_model()
            segs, _ = model.transcribe(
                str(tail_wav),
                word_timestamps=True,
                vad_filter=False,
                condition_on_previous_text=True,
            )
            words: list[tuple[float, float, str]] = []
            for seg in segs:
                seg_words = getattr(seg, "words", None) or []
                for w in seg_words:
                    wt = (w.word or "").strip()
                    if wt:
                        words.append((float(w.start), float(w.end), wt))

            if words:
                # 1. Prefer explicit sentence-ending punctuation near/after nominal_duration
                for ws, we, wt in words:
                    if we >= nominal_duration - 1.0 and wt.rstrip("\"'”’").endswith((".", "?", "!", "।")):
                        chosen = min(total_dur, we + 0.32)
                        break
                # 2. Else find first natural pause gap (>= 0.26s) after nominal_duration - 0.5s
                if chosen is None:
                    for i in range(len(words) - 1):
                        cur_end = words[i][1]
                        nxt_start = words[i + 1][0]
                        if cur_end >= nominal_duration - 0.5 and (nxt_start - cur_end) >= 0.26:
                            chosen = min(total_dur, cur_end + 0.28)
                            break
                # 3. Else if the speaker finished talking before the tail ended
                if chosen is None and words[-1][1] < total_dur - 0.35 and words[-1][1] >= nominal_duration - 1.5:
                    chosen = min(total_dur, words[-1][1] + 0.30)
        except Exception:
            chosen = None

        if chosen is None:
            chosen = _find_rms_pause_after(tail_wav, nominal_duration, total_dur)

        if chosen is not None:
            snapped_end = max(max(4.0, nominal_duration - 1.5), min(total_dur, chosen))
    finally:
        tail_wav.unlink(missing_ok=True)

    cmd = [
        settings.ffmpeg_bin,
        "-y",
        "-nostats",
        "-loglevel",
        "error",
        "-i",
        str(raw_clip_path),
        "-t",
        f"{snapped_end:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        str(output_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return output_path


def detect_scene_cut_times(video_path: Path) -> list[float]:
    """Use PySceneDetect ContentDetector to identify scene transition timestamps."""
    try:
        scene_list = detect(str(video_path), ContentDetector(threshold=27.0))
        return [float(start.get_seconds()) for start, _end in scene_list]
    except Exception:
        return []


def _smooth_segment(vals: list[float], fps: float) -> list[float]:
    if len(vals) <= 3:
        return vals
    win = max(5, min(len(vals), int(round(fps * 0.9))))
    if win % 2 == 0:
        win -= 1
    if win < 3:
        return vals
    sigma = max(1.2, win / 4.0)
    kx = np.arange(-(win // 2), win // 2 + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (kx / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(np.array(vals, dtype=np.float64), win // 2, mode="edge")
    return np.convolve(padded, kernel, mode="valid").tolist()


def _build_piecewise_smooth_centers(
    raw_samples: list[tuple[int, float, bool]],
    total_frames: int,
    fps: float,
    default_cx: float,
) -> tuple[list[float], list[float]]:
    """
    Interpolate & Gaussian-smooth per-frame camera X centers within each continuous shot/speaker
    segment, while snapping cleanly at speaker switches and returning switch timestamps.
    """
    if not raw_samples:
        return [default_cx] * max(1, total_frames), []

    switch_times: list[float] = []
    # Split raw_samples into segments whenever is_jump == True
    segments: list[list[tuple[int, float]]] = [[]]
    for frame_i, cx, is_jump in raw_samples:
        if is_jump and segments[-1]:
            switch_times.append(frame_i / max(1.0, fps))
            segments.append([(frame_i, cx)])
        else:
            segments[-1].append((frame_i, cx))

    centers = [default_cx] * max(1, total_frames)
    for seg_idx, seg in enumerate(segments):
        start_f = seg[0][0] if seg_idx > 0 else 0
        end_f = (segments[seg_idx + 1][0][0] - 1) if (seg_idx + 1 < len(segments)) else (total_frames - 1)
        if end_f < start_f:
            continue
        s_indices = np.array([p[0] for p in seg], dtype=np.float64)
        s_vals = np.array([p[1] for p in seg], dtype=np.float64)
        f_indices = np.arange(start_f, end_f + 1, dtype=np.float64)
        interp = np.interp(f_indices, s_indices, s_vals).tolist()
        smoothed = _smooth_segment(interp, fps)
        for offset, val in enumerate(smoothed):
            if start_f + offset < total_frames:
                centers[start_f + offset] = val

    return centers, switch_times


def _extract_mouth_patch(small_bgr: np.ndarray, face_row: np.ndarray) -> Optional[np.ndarray]:
    """Extract a lighting-normalized 32x20 grayscale mouth patch using YuNet mouth landmarks."""
    sh, sw = small_bgr.shape[:2]
    fx, fy, fw, fh = float(face_row[0]), float(face_row[1]), float(face_row[2]), float(face_row[3])
    mrx, mry = float(face_row[10]), float(face_row[11])
    mlx, mly = float(face_row[12]), float(face_row[13])

    mcx = (mrx + mlx) / 2.0
    mcy = (mry + mly) / 2.0
    if mcx <= 0 or mcy <= 0:
        mcx = fx + fw * 0.5
        mcy = fy + fh * 0.74

    rw = max(12.0, fw * 0.44)
    rh = max(8.0, fh * 0.26)
    x0 = max(0, int(round(mcx - rw / 2.0)))
    y0 = max(0, int(round(mcy - rh / 2.0)))
    x1 = min(sw, int(round(mcx + rw / 2.0)))
    y1 = min(sh, int(round(mcy + rh / 2.0)))
    if x1 - x0 < 6 or y1 - y0 < 4:
        return None

    patch = cv2.cvtColor(small_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    patch = cv2.resize(patch, (32, 20), interpolation=cv2.INTER_AREA).astype(np.float32)
    patch -= float(patch.mean())
    return patch


def _load_yunet_detector(src_w: int, src_h: int) -> Optional[Any]:
    if not hasattr(cv2, "FaceDetectorYN"):
        return None
    yunet_model = settings.data_dir / "models" / "face_detection_yunet_2023mar.onnx"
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
            return cv2.FaceDetectorYN.create(str(yunet_model), "", (small_w, small_h), 0.62, 0.3, 10)
        except Exception:
            return None
    return None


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


def track_active_speaker(
    video_path: Path, src_w: int, src_h: int, fps: float, total_frames: int
) -> tuple[list[float], list[float]]:
    """
    Multi-person active speaker tracker:
    - Detects all faces (e.g., 2-3+ people in a podcast) with OpenCV YuNet
    - Measures mouth-landmark lip activity per person slot
    - Locks onto the speaking person with hysteresis & emits clean cut points when speakers switch
    """
    default_cx = src_w / 2.0
    if total_frames <= 0:
        return [default_cx], []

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

    yunet = _load_yunet_detector(src_w, src_h)

    cap = cv2.VideoCapture(str(video_path))
    sample_stride = max(1, int(round(fps / 6.0)))
    raw_samples: list[tuple[int, float, bool]] = []
    last_cx = default_cx
    deadzone_px = src_w * 0.04
    jump_threshold_px = src_w * 0.16
    prev_gray: Optional[np.ndarray] = None

    # Speaker slots for multi-person tracking
    slots: list[dict[str, Any]] = []
    next_slot_id = 1
    active_slot_id: Optional[int] = None
    challenger_id: Optional[int] = None
    challenger_streak = 0

    try:
        idx = 0
        sample_step = 0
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
                is_jump = False

                if yunet is not None:
                    yunet.setInputSize((small_w, small_h))
                    _ok, faces = yunet.detect(small)
                    if faces is not None and len(faces) > 0:
                        # Update speaker slots using mouth landmark motion
                        current_frame_slots: list[dict[str, Any]] = []
                        match_tol = max(src_w * 0.11, 60.0)

                        for f in faces:
                            fcx = (float(f[0]) + float(f[2]) / 2.0) / scale
                            farea = float(f[2] * f[3]) / (scale * scale)
                            mouth = _extract_mouth_patch(small, f)

                            best_slot = None
                            best_dist = 1e9
                            for s in slots:
                                d = abs(s["cx"] - fcx)
                                if d < match_tol and d < best_dist:
                                    best_dist = d
                                    best_slot = s

                            if best_slot is None:
                                best_slot = {
                                    "id": next_slot_id,
                                    "cx": fcx,
                                    "area": farea,
                                    "prev_mouth": mouth,
                                    "speaking_ema": 0.0,
                                    "last_step": sample_step,
                                }
                                next_slot_id += 1
                                slots.append(best_slot)
                            else:
                                activity = 0.0
                                if mouth is not None and best_slot["prev_mouth"] is not None:
                                    activity = float(np.mean(np.abs(mouth - best_slot["prev_mouth"])))
                                best_slot["prev_mouth"] = mouth
                                best_slot["cx"] = 0.72 * best_slot["cx"] + 0.28 * fcx
                                best_slot["area"] = farea
                                best_slot["speaking_ema"] = 0.62 * best_slot["speaking_ema"] + 0.38 * activity
                                best_slot["last_step"] = sample_step

                            current_frame_slots.append(best_slot)

                        # Decay slots not seen recently and prune very stale slots
                        slots = [s for s in slots if sample_step - s["last_step"] <= 12]

                        if len(current_frame_slots) == 1:
                            chosen = current_frame_slots[0]
                            active_slot_id = chosen["id"]
                            challenger_id = None
                            challenger_streak = 0
                            detected_cx = chosen["cx"]
                        else:
                            # Multi-person shot: find best active speaker
                            active_slot = next((s for s in current_frame_slots if s["id"] == active_slot_id), None)
                            top_speaker = max(current_frame_slots, key=lambda s: (s["speaking_ema"], s["area"]))

                            if active_slot is None:
                                chosen = top_speaker
                                active_slot_id = chosen["id"]
                                challenger_id = None
                                challenger_streak = 0
                            else:
                                active_score = active_slot["speaking_ema"]
                                top_score = top_speaker["speaking_ema"]
                                if (
                                    top_speaker["id"] != active_slot["id"]
                                    and top_score > active_score * 1.25 + 1.2
                                ):
                                    if challenger_id == top_speaker["id"]:
                                        challenger_streak += 1
                                    else:
                                        challenger_id = top_speaker["id"]
                                        challenger_streak = 1

                                    if challenger_streak >= 3:
                                        chosen = top_speaker
                                        active_slot_id = chosen["id"]
                                        challenger_id = None
                                        challenger_streak = 0
                                    else:
                                        chosen = active_slot
                                else:
                                    challenger_id = None
                                    challenger_streak = 0
                                    chosen = active_slot

                            detected_cx = chosen["cx"]

                elif frontal is not None:
                    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                    faces = frontal.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(22, 22))
                    if len(faces) == 0 and profile is not None:
                        faces = profile.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(22, 22))
                    if len(faces) > 0:
                        best_f = max(faces, key=lambda f: f[2] * f[3])
                        detected_cx = (best_f[0] + best_f[2] / 2.0) / scale

                if detected_cx is None:
                    small_cx, prev_gray = _detect_subject_center_motion_skin(small, prev_gray)
                    if small_cx is not None:
                        detected_cx = small_cx / scale

                if detected_cx is not None:
                    diff = abs(detected_cx - last_cx)
                    if diff > jump_threshold_px and raw_samples:
                        # Instant snap to new speaker + trigger smooth cross-dissolve transition!
                        last_cx = detected_cx
                        is_jump = True
                    elif diff > deadzone_px:
                        last_cx = 0.78 * last_cx + 0.22 * detected_cx

                raw_samples.append((idx, last_cx, is_jump))
                sample_step += 1
            idx += 1
    finally:
        cap.release()

    return _build_piecewise_smooth_centers(raw_samples, total_frames, fps, default_cx)


def compute_smart_face_centers(video_path: Path, src_w: int, src_h: int, fps: float, total_frames: int) -> list[float]:
    """Return smooth per-frame speaker X centers (tracking the active speaking person)."""
    centers, _switches = track_active_speaker(video_path, src_w, src_h, fps, total_frames)
    return centers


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
    vertical_offset_ratio: float = 0.0,
    polish: bool = True,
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
        if polish:
            soft = cv2.GaussianBlur(fg, (0, 0), 1.3)
            fg = cv2.addWeighted(fg, 1.12, soft, -0.12, 0)

        # Center slightly above mid-screen, gliding smoothly downward during floating PiP B-roll
        fx0 = (target_w - fg_w) // 2
        base_fy0 = max(int(target_h * 0.19), (target_h - fg_h) // 2 - int(target_h * 0.03))
        fy0 = base_fy0 + int(round(target_h * vertical_offset_ratio))
        fy0 = max(int(target_h * 0.06), min(target_h - fg_h - int(target_h * 0.14), fy0))

        radius = min(28, fg_w // 12, fg_h // 12)
        mask = _rounded_card_mask(fg_w, fg_h, radius)

        # Feathered Gaussian rounded drop shadow behind speaker card
        pad = 20
        sx0 = max(0, fx0 - pad)
        sy0 = max(0, fy0 - pad)
        sx1 = min(target_w, fx0 + fg_w + pad)
        sy1 = min(target_h, fy0 + fg_h + pad)
        sh_h, sh_w = sy1 - sy0, sx1 - sx0
        if sh_h > 0 and sh_w > 0:
            sh_canvas = np.zeros((sh_h, sh_w, 1), dtype=np.float32)
            ox = fx0 - sx0
            oy = (fy0 - sy0) + 6
            ey = min(sh_h, oy + fg_h)
            ex = min(sh_w, ox + fg_w)
            if ey > oy and ex > ox:
                sh_canvas[oy:ey, ox:ex] = mask[: ey - oy, : ex - ox]
            sh_blur = cv2.GaussianBlur(sh_canvas[:, :, 0], (31, 31), 9.0)[:, :, None] * 0.50
            bg[sy0:sy1, sx0:sx1] = np.clip(bg[sy0:sy1, sx0:sx1].astype(np.float32) * (1.0 - sh_blur), 0, 255).astype(np.uint8)

        roi = bg[fy0 : fy0 + fg_h, fx0 : fx0 + fg_w].astype(np.float32)
        blended = roi * (1.0 - mask) + fg.astype(np.float32) * mask
        bg[fy0 : fy0 + fg_h, fx0 : fx0 + fg_w] = np.clip(blended, 0, 255).astype(np.uint8)

        # Crisp rounded edge highlight matching the exact card corner radius
        border_img = Image.new("RGBA", (fg_w, fg_h), (0, 0, 0, 0))
        bdraw = ImageDraw.Draw(border_img)
        bdraw.rounded_rectangle([(0, 0), (fg_w - 1, fg_h - 1)], radius=radius, outline=(145, 175, 220, 175), width=2)
        bg[fy0 : fy0 + fg_h, fx0 : fx0 + fg_w] = _alpha_composite_rgba_onto_bgr(
            bg[fy0 : fy0 + fg_h, fx0 : fx0 + fg_w],
            np.array(border_img),
        )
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
    cropped = resized[y0 : y0 + target_h, x0 : x0 + target_w]
    if polish:
        soft = cv2.GaussianBlur(cropped, (0, 0), 1.3)
        cropped = cv2.addWeighted(cropped, 1.10, soft, -0.10, 0)
    return cropped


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
    intro, documentary micro-push, scene transitions, and outro fades.
    """
    zoom = 1.0
    brightness = 1.0

    if transitions:
        # Gentle continuous documentary breathing push-in/out so speaker stays dynamic
        zoom = 1.0 + 0.014 * (0.5 - 0.5 * math.cos(2.0 * math.pi * (t / 7.5)))
        intro_dur = min(0.42, duration * 0.15)
        outro_dur = min(0.38, duration * 0.15)
        if t < intro_dur and intro_dur > 0:
            p = t / intro_dur
            eased = 0.5 * (1.0 - math.cos(math.pi * p))
            brightness *= 0.18 + 0.82 * eased
            zoom = max(zoom, 1.0 + 0.055 * (1.0 - eased))
        elif duration - t < outro_dur and outro_dur > 0:
            p = max(0.0, (duration - t) / outro_dur)
            eased = 0.5 * (1.0 - math.cos(math.pi * p))
            brightness *= 0.22 + 0.78 * eased

    if scene_detect and scene_times:
        for st in scene_times:
            if st < 0.5:
                continue
            dt = t - st
            if 0.0 <= dt <= 0.55:
                # Smooth cosine pulse & gentle zoom settle across scene cut
                pulse = math.sin(math.pi * (dt / 0.55))
                zoom = max(zoom, 1.0 + 0.032 * pulse)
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
    caption_font: str = "modern_sans",
    caption_scale: float = 1.0,
    caption_position: str = "bottom",
    bounce_animation: bool = True,
    show_hook_banner: bool = False,
    show_wow_badge: bool = True,
    transitions: bool = True,
    auto_cut_silence: bool = True,
    scene_detect: bool = True,
    smart_end_snap: bool = True,
    voice_enhance: bool = False,
    bg_music: str = "none",
    bg_music_volume: float = 0.12,
    sfx_enabled: bool = False,
    sfx_intro_whoosh: bool = False,
    sfx_transition_whoosh: bool = False,
    sfx_caption_pop: bool = False,
    sfx_hook_chime: bool = False,
    sfx_volume: float = 0.28,
    auto_broll: bool = True,
    broll_style: str = "smart_mix",
    broll_moments: Optional[list[dict[str, Any]]] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> dict[str, Any]:
    """
    Full studio editing pipeline:
    1. Smart complete-sentence end snapping (prevents mid-word / mid-sentence cutoffs)
    2. Optional silence trimming via `auto-editor`
    3. Scene cut detection via `PySceneDetect`
    4. Full-clip speech/transcript alignment via `faster-whisper` + YouTube transcript + Gemini
    5. `cinema_fit` (uncropped rounded card over blur) or multi-speaker active `smart_face` tracking
    6. Animated Sinhala/English bounce captions, smooth transitions & SFX + purified podcast audio
    """
    work_clip = raw_clip_path
    snapped_clip: Optional[Path] = None
    ae_clip: Optional[Path] = None

    raw_info = probe_video_info(raw_clip_path)
    hook_start = int(hook_data.get("start_seconds") or 0)
    hook_end = int(hook_data.get("end_seconds") or 0)
    nominal_dur = float(max(0, hook_end - hook_start)) if hook_end > hook_start else float(raw_info["duration"])
    if smart_end_snap and raw_info["duration"] > nominal_dur + 0.45 and nominal_dur >= 4.0:
        if progress_cb:
            progress_cb(25, "Aligning clip ending to complete sentence boundary...")
        snapped_clip = settings.temp_dir / f"{raw_clip_path.stem}_snapped.mp4"
        work_clip = snap_clip_to_complete_sentence_end(raw_clip_path, nominal_dur, snapped_clip)

    if auto_cut_silence:
        if progress_cb:
            progress_cb(35, "Tightening silences with auto-editor...")
        ae_clip = settings.temp_dir / f"{raw_clip_path.stem}_autocut.mp4"
        work_clip = run_auto_editor_silence_cut(work_clip, ae_clip)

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
    speaker_switches: list[float] = []

    if crop_mode == "smart_face" and aspect_ratio != "original":
        if progress_cb:
            progress_cb(62, "Tracking active speaking face with OpenCV YuNet...")
        centers, speaker_switches = track_active_speaker(work_clip, src_w, src_h, fps, total_frames)
    else:
        centers = [src_w / 2.0] * total_frames

    dissolve_points = sorted(set(speaker_switches + [st for st in scene_times if st >= 0.5])) if transitions else []

    # Plan & resolve context-aware visual B-roll cutaways (e.g. Sri Lanka visual when talking about Sri Lanka)
    broll_players: list[dict[str, Any]] = []
    broll_sfx_times: list[float] = []
    if auto_broll and duration >= 5.0:
        if progress_cb:
            progress_cb(58, "Planning & fetching context-aware visual B-roll cutaways...")
        planned = broll_moments if (broll_moments and len(broll_moments) > 0) else plan_broll_moments(
            cues=cues,
            clip_duration=duration,
            hook_en=hook_data.get("hook_en", ""),
            hook_si=hook_data.get("hook_si", ""),
            max_moments=5,
        )
        used_broll_urls: set[str] = set()
        for idx, m in enumerate(planned):
            st = float(m.get("start") or 0.0)
            en = min(duration - 0.25, float(m.get("end") or st + 2.8))
            if en - st < 1.2:
                continue
            asset = resolve_broll_asset(m, used_urls=used_broll_urls)
            player = BrollClipPlayer(asset, broll_idx=idx)
            # Line-by-line seamless full-screen cutaways by default (no pop-up box over speaker)
            layout_mode = "full_cutaway" if broll_style in ("smart_mix", "full_cutaway") else broll_style
            broll_players.append(
                {
                    "start": st,
                    "end": en,
                    "layout": layout_mode,
                    "player": player,
                }
            )
            broll_sfx_times.append(st)

    if progress_cb:
        if not voice_enhance and bg_music == "none" and not sfx_enabled:
            progress_cb(68, "Preparing original clean video audio track...")
        else:
            progress_cb(68, "Mixing custom audio & optional effects...")

    mixed_audio_wav = settings.temp_dir / f"{output_clip_path.stem}_mix.wav"
    cue_starts = [float(c["start"]) for c in cues]
    all_sfx_transitions = sorted(set(dissolve_points + broll_sfx_times))
    build_studio_audio_mix(
        work_clip,
        mixed_audio_wav,
        duration=duration,
        voice_enhance=voice_enhance,
        transitions=transitions,
        bg_music=bg_music,
        bg_music_volume=bg_music_volume,
        sfx_enabled=sfx_enabled,
        sfx_intro_whoosh=sfx_intro_whoosh,
        sfx_transition_whoosh=sfx_transition_whoosh,
        sfx_caption_pop=sfx_caption_pop,
        sfx_hook_chime=sfx_hook_chime,
        sfx_volume=sfx_volume,
        cue_start_times=cue_starts,
        transition_times=all_sfx_transitions,
    )

    if progress_cb:
        progress_cb(72, "Rendering transitions, AI B-roll & Sinhala bounce captions...")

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
            caption_font=caption_font,
            bounce_animation=bounce_animation,
            elapsed=1.0,
            opacity=1.0,
        )
    )

    overlay_cache: dict[tuple[int, int, int, int], np.ndarray] = {}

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
        str(mixed_audio_wav),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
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
    prev_base_frame: Optional[np.ndarray] = None
    dissolve_snapshot: Optional[np.ndarray] = None
    dissolve_start_t: float = -10.0
    dissolve_dur: float = 0.26
    triggered_switches: set[float] = set()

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
                dissolve_points if dissolve_points else scene_times,
                transitions=transitions,
                scene_detect=scene_detect or bool(speaker_switches),
            )

            # Smoothly glide Cinema Fit speaker frame down when a top PiP B-roll card enters so there is zero face overlap
            v_shift_ratio = 0.0
            for bp in broll_players:
                if bp["layout"] == "pip_card" and (bp["start"] - 0.15) <= t <= (bp["end"] + 0.15):
                    st_b, en_b = bp["start"], bp["end"]
                    if t < st_b + 0.30:
                        p_b = max(0.0, min(1.0, (t - (st_b - 0.15)) / 0.45))
                    elif t > en_b - 0.25:
                        p_b = max(0.0, min(1.0, ((en_b + 0.15) - t) / 0.40))
                    else:
                        p_b = 1.0
                    eased_b = 0.5 * (1.0 - math.cos(math.pi * p_b))
                    v_shift_ratio = 0.095 * eased_b
                    break

            composed = _frame_to_aspect(
                frame_bgr,
                target_w,
                target_h,
                crop_mode=crop_mode,
                center_x=cx,
                zoom_factor=zoom_factor,
                vertical_offset_ratio=v_shift_ratio,
                polish=transitions,
            )

            # Smooth cross-dissolve transition when switching speakers or across scene cuts
            if transitions and dissolve_points:
                for sw_t in dissolve_points:
                    if sw_t not in triggered_switches and t >= sw_t:
                        triggered_switches.add(sw_t)
                        if frame_idx > 0 and prev_base_frame is not None:
                            dissolve_snapshot = prev_base_frame
                            dissolve_start_t = t
                        break
                if dissolve_snapshot is not None:
                    dt_d = t - dissolve_start_t
                    if 0.0 <= dt_d < dissolve_dur:
                        alpha = 0.5 * (1.0 - math.cos(math.pi * (dt_d / dissolve_dur)))
                        blended = cv2.addWeighted(dissolve_snapshot, 1.0 - alpha, composed, alpha, 0)
                        mid_blur = math.sin(math.pi * alpha) * 4.0
                        if mid_blur >= 0.8:
                            blended = cv2.GaussianBlur(blended, (0, 0), mid_blur)
                        composed = blended
                    else:
                        dissolve_snapshot = None

            prev_base_frame = composed

            if brightness < 0.995:
                composed = np.clip(composed.astype(np.float32) * brightness, 0, 255).astype(np.uint8)

            # Animated AI B-Roll / Google Flow Cutaway (when speaker talks about a topic like Sri Lanka)
            for bp in broll_players:
                if bp["start"] <= t <= bp["end"]:
                    composed = composite_broll_onto_frame(
                        composed,
                        bp["player"],
                        t=t,
                        start=bp["start"],
                        end=bp["end"],
                        layout_mode=bp["layout"],
                        rounded_mask_fn=_rounded_card_mask,
                        alpha_comp_fn=_alpha_composite_rgba_onto_bgr,
                    )
                    break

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
                            caption_font=caption_font,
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
                            caption_font=caption_font,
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
                            caption_font=caption_font,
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
        for bp in broll_players:
            try:
                bp["player"].close()
            except Exception:
                pass
        if proc.stdin:
            proc.stdin.close()
        retcode = proc.wait()
        err_fh.close()
        stderr_out = ffmpeg_err_log.read_text(encoding="utf-8", errors="replace") if ffmpeg_err_log.exists() else ""
        ffmpeg_err_log.unlink(missing_ok=True)
        mixed_audio_wav.unlink(missing_ok=True)
        if ae_clip and ae_clip.exists():
            ae_clip.unlink(missing_ok=True)
        if snapped_clip and snapped_clip.exists():
            snapped_clip.unlink(missing_ok=True)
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
        "speaker_switches": len(speaker_switches),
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
    caption_font: str = "modern_sans",
    caption_scale: float = 1.0,
    caption_position: str = "bottom",
    bounce_animation: bool = True,
    show_hook_banner: bool = False,
    show_wow_badge: bool = True,
) -> Path:
    """Render an authentic WYSIWYG PNG frame using the exact framing and caption engines."""
    src_h, src_w = source_image_bgr.shape[:2]
    if aspect_ratio in ASPECT_DIMENSIONS:
        full_w, full_h = ASPECT_DIMENSIONS[aspect_ratio]
    else:
        full_w, full_h = src_w - (src_w % 2), src_h - (src_h % 2)

    preview_cx = src_w / 2.0
    if crop_mode == "smart_face":
        yunet = _load_yunet_detector(src_w, src_h)
        if yunet is not None:
            small_w = 360
            scale = small_w / float(src_w)
            small_h = max(1, int(src_h * scale))
            small = cv2.resize(source_image_bgr, (small_w, small_h))
            yunet.setInputSize((small_w, small_h))
            _ok, faces = yunet.detect(small)
            if faces is not None and len(faces) > 0:
                best = max(faces, key=lambda f: float(f[2] * f[3]))
                preview_cx = (float(best[0]) + float(best[2]) / 2.0) / scale

    composed = _frame_to_aspect(
        source_image_bgr,
        full_w,
        full_h,
        crop_mode=crop_mode,
        center_x=preview_cx,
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
                caption_font=caption_font,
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
            caption_font=caption_font,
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
