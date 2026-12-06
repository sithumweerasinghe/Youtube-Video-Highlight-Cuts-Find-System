"""YouTube metadata, subtitle transcript extraction, and partial section downloading via yt-dlp."""

from __future__ import annotations

import glob
import html
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, urlparse

import yt_dlp

from app.config import settings


@dataclass
class YouTubeMetadataResult:
    youtube_id: str
    video_url: str
    title: str
    channel: str
    duration_seconds: int
    thumbnail_url: str
    transcript_language: str
    transcript_source: str
    transcript_text: str
    audio_fallback_path: Optional[str] = None


def extract_youtube_id(url: str) -> str:
    """Extract the 11-char YouTube video ID from watch, youtu.be, shorts, or live URLs."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    host = (parsed.netloc or "").lower()

    if "youtu.be" in host:
        candidate = parsed.path.strip("/").split("/")[0]
        if candidate:
            return candidate[:32]

    if "youtube.com" in host or "youtube-nocookie.com" in host:
        qs = parse_qs(parsed.query)
        if "v" in qs and qs["v"]:
            return qs["v"][0][:32]
        parts = [p for p in parsed.path.split("/") if p]
        for marker in ("shorts", "live", "embed", "v"):
            if marker in parts:
                idx = parts.index(marker)
                if idx + 1 < len(parts):
                    return parts[idx + 1][:32]

    match = re.search(r"([A-Za-z0-9_-]{11})", cleaned)
    if match:
        return match.group(1)
    raise ValueError(f"Could not parse YouTube video ID from URL: {url}")


def seconds_to_hms(seconds: float) -> str:
    """Format non-negative seconds as HH:MM:SS."""
    total = max(0, int(round(seconds)))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def _vtt_timestamp_to_seconds(ts: str) -> int:
    ts = ts.strip().replace(",", ".")
    parts = ts.split(":")
    try:
        if len(parts) == 3:
            return int(float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2]))
        if len(parts) == 2:
            return int(float(parts[0]) * 60 + float(parts[1]))
    except ValueError:
        return 0
    return 0


def parse_vtt_or_srt_to_transcript(content: str) -> str:
    """Parse VTT/SRT subtitles into clean deduplicated `[HH:MM:SS] text` lines."""
    lines = content.splitlines()
    entries: list[tuple[int, str]] = []
    current_start: Optional[int] = None
    buffer: list[str] = []

    ts_pattern = re.compile(
        r"((?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3})\s*-->\s*((?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3})"
    )

    def flush() -> None:
        nonlocal current_start, buffer
        if current_start is not None and buffer:
            raw_text = " ".join(buffer)
            cleaned = re.sub(r"<[^>]+>", "", raw_text)
            cleaned = html.unescape(cleaned)
            cleaned = re.sub(r"\s+", " ", cleaned).strip()
            if cleaned and not cleaned.startswith("WEBVTT"):
                entries.append((current_start, cleaned))
        current_start = None
        buffer = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        if stripped.startswith(("WEBVTT", "Kind:", "Language:", "NOTE", "STYLE")):
            continue
        if re.fullmatch(r"\d+", stripped) and current_start is None:
            continue

        match = ts_pattern.search(stripped)
        if match:
            flush()
            current_start = _vtt_timestamp_to_seconds(match.group(1))
            continue

        if current_start is not None:
            buffer.append(stripped)

    flush()

    # Deduplicate rolling YouTube auto-caption lines
    deduped: list[str] = []
    last_text = ""
    for sec, text in entries:
        if text == last_text:
            continue
        # Handle YouTube rolling cues where the new cue starts with the previous cue
        if last_text and text.startswith(last_text) and len(text) > len(last_text):
            delta = text[len(last_text):].strip()
            if delta:
                deduped.append(f"[{seconds_to_hms(sec)}] {delta}")
        elif last_text and last_text in text and len(text) - len(last_text) < 12:
            pass
        else:
            deduped.append(f"[{seconds_to_hms(sec)}] {text}")
        last_text = text

    return "\n".join(deduped)


def parse_json3_to_transcript(content: str) -> str:
    """Parse YouTube json3 subtitle payload into `[HH:MM:SS] text` lines."""
    data = json.loads(content)
    events = data.get("events", [])
    lines: list[str] = []
    last_text = ""
    for ev in events:
        segs = ev.get("segs")
        if not segs:
            continue
        start_ms = int(ev.get("tStartMs", 0))
        text = "".join(str(s.get("utf8", "")) for s in segs)
        text = html.unescape(re.sub(r"\s+", " ", text)).strip()
        if not text or text == last_text:
            continue
        lines.append(f"[{seconds_to_hms(start_ms / 1000.0)}] {text}")
        last_text = text
    return "\n".join(lines)


def _is_native_auto_caption(items: list[dict[str, Any]]) -> bool:
    """Return True if an automatic_captions track is the original spoken language (not tlang-translated)."""
    if not items:
        return False
    return any("tlang=" not in str(it.get("url", "")) for it in items)


def _pick_subtitle_candidates(info: dict[str, Any]) -> list[tuple[str, bool]]:
    """Build ordered (lang, is_auto) candidates preferring manual subtitles and native auto-captions."""
    manual = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}
    video_lang = (info.get("language") or "").strip()

    candidates: list[tuple[str, bool]] = []
    seen: set[tuple[str, bool]] = set()

    def add(lang: str, is_auto: bool) -> None:
        if not lang or lang == "live_chat":
            return
        key = (lang, is_auto)
        if key not in seen:
            seen.add(key)
            candidates.append(key)

    priority = [video_lang, "si", "si-LK", "en", "en-US", "en-GB", "en-orig"]

    # 1. Manual subtitles matching preferred/native languages first
    for lang in priority:
        if lang and lang in manual and manual[lang]:
            add(lang, False)
    for lang, items in manual.items():
        if items and (lang.startswith("si") or lang.startswith("en") or (video_lang and lang.startswith(video_lang.split("-")[0]))):
            add(lang, False)

    # 2. Native (non-translated) automatic captions matching video language / si / en
    if video_lang:
        for key in (f"{video_lang}-orig", video_lang):
            if key in auto and _is_native_auto_caption(auto[key]):
                add(key, True)
    for lang, items in auto.items():
        if lang.endswith("-orig") and _is_native_auto_caption(items):
            add(lang, True)
    for lang in priority:
        if lang and lang in auto and _is_native_auto_caption(auto[lang]):
            add(lang, True)
    for lang, items in auto.items():
        if _is_native_auto_caption(items):
            add(lang, True)

    # 3. Remaining manual subtitles (other languages)
    for lang, items in manual.items():
        if items:
            add(lang, False)

    # 4. Last resort: any auto-translated captions
    for lang in priority:
        if lang and lang in auto and auto[lang]:
            add(lang, True)

    return candidates


def fetch_video_metadata_and_transcript(
    video_url: str,
    *,
    use_whisper_fallback: bool = True,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> YouTubeMetadataResult:
    """Fetch video metadata and timestamped transcript WITHOUT downloading the full video."""
    youtube_id = extract_youtube_id(video_url)
    sub_dir = settings.temp_dir / f"subs_{youtube_id}"
    sub_dir.mkdir(parents=True, exist_ok=True)

    # Clear older subtitle files for clean detection
    for old_file in sub_dir.glob("*"):
        if old_file.is_file():
            old_file.unlink()

    if progress_cb:
        progress_cb(12, "Fetching YouTube metadata and available captions...")

    probe_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(probe_opts) as ydl:
        info = ydl.extract_info(video_url, download=False)

    title = info.get("title") or f"YouTube Video ({youtube_id})"
    channel = info.get("channel") or info.get("uploader") or ""
    duration_seconds = int(info.get("duration") or 0)
    thumbnail_url = info.get("thumbnail") or f"https://i.ytimg.com/vi/{youtube_id}/hqdefault.jpg"

    sub_candidates = _pick_subtitle_candidates(info)
    transcript_text = ""
    transcript_source = ""
    transcript_language = ""

    for lang, is_auto in sub_candidates[:3]:
        if progress_cb:
            kind = "auto-captions" if is_auto else "subtitles"
            progress_cb(28, f"Downloading {lang} {kind} only (no video download)...")
        sub_opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "noplaylist": True,
            "writesubtitles": not is_auto,
            "writeautomaticsub": is_auto,
            "subtitleslangs": [lang],
            "subtitlesformat": "vtt/srt/json3/best",
            "outtmpl": str(sub_dir / f"{youtube_id}.%(ext)s"),
        }
        try:
            with yt_dlp.YoutubeDL(sub_opts) as ydl:
                ydl.download([video_url])
        except Exception:
            continue

        sub_files = sorted(
            [p for p in sub_dir.glob(f"{youtube_id}*") if p.suffix in {".vtt", ".srt", ".json3"}],
            key=lambda p: {".vtt": 0, ".srt": 1, ".json3": 2}.get(p.suffix, 9),
        )
        if sub_files:
            chosen = sub_files[0]
            raw = chosen.read_text(encoding="utf-8", errors="replace")
            if chosen.suffix == ".json3":
                transcript_text = parse_json3_to_transcript(raw)
            else:
                transcript_text = parse_vtt_or_srt_to_transcript(raw)
            if transcript_text.strip():
                transcript_language = lang
                transcript_source = "youtube_auto_captions" if is_auto else "youtube_subtitles"
                break

    audio_fallback_path: Optional[str] = None
    if not transcript_text.strip() and use_whisper_fallback:
        if progress_cb:
            progress_cb(34, "No YouTube captions found — downloading lightweight audio-only stream...")
        audio_out_tmpl = str(settings.temp_dir / f"{youtube_id}_audio.%(ext)s")
        for existing in glob.glob(str(settings.temp_dir / f"{youtube_id}_audio.*")):
            Path(existing).unlink(missing_ok=True)

        audio_opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "format": "worstaudio[ext=m4a]/bestaudio[ext=m4a]/worstaudio/bestaudio",
            "outtmpl": audio_out_tmpl,
            "ffmpeg_location": str(Path(settings.ffmpeg_bin).parent),
        }
        with yt_dlp.YoutubeDL(audio_opts) as ydl:
            ydl.download([video_url])

        matches = sorted(settings.temp_dir.glob(f"{youtube_id}_audio.*"))
        if matches:
            audio_fallback_path = str(matches[0])
            transcript_source = "faster_whisper_audio"

    # Append chapters if transcript is still empty
    if not transcript_text.strip() and not audio_fallback_path:
        chapters = info.get("chapters") or []
        if chapters:
            chap_lines = [
                f"[{seconds_to_hms(float(c.get('start_time', 0)))}] {c.get('title', 'Section')}"
                for c in chapters
            ]
            transcript_text = "\n".join(chap_lines)
            transcript_source = "youtube_chapters"

    return YouTubeMetadataResult(
        youtube_id=youtube_id,
        video_url=video_url,
        title=title,
        channel=channel,
        duration_seconds=duration_seconds,
        thumbnail_url=thumbnail_url,
        transcript_language=transcript_language,
        transcript_source=transcript_source,
        transcript_text=transcript_text,
        audio_fallback_path=audio_fallback_path,
    )


def download_clip_section(
    video_url: str,
    youtube_id: str,
    hook_index: int,
    start_seconds: int,
    end_seconds: int,
    *,
    quality_height: int = 1080,
    full_video_path: Optional[str] = None,
    extra_tail_seconds: int = 5,
) -> Path:
    """
    Download ONLY the selected section [start_seconds, end_seconds + extra_tail_seconds]
    without downloading the full video. Keeps extra trailing seconds so smart sentence-end
    snapping can finish the speaker's final thought cleanly.
    """
    if end_seconds <= start_seconds:
        raise ValueError(f"Invalid clip bounds: {start_seconds} >= {end_seconds}")

    tail = max(0, int(extra_tail_seconds))
    tail_tag = f"_t{tail}" if tail > 0 else ""
    out_path = settings.downloads_dir / f"{youtube_id}_hook{hook_index}_{start_seconds}_{end_seconds}{tail_tag}.mp4"
    if out_path.exists() and out_path.stat().st_size > 10_000:
        return out_path

    ffmpeg_bin = settings.ffmpeg_bin
    target_duration = (end_seconds - start_seconds) + tail

    # If user explicitly opted to use an already-downloaded full source video, slice locally
    if full_video_path and Path(full_video_path).exists():
        cmd = [
            ffmpeg_bin,
            "-y",
            "-ss",
            str(start_seconds),
            "-i",
            full_video_path,
            "-t",
            str(target_duration),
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
            str(out_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return out_path

    # Pad section by 1 second before and +1s after requested window+tail for clean keyframes
    pad_before = min(1, start_seconds)
    dl_start = max(0, start_seconds - pad_before)
    dl_end = end_seconds + tail + 1

    raw_section_tmpl = str(settings.temp_dir / f"{youtube_id}_raw_h{hook_index}_{start_seconds}_{end_seconds}.%(ext)s")
    for leftover in settings.temp_dir.glob(f"{youtube_id}_raw_h{hook_index}_{start_seconds}_{end_seconds}.*"):
        leftover.unlink(missing_ok=True)

    section_spec = f"*{seconds_to_hms(dl_start)}-{seconds_to_hms(dl_end)}"
    fmt = (
        f"bv*[height<={quality_height}][ext=mp4]+ba[ext=m4a]/"
        f"b[height<={quality_height}][ext=mp4]/"
        f"bv*[height<={quality_height}]+ba/b"
    )

    cmd = [
        settings.yt_dlp_bin,
        "--no-playlist",
        "--download-sections",
        section_spec,
        "--force-keyframes-at-cuts",
        "--ffmpeg-location",
        str(Path(ffmpeg_bin).parent),
        "-f",
        fmt,
        "--merge-output-format",
        "mp4",
        "-o",
        raw_section_tmpl,
        video_url,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp section download failed: {proc.stderr[-800:]}")

    downloaded = sorted(
        settings.temp_dir.glob(f"{youtube_id}_raw_h{hook_index}_{start_seconds}_{end_seconds}.*")
    )
    if not downloaded:
        raise FileNotFoundError("yt-dlp did not produce an output file for the selected clip section.")

    raw_file = downloaded[0]

    # Trim padding precisely to exact requested window
    trim_cmd = [
        ffmpeg_bin,
        "-y",
        "-ss",
        str(pad_before),
        "-i",
        str(raw_file),
        "-t",
        str(target_duration),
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
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    subprocess.run(trim_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    raw_file.unlink(missing_ok=True)
    return out_path


def download_full_video(video_url: str, youtube_id: str, quality_height: int = 1080) -> Path:
    """Optional full video download (only used if explicitly requested by user)."""
    out_path = settings.downloads_dir / f"{youtube_id}_full.mp4"
    if out_path.exists() and out_path.stat().st_size > 100_000:
        return out_path

    fmt = (
        f"bv*[height<={quality_height}][ext=mp4]+ba[ext=m4a]/"
        f"b[height<={quality_height}][ext=mp4]/"
        f"bv*[height<={quality_height}]+ba/b"
    )
    cmd = [
        settings.yt_dlp_bin,
        "--no-playlist",
        "--ffmpeg-location",
        str(Path(settings.ffmpeg_bin).parent),
        "-f",
        fmt,
        "--merge-output-format",
        "mp4",
        "-o",
        str(out_path),
        video_url,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp full download failed: {proc.stderr[-800:]}")
    return out_path
