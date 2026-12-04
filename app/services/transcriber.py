"""Speech recognition & full-clip word-level caption timing via faster-whisper + transcript fallback + Gemini."""

from __future__ import annotations

import re
import subprocess
import threading
from pathlib import Path
from typing import Any, Optional

from faster_whisper import WhisperModel

from app.config import settings
from app.services.gemini_service import enrich_timed_segments_for_captions, parse_timestamp_to_seconds
from app.services.youtube_service import seconds_to_hms

_MODEL_LOCK = threading.Lock()
_WHISPER_MODEL: Optional[WhisperModel] = None
_TS_LINE_RE = re.compile(r"^\[(\d{1,2}:\d{2}(?::\d{2})?)\]\s*(.+)$")
_HASHTAG_RE = re.compile(r"\s*#\S+")


def get_whisper_model() -> WhisperModel:
    """Lazily initialize and cache the faster-whisper model."""
    global _WHISPER_MODEL
    with _MODEL_LOCK:
        if _WHISPER_MODEL is None:
            _WHISPER_MODEL = WhisperModel(
                settings.whisper_model_size,
                device="cpu",
                compute_type="int8",
            )
        return _WHISPER_MODEL


def extract_wav_audio(input_media_path: Path, output_wav_path: Path, normalize: bool = True) -> Path:
    """Extract 16kHz mono PCM WAV (optionally loudness-normalized) for reliable Whisper ASR."""
    cmd = [
        settings.ffmpeg_bin,
        "-y",
        "-i",
        str(input_media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
    ]
    if normalize:
        cmd.extend(["-af", "dynaudnorm=f=150:g=15"])
    cmd.extend(["-c:a", "pcm_s16le", str(output_wav_path)])
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 and normalize:
        return extract_wav_audio(input_media_path, output_wav_path, normalize=False)
    if proc.returncode != 0:
        raise RuntimeError(f"WAV extraction failed: {proc.stderr.decode('utf-8', errors='replace')[-400:]}")
    return output_wav_path


def transcribe_audio_for_hooks(audio_path: str) -> tuple[str, str]:
    """Generate a timestamped `[HH:MM:SS] text` transcript from audio when YT has no captions."""
    wav_path = settings.temp_dir / f"{Path(audio_path).stem}_16k.wav"
    extract_wav_audio(Path(audio_path), wav_path)

    model = get_whisper_model()
    segments, info = model.transcribe(str(wav_path), vad_filter=False)
    lines: list[str] = []
    for seg in segments:
        txt = seg.text.strip()
        if txt:
            lines.append(f"[{seconds_to_hms(seg.start)}] {txt}")

    wav_path.unlink(missing_ok=True)
    return "\n".join(lines), (info.language or "unknown")


def _distribute_tokens_across_window(
    text: str,
    start: float,
    end: float,
    *,
    source_words: Optional[list[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Map spoken words or translated tokens to word-level start/end timestamps for bounce effects."""
    tokens = [t for t in text.strip().split() if t]
    if not tokens:
        return []

    if source_words and len(source_words) == len(tokens):
        return [
            {
                "word": tok,
                "start": float(w["start"]),
                "end": max(float(w["start"]) + 0.08, float(w["end"])),
            }
            for tok, w in zip(tokens, source_words)
        ]

    duration = max(0.25, end - start)
    weights = [max(2, len(t)) for t in tokens]
    total_weight = sum(weights)
    cursor = start
    result: list[dict[str, Any]] = []
    for tok, w in zip(tokens, weights):
        slice_dur = duration * (w / total_weight)
        result.append(
            {
                "word": tok,
                "start": cursor,
                "end": min(end, cursor + slice_dur),
            }
        )
        cursor += slice_dur
    return result


def _chunk_words_into_cues(words: list[str], start: float, end: float, words_per_cue: int = 5) -> list[dict[str, Any]]:
    """Split a long sentence/paragraph into crisp 4-5 word timed cues spanning [start, end]."""
    cleaned = [w for w in words if w.strip()]
    if not cleaned:
        return []
    chunks = [cleaned[i : i + words_per_cue] for i in range(0, len(cleaned), words_per_cue)]
    total_dur = max(0.5, end - start)
    weights = [sum(max(2, len(w)) for w in ch) for ch in chunks]
    total_w = max(1, sum(weights))
    cursor = start
    out: list[dict[str, Any]] = []
    for ch, w in zip(chunks, weights):
        dur = max(0.35, total_dur * (w / total_w))
        cue_end = min(end, cursor + dur)
        txt = " ".join(ch)
        out.append(
            {
                "start": cursor,
                "end": cue_end,
                "text": txt,
                "raw_words": _distribute_tokens_across_window(txt, cursor, cue_end),
            }
        )
        cursor = cue_end
    if out:
        out[-1]["end"] = max(out[-1]["end"], end)
    return out


def slice_transcript_to_cues(
    transcript_text: str,
    hook_start_sec: int,
    hook_end_sec: int,
    clip_duration: float,
) -> list[dict[str, Any]]:
    """
    Slice timestamped YouTube transcript lines inside [hook_start_sec, hook_end_sec]
    and normalize timestamps into [0.0, clip_duration] for continuous full-clip captions.
    """
    if not transcript_text or hook_end_sec <= hook_start_sec:
        return []

    parsed: list[tuple[int, str]] = []
    for raw_line in transcript_text.splitlines():
        m = _TS_LINE_RE.match(raw_line.strip())
        if not m:
            continue
        ts_sec = parse_timestamp_to_seconds(m.group(1))
        txt = _HASHTAG_RE.sub("", m.group(2)).strip()
        if ts_sec is not None and txt:
            parsed.append((ts_sec, txt))

    if not parsed:
        return []

    # Collect entries within hook window (with 3s slack before/after)
    in_window = [
        (ts, txt)
        for ts, txt in parsed
        if (hook_start_sec - 3) <= ts <= (hook_end_sec + 2)
    ]
    if not in_window:
        return []

    orig_span = max(1.0, float(hook_end_sec - hook_start_sec))
    target_dur = max(1.0, clip_duration or orig_span)
    time_scale = target_dur / orig_span

    cues: list[dict[str, Any]] = []
    for idx, (ts, txt) in enumerate(in_window):
        rel_start = max(0.0, (ts - hook_start_sec) * time_scale)
        if idx + 1 < len(in_window):
            next_rel = max(rel_start + 0.4, (in_window[idx + 1][0] - hook_start_sec) * time_scale)
        else:
            next_rel = target_dur
        rel_end = min(target_dur, max(rel_start + 0.6, next_rel))
        if rel_start >= target_dur - 0.15:
            continue
        words = txt.split()
        if len(words) > 6:
            cues.extend(_chunk_words_into_cues(words, rel_start, rel_end, words_per_cue=5))
        else:
            cues.append(
                {
                    "start": rel_start,
                    "end": rel_end,
                    "text": txt,
                    "raw_words": _distribute_tokens_across_window(txt, rel_start, rel_end),
                }
            )
    return cues


def _run_whisper_pass(model: WhisperModel, wav_path: Path, *, vad_filter: bool) -> list[dict[str, Any]]:
    raw_segments, _info = model.transcribe(
        str(wav_path),
        word_timestamps=True,
        vad_filter=vad_filter,
        condition_on_previous_text=True,
        no_speech_threshold=0.85 if not vad_filter else 0.6,
        log_prob_threshold=-1.6 if not vad_filter else -1.0,
    )
    cues: list[dict[str, Any]] = []
    buf_words: list[dict[str, Any]] = []

    def flush_buf() -> None:
        nonlocal buf_words
        if not buf_words:
            return
        text = " ".join(w["word"].strip() for w in buf_words).strip()
        if text:
            cues.append(
                {
                    "start": float(buf_words[0]["start"]),
                    "end": max(float(buf_words[-1]["end"]), float(buf_words[0]["start"]) + 0.25),
                    "text": text,
                    "raw_words": [
                        {
                            "word": w["word"].strip(),
                            "start": float(w["start"]),
                            "end": float(w["end"]),
                        }
                        for w in buf_words
                        if w["word"].strip()
                    ],
                }
            )
        buf_words = []

    for seg in raw_segments:
        words = getattr(seg, "words", None) or []
        if not words:
            txt = seg.text.strip()
            if txt:
                cues.extend(_chunk_words_into_cues(txt.split(), float(seg.start), max(float(seg.end), float(seg.start) + 0.4)))
            continue

        for w in words:
            word_txt = (w.word or "").strip()
            if not word_txt:
                continue
            if buf_words:
                gap = float(w.start) - float(buf_words[-1]["end"])
                span = float(w.end) - float(buf_words[0]["start"])
                if len(buf_words) >= 4 or gap > 0.55 or span > 2.4:
                    flush_buf()
            buf_words.append({"word": word_txt, "start": float(w.start), "end": float(w.end)})
        flush_buf()

    return cues


def _cues_covered_seconds(cues: list[dict[str, Any]]) -> float:
    return sum(max(0.0, float(c["end"]) - float(c["start"])) for c in cues)


def build_clip_captions(
    clip_media_path: Path,
    *,
    caption_language: str,
    hook_en: str = "",
    hook_si: str = "",
    summary_en: str = "",
    summary_si: str = "",
    fallback_caption_en: str = "",
    fallback_caption_si: str = "",
    transcript_text: str = "",
    hook_start_sec: int = 0,
    hook_end_sec: int = 0,
    clip_duration: float = 0.0,
) -> list[dict[str, Any]]:
    """
    Build full-duration continuous captions across the entire clip:
    1. Run faster-whisper (retrying with vad_filter=False if coverage is sparse)
    2. Compare/supplement with sliced YouTube transcript lines when available
    3. Fallback across the full clip duration (never leaving silent caption gaps)
    4. Enrich via Gemini into crisp Sinhala + English subtitles
    """
    cues: list[dict[str, Any]] = []
    wav_path = settings.temp_dir / f"{clip_media_path.stem}_cap16k.wav"

    try:
        extract_wav_audio(clip_media_path, wav_path, normalize=True)
        model = get_whisper_model()
        cues = _run_whisper_pass(model, wav_path, vad_filter=True)
        min_expected_cov = max(2.0, clip_duration * 0.45)
        if len(cues) < 2 or _cues_covered_seconds(cues) < min_expected_cov:
            no_vad_cues = _run_whisper_pass(model, wav_path, vad_filter=False)
            if _cues_covered_seconds(no_vad_cues) > _cues_covered_seconds(cues):
                cues = no_vad_cues
    except Exception:
        cues = []
    finally:
        wav_path.unlink(missing_ok=True)

    # Check YouTube timestamped transcript slice if Whisper was blocked/noisy/sparse
    transcript_cues = slice_transcript_to_cues(
        transcript_text, hook_start_sec, hook_end_sec, clip_duration
    )
    if transcript_cues and (
        len(cues) < 2 or _cues_covered_seconds(transcript_cues) > _cues_covered_seconds(cues) * 1.35
    ):
        cues = transcript_cues

    # Final continuous coverage fallback across the whole clip duration
    if not cues:
        dur = max(2.0, clip_duration or 6.0)
        en_body = _HASHTAG_RE.sub("", " ".join(x for x in [summary_en, fallback_caption_en, hook_en] if x)).strip()
        if not en_body:
            en_body = "Watch this highlight moment carefully till the end."
        si_body = _HASHTAG_RE.sub("", " ".join(x for x in [summary_si, fallback_caption_si, hook_si] if x)).strip()
        if not si_body:
            si_body = "මෙම සුවිශේෂී කොටස අවසානය දක්වා නරඹන්න."

        en_chunks = _chunk_words_into_cues(en_body.split(), 0.2, max(1.0, dur - 0.15), words_per_cue=5)
        si_words = si_body.split()
        # Pair each chunk proportionally with Sinhala text so bilingual mode stays full-length
        n = max(1, len(en_chunks))
        si_per = max(1, (len(si_words) + n - 1) // n)
        cues = []
        for idx, ch in enumerate(en_chunks):
            si_slice = " ".join(si_words[idx * si_per : (idx + 1) * si_per]).strip() or si_body
            cues.append(
                {
                    **ch,
                    "text_en": ch["text"],
                    "text_si": si_slice,
                }
            )
    else:
        cues = enrich_timed_segments_for_captions(
            cues,
            caption_language=caption_language,
            hook_context_en=hook_en,
            hook_context_si=hook_si,
        )

    # Build final animation cues with word-level timing for active bounce highlighting
    final_cues: list[dict[str, Any]] = []
    for cue in cues:
        start = float(cue["start"])
        end = float(cue["end"])
        text_en = _HASHTAG_RE.sub("", (cue.get("text_en") or cue.get("text") or "")).strip()
        text_si = _HASHTAG_RE.sub("", (cue.get("text_si") or "")).strip()

        if caption_language == "sinhala":
            primary_text = text_si or text_en
            secondary_text = ""
            primary_words = _distribute_tokens_across_window(primary_text, start, end)
        elif caption_language == "bilingual":
            primary_text = text_si or text_en
            secondary_text = text_en if text_si and text_en != text_si else ""
            primary_words = _distribute_tokens_across_window(primary_text, start, end)
        elif caption_language == "english":
            primary_text = text_en
            secondary_text = ""
            primary_words = _distribute_tokens_across_window(
                primary_text, start, end, source_words=cue.get("raw_words")
            )
        else:  # auto_whisper
            primary_text = _HASHTAG_RE.sub("", cue.get("text", text_en)).strip()
            secondary_text = ""
            primary_words = _distribute_tokens_across_window(
                primary_text, start, end, source_words=cue.get("raw_words")
            )

        if primary_text:
            final_cues.append(
                {
                    "start": start,
                    "end": end,
                    "primary_text": primary_text,
                    "secondary_text": secondary_text,
                    "words": primary_words,
                }
            )

    return final_cues
