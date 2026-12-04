"""Speech recognition & word-level caption timing via faster-whisper + Gemini alignment."""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path
from typing import Any, Optional

from faster_whisper import WhisperModel

from app.config import settings
from app.services.gemini_service import enrich_timed_segments_for_captions
from app.services.youtube_service import seconds_to_hms

_MODEL_LOCK = threading.Lock()
_WHISPER_MODEL: Optional[WhisperModel] = None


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


def extract_wav_audio(input_media_path: Path, output_wav_path: Path) -> Path:
    """Extract 16kHz mono PCM WAV for accurate Whisper speech alignment."""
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
        "-c:a",
        "pcm_s16le",
        str(output_wav_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return output_wav_path


def transcribe_audio_for_hooks(audio_path: str) -> tuple[str, str]:
    """Generate a timestamped `[HH:MM:SS] text` transcript from audio when YT has no captions."""
    wav_path = settings.temp_dir / f"{Path(audio_path).stem}_16k.wav"
    extract_wav_audio(Path(audio_path), wav_path)

    model = get_whisper_model()
    segments, info = model.transcribe(str(wav_path), vad_filter=True)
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


def build_clip_captions(
    clip_media_path: Path,
    *,
    caption_language: str,
    hook_en: str = "",
    hook_si: str = "",
    fallback_caption_en: str = "",
    fallback_caption_si: str = "",
    clip_duration: float = 0.0,
) -> list[dict[str, Any]]:
    """
    Transcribe clip audio with faster-whisper word_timestamps, group into punchy
    short-form cues, and enrich with Sinhala + English captions when requested.
    """
    cues: list[dict[str, Any]] = []
    try:
        wav_path = settings.temp_dir / f"{clip_media_path.stem}_cap16k.wav"
        extract_wav_audio(clip_media_path, wav_path)

        model = get_whisper_model()
        raw_segments, _info = model.transcribe(
            str(wav_path),
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 250},
        )

        # Group Whisper words into crisp 3-5 word chunks (<= 2.2s each)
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
                    cues.append(
                        {
                            "start": float(seg.start),
                            "end": max(float(seg.end), float(seg.start) + 0.4),
                            "text": txt,
                            "raw_words": _distribute_tokens_across_window(txt, float(seg.start), float(seg.end)),
                        }
                    )
                continue

            for w in words:
                word_txt = (w.word or "").strip()
                if not word_txt:
                    continue
                if buf_words:
                    gap = float(w.start) - float(buf_words[-1]["end"])
                    span = float(w.end) - float(buf_words[0]["start"])
                    if len(buf_words) >= 4 or gap > 0.45 or span > 2.2:
                        flush_buf()
                buf_words.append({"word": word_txt, "start": float(w.start), "end": float(w.end)})
            flush_buf()

        wav_path.unlink(missing_ok=True)
    except Exception:
        wav_path = settings.temp_dir / f"{clip_media_path.stem}_cap16k.wav"
        wav_path.unlink(missing_ok=True)
        cues = []

    # Fallback cue if audio had no detectable speech
    if not cues:
        import re as _re

        dur = max(2.0, clip_duration or 6.0)
        en_txt = _re.sub(r"\s*#\S+", "", (fallback_caption_en or hook_en or "Watch till the end!")).strip()
        si_txt = _re.sub(r"\s*#\S+", "", (fallback_caption_si or hook_si or "අවසානය දක්වා බලන්න!")).strip()
        cues = [
            {
                "start": 0.2,
                "end": min(dur - 0.1, 4.5),
                "text": en_txt,
                "text_en": en_txt,
                "text_si": si_txt,
                "raw_words": _distribute_tokens_across_window(en_txt, 0.2, min(dur - 0.1, 4.5)),
            }
        ]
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
        text_en = (cue.get("text_en") or cue.get("text") or "").strip()
        text_si = (cue.get("text_si") or "").strip()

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
            primary_text = cue.get("text", text_en)
            secondary_text = ""
            primary_words = _distribute_tokens_across_window(
                primary_text, start, end, source_words=cue.get("raw_words")
            )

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
