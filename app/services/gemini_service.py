"""Gemini AI viral wow-hook extraction and bilingual Sinhala/English caption alignment."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Literal, Optional

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

from app.config import settings

FALLBACK_GEMINI_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
]

_TRANSIENT_STATUS_CODES = {404, 429, 500, 502, 503, 504}


def _generate_with_model_fallback(
    client: genai.Client,
    *,
    contents: Any,
    config: types.GenerateContentConfig,
    prefer_lite: bool = False,
    thinking_budget: Optional[int] = None,
) -> Any:
    """
    Call Gemini generate_content with short retries, optional Flash-Lite routing for
    low-cost structured tasks, optional thinking budget cap, and automatic model fallback.
    """
    raw_order = (
        [settings.gemini_fast_model, "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", settings.gemini_model, *FALLBACK_GEMINI_MODELS]
        if prefer_lite
        else [settings.gemini_model, *FALLBACK_GEMINI_MODELS]
    )
    candidates: list[str] = []
    for m in raw_order:
        if m and m not in candidates:
            candidates.append(m)

    last_err: Optional[Exception] = None
    for idx, model_name in enumerate(candidates):
        attempts = 2 if idx == 0 else 1
        use_thinking_cfg = (
            thinking_budget is not None
            and "lite" not in model_name.lower()
            and getattr(config, "thinking_config", None) is None
        )
        req_config = (
            config.model_copy(update={"thinking_config": types.ThinkingConfig(thinking_budget=thinking_budget)})
            if use_thinking_cfg
            else config
        )
        for attempt in range(attempts):
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=req_config,
                )
            except genai_errors.APIError as exc:
                last_err = exc
                code = getattr(exc, "code", None)
                if code == 400 and use_thinking_cfg:
                    # Retry same model without ThinkingConfig if model rejects thinking_budget
                    req_config = config
                    use_thinking_cfg = False
                    try:
                        return client.models.generate_content(
                            model=model_name,
                            contents=contents,
                            config=req_config,
                        )
                    except genai_errors.APIError as inner_exc:
                        last_err = inner_exc
                        code = getattr(inner_exc, "code", None)
                if code == 404:
                    break  # Skip immediately to next model
                if code in _TRANSIENT_STATUS_CODES:
                    if attempt + 1 < attempts:
                        time.sleep(1.5)
                        continue
                    time.sleep(0.5)
                    break  # Fall back to next available Flash model
                raise
    if last_err:
        raise last_err
    raise RuntimeError("No Gemini model candidates available.")


class WowHookSchema(BaseModel):
    id: int
    start: str
    end: str
    duration_seconds: int
    wow_factor_en: str
    wow_factor_si: str
    hook_en: str
    hook_si: str
    summary_en: str
    summary_si: str
    caption_en: str
    caption_si: str
    confidence: Literal["high", "medium", "low"]


class WowHooksResponseSchema(BaseModel):
    video_url: str
    min_clip_seconds: int
    wow_hooks: list[WowHookSchema]


class CaptionSegmentSchema(BaseModel):
    idx: int
    text_en: str
    text_si: str


class CaptionsResponseSchema(BaseModel):
    captions: list[CaptionSegmentSchema]


def parse_timestamp_to_seconds(time_str: Any) -> Optional[int]:
    """Convert 'HH:MM:SS' or 'MM:SS' into total seconds."""
    if not isinstance(time_str, str):
        return None
    parts_raw = time_str.strip().split(":")
    if len(parts_raw) not in (2, 3):
        return None
    try:
        parts = [int(float(p)) for p in parts_raw]
    except ValueError:
        return None
    if any(n < 0 for n in parts):
        return None

    if len(parts) == 3:
        h, m, s = parts
        return h * 3600 + m * 60 + s
    m, s = parts
    return m * 60 + s


def normalize_timestamp(time_str: str) -> str:
    """Normalize 'MM:SS' or 'H:M:S' to 'HH:MM:SS'."""
    sec = parse_timestamp_to_seconds(time_str)
    if sec is None:
        return str(time_str)
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def _build_client() -> genai.Client:
    if not settings.gemini_api_key:
        raise ValueError("GEMINI_API_KEY is missing in .env")
    return genai.Client(api_key=settings.gemini_api_key)


def _extract_json_text(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def _compact_transcript_for_llm(transcript_text: str) -> str:
    """Deduplicate consecutive repeated YouTube auto-caption lines to cut LLM token cost cleanly."""
    compacted: list[str] = []
    prev_body = ""
    for raw_line in transcript_text.splitlines():
        line = " ".join(raw_line.split()).strip()
        if not line:
            continue
        body = re.sub(r"^\[?\d{1,2}:\d{2}(?::\d{2})?\]?\s*", "", line).strip().lower()
        if body and body == prev_body:
            continue
        prev_body = body
        compacted.append(line)
    return "\n".join(compacted)


def extract_wow_hooks(
    *,
    video_url: str,
    video_title: str,
    duration_seconds: int,
    transcript_text: str,
    min_seconds: int = 10,
    max_hooks: int = 10,
) -> dict[str, Any]:
    """
    Extract high-retention "hook / wow" points from any YouTube video's transcript text.
    Mirrors the exact JS extractWowHooks prompt, structured JSON schema, and post-validation.
    """
    if not transcript_text.strip():
        raise ValueError("Transcript text is empty; cannot extract wow hooks.")

    compact_transcript = _compact_transcript_for_llm(transcript_text) or transcript_text

    prompt = f"""
You are a short-form video editor and viral hook strategist for TikTok, Reels, and Shorts.

Analyze the transcript below (which may be in Sinhala, English, or mixed Sinhala-English) and extract up to {max_hooks} of the strongest "hook" / "wow" moments:
- Bold claims, surprising facts, funny reactions, plot twists, emotional peaks, common mistakes, or sharp "aha!" takeaways.
- Every clip MUST be at least {min_seconds} seconds long (end_seconds - start_seconds >= {min_seconds}).
- Always set each clip's `end` timestamp AFTER the speaker finishes their complete sentence or thought (add 1-2 seconds of breathing room after the final word so the clip never cuts off mid-sentence).
- Use exact timestamps from the transcript whenever available.
- If the transcript is noisy, garbled, or lacks exact timestamps, pick the closest reasonable candidate windows and set "confidence": "low" instead of inventing fake quotes.
- Provide BOTH Sinhala (සිංහල) and English for hooks, wow factors, summaries, and captions.

Video Metadata:
- Title: {video_title}
- URL: {video_url}
- Duration (seconds): {duration_seconds}
- Minimum Clip Duration (seconds): {min_seconds}
- Target Max Hooks: {max_hooks}

Transcript:
{compact_transcript}
""".strip()

    client = _build_client()
    response = _generate_with_model_fallback(
        client,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=WowHooksResponseSchema,
            temperature=0.3,
        ),
        thinking_budget=256,
    )

    data = _extract_json_text(response.text)

    validated_hooks: list[dict[str, Any]] = []
    for clip in data.get("wow_hooks") or []:
        start_sec = parse_timestamp_to_seconds(clip.get("start"))
        end_sec = parse_timestamp_to_seconds(clip.get("end"))

        computed_duration = int(clip.get("duration_seconds") or 0)
        if start_sec is not None and end_sec is not None and end_sec > start_sec:
            computed_duration = end_sec - start_sec

        if duration_seconds > 0 and end_sec is not None and end_sec > duration_seconds:
            end_sec = duration_seconds
            if start_sec is not None:
                computed_duration = max(0, end_sec - start_sec)

        if computed_duration >= min_seconds:
            confidence = str(clip.get("confidence", "medium")).lower()
            if confidence not in ("high", "medium", "low"):
                confidence = "medium"

            validated_hooks.append(
                {
                    **clip,
                    "id": len(validated_hooks) + 1,
                    "start": normalize_timestamp(clip.get("start", "00:00:00")),
                    "end": normalize_timestamp(
                        f"{end_sec // 3600:02d}:{(end_sec % 3600) // 60:02d}:{end_sec % 60:02d}"
                        if end_sec is not None
                        else clip.get("end", "00:00:00")
                    ),
                    "duration_seconds": computed_duration,
                    "confidence": confidence,
                }
            )

        if len(validated_hooks) >= max_hooks:
            break

    return {
        "video_url": video_url,
        "min_clip_seconds": min_seconds,
        "wow_hooks": validated_hooks,
    }


def save_hooks_json(youtube_id: str, payload: dict[str, Any]) -> Path:
    """Persist extracted wow hooks JSON to `data/hooks/<youtube_id>_hooks.json`."""
    out_file = settings.hooks_dir / f"{youtube_id}_hooks.json"
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_file


def enrich_timed_segments_for_captions(
    segments: list[dict[str, Any]],
    *,
    caption_language: str,
    hook_context_en: str = "",
    hook_context_si: str = "",
) -> list[dict[str, Any]]:
    """
    Given speech segments [{start, end, text}] from faster-whisper, use Gemini
    to generate crisp, punchy short-form Sinhala and/or English captions aligned
    to each segment's exact timestamps.
    """
    if not segments:
        return []
    if caption_language == "auto_whisper":
        return segments

    compact = [
        {"idx": i, "start": round(float(s["start"]), 2), "end": round(float(s["end"]), 2), "text": s["text"]}
        for i, s in enumerate(segments)
    ]

    prompt = f"""
You are a professional bilingual (Sinhala සිංහල + English) subtitle translator and short-form caption editor.
For EVERY segment below, translate and format the ACTUAL spoken words in `text` into clean, accurate on-screen subtitles:
- `text_en`: clean, crisp English spoken words (fix minor ASR punctuation/casing, keep full spoken meaning; NO #hashtags, NO emojis, NO brackets).
- `text_si`: accurate, natural spoken Sinhala (සිංහල) translation of that exact spoken segment (concise 4-9 words, NO #hashtags, NO emojis).
Do NOT replace the spoken line with a generic video title or hook summary — keep the true spoken dialogue aligned to each `idx`, `start`, and `end`.
Optional topic context: {hook_context_en} / {hook_context_si}

Segments JSON:
{json.dumps(compact, ensure_ascii=False)}
""".strip()

    try:
        client = _build_client()
        resp = _generate_with_model_fallback(
            client,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=CaptionsResponseSchema,
                temperature=0.2,
            ),
            prefer_lite=True,
            thinking_budget=0,
        )
        parsed = _extract_json_text(resp.text)
        by_idx = {int(c["idx"]): c for c in parsed.get("captions", [])}

        enriched: list[dict[str, Any]] = []
        for i, seg in enumerate(segments):
            item = by_idx.get(i, {})
            raw_en = (item.get("text_en") or seg["text"]).strip()
            raw_si = (item.get("text_si") or "").strip()
            text_en = re.sub(r"\s*#\S+", "", raw_en).strip() or seg["text"]
            text_si = re.sub(r"\s*#\S+", "", raw_si).strip()
            enriched.append(
                {
                    **seg,
                    "text_en": text_en,
                    "text_si": text_si,
                }
            )
        return enriched
    except Exception:
        # Non-fatal fallback: keep raw faster-whisper words/text if translation fails
        return [{**s, "text_en": s["text"], "text_si": ""} for s in segments]
