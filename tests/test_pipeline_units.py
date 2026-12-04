"""Unit and smoke integration tests for Video AutoCut."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.services.caption_renderer import (
    render_caption_overlay_rgba,
    render_hook_banner_rgba,
    render_sinhala_test_card,
)
from app.services.gemini_service import normalize_timestamp, parse_timestamp_to_seconds
from app.services.video_editor import _frame_to_aspect, edit_and_export_clip, probe_video_info
from app.services.youtube_service import extract_youtube_id, parse_vtt_or_srt_to_transcript


def test_timestamp_parsing_and_normalization() -> None:
    assert parse_timestamp_to_seconds("01:25") == 85
    assert parse_timestamp_to_seconds("01:02:03") == 3723
    assert parse_timestamp_to_seconds("invalid") is None
    assert parse_timestamp_to_seconds("-1:10") is None
    assert normalize_timestamp("01:25") == "00:01:25"
    assert normalize_timestamp("02:05:09") == "02:05:09"


def test_youtube_id_extraction() -> None:
    assert extract_youtube_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_id("https://youtu.be/dQw4w9WgXcQ?t=12") == "dQw4w9WgXcQ"
    assert extract_youtube_id("https://www.youtube.com/shorts/abcDEF12345") == "abcDEF12345"
    assert extract_youtube_id("https://www.youtube.com/live/xyz78901234?feature=share") == "xyz78901234"


def test_vtt_deduplication_parser() -> None:
    sample_vtt = """WEBVTT
Kind: captions
Language: en

00:00:01.000 --> 00:00:03.000
<c>Hello</c> everyone

00:00:02.000 --> 00:00:04.000
Hello everyone welcome back

00:00:04.500 --> 00:00:06.500
Today we test Sinhala hooks!
"""
    parsed = parse_vtt_or_srt_to_transcript(sample_vtt)
    assert "[00:00:01] Hello everyone" in parsed
    assert "[00:00:02] welcome back" in parsed
    assert "[00:00:04] Today we test Sinhala hooks!" in parsed


def test_sinhala_caption_and_banner_rendering(tmp_path: Path) -> None:
    card_path = tmp_path / "sinhala_test.png"
    info = render_sinhala_test_card(str(card_path), "සුපිරිම Hook එකක්! ප්‍රතිඵලය බලන්න")
    assert card_path.exists() and card_path.stat().st_size > 1000
    assert info["font_used"]

    banner = render_hook_banner_rgba(
        1080,
        1920,
        hook_en="Nobody tells you this secret!",
        hook_si="කවුරුත් නොකියන සුපිරි රහස මෙන්න!",
        wow_factor_en="High curiosity opener",
        wow_factor_si="කුතුහලය දනවන ආරම්භයක්",
        caption_language="bilingual",
        bounce_animation=True,
        elapsed=0.2,
    )
    assert banner.size == (1080, 1920)

    cue = {
        "start": 0.0,
        "end": 2.0,
        "primary_text": "මේක ඇත්තටම වැඩ කරනවා!",
        "secondary_text": "This actually works!",
        "words": [
            {"word": "මේක", "start": 0.0, "end": 0.5},
            {"word": "ඇත්තටම", "start": 0.5, "end": 1.1},
            {"word": "වැඩ", "start": 1.1, "end": 1.5},
            {"word": "කරනවා!", "start": 1.5, "end": 2.0},
        ],
    }
    for style in ("bounce_pop", "neon_pill", "gold_cinema", "minimal"):
        ov = render_caption_overlay_rgba(
            1080,
            1920,
            cue=cue,
            active_word_idx=1,
            word_elapsed=0.08,
            caption_style=style,
            bounce_animation=True,
            show_wow_badge=True,
            progress_ratio=0.45,
        )
        assert ov.size == (1080, 1920)


def test_aspect_ratio_framing() -> None:
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    for ratio, (tw, th) in [("9:16", (1080, 1920)), ("16:9", (1920, 1080)), ("1:1", (1080, 1080))]:
        for mode in ("smart_face", "blur_fit", "center_crop"):
            out = _frame_to_aspect(dummy, tw, th, crop_mode=mode, center_x=640.0)
            assert out.shape == (th, tw, 3)


def test_synthetic_clip_render_pipeline(tmp_path: Path) -> None:
    raw_mp4 = tmp_path / "synthetic_input.mp4"
    out_mp4 = tmp_path / "synthetic_output_9x16.mp4"

    # Generate a 3-second synthetic 1280x720 test video with sine audio via ffmpeg
    subprocess.run(
        [
            settings.ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=3:size=1280x720:rate=24",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(raw_mp4),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    stats = edit_and_export_clip(
        raw_mp4,
        out_mp4,
        hook_data={
            "hook_en": "Wait till the end!",
            "hook_si": "අවසානය දක්වා බලන්න!",
            "wow_factor_en": "Unexpected reveal",
            "wow_factor_si": "අනපේක්ෂිත හෙළිදරව්ව",
            "caption_en": "Watch how cleanly this renders.",
            "caption_si": "මෙය කෙතරම් පැහැදිලිව පෙනෙනවාද බලන්න.",
        },
        aspect_ratio="9:16",
        crop_mode="blur_fit",
        caption_language="auto_whisper",
        caption_style="bounce_pop",
        bounce_animation=True,
        show_hook_banner=True,
        show_wow_badge=True,
        auto_cut_silence=False,
        scene_detect=True,
    )
    assert out_mp4.exists() and out_mp4.stat().st_size > 20_000
    assert stats["width"] == 1080 and stats["height"] == 1920
    probed = probe_video_info(out_mp4)
    assert probed["width"] == 1080 and probed["height"] == 1920
    assert probed["duration"] >= 2.0


def test_fastapi_root_ui_served() -> None:
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Video AutoCut Studio" in resp.text
