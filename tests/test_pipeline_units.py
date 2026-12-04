"""Unit and smoke integration tests for Video AutoCut."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.models import PreviewFrameRequest, RenderClipsRequest
from app.services.caption_renderer import (
    FONT_PRESETS,
    render_caption_overlay_rgba,
    render_hook_banner_rgba,
    render_sinhala_test_card,
)
from app.services.gemini_service import normalize_timestamp, parse_timestamp_to_seconds
from app.services.transcriber import build_clip_captions, slice_transcript_to_cues
from app.services.video_editor import (
    _build_piecewise_smooth_centers,
    _frame_to_aspect,
    compute_smart_face_centers,
    edit_and_export_clip,
    generate_live_preview_png,
    probe_video_info,
    track_active_speaker,
)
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


def test_transcript_slicing_full_clip_coverage() -> None:
    transcript = "\n".join(
        [
            "[00:01:00] First sentence in the hook about starting out.",
            "[00:01:05] Second sentence explains why most creators quit early.",
            "[00:01:10] Third sentence reveals the exact trick that changed everything.",
        ]
    )
    cues = slice_transcript_to_cues(transcript, hook_start_sec=60, hook_end_sec=75, clip_duration=15.0)
    assert len(cues) >= 3
    assert cues[0]["start"] == 0.0
    assert cues[-1]["end"] >= 14.0


def test_sinhala_caption_and_banner_rendering_sizes_and_positions(tmp_path: Path) -> None:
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
        opacity=0.85,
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
        for font_name in FONT_PRESETS.keys():
            ov = render_caption_overlay_rgba(
                1080,
                1920,
                cue=cue,
                active_word_idx=1,
                word_elapsed=0.08,
                caption_style=style,
                caption_font=font_name,
                caption_scale=1.35,
                caption_position="bottom",
                bounce_animation=True,
                show_wow_badge=True,
                progress_ratio=0.45,
            )
            assert ov.size == (1080, 1920)


def test_piecewise_speaker_switch_smoothing_and_defaults() -> None:
    req = RenderClipsRequest(video_id=1, hook_ids=[1])
    prev_req = PreviewFrameRequest(video_id=1)
    assert req.show_hook_banner is False
    assert prev_req.show_hook_banner is False

    # Simulate speaker 1 at x=260 for first 30 frames, then speaker 2 at x=1020 for next 30 frames
    samples = [(i * 5, 260.0, False) for i in range(6)] + [(30 + i * 5, 1020.0, i == 0) for i in range(6)]
    centers, switches = _build_piecewise_smooth_centers(samples, total_frames=60, fps=30.0, default_cx=640.0)
    assert len(centers) == 60
    assert len(switches) == 1 and switches[0] == 1.0
    assert centers[29] < 320.0
    assert centers[30] > 960.0


def test_aspect_ratio_framing_and_live_preview(tmp_path: Path) -> None:
    dummy = np.full((720, 1280, 3), 80, dtype=np.uint8)
    for ratio, (tw, th) in [("9:16", (1080, 1920)), ("16:9", (1920, 1080)), ("1:1", (1080, 1080))]:
        for mode in ("cinema_fit", "smart_face", "blur_fit", "center_crop"):
            out = _frame_to_aspect(dummy, tw, th, crop_mode=mode, center_x=640.0)
            assert out.shape == (th, tw, 3)

    prev_png = tmp_path / "preview.png"
    generate_live_preview_png(
        dummy,
        prev_png,
        hook_data={
            "hook_en": "Never lose edges again!",
            "hook_si": "දැන් වීඩියෝව කැපෙන්නේ නැහැ!",
            "caption_en": "Full frame cinema portrait preview.",
            "caption_si": "සම්පූර්ණ වීඩියෝවම පැහැදිලිව පෙනෙනවා.",
        },
        aspect_ratio="9:16",
        crop_mode="cinema_fit",
        caption_scale=1.2,
        caption_position="bottom",
    )
    assert prev_png.exists() and prev_png.stat().st_size > 5000


def test_synthetic_clip_render_pipeline(tmp_path: Path) -> None:
    raw_mp4 = tmp_path / "synthetic_input.mp4"
    out_mp4 = tmp_path / "synthetic_output_9x16.mp4"

    subprocess.run(
        [
            settings.ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=4:size=1280x720:rate=24",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=4",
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
            "start_seconds": 0,
            "end_seconds": 4,
            "hook_en": "Wait till the end!",
            "hook_si": "අවසානය දක්වා බලන්න!",
            "wow_factor_en": "Unexpected reveal",
            "wow_factor_si": "අනපේක්ෂිත හෙළිදරව්ව",
            "summary_en": "First part of the story leads to an unforgettable ending right here.",
            "summary_si": "මෙම කතාවේ පළමු කොටස අමතක නොවන අවසානයකට යොමු කරයි.",
            "caption_en": "Watch how cleanly this renders.",
            "caption_si": "මෙය කෙතරම් පැහැදිලිව පෙනෙනවාද බලන්න.",
        },
        aspect_ratio="9:16",
        crop_mode="cinema_fit",
        caption_language="bilingual",
        caption_style="neon_pill",
        caption_scale=1.15,
        caption_position="bottom",
        bounce_animation=True,
        show_hook_banner=True,
        show_wow_badge=True,
        transitions=True,
        auto_cut_silence=False,
        scene_detect=True,
    )
    assert out_mp4.exists() and out_mp4.stat().st_size > 20_000
    assert stats["width"] == 1080 and stats["height"] == 1920
    assert stats["cues_count"] >= 2
    probed = probe_video_info(out_mp4)
    assert probed["width"] == 1080 and probed["height"] == 1920
    assert probed["duration"] >= 3.0

    # Also verify smart_face tracking works without CascadeClassifier on OpenCV 5.x
    centers = compute_smart_face_centers(raw_mp4, 1280, 720, 24.0, 96)
    assert len(centers) == 96
    assert all(0.0 <= c <= 1280.0 for c in centers)


def test_fastapi_root_ui_served() -> None:
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Live Interactive Preview" in resp.text
    assert "Cinema Fit" in resp.text
    assert "Caption Text Size" in resp.text
    assert "Subtitle Font Design" in resp.text
    assert 'id="toggleHookBanner" type="checkbox"' in resp.text
    assert 'id="toggleHookBanner" type="checkbox" checked' not in resp.text
