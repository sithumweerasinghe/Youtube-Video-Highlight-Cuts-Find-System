"""Unit and smoke integration tests for Video AutoCut."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.models import PreviewFrameRequest, RenderClipsRequest
from app.services.audio_service import build_studio_audio_mix, ensure_audio_assets, list_available_audio_library
from app.services.broll_service import (
    BrollClipPlayer,
    _create_stylized_topic_graphic,
    composite_broll_onto_frame,
)
from app.services.caption_renderer import (
    FONT_PRESETS,
    render_caption_overlay_rgba,
    render_hook_banner_rgba,
    render_sinhala_test_card,
)
from app.services.gemini_service import _generate_with_model_fallback, normalize_timestamp, parse_timestamp_to_seconds
from app.services.transcriber import build_clip_captions, slice_transcript_to_cues
from app.services.video_editor import (
    _alpha_composite_rgba_onto_bgr,
    _build_piecewise_smooth_centers,
    _frame_to_aspect,
    _rounded_card_mask,
    compute_smart_face_centers,
    edit_and_export_clip,
    generate_live_preview_png,
    probe_video_info,
    snap_clip_to_complete_sentence_end,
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
    assert req.voice_enhance is False
    assert req.sfx_enabled is False
    assert req.sfx_intro_whoosh is False
    assert req.sfx_transition_whoosh is False
    assert req.sfx_caption_pop is False
    assert req.bg_music == "none"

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


def test_studio_audio_synthesis_and_mix(tmp_path: Path) -> None:
    lib = list_available_audio_library()
    assert lib["music_presets"][0]["id"] == "none"
    assert not any(m["id"] in {"ambient_podcast", "chill_lofi", "cinematic_story"} for m in lib["music_presets"])
    assert len(lib["sfx"]) == 4

    # Generate a 4-second synthetic video with voice-range tone and pause at 3.1s
    raw_mp4 = tmp_path / "audio_test.mp4"
    subprocess.run(
        [
            settings.ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=4:size=640x360:rate=24",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:duration=4",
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

    # Default untouched clean audio mix (voice_enhance=False, bg_music='none', sfx_enabled=False)
    clean_wav = tmp_path / "clean_out.wav"
    build_studio_audio_mix(raw_mp4, clean_wav, duration=4.0)
    assert clean_wav.exists() and clean_wav.stat().st_size > 100_000

    # Optional explicit SFX + custom audio synthesis still works when explicitly enabled
    assets = ensure_audio_assets()
    for name in ("intro_whoosh", "transition_whoosh", "bounce_pop", "hook_chime"):
        assert name in assets and assets[name].exists() and assets[name].stat().st_size > 1000
    mixed_wav = tmp_path / "mixed_out.wav"
    build_studio_audio_mix(
        raw_mp4,
        mixed_wav,
        duration=4.0,
        voice_enhance=True,
        transitions=True,
        bg_music="ambient_podcast",
        bg_music_volume=0.14,
        sfx_enabled=True,
        sfx_intro_whoosh=True,
        sfx_transition_whoosh=True,
        sfx_caption_pop=True,
        sfx_hook_chime=True,
        sfx_volume=0.30,
        cue_start_times=[0.2, 1.5, 2.8],
        transition_times=[1.8],
    )
    assert mixed_wav.exists() and mixed_wav.stat().st_size > 100_000

    snapped = tmp_path / "snapped.mp4"
    snap_clip_to_complete_sentence_end(raw_mp4, nominal_duration=2.5, output_path=snapped)
    assert snapped.exists() and snapped.stat().st_size > 10_000


def test_gemini_503_fallback_recovery() -> None:
    from google.genai import errors as genai_errors
    from google.genai import types
    from app.services.gemini_service import _compact_transcript_for_llm

    compacted = _compact_transcript_for_llm(
        "[00:00:01] Hello Sri Lanka\n[00:00:02] Hello Sri Lanka\n\n[00:00:05] Beautiful country\n"
    )
    assert compacted.count("Hello Sri Lanka") == 1
    assert "Beautiful country" in compacted

    calls: list[str] = []

    class _FakeModels:
        def generate_content(self, *, model: str, contents: str, config: types.GenerateContentConfig):
            calls.append(model)
            if len(calls) <= 2:
                raise genai_errors.ServerError(503, {"error": {"code": 503, "message": "high demand"}}, None)
            return {"ok_model": model}

    class _FakeClient:
        models = _FakeModels()

    res = _generate_with_model_fallback(
        _FakeClient(),  # type: ignore[arg-type]
        contents="hello",
        config=types.GenerateContentConfig(),
    )
    assert res["ok_model"] != calls[0]
    assert len(calls) == 3

    lite_calls: list[str] = []

    class _FakeLiteModels:
        def generate_content(self, *, model: str, contents: str, config: types.GenerateContentConfig):
            lite_calls.append(model)
            return {"ok_model": model}

    class _FakeLiteClient:
        models = _FakeLiteModels()

    lite_res = _generate_with_model_fallback(
        _FakeLiteClient(),  # type: ignore[arg-type]
        contents="hello",
        config=types.GenerateContentConfig(),
        prefer_lite=True,
        thinking_budget=0,
    )
    assert "lite" in lite_res["ok_model"]


def test_broll_cutaway_animations(tmp_path: Path) -> None:
    from app.services.broll_service import _score_media_title

    assert _score_media_title("File:Colombo Lotus Tower skyline.jpg", "Colombo skyline", 1600, 900) > _score_media_title(
        "File:Random object.jpg", "Colombo skyline", 800, 1200
    )

    shifted = _frame_to_aspect(
        np.full((720, 1280, 3), 80, dtype=np.uint8),
        1080,
        1920,
        crop_mode="cinema_fit",
        center_x=640.0,
        vertical_offset_ratio=0.115,
    )
    assert shifted.shape == (1920, 1080, 3)

    img_path = tmp_path / "srilanka_card.png"
    _create_stylized_topic_graphic("Sri Lanka", "ශ්‍රී ලංකාව", img_path)
    assert img_path.exists() and img_path.stat().st_size > 5000

    for idx in range(4):
        p_idx = BrollClipPlayer(
            {
                "media_path": str(img_path),
                "is_video": False,
                "topic_en": "Sri Lanka",
                "topic_si": "ශ්‍රී ලංකාව",
            },
            broll_idx=idx,
        )
        base = np.full((1920, 1080, 3), 30, dtype=np.uint8)
        for sample_t in (1.58, 2.5, 4.38):
            out = composite_broll_onto_frame(
                base,
                p_idx,
                t=sample_t,
                start=1.5,
                end=4.5,
                layout_mode="full_cutaway",
                rounded_mask_fn=_rounded_card_mask,
                alpha_comp_fn=_alpha_composite_rgba_onto_bgr,
            )
            assert out.shape == (1920, 1080, 3)
        p_idx.close()

    player = BrollClipPlayer(
        {
            "media_path": str(img_path),
            "is_video": False,
            "topic_en": "Sri Lanka",
            "topic_si": "ශ්‍රී ලංකාව",
        }
    )
    for w, h in ((1080, 1920), (1920, 1080)):
        base = np.full((h, w, 3), 30, dtype=np.uint8)
        for layout in ("pip_card", "full_cutaway", "split_screen"):
            out = composite_broll_onto_frame(
                base,
                player,
                t=2.5,
                start=1.5,
                end=4.5,
                layout_mode=layout,
                rounded_mask_fn=_rounded_card_mask,
                alpha_comp_fn=_alpha_composite_rgba_onto_bgr,
            )
            assert out.shape == (h, w, 3)
    player.close()


def test_fastapi_root_ui_served() -> None:
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Live Interactive Preview" in resp.text
    assert "Cinema Fit" in resp.text
    assert "Caption Text Size" in resp.text
    assert "Subtitle Font Design" in resp.text
    assert "Podcast Voice Purification" in resp.text
    assert "Smart Complete-Sentence Ending" in resp.text
    assert "Auto AI Visual B-Roll Cutaways" in resp.text
    assert "Google Flow" in resp.text
    assert 'id="toggleHookBanner" type="checkbox"' in resp.text
    assert 'id="toggleHookBanner" type="checkbox" checked' not in resp.text
    assert 'id="toggleVoiceEnhance" type="checkbox" checked' not in resp.text
    assert 'id="toggleSfxMaster" type="checkbox" checked' not in resp.text
    assert "Warm Podcast Pad" not in resp.text
    assert "+ Add Custom Audio" in resp.text

    lib_resp = client.get("/api/audio/library")
    assert lib_resp.status_code == 200
    ids = [m["id"] for m in lib_resp.json()["music_presets"]]
    assert ids[0] == "none"
    assert "ambient_podcast" not in ids
    assert "chill_lofi" not in ids
    assert "cinematic_story" not in ids

    sfx_resp = client.get("/api/audio/preview/sfx/bounce_pop")
    assert sfx_resp.status_code == 200 and len(sfx_resp.content) > 1000
