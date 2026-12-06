"""Studio audio synthesis, podcast voice purification, background music ducking & bounce SFX mixing."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np

from app.config import settings

SAMPLE_RATE = 44100


def _write_stereo_wav(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Write float32 [-1, 1] mono or stereo samples to a 16-bit PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if samples.ndim == 1:
        stereo = np.stack([samples, samples], axis=1)
    else:
        stereo = samples
    clipped = np.clip(stereo, -0.98, 0.98)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _synthesize_whoosh(duration: float, f_start: float, f_end: float, peak_amp: float = 0.45) -> np.ndarray:
    """Create a smooth filtered noise sweep whoosh SFX."""
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, duration, n, endpoint=False)
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 1.0, n)

    # Moving resonant sine + smoothed noise envelope
    freqs = np.linspace(f_start, f_end, n)
    phase = 2.0 * np.pi * np.cumsum(freqs) / SAMPLE_RATE
    body = np.sin(phase) * 0.35

    # Simple 2-pass boxcar smooth on noise for warm air whoosh
    kernel = np.ones(64) / 64.0
    airy = np.convolve(noise, kernel, mode="same") * 1.4
    env = np.sin(np.pi * (t / duration)) ** 1.7
    return ((airy + body) * env * peak_amp).astype(np.float32)


def _synthesize_bounce_pop(duration: float = 0.11) -> np.ndarray:
    """Create a soft, pleasant bubble-pop sound for caption bounces."""
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, duration, n, endpoint=False)
    # Pitch drop from 620 Hz -> 240 Hz with snappy exponential decay
    freq = 240.0 + 380.0 * np.exp(-t * 36.0)
    phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    env = np.exp(-t * 34.0) * np.minimum(1.0, t / 0.006)
    wave_out = (np.sin(phase) + 0.25 * np.sin(2.0 * phase)) * env * 0.50
    return wave_out.astype(np.float32)


def _synthesize_hook_chime(duration: float = 0.60) -> np.ndarray:
    """Create a gentle, shimmering two-note highlight chime."""
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, duration, n, endpoint=False)
    env1 = np.exp(-t * 6.5) * np.minimum(1.0, t / 0.015)
    t2 = np.maximum(0.0, t - 0.10)
    env2 = np.where(t >= 0.10, np.exp(-t2 * 5.5) * np.minimum(1.0, t2 / 0.015), 0.0)
    note1 = np.sin(2 * np.pi * 659.25 * t) * env1 * 0.28  # E5
    note2 = np.sin(2 * np.pi * 987.77 * t) * env2 * 0.30  # B5
    return (note1 + note2).astype(np.float32)


def _synthesize_ambient_bed(preset: str, duration: float = 16.0) -> np.ndarray:
    """Synthesize a seamless loopable warm ambient music bed suitable under podcasts."""
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, duration, n, endpoint=False)

    if preset == "cinematic_story":
        chords = [(130.81, 196.00, 233.08), (116.54, 174.61, 207.65)]  # Cm / Bb
        pulse_hz = 1.0
    elif preset == "chill_lofi":
        chords = [(220.00, 261.63, 329.63, 392.00), (174.61, 220.00, 261.63, 329.63)]  # Am7 / Fmaj7
        pulse_hz = 0.75
    else:  # ambient_podcast
        chords = [(196.00, 246.94, 293.66, 369.99), (164.81, 246.94, 293.66, 329.63)]  # Gmaj7 / Em7
        pulse_hz = 0.5

    seg_len = n // len(chords)
    out = np.zeros(n, dtype=np.float32)
    for idx, chord in enumerate(chords):
        start = idx * seg_len
        end = n if idx == len(chords) - 1 else (idx + 1) * seg_len
        seg_t = t[start:end]
        pad = np.zeros_like(seg_t)
        for f in chord:
            pad += np.sin(2 * np.pi * f * seg_t) * 0.12
            pad += np.sin(2 * np.pi * (f * 0.5) * seg_t) * 0.08
        # Smooth chord crossfade envelope + subtle warm pulse
        local_pos = np.linspace(0.0, 1.0, len(seg_t), endpoint=False)
        chord_env = np.minimum(1.0, local_pos / 0.12) * np.minimum(1.0, (1.0 - local_pos) / 0.12)
        pulse = 0.82 + 0.18 * np.sin(2 * np.pi * pulse_hz * seg_t)
        out[start:end] = pad * chord_env * pulse

    # Seamless loop crossfade at ends
    fade = min(4410, n // 10)
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    out[:fade] *= ramp
    out[-fade:] *= (1.0 - ramp)
    return out


def ensure_audio_assets() -> dict[str, Path]:
    """Ensure all synthesized studio SFX and built-in music beds exist on disk."""
    sfx_assets = {
        "intro_whoosh": settings.sfx_dir / "intro_whoosh.wav",
        "transition_whoosh": settings.sfx_dir / "transition_whoosh.wav",
        "bounce_pop": settings.sfx_dir / "bounce_pop.wav",
        "hook_chime": settings.sfx_dir / "hook_chime.wav",
    }
    if not sfx_assets["intro_whoosh"].exists():
        _write_stereo_wav(sfx_assets["intro_whoosh"], _synthesize_whoosh(0.45, 180.0, 950.0, 0.42))
    if not sfx_assets["transition_whoosh"].exists():
        _write_stereo_wav(sfx_assets["transition_whoosh"], _synthesize_whoosh(0.28, 320.0, 1200.0, 0.36))
    if not sfx_assets["bounce_pop"].exists():
        _write_stereo_wav(sfx_assets["bounce_pop"], _synthesize_bounce_pop(0.11))
    if not sfx_assets["hook_chime"].exists():
        _write_stereo_wav(sfx_assets["hook_chime"], _synthesize_hook_chime(0.60))

    music_assets = {
        "ambient_podcast": settings.music_dir / "ambient_podcast.wav",
        "chill_lofi": settings.music_dir / "chill_lofi.wav",
        "cinematic_story": settings.music_dir / "cinematic_story.wav",
    }
    for name, path in music_assets.items():
        if not path.exists():
            _write_stereo_wav(path, _synthesize_ambient_bed(name, duration=16.0))

    return {**sfx_assets, **music_assets}


def resolve_bg_music_path(bg_music: str) -> Optional[Path]:
    """Resolve a built-in music preset name or uploaded custom music filename."""
    if not bg_music or bg_music == "none":
        return None
    assets = ensure_audio_assets()
    if bg_music in assets and assets[bg_music].exists():
        return assets[bg_music]
    uploads_dir = settings.audio_dir / "uploads"
    candidate = uploads_dir / Path(bg_music).name
    if candidate.exists() and candidate.is_file():
        return candidate
    return None


def list_available_audio_library() -> dict[str, Any]:
    """List custom uploaded background audio tracks (never suggests built-in tracks)."""
    uploads_dir = settings.audio_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    custom_tracks = sorted(
        p.name for p in uploads_dir.iterdir() if p.is_file() and p.suffix.lower() in {".mp3", ".wav", ".m4a", ".aac", ".ogg"}
    )
    return {
        "music_presets": [
            {"id": "none", "label": "Disabled (Keep Original Video Audio)"},
            *[{"id": fname, "label": f"Custom Audio: {fname}"} for fname in custom_tracks],
        ],
        "sfx": [
            {"id": "intro_whoosh", "label": "Intro Whoosh"},
            {"id": "transition_whoosh", "label": "Transition / Speaker Swish"},
            {"id": "bounce_pop", "label": "Caption Bounce Pop"},
            {"id": "hook_chime", "label": "Hook Reveal Chime"},
        ],
    }


def _media_has_audio_stream(media_path: Path) -> bool:
    cmd = [
        settings.ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=index",
        "-of",
        "csv=p=0",
        str(media_path),
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10)
        return bool(res.stdout.strip())
    except Exception:
        return True


def build_studio_audio_mix(
    source_media_path: Path,
    output_wav_path: Path,
    *,
    duration: float,
    voice_enhance: bool = False,
    transitions: bool = True,
    bg_music: str = "none",
    bg_music_volume: float = 0.12,
    sfx_enabled: bool = False,
    sfx_intro_whoosh: bool = False,
    sfx_transition_whoosh: bool = False,
    sfx_caption_pop: bool = False,
    sfx_hook_chime: bool = False,
    sfx_volume: float = 0.28,
    cue_start_times: Optional[list[float]] = None,
    transition_times: Optional[list[float]] = None,
) -> Path:
    """
    Preserve clean original video audio by default, or optionally layer
    voice purification, user-uploaded custom background audio, and SFX when explicitly enabled.
    """
    has_voice = _media_has_audio_stream(source_media_path)
    music_path = resolve_bg_music_path(bg_music)
    needs_sfx = bool(sfx_enabled and sfx_volume > 0.01)
    assets = ensure_audio_assets() if needs_sfx else {}

    inputs: list[str] = []
    filter_parts: list[str] = []
    mix_labels: list[str] = []
    in_idx = 0

    if has_voice:
        inputs.extend(["-i", str(source_media_path)])
        voice_chain = []
        if voice_enhance:
            # Podcast voice clarity chain: de-rumble, gentle de-noise, vocal warmth/presence, compressor
            voice_chain.extend(
                [
                    "highpass=f=80",
                    "afftdn=nf=-24",
                    "equalizer=f=3200:t=q:w=1.4:g=2.5",
                    "acompressor=threshold=-18dB:ratio=2.8:attack=15:release=180",
                    "loudnorm=I=-14:TP=-1.5:LRA=11",
                ]
            )
        elif music_path or needs_sfx:
            voice_chain.append("loudnorm=I=-14:TP=-1.5:LRA=11")
        if transitions and duration > 1.2:
            fade_out_start = max(0.3, duration - 0.32)
            voice_chain.append(f"afade=t=in:st=0:d=0.20,afade=t=out:st={fade_out_start:.2f}:d=0.30")
        voice_chain.append("aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo")
        filter_parts.append(f"[{in_idx}:a]{','.join(voice_chain)}[voice]")
        mix_labels.append("[voice]")
        in_idx += 1
    else:
        inputs.extend(["-f", "lavfi", "-t", f"{duration:.3f}", "-i", "anullsrc=r=44100:cl=stereo"])
        filter_parts.append(f"[{in_idx}:a]aresample=44100[voice]")
        mix_labels.append("[voice]")
        in_idx += 1

    # Background music bed
    if music_path and bg_music_volume > 0.005:
        inputs.extend(["-stream_loop", "-1", "-i", str(music_path)])
        vol = max(0.0, min(0.6, float(bg_music_volume)))
        fade_out_m = max(0.4, duration - 0.8)
        filter_parts.append(
            f"[{in_idx}:a]atrim=0:{duration:.3f},asetpts=PTS-STARTPTS,"
            f"aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"volume={vol:.3f},afade=t=in:st=0:d=0.5,afade=t=out:st={fade_out_m:.2f}:d=0.75[bgm]"
        )
        mix_labels.append("[bgm]")
        in_idx += 1

    # Scheduled SFX events (max 22 events for crisp, fast mixing without filtergraph bloat)
    if sfx_enabled and sfx_volume > 0.01:
        events: list[tuple[str, float]] = []
        if sfx_intro_whoosh:
            events.append(("intro_whoosh", 0.04))
        if sfx_hook_chime:
            events.append(("hook_chime", 0.14))
        if sfx_transition_whoosh and transition_times:
            for tt in transition_times:
                if 0.35 < tt < duration - 0.3:
                    events.append(("transition_whoosh", float(tt)))
        if sfx_caption_pop and cue_start_times:
            last_pop = -1.0
            for ct in cue_start_times:
                # Space caption pops cleanly >= 0.75s apart so they feel rhythmic, never spammy
                if 0.1 <= ct < duration - 0.2 and (ct - last_pop) >= 0.75:
                    events.append(("bounce_pop", float(ct)))
                    last_pop = ct

        sfx_vol = max(0.0, min(1.0, float(sfx_volume)))
        for ev_idx, (sfx_name, t_sec) in enumerate(events[:22]):
            sfx_path = assets.get(sfx_name)
            if not sfx_path or not sfx_path.exists():
                continue
            delay_ms = max(0, int(round(t_sec * 1000.0)))
            lbl = f"sfx{ev_idx}"
            inputs.extend(["-i", str(sfx_path)])
            filter_parts.append(
                f"[{in_idx}:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"volume={sfx_vol:.3f},adelay={delay_ms}|{delay_ms}[{lbl}]"
            )
            mix_labels.append(f"[{lbl}]")
            in_idx += 1

    if len(mix_labels) == 1:
        filter_parts.append(f"{mix_labels[0]}alimiter=limit=0.95[aout]")
    else:
        inputs_str = "".join(mix_labels)
        filter_parts.append(
            f"{inputs_str}amix=inputs={len(mix_labels)}:duration=first:dropout_transition=2:normalize=0,"
            f"alimiter=limit=0.95[aout]"
        )

    cmd = [
        settings.ffmpeg_bin,
        "-y",
        "-nostats",
        "-loglevel",
        "error",
        *inputs,
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        "[aout]",
        "-t",
        f"{duration:.3f}",
        "-c:a",
        "pcm_s16le",
        str(output_wav_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return output_wav_path
