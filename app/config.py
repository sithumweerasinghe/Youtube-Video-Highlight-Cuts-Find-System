"""Central configuration loaded from .env for Video AutoCut."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Application settings sourced from environment variables."""

    gemini_api_key: str
    gemini_model: str
    gemini_fast_model: str
    mysql_host: str
    mysql_port: int
    mysql_user: str
    mysql_password: str
    mysql_database: str
    app_host: str
    app_port: int
    data_dir: Path
    hooks_dir: Path
    downloads_dir: Path
    temp_dir: Path
    outputs_dir: Path
    fonts_dir: Path
    audio_dir: Path
    sfx_dir: Path
    music_dir: Path
    broll_dir: Path
    broll_cache_dir: Path
    broll_custom_dir: Path
    pexels_api_key: str
    whisper_model_size: str
    ffmpeg_bin: str
    ffprobe_bin: str
    yt_dlp_bin: str
    sinhala_font_bold: str
    sinhala_font_regular: str
    latin_font_bold: str


def _resolve_existing_path(candidates: list[str], fallback: str = "") -> str:
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    return fallback


def load_settings() -> Settings:
    """Load and normalize settings, ensuring workspace data directories exist."""
    raw_data_dir = os.getenv("DATA_DIR", "data").strip() or "data"
    data_dir = Path(raw_data_dir)
    if not data_dir.is_absolute():
        data_dir = BASE_DIR / data_dir

    hooks_dir = data_dir / "hooks"
    downloads_dir = data_dir / "downloads"
    temp_dir = data_dir / "temp"
    outputs_dir = data_dir / "outputs"
    fonts_dir = data_dir / "fonts"
    audio_dir = data_dir / "audio"
    sfx_dir = audio_dir / "sfx"
    music_dir = audio_dir / "music"
    broll_dir = data_dir / "broll"
    broll_cache_dir = broll_dir / "cache"
    broll_custom_dir = broll_dir / "custom"

    for folder in (
        data_dir,
        hooks_dir,
        downloads_dir,
        temp_dir,
        outputs_dir,
        fonts_dir,
        audio_dir,
        sfx_dir,
        music_dir,
        broll_dir,
        broll_cache_dir,
        broll_custom_dir,
    ):
        folder.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = shutil.which("ffmpeg") or _resolve_existing_path(
        ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"], "ffmpeg"
    )
    ffprobe_bin = shutil.which("ffprobe") or _resolve_existing_path(
        ["/opt/homebrew/bin/ffprobe", "/usr/local/bin/ffprobe"], "ffprobe"
    )
    yt_dlp_bin = shutil.which("yt-dlp") or _resolve_existing_path(
        ["/opt/homebrew/bin/yt-dlp", "/usr/local/bin/yt-dlp"], "yt-dlp"
    )

    sinhala_font_bold = _resolve_existing_path(
        [
            "/System/Library/Fonts/Supplemental/Sinhala Sangam MN.ttc",
            "/System/Library/Fonts/Supplemental/Sinhala MN.ttc",
            "/Library/Fonts/NotoSansSinhala-Bold.ttf",
        ]
    )
    sinhala_font_regular = _resolve_existing_path(
        [
            "/System/Library/Fonts/Supplemental/Sinhala MN.ttc",
            "/System/Library/Fonts/Supplemental/Sinhala Sangam MN.ttc",
            "/Library/Fonts/NotoSansSinhala-Regular.ttf",
        ]
    )
    latin_font_bold = _resolve_existing_path(
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/SFNS.ttf",
            sinhala_font_bold,
        ]
    )

    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash").strip() or "gemini-3.5-flash",
        gemini_fast_model=os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
        mysql_host=os.getenv("MYSQL_HOST", "127.0.0.1").strip() or "127.0.0.1",
        mysql_port=int(os.getenv("MYSQL_PORT", "3306") or "3306"),
        mysql_user=os.getenv("MYSQL_USER", "root").strip() or "root",
        mysql_password=os.getenv("MYSQL_PASSWORD", ""),
        mysql_database=os.getenv("MYSQL_DATABASE", "video auto").strip() or "video auto",
        app_host=os.getenv("APP_HOST", "127.0.0.1").strip() or "127.0.0.1",
        app_port=int(os.getenv("APP_PORT", "8000") or "8000"),
        data_dir=data_dir,
        hooks_dir=hooks_dir,
        downloads_dir=downloads_dir,
        temp_dir=temp_dir,
        outputs_dir=outputs_dir,
        fonts_dir=fonts_dir,
        audio_dir=audio_dir,
        sfx_dir=sfx_dir,
        music_dir=music_dir,
        broll_dir=broll_dir,
        broll_cache_dir=broll_cache_dir,
        broll_custom_dir=broll_custom_dir,
        pexels_api_key=os.getenv("PEXELS_API_KEY", "").strip(),
        whisper_model_size=os.getenv("WHISPER_MODEL_SIZE", "base").strip() or "base",
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
        yt_dlp_bin=yt_dlp_bin,
        sinhala_font_bold=sinhala_font_bold,
        sinhala_font_regular=sinhala_font_regular,
        latin_font_bold=latin_font_bold,
    )


settings = load_settings()
