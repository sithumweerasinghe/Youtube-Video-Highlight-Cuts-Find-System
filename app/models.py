"""Pydantic schemas and editing option enums for Video AutoCut."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class AspectRatio(str, Enum):
    PORTRAIT = "9:16"
    LANDSCAPE = "16:9"
    SQUARE = "1:1"
    ORIGINAL = "original"


class CropMode(str, Enum):
    CINEMA_FIT = "cinema_fit"
    SMART_FACE = "smart_face"
    BLUR_FIT = "blur_fit"
    CENTER_CROP = "center_crop"


class CaptionLanguage(str, Enum):
    BILINGUAL = "bilingual"
    SINHALA = "sinhala"
    ENGLISH = "english"
    AUTO_WHISPER = "auto_whisper"


class CaptionStyle(str, Enum):
    BOUNCE_POP = "bounce_pop"
    NEON_PILL = "neon_pill"
    GOLD_CINEMA = "gold_cinema"
    MINIMAL = "minimal"


class CaptionFont(str, Enum):
    MODERN_SANS = "modern_sans"
    VIRAL_DISPLAY = "viral_display"
    EDITORIAL_SERIF = "editorial_serif"
    ROUNDED_CLEAN = "rounded_clean"
    CINEMA_SERIF = "cinema_serif"


class CaptionPosition(str, Enum):
    BOTTOM = "bottom"
    LOWER_THIRD = "lower_third"
    CENTER = "center"


class AnalyzeVideoRequest(BaseModel):
    video_url: str = Field(..., min_length=5, description="YouTube video URL")
    min_seconds: int = Field(default=10, ge=5, le=180)
    max_hooks: int = Field(default=10, ge=1, le=25)
    use_whisper_fallback: bool = Field(
        default=True,
        description="If YouTube captions are unavailable, extract audio-only track and transcribe via faster-whisper",
    )


class UpdateHookRequest(BaseModel):
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    hook_en: Optional[str] = None
    hook_si: Optional[str] = None
    wow_factor_en: Optional[str] = None
    wow_factor_si: Optional[str] = None
    caption_en: Optional[str] = None
    caption_si: Optional[str] = None
    is_selected: Optional[bool] = None


class BackgroundMusicPreset(str, Enum):
    NONE = "none"
    AMBIENT_PODCAST = "ambient_podcast"
    CHILL_LOFI = "chill_lofi"
    CINEMATIC_STORY = "cinematic_story"


class BrollStyle(str, Enum):
    SMART_MIX = "smart_mix"
    PIP_CARD = "pip_card"
    FULL_CUTAWAY = "full_cutaway"
    SPLIT_SCREEN = "split_screen"


class BrollMomentInput(BaseModel):
    id: int = 1
    start: float
    end: float
    topic_en: str = ""
    topic_si: str = ""
    search_query: str = ""
    flow_prompt: str = ""
    layout: str = "full_cutaway"
    custom_media: Optional[str] = None


class PlanBrollRequest(BaseModel):
    video_id: int
    hook_id: int
    max_moments: int = Field(default=5, ge=1, le=8)


class RenderClipsRequest(BaseModel):
    video_id: int
    hook_ids: list[int] = Field(..., min_length=1, description="Database hook IDs to download & edit")
    aspect_ratio: AspectRatio = AspectRatio.PORTRAIT
    crop_mode: CropMode = CropMode.CINEMA_FIT
    caption_language: CaptionLanguage = CaptionLanguage.BILINGUAL
    caption_style: CaptionStyle = CaptionStyle.BOUNCE_POP
    caption_font: CaptionFont = CaptionFont.MODERN_SANS
    caption_scale: float = Field(default=1.0, ge=0.55, le=2.0)
    caption_position: CaptionPosition = CaptionPosition.BOTTOM
    bounce_animation: bool = True
    show_hook_banner: bool = False
    show_wow_badge: bool = True
    transitions: bool = True
    auto_cut_silence: bool = True
    scene_detect: bool = True
    smart_end_snap: bool = True
    voice_enhance: bool = False
    bg_music: str = "none"
    bg_music_volume: float = Field(default=0.12, ge=0.0, le=0.6)
    sfx_enabled: bool = False
    sfx_intro_whoosh: bool = False
    sfx_transition_whoosh: bool = False
    sfx_caption_pop: bool = False
    sfx_hook_chime: bool = False
    sfx_volume: float = Field(default=0.28, ge=0.0, le=1.0)
    auto_broll: bool = True
    broll_style: BrollStyle = BrollStyle.SMART_MIX
    broll_moments: Optional[list[BrollMomentInput]] = None
    download_full_video: bool = Field(
        default=False,
        description="Default False: download ONLY selected clip sections via yt-dlp --download-sections",
    )
    quality_height: int = Field(default=1080, ge=360, le=2160)


class PreviewFrameRequest(BaseModel):
    video_id: int
    hook_id: Optional[int] = None
    aspect_ratio: AspectRatio = AspectRatio.PORTRAIT
    crop_mode: CropMode = CropMode.CINEMA_FIT
    caption_language: CaptionLanguage = CaptionLanguage.BILINGUAL
    caption_style: CaptionStyle = CaptionStyle.BOUNCE_POP
    caption_font: CaptionFont = CaptionFont.MODERN_SANS
    caption_scale: float = Field(default=1.0, ge=0.55, le=2.0)
    caption_position: CaptionPosition = CaptionPosition.BOTTOM
    bounce_animation: bool = True
    show_hook_banner: bool = False
    show_wow_badge: bool = True


class JobResponse(BaseModel):
    job_id: str
    video_id: Optional[int] = None
    status: str
    progress: int
    message: str
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
