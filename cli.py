"""Command-line interface for Video AutoCut (analyze YouTube URL -> JSON + MySQL -> clip & edit)."""

from __future__ import annotations

import argparse
import json
import uuid

from app import database as db
from app.models import AspectRatio, BrollStyle, CaptionFont, CaptionLanguage, CaptionPosition, CaptionStyle, CropMode, RenderClipsRequest
from app.services.pipeline import analyze_youtube_video_pipeline, render_selected_clips_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Video AutoCut CLI — Extract viral wow hooks, download selected sections only, and edit with Sinhala/EN bounce captions."
    )
    parser.add_argument("--url", required=True, help="YouTube video URL")
    parser.add_argument("--min-seconds", type=int, default=10, help="Minimum hook duration in seconds")
    parser.add_argument("--max-hooks", type=int, default=10, help="Max hooks to extract")
    parser.add_argument(
        "--top-clips",
        type=int,
        default=3,
        help="Automatically select and render top N hooks (0 = analyze only)",
    )
    parser.add_argument(
        "--aspect-ratio",
        choices=[a.value for a in AspectRatio],
        default="9:16",
        help="Output video aspect ratio",
    )
    parser.add_argument(
        "--crop-mode",
        choices=[c.value for c in CropMode],
        default="cinema_fit",
        help="Framing mode for portrait/square output",
    )
    parser.add_argument(
        "--caption-lang",
        choices=[c.value for c in CaptionLanguage],
        default="bilingual",
        help="Caption language mode",
    )
    parser.add_argument(
        "--caption-style",
        choices=[c.value for c in CaptionStyle],
        default="bounce_pop",
        help="Caption visual design",
    )
    parser.add_argument(
        "--caption-font",
        choices=[f.value for f in CaptionFont],
        default="modern_sans",
        help="Subtitle font design",
    )
    parser.add_argument("--caption-scale", type=float, default=1.0, help="Caption font scale (0.55 - 2.0)")
    parser.add_argument(
        "--caption-position",
        choices=[p.value for p in CaptionPosition],
        default="bottom",
        help="Caption vertical position",
    )
    parser.add_argument("--no-bounce", action="store_true", help="Disable bounce animation")
    parser.add_argument("--hook-banner", action="store_true", help="Enable optional top hook card (disabled by default)")
    parser.add_argument("--no-transitions", action="store_true", help="Disable smooth intro/scene/outro transitions")
    parser.add_argument("--no-autocut", action="store_true", help="Disable auto-editor silence trimming")
    parser.add_argument("--voice-enhance", action="store_true", help="Enable optional podcast voice EQ/denoise (off by default)")
    parser.add_argument("--bg-music", default="none", help="Optional custom uploaded audio filename (disabled by default)")
    parser.add_argument("--bg-music-volume", type=float, default=0.12, help="Custom background audio volume (0.0 - 0.6)")
    parser.add_argument("--sfx", action="store_true", help="Enable optional sound effects (off by default)")
    parser.add_argument("--sfx-volume", type=float, default=0.28, help="SFX volume (0.0 - 1.0)")
    parser.add_argument("--no-smart-end", action="store_true", help="Disable complete-sentence end snapping")
    parser.add_argument("--no-broll", action="store_true", help="Disable AI visual B-roll cutaways")
    parser.add_argument("--broll-style", choices=[b.value for b in BrollStyle], default="smart_mix", help="B-roll animation layout")
    parser.add_argument("--full-download", action="store_true", help="Download full video instead of clip sections")

    args = parser.parse_args()

    print(f"[1/2] Analyzing video: {args.url}")
    analysis = analyze_youtube_video_pipeline(
        video_url=args.url,
        min_seconds=args.min_seconds,
        max_hooks=args.max_hooks,
        progress_cb=lambda pct, msg: print(f"  [{pct:3d}%] {msg}"),
    )
    video = analysis["video"]
    hooks = video["hooks"]
    print(f"Saved JSON -> {analysis['hooks_json_path']}")
    print(f"Saved DB   -> video_id={analysis['video_id']}, extracted {len(hooks)} hooks")

    if args.top_clips <= 0 or not hooks:
        print(json.dumps({"video_id": analysis["video_id"], "hooks_count": len(hooks)}, indent=2))
        return

    chosen_hooks = hooks[: args.top_clips]
    hook_ids = [int(h["id"]) for h in chosen_hooks]
    print(f"[2/2] Rendering {len(hook_ids)} selected clip(s) ({args.aspect_ratio}, {args.caption_lang})...")

    job_id = f"cli_{uuid.uuid4().hex[:10]}"
    db.create_job(job_id, "render", video_id=analysis["video_id"], message="CLI render job")

    req = RenderClipsRequest(
        video_id=analysis["video_id"],
        hook_ids=hook_ids,
        aspect_ratio=AspectRatio(args.aspect_ratio),
        crop_mode=CropMode(args.crop_mode),
        caption_language=CaptionLanguage(args.caption_lang),
        caption_style=CaptionStyle(args.caption_style),
        caption_font=CaptionFont(args.caption_font),
        caption_scale=args.caption_scale,
        caption_position=CaptionPosition(args.caption_position),
        bounce_animation=not args.no_bounce,
        show_hook_banner=args.hook_banner,
        transitions=not args.no_transitions,
        auto_cut_silence=not args.no_autocut,
        smart_end_snap=not args.no_smart_end,
        voice_enhance=args.voice_enhance,
        bg_music=args.bg_music,
        bg_music_volume=args.bg_music_volume,
        sfx_enabled=args.sfx,
        sfx_volume=args.sfx_volume,
        auto_broll=not args.no_broll,
        broll_style=BrollStyle(args.broll_style),
        download_full_video=args.full_download,
    )
    res = render_selected_clips_pipeline(req, job_id=job_id)
    print(json.dumps(res, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
