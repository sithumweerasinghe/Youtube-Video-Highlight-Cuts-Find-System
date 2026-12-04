# Video AutoCut Studio

AI-powered YouTube Viral Hook Extractor, Partial Section Downloader & Sinhala/English Bounce Caption Video Editor.

## Features
- **No Full Video Download Needed**: Fetches YouTube metadata + subtitles (`yt-dlp --skip-download`), with lightweight audio-only `faster-whisper` fallback when captions are absent.
- **Gemini 2.5 Flash Viral Hook Extraction**: Extracts bilingual **Sinhala (සිංහල) + English** wow hooks, timestamps, summaries, and captions into JSON (`data/hooks/*.json`) and MySQL (`video auto`).
- **Partial Section Downloading**: Downloads **only** your selected clips (e.g., top 3 hooks) via `yt-dlp --download-sections` + `FFmpeg`.
- **Aspect Ratio & Framing Studio**: Choose `9:16` Portrait (`Smart Face Tracking via OpenCV`, `Blurred Background Fit`, or `Center Crop`), `16:9` Landscape, `1:1` Square, or `Original`.
- **Sinhala + English Bounce Captions**: Complex Sinhala script shaping (`Pillow` + `libraqm`/`HarfBuzz`) with 4 viral caption designs (`Bounce Pop`, `Neon Cyber Pill`, `Gold Cinema`, `Minimal Clean`), active word pop animation, Top Hook Banner, and retention progress bar.
- **Pro Auto-Editing Stack**: `FFmpeg`, `yt-dlp`, `MoviePy 2.x` (including combined highlight reel merge), `faster-whisper`, `auto-editor` (silence removal), `PySceneDetect` (dynamic transition punch-ins), `OpenCV`, and `Pillow`.

## Project Structure
```
Video AutoCut/
├── .env                  # Gemini API key & MySQL credentials
├── requirements.txt
├── run.py                # Web Studio launcher (http://127.0.0.1:8000)
├── cli.py                # CLI runner
├── app/
│   ├── config.py
│   ├── database.py       # MySQL (`video auto`) utf8mb4 schema & CRUD
│   ├── models.py
│   ├── main.py           # FastAPI backend
│   ├── services/
│   │   ├── youtube_service.py
│   │   ├── gemini_service.py
│   │   ├── transcriber.py
│   │   ├── caption_renderer.py
│   │   ├── video_editor.py
│   │   └── pipeline.py
│   └── static/           # Studio Frontend UI
├── data/
│   ├── hooks/            # Extracted JSON files
│   ├── downloads/        # Partial clip downloads
│   ├── temp/
│   └── outputs/          # Final edited MP4 clips
└── tests/
```

## Quick Start
1. Ensure XAMPP / MySQL is running on `127.0.0.1:3306` (`user=root`, empty password, database `video auto`).
2. Start the Studio UI:
   ```bash
   .venv/bin/python run.py
   ```
   Then open http://127.0.0.1:8000 in your browser.
3. Or run via CLI:
   ```bash
   .venv/bin/python cli.py --url "https://www.youtube.com/watch?v=..." --top-clips 3 --aspect-ratio 9:16 --caption-lang bilingual
   ```
