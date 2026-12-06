"""AI B-Roll planner (Gemini), Google Flow / Gemini Image / Stock media resolver, and animated cutaway engine."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import requests
from google import genai
from google.genai import types
from PIL import Image, ImageDraw
from pydantic import BaseModel

from app.config import settings
from app.services.caption_renderer import _clean_render_text, _measure_text, _pick_font
from app.services.gemini_service import _extract_json_text, _generate_with_model_fallback


class BrollMomentSchema(BaseModel):
    id: int
    start: float
    end: float
    topic_en: str
    topic_si: str
    search_query: str
    wiki_entity: str = ""
    flow_prompt: str
    layout: str


class BrollPlanSchema(BaseModel):
    broll_moments: list[BrollMomentSchema]


def plan_broll_moments(
    *,
    cues: list[dict[str, Any]],
    clip_duration: float,
    hook_en: str = "",
    hook_si: str = "",
    max_moments: int = 5,
) -> list[dict[str, Any]]:
    """
    Use Gemini to identify concrete visual B-roll moments inside the spoken clip
    (e.g. when the speaker mentions Sri Lanka, a country, product, campus, or scene)
    and generate both a Google Flow prompt and a clean photo search query.
    """
    if not settings.gemini_api_key or clip_duration < 5.0:
        return []

    compact_cues = [
        {
            "idx": i + 1,
            "start": round(float(c["start"]), 2),
            "end": round(float(c["end"]), 2),
            "text": f"{c.get('primary_text', '')} {c.get('secondary_text', '')}".strip(),
        }
        for i, c in enumerate(cues)
    ]
    if not compact_cues:
        compact_cues = [{"idx": 1, "start": 1.5, "end": min(clip_duration - 1.0, 5.5), "text": f"{hook_en} {hook_si}".strip()}]

    plan_key = hashlib.sha1(
        json.dumps({"cues": compact_cues, "dur": round(clip_duration, 1), "max": max_moments, "v": 3}, sort_keys=True).encode("utf-8")
    ).hexdigest()[:14]
    plan_cache = settings.broll_cache_dir / f"plan_{plan_key}.json"
    if plan_cache.exists():
        try:
            cached = json.loads(plan_cache.read_text(encoding="utf-8"))
            if isinstance(cached, list) and cached:
                return cached
        except Exception:
            pass

    prompt = f"""
You are a senior short-form video editor planning line-by-line, seamless full-screen visual B-roll cutaways inside a talking-head or podcast clip.
Do NOT cover the speaker permanently, and do NOT use small pop-up cards — every cutaway will transition smoothly to FULL SCREEN over key spoken lines and then back to the speaker.
Pick up to {max_moments} distinct spoken moments (each 2.2 to 3.6 seconds long, spaced at least 1.0 second apart) where showing a real photo/video cutaway illustrates the exact spoken line.

Accuracy Rules:
- Lock each moment's `start` directly to the exact cue `start` when the speaker says that line/topic (within [0.8, {max(2.0, clip_duration - 0.8):.1f}]s).
- `topic_en`: crisp 1-3 word minimal label (e.g., "Sri Lanka Tea Hills", "Colombo Skyline").
- `topic_si`: crisp 1-3 word Sinhala minimal label (e.g., "තේ වතු සහ කඳුකරය").
- `wiki_entity`: exact Wikipedia landmark/city/country/subject article name most likely to have an iconic photo (e.g., "Nuwara Eliya tea plantations", "Coconut Tree Hill", "Lotus Tower", "Harvard University").
- `search_query`: 2 to 4 crisp concrete English photo nouns (NO adjectives like cinematic/modern/lush/urban/dusk; e.g. "Sri Lanka tea hills", "Mirissa beach sunset", "Colombo Lotus Tower skyline").
- `flow_prompt`: rich, photorealistic cinematic video prompt suitable for Google Flow / Veo / Imagen.
- `layout`: ALWAYS set `"full_cutaway"`.

Clip Hook Context: {hook_en} / {hook_si}
Timed Spoken Cues:
{json.dumps(compact_cues, ensure_ascii=False)}
""".strip()

    try:
        client = genai.Client(api_key=settings.gemini_api_key)
        resp = _generate_with_model_fallback(
            client,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=BrollPlanSchema,
                temperature=0.35,
            ),
            prefer_lite=True,
            thinking_budget=0,
        )
        parsed = _extract_json_text(resp.text)
        raw_moments = parsed.get("broll_moments") or []
    except Exception:
        return []

    cleaned: list[dict[str, Any]] = []
    last_end = 0.0
    for m in raw_moments:
        st = max(0.8, float(m.get("start") or 0.0))
        en = min(max(st + 2.0, float(m.get("end") or st + 2.8)), clip_duration - 0.4)
        if en - st < 1.6 or st < last_end + 0.6:
            continue
        cleaned.append(
            {
                "id": len(cleaned) + 1,
                "start": round(st, 2),
                "end": round(en, 2),
                "topic_en": str(m.get("topic_en") or "Visual").strip(),
                "topic_si": str(m.get("topic_si") or "").strip(),
                "search_query": str(m.get("search_query") or m.get("topic_en") or "scenic landscape").strip(),
                "wiki_entity": str(m.get("wiki_entity") or "").strip(),
                "flow_prompt": str(m.get("flow_prompt") or "").strip(),
                "layout": "full_cutaway",
            }
        )
        last_end = en
        if len(cleaned) >= max_moments:
            break
    if cleaned:
        try:
            plan_cache.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    return cleaned


def _try_gemini_image_broll(flow_prompt: str, dest_path: Path) -> Optional[Path]:
    """Attempt Gemini image generation if the API key has image generation quota."""
    if not settings.gemini_api_key or not flow_prompt:
        return None
    client = genai.Client(api_key=settings.gemini_api_key)
    for model_name in ("gemini-3.1-flash-image", "gemini-2.5-flash-image"):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=flow_prompt,
                config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
            )
            for part in resp.candidates[0].content.parts:
                inline = getattr(part, "inline_data", None)
                if inline and getattr(inline, "data", None):
                    dest_path.write_bytes(inline.data)
                    if dest_path.stat().st_size > 8000:
                        return dest_path
        except Exception as exc:
            msg = str(exc)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                return None  # Free tier limit=0: fail fast without wasting calls
            continue
    return None


def _try_pexels_video(
    query: str,
    dest_path: Path,
    *,
    used_urls: Optional[set[str]] = None,
) -> Optional[Path]:
    """Fetch a free 720p/1080p MP4 stock B-roll video from Pexels Videos API (when PEXELS_API_KEY is set)."""
    if not settings.pexels_api_key or not query:
        return None
    used = used_urls if used_urls is not None else set()
    for q in _build_search_candidates(query)[:2]:
        try:
            r = requests.get(
                "https://api.pexels.com/videos/search",
                params={"query": q, "per_page": 5, "orientation": "landscape", "size": "medium"},
                headers={"Authorization": settings.pexels_api_key},
                timeout=8,
            )
            if not r.ok:
                continue
            for vid in r.json().get("videos") or []:
                files = [
                    vf for vf in (vid.get("video_files") or [])
                    if vf.get("file_type") == "video/mp4" and int(vf.get("width") or 0) >= 640
                ]
                files.sort(key=lambda vf: abs(int(vf.get("width") or 1280) - 1280))
                for vf in files:
                    link = vf.get("link") or ""
                    canon = f"pexels_vid:{vid.get('id')}"
                    if not link or canon in used:
                        continue
                    vr = requests.get(link, timeout=18)
                    if vr.ok and 50_000 < len(vr.content) < 25_000_000:
                        dest_path.write_bytes(vr.content)
                        dest_path.with_suffix(".url").write_text(canon, encoding="utf-8")
                        used.add(canon)
                        return dest_path
        except Exception:
            continue
    return None


def _try_pexels_photo(query: str, dest_path: Path) -> Optional[Path]:
    if not settings.pexels_api_key or not query:
        return None
    try:
        r = requests.get(
            "https://api.pexels.com/v1/search",
            params={"query": query, "per_page": 3, "orientation": "landscape"},
            headers={"Authorization": settings.pexels_api_key},
            timeout=8,
        )
        if not r.ok:
            return None
        photos = r.json().get("photos") or []
        for ph in photos:
            url = (ph.get("src") or {}).get("large2x") or (ph.get("src") or {}).get("large")
            if url:
                ir = requests.get(url, timeout=10)
                if ir.ok and len(ir.content) > 12000:
                    dest_path.write_bytes(ir.content)
                    return dest_path
    except Exception:
        return None
    return None


_FILLER_WORDS = {
    "cinematic", "lush", "green", "misty", "morning", "modern", "urban", "lights",
    "dusk", "golden", "vibrant", "dramatic", "stunning", "scenic", "southern",
    "northern", "eastern", "western", "beautiful", "photorealistic", "tropical",
    "emerald", "busy", "tall", "iconic", "famous", "view", "shot", "aerial",
    "background", "light", "intense", "heavy", "ultra", "resolution",
}

_SKIP_TITLE_TOKENS = (
    "map", "flag", "logo", "coat_of_arms", "seal", "locator", "svg", "diagram",
    "chart", "drawing", "sketch", "engraving", "lithograph", "painting", "etching",
    "illustration", "postcard", "stamp", "emblem", "plan", "blueprint", "woodcut",
    "plaque", "signature", "screenshot", "infographic", "wikipe", "medal", "coin",
)


def _score_media_title(title: str, query: str, w: int, h: int) -> float:
    t_low = title.lower()
    q_words = [w_.lower().strip(".,;:!?\"'") for w_ in query.split() if len(w_.strip()) > 2 and w_.lower() not in _FILLER_WORDS]
    matches = sum(1 for qw in q_words if qw in t_low)
    ratio = matches / max(1, len(q_words))
    score = ratio * 3.0 + min(matches, 3) * 0.6
    aspect = w / max(1, h)
    if 1.15 <= aspect <= 2.1:
        score += 0.6  # Ideal widescreen/landscape framing for PiP cards & cutaways
    elif 0.75 <= aspect < 1.15:
        score += 0.2
    if w >= 1200:
        score += 0.35
    return score


def _try_wikipedia_page_image(
    entity_query: str,
    dest_path: Path,
    *,
    used_urls: Optional[set[str]] = None,
) -> Optional[Path]:
    """Fetch human-curated hero photography from Wikipedia PageImages for specific landmarks/topics."""
    if not entity_query:
        return None
    headers = {"User-Agent": "VideoAutoCutStudio/1.0 (https://localhost)"}
    used = used_urls if used_urls is not None else set()
    try:
        r = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": entity_query,
                "gsrlimit": 4,
                "prop": "pageimages",
                "piprop": "thumbnail",
                "pithumbsize": 1280,
                "format": "json",
            },
            headers=headers,
            timeout=8,
        )
        if not r.ok:
            return None
        pages = (r.json().get("query") or {}).get("pages") or {}
        for p in sorted(pages.values(), key=lambda x: x.get("index", 99)):
            thumb = p.get("thumbnail") or {}
            url = thumb.get("source") or ""
            tw = int(thumb.get("width") or 0)
            th = int(thumb.get("height") or 0)
            if not url or tw < 720 or th < 420:
                continue
            url_low = url.lower()
            if any(bad in url_low for bad in _SKIP_TITLE_TOKENS) or url_low.endswith(".svg.png"):
                continue
            if re.search(r"\b(?:1[5-8]\d\d|19[0-3]\d)\b", url_low):
                continue
            canon = f"wiki:{url.split('?')[0]}"
            if canon in used:
                continue
            ir = requests.get(url, headers=headers, timeout=10)
            if ir.ok and len(ir.content) >= 22_000:
                dest_path.write_bytes(ir.content)
                dest_path.with_suffix(".url").write_text(canon, encoding="utf-8")
                used.add(canon)
                return dest_path
    except Exception:
        return None
    return None


def _build_search_candidates(query: str) -> list[str]:
    words = [w.strip(".,;:!?\"'") for w in query.split() if w.strip()]
    core = [w for w in words if w.lower() not in _FILLER_WORDS]
    if not core:
        core = words
    candidates: list[str] = []

    def _add(parts: list[str]) -> None:
        q = " ".join(parts).strip()
        if q and q.lower() not in {c.lower() for c in candidates}:
            candidates.append(q)

    if 1 <= len(words) <= 4:
        _add(words)
    if len(core) <= 4:
        _add(core)
    else:
        _add(core[:4])
        _add(core[:2] + core[-2:])
    if len(core) >= 3:
        _add(core[:3])
    if len(core) >= 4:
        # Keep country/city anchor (word 0..1) + specific noun (word -1)
        _add([core[0], core[1], core[-1]])
    if len(core) >= 2:
        _add(core[-2:])
        _add(core[:2])
    return candidates or [query]


def _try_wikimedia_commons_photo(
    query: str,
    dest_path: Path,
    *,
    used_urls: Optional[set[str]] = None,
) -> Optional[Path]:
    """Fetch a unique, modern high-res photograph (skipping maps/flags/drawings/duplicates) from Wikimedia Commons."""
    if not query:
        return None
    headers = {"User-Agent": "VideoAutoCutStudio/1.0 (https://localhost)"}
    used = used_urls if used_urls is not None else set()
    queries = _build_search_candidates(query)
    for q in queries:
        try:
            r = requests.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": f"{q} filetype:bitmap",
                    "gsrnamespace": 6,
                    "gsrlimit": 10,
                    "prop": "imageinfo",
                    "iiprop": "url|size|mime",
                    "iiurlwidth": 1280,
                    "format": "json",
                },
                headers=headers,
                timeout=8,
            )
            if not r.ok:
                continue
            pages = (r.json().get("query") or {}).get("pages") or {}
            ranked = sorted(pages.values(), key=lambda x: x.get("index", 99))
            scored: list[tuple[float, dict[str, Any], str]] = []
            for p in ranked:
                title = (p.get("title") or "").lower()
                if any(bad in title for bad in _SKIP_TITLE_TOKENS):
                    continue
                if re.search(r"\b(?:1[5-8]\d\d|19[0-3]\d)\b", title):
                    continue
                info = (p.get("imageinfo") or [{}])[0]
                mime = info.get("mime", "")
                w = int(info.get("width") or 0)
                h = int(info.get("height") or 0)
                url = info.get("thumburl") or info.get("url") or ""
                canon = (p.get("title") or url).strip()
                if not url or canon in used or w < 750 or h < 420:
                    continue
                if mime in ("image/jpeg", "image/webp"):
                    sc = _score_media_title(title, q, w, h) + 1.0
                    scored.append((sc, info, canon))
                elif mime == "image/png":
                    sc = _score_media_title(title, q, w, h)
                    scored.append((sc, info, canon))
            scored.sort(key=lambda item: item[0], reverse=True)
            for _, info, canon in scored:
                mime = info.get("mime", "")
                min_bytes = 90_000 if mime == "image/png" else 18_000
                url = info.get("thumburl") or info.get("url") or ""
                ir = requests.get(url, headers=headers, timeout=10)
                if ir.ok and len(ir.content) >= min_bytes:
                    dest_path.write_bytes(ir.content)
                    dest_path.with_suffix(".url").write_text(canon, encoding="utf-8")
                    used.add(canon)
                    return dest_path
        except Exception:
            continue
    return None


def _create_stylized_topic_graphic(topic_en: str, topic_si: str, dest_path: Path) -> Path:
    """Procedural sleek visual fallback card when network/stock search is unavailable."""
    w, h = 1280, 720
    x_grid = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    y_grid = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    r_ch = np.clip(18 + 38 * x_grid + 20 * (1 - y_grid), 0, 255).astype(np.uint8)
    g_ch = np.clip(28 + 45 * (1 - x_grid) + 32 * y_grid, 0, 255).astype(np.uint8)
    b_ch = np.clip(62 + 80 * x_grid * y_grid, 0, 255).astype(np.uint8)
    bg = np.stack([r_ch, g_ch, b_ch], axis=2)

    img = Image.fromarray(bg).convert("RGBA")
    draw = ImageDraw.Draw(img)
    f_si = _pick_font(topic_si or topic_en, 72, bold=True, caption_font="viral_display")
    f_en = _pick_font(topic_en, 44, bold=True, caption_font="modern_sans")

    main_txt = _clean_render_text(topic_si or topic_en)
    sub_txt = _clean_render_text(topic_en if topic_si and topic_en != topic_si else "")
    mw, mh = _measure_text(draw, main_txt, f_si)
    draw.text(((w - mw) // 2, h // 2 - mh // 2 - (24 if sub_txt else 0)), main_txt, font=f_si, fill=(255, 224, 90, 255))
    if sub_txt:
        sw, _ = _measure_text(draw, sub_txt, f_en)
        draw.text(((w - sw) // 2, h // 2 + mh // 2), sub_txt, font=f_en, fill=(235, 245, 255, 240))
    img.convert("RGB").save(dest_path)
    return dest_path


def resolve_broll_asset(
    moment: dict[str, Any],
    *,
    used_urls: Optional[set[str]] = None,
) -> dict[str, Any]:
    """
    Resolve a planned B-roll moment to a local image or video (.mp4) asset:
    1. Custom / Google Flow uploaded MP4 or Image (if attached)
    2. Gemini Image Generation (if API key has paid image quota)
    3. Pexels stock photo (if PEXELS_API_KEY configured)
    4. Free Wikimedia Commons real HD photo
    5. Stylized topic card fallback
    """
    custom_media = moment.get("custom_media")
    if custom_media:
        custom_p = settings.broll_custom_dir / Path(str(custom_media)).name
        if custom_p.exists():
            is_video = custom_p.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv"}
            return {**moment, "media_path": str(custom_p), "is_video": is_video}

    used = used_urls if used_urls is not None else set()
    query = str(moment.get("search_query") or moment.get("topic_en") or "scenic landscape").strip()
    wiki_entity = str(moment.get("wiki_entity") or "").strip()
    flow_prompt = str(moment.get("flow_prompt") or "").strip()
    key_hash = hashlib.sha1(f"{query}|{wiki_entity}|{flow_prompt}".encode("utf-8")).hexdigest()[:12]
    cached_vid = settings.broll_cache_dir / f"broll_{key_hash}.mp4"
    vid_sidecar = cached_vid.with_suffix(".url")
    vid_canon = vid_sidecar.read_text(encoding="utf-8").strip() if vid_sidecar.exists() else str(cached_vid)
    if cached_vid.exists() and cached_vid.stat().st_size > 40_000 and vid_canon not in used:
        used.add(vid_canon)
        return {**moment, "media_path": str(cached_vid), "is_video": True}

    if settings.pexels_api_key:
        pexels_vid = _try_pexels_video(query, cached_vid, used_urls=used)
        if pexels_vid:
            return {**moment, "media_path": str(pexels_vid), "is_video": True}

    cached_img = settings.broll_cache_dir / f"broll_{key_hash}.jpg"
    sidecar = cached_img.with_suffix(".url")
    cached_canon = sidecar.read_text(encoding="utf-8").strip() if sidecar.exists() else str(cached_img)

    if cached_img.exists() and cached_img.stat().st_size > 10_000 and cached_canon not in used:
        used.add(cached_canon)
        return {**moment, "media_path": str(cached_img), "is_video": False}

    # Try Gemini Image (paid quota), Pexels Photo, Curated Wikipedia PageImage, Scored Wikimedia Commons HD, then stylized card
    resolved = (
        _try_gemini_image_broll(flow_prompt, cached_img)
        or _try_pexels_photo(query, cached_img)
        or (_try_wikipedia_page_image(wiki_entity, cached_img, used_urls=used) if wiki_entity else None)
        or _try_wikimedia_commons_photo(query, cached_img, used_urls=used)
        or _try_wikipedia_page_image(query, cached_img, used_urls=used)
        or _create_stylized_topic_graphic(moment.get("topic_en", "Visual"), moment.get("topic_si", ""), cached_img)
    )
    return {**moment, "media_path": str(resolved), "is_video": False}


class BrollClipPlayer:
    """Loads either an MP4 video (e.g. from Google Flow) or an HD image with silky Ken Burns motion."""

    def __init__(self, asset: dict[str, Any], broll_idx: int = 0) -> None:
        self.asset = asset
        self.path = Path(asset["media_path"])
        self.is_video = bool(asset.get("is_video"))
        self.broll_idx = broll_idx
        self._cap: Optional[cv2.VideoCapture] = None
        self._image_bgr: Optional[np.ndarray] = None
        self._vid_fps = 30.0

        if self.is_video and self.path.exists():
            self._cap = cv2.VideoCapture(str(self.path))
            if self._cap.isOpened():
                self._vid_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 30.0)
            else:
                self._cap = None
                self.is_video = False

        if not self.is_video:
            img = cv2.imread(str(self.path))
            if img is None:
                img = np.full((720, 1280, 3), (28, 36, 56), dtype=np.uint8)
            self._image_bgr = img

        self._badge_cache: dict[tuple[int, int], np.ndarray] = {}

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def get_frame_ken_burns(self, box_w: int, box_h: int, progress: float) -> np.ndarray:
        """Return a (box_h, box_w, 3) BGR frame with smooth sub-pixel Ken Burns motion or Flow video playback."""
        progress = max(0.0, min(1.0, progress))
        if self._cap is not None:
            ret, frm = self._cap.read()
            if not ret:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frm = self._cap.read()
            if ret and frm is not None:
                sh, sw = frm.shape[:2]
                scale = max(box_w / max(1, sw), box_h / max(1, sh))
                rw, rh = max(box_w, int(round(sw * scale))), max(box_h, int(round(sh * scale)))
                res = cv2.resize(frm, (rw, rh), interpolation=cv2.INTER_LINEAR)
                x0 = (rw - box_w) // 2
                y0 = (rh - box_h) // 2
                return res[y0 : y0 + box_h, x0 : x0 + box_w]

        src = self._image_bgr
        assert src is not None
        sh, sw = src.shape[:2]

        # Smooth 3-axis Ken Burns editorial motion (cosine dolly zoom + X/Y pan)
        zoom_start, zoom_end = (1.02, 1.16) if (self.broll_idx % 2 == 0) else (1.15, 1.02)
        eased = 0.5 * (1.0 - math.cos(math.pi * progress))
        z = zoom_start + (zoom_end - zoom_start) * eased

        base_scale = max(box_w / max(1, sw), box_h / max(1, sh))
        s = base_scale * z

        pan_dir = 1.0 if (self.broll_idx % 2 == 0) else -1.0
        extra_x = max(0.0, sw * s - box_w)
        extra_y = max(0.0, sh * s - box_h)
        tx = -(extra_x * (0.5 + pan_dir * 0.36 * (eased - 0.5)))
        ty = -(extra_y * (0.5 - pan_dir * 0.22 * (eased - 0.5)))

        M = np.array([[s, 0.0, tx], [0.0, s, ty]], dtype=np.float32)
        warped = cv2.warpAffine(src, M, (box_w, box_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        # Crisp editorial clarity pop
        soft = cv2.GaussianBlur(warped, (0, 0), 1.4)
        return cv2.addWeighted(warped, 1.16, soft, -0.16, 0)

    def get_topic_badge(self, max_w: int) -> Optional[np.ndarray]:
        key = (max_w, self.broll_idx)
        if key in self._badge_cache:
            return self._badge_cache[key]

        t_en = _clean_render_text(self.asset.get("topic_en") or "")
        t_si = _clean_render_text(self.asset.get("topic_si") or "")
        label = f"{t_si}  •  {t_en}".strip(" •") if (t_si and t_en and t_si != t_en) else (t_si or t_en)
        if not label:
            return None

        font = _pick_font(label, max(16, int(max_w * 0.032)), bold=True, caption_font="modern_sans")
        dummy = Image.new("RGBA", (10, 10))
        d = ImageDraw.Draw(dummy)
        tw, th = _measure_text(d, label, font)
        pw = min(max_w, tw + 44)
        ph = th + 18
        badge = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        bd = ImageDraw.Draw(badge)
        bd.rounded_rectangle([(0, 0), (pw - 1, ph - 1)], radius=ph // 2, fill=(10, 14, 24, 168), outline=(255, 255, 255, 72), width=1)
        dot_r = 4
        bd.ellipse([(14, ph // 2 - dot_r), (14 + dot_r * 2, ph // 2 + dot_r)], fill=(251, 191, 36, 235))
        bd.text((28, (ph - th) // 2 - 2), label, font=font, fill=(248, 250, 252, 245))
        arr = np.array(badge)
        self._badge_cache[key] = arr
        return arr


def _ease_out_back(t: float) -> float:
    t = max(0.0, min(1.0, t))
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)


def composite_broll_onto_frame(
    base_bgr: np.ndarray,
    player: BrollClipPlayer,
    *,
    t: float,
    start: float,
    end: float,
    layout_mode: str,
    rounded_mask_fn: Any,
    alpha_comp_fn: Any,
) -> np.ndarray:
    """
    Composite an animated B-roll cutaway (pip_card, full_cutaway, or split_screen)
    onto `base_bgr` with smooth spring entrance, Ken Burns motion, topic badge & exit ease.
    """
    h, w = base_bgr.shape[:2]
    dur = max(0.5, end - start)
    local_t = t - start
    progress = max(0.0, min(1.0, local_t / dur))

    in_dur = min(0.32, dur * 0.22)
    out_dur = min(0.28, dur * 0.22)
    opacity = 1.0
    enter_scale = 1.0
    if local_t < in_dur:
        p = local_t / max(0.01, in_dur)
        opacity = p
        enter_scale = 0.72 + 0.28 * _ease_out_back(p)
        enter_scale = max(0.65, min(1.06, enter_scale))
    elif (end - t) < out_dur:
        p = max(0.0, (end - t) / max(0.01, out_dur))
        opacity = p
        enter_scale = 0.85 + 0.15 * p

    is_portrait = h > w

    if layout_mode == "full_cutaway":
        fg = player.get_frame_ken_burns(w, h, progress)
        tr_style = player.broll_idx % 4
        eased_in = 0.5 * (1.0 - math.cos(math.pi * min(1.0, local_t / max(0.01, in_dur)))) if local_t < in_dur else 1.0
        eased_out = 0.5 * (1.0 - math.cos(math.pi * max(0.0, min(1.0, (end - t) / max(0.01, out_dur))))) if (end - t) < out_dur else 1.0
        blend = eased_in if local_t < in_dur else (eased_out if (end - t) < out_dur else 1.0)

        bg_src = base_bgr
        fg_src = fg
        if local_t < in_dur:
            if tr_style == 0:
                # Transition A: Whip-Zoom Motion Blur Dissolve (outgoing zooms & blurs smoothly into incoming settle)
                out_sc = 1.0 + 0.14 * (eased_in ** 1.4)
                bw_s, bh_s = int(round(w * out_sc)), int(round(h * out_sc))
                bg_z = cv2.resize(base_bgr, (bw_s, bh_s), interpolation=cv2.INTER_LINEAR)
                bx0, by0 = max(0, (bw_s - w) // 2), max(0, (bh_s - h) // 2)
                bg_src = bg_z[by0 : by0 + h, bx0 : bx0 + w]
                k_sig = 1.0 + 10.0 * math.sin(math.pi * eased_in)
                bg_src = cv2.GaussianBlur(bg_src, (0, 0), k_sig)

                in_sc = 1.0 + 0.12 * ((1.0 - eased_in) ** 2)
                fw_s, fh_s = int(round(w * in_sc)), int(round(h * in_sc))
                fg_z = cv2.resize(fg, (fw_s, fh_s), interpolation=cv2.INTER_LINEAR)
                fx0, fy0 = max(0, (fw_s - w) // 2), max(0, (fh_s - h) // 2)
                fg_src = fg_z[fy0 : fy0 + h, fx0 : fx0 + w]
            elif tr_style == 1:
                # Transition B: Warm Cinema Light-Bloom Dissolve
                pass
            elif tr_style == 2:
                # Transition C: Smooth Horizontal Whip-Slide Entrance
                shift_x = int(round(w * 0.22 * ((1.0 - eased_in) ** 2)))
                if shift_x > 0:
                    slid = np.empty_like(fg)
                    slid[:, : w - shift_x] = fg[:, shift_x:]
                    slid[:, w - shift_x :] = fg[:, -shift_x:]
                    fg_src = cv2.GaussianBlur(slid, (0, 0), 1.0 + 5.0 * (1.0 - eased_in))
            else:
                # Transition D: Punch-Zoom Settle
                punch = 1.0 + 0.08 * ((1.0 - eased_in) ** 2)
                pw_s, ph_s = int(round(w * punch)), int(round(h * punch))
                zoomed = cv2.resize(fg, (pw_s, ph_s), interpolation=cv2.INTER_LINEAR)
                zx0, zy0 = max(0, (pw_s - w) // 2), max(0, (ph_s - h) // 2)
                fg_src = zoomed[zy0 : zy0 + h, zx0 : zx0 + w]
        elif (end - t) < out_dur:
            # Smooth exit zoom-settle back onto speaker
            out_sc = 1.0 + 0.03 * (1.0 - eased_out)
            bw_s, bh_s = int(round(w * out_sc)), int(round(h * out_sc))
            bg_z = cv2.resize(base_bgr, (bw_s, bh_s), interpolation=cv2.INTER_LINEAR)
            bx0, by0 = max(0, (bw_s - w) // 2), max(0, (bh_s - h) // 2)
            bg_src = bg_z[by0 : by0 + h, bx0 : bx0 + w]

        out = cv2.addWeighted(bg_src, 1.0 - blend, fg_src, blend, 0)
        if local_t < 0.22 and tr_style in (1, 3):
            glow_peak = math.sin(math.pi * (local_t / 0.22))
            if tr_style == 1:
                warm = np.array([12, 24, 38], dtype=np.float32) * glow_peak
                out = np.clip(out.astype(np.float32) * (1.0 + 0.14 * glow_peak) + warm, 0, 255).astype(np.uint8)
            else:
                out = np.clip(out.astype(np.float32) * (1.0 + 0.14 * glow_peak), 0, 255).astype(np.uint8)

        # Crisp top & bottom gradient scrims so minimal pill & subtitles stay effortlessly legible
        if blend > 0.15:
            bot_h = int(h * 0.30)
            grad = np.linspace(1.0, 1.0 - 0.50 * blend, bot_h, dtype=np.float32)[:, None, None]
            out[h - bot_h : h, :] = np.clip(out[h - bot_h : h, :].astype(np.float32) * grad, 0, 255).astype(np.uint8)
            top_h = int(h * 0.12)
            t_grad = np.linspace(1.0 - 0.26 * blend, 1.0, top_h, dtype=np.float32)[:, None, None]
            out[0:top_h, :] = np.clip(out[0:top_h, :].astype(np.float32) * t_grad, 0, 255).astype(np.uint8)

        badge = player.get_topic_badge(int(w * 0.78))
        if badge is not None and blend > 0.25:
            bh, bw = badge.shape[:2]
            bx = int(w * 0.055)
            by = int(h * 0.05)
            roi = out[by : by + bh, bx : bx + bw]
            if roi.shape[:2] == (bh, bw):
                out[by : by + bh, bx : bx + bw] = alpha_comp_fn(roi, badge)
        return out

    if layout_mode == "split_screen":
        if is_portrait:
            target_split = int(h * 0.44)
            reveal = _ease_out_back(local_t / max(0.01, in_dur)) if local_t < in_dur else opacity
            split_h = max(8, min(target_split, int(round(target_split * min(1.0, max(0.0, reveal))))))
            fg = player.get_frame_ken_burns(w, target_split, progress)
            # Smoothly shift speaker frame downward during split so face stays centered below divider
            shift_px = int(round(h * 0.14 * min(1.0, opacity)))
            if shift_px > 0:
                shifted = np.empty_like(base_bgr)
                shifted[shift_px:, :] = base_bgr[: h - shift_px, :]
                shifted[:shift_px, :] = base_bgr[:shift_px, :]
                out = shifted
            else:
                out = base_bgr.copy()
            out[0:split_h, 0:w] = cv2.addWeighted(out[0:split_h, 0:w], 1.0 - opacity, fg[:split_h, :w], opacity, 0)
            # Soft shadow cast downward onto speaker panel + sleek luminous divider bar
            sh_end = min(h, split_h + 18)
            if sh_end > split_h:
                s_grad = np.linspace(1.0 - 0.38 * opacity, 1.0, sh_end - split_h, dtype=np.float32)[:, None, None]
                out[split_h:sh_end, :] = np.clip(out[split_h:sh_end, :].astype(np.float32) * s_grad, 0, 255).astype(np.uint8)
            if opacity > 0.2:
                cv2.line(out, (0, split_h), (w, split_h), (250, 200, 50), max(3, int(round(4 * opacity))), cv2.LINE_AA)
            badge = player.get_topic_badge(int(w * 0.8))
            if badge is not None and opacity > 0.25:
                bh, bw = badge.shape[:2]
                bx, by = 28, 32
                roi = out[by : by + bh, bx : bx + bw]
                if roi.shape[:2] == (bh, bw):
                    out[by : by + bh, bx : bx + bw] = alpha_comp_fn(roi, badge)
            return out
        else:
            # 16:9 Landscape / 1:1 Square sleek left-side split showcase
            split_w = int(w * 0.46)
            fg = player.get_frame_ken_burns(split_w, h, progress)
            out = base_bgr.copy()
            out[0:h, 0:split_w] = cv2.addWeighted(out[0:h, 0:split_w], 1.0 - opacity, fg, opacity, 0)
            if opacity > 0.2:
                cv2.line(out, (split_w, 0), (split_w, h), (250, 200, 50), 4, cv2.LINE_AA)
            badge = player.get_topic_badge(int(split_w * 0.88))
            if badge is not None and opacity > 0.25:
                bh, bw = badge.shape[:2]
                bx, by = 28, 32
                roi = out[by : by + bh, bx : bx + bw]
                if roi.shape[:2] == (bh, bw):
                    out[by : by + bh, bx : bx + bw] = alpha_comp_fn(roi, badge)
            return out

    # Default: pip_card (Floating spring-animated rounded B-roll card positioned cleanly above shifted speaker!)
    card_w = int(w * (0.84 if is_portrait else 0.42))
    card_h = int(card_w * (9.0 / 16.0))
    sw = max(24, int(round(card_w * enter_scale)))
    sh = max(24, int(round(card_h * enter_scale)))

    fg = player.get_frame_ken_burns(sw, sh, progress)
    out = base_bgr.copy()

    slide_y = int(round((1.0 - min(1.0, local_t / max(0.01, in_dur))) * -38)) if local_t < in_dur else 0
    cx = w // 2 if is_portrait else int(w * 0.74)
    cy = (int(h * 0.175) + slide_y) if is_portrait else (int(h * 0.34) + slide_y)
    x0 = max(8, min(w - sw - 8, cx - sw // 2))
    y0 = max(8, min(h - sh - 8, cy - sh // 2))

    radius = min(26, sw // 10, sh // 10)
    card_mask = rounded_mask_fn(sw, sh, radius) * float(opacity)

    # Soft feathered rounded drop shadow behind card
    pad = 18
    sx0, sy0 = max(0, x0 - pad), max(0, y0 - pad)
    sx1, sy1 = min(w, x0 + sw + pad), min(h, y0 + sh + pad)
    sh_h, sh_w = sy1 - sy0, sx1 - sx0
    if sh_h > 0 and sh_w > 0:
        shadow_canvas = np.zeros((sh_h, sh_w, 1), dtype=np.float32)
        ox = (x0 - sx0)
        oy = (y0 - sy0) + 6
        ey = min(sh_h, oy + sh)
        ex = min(sh_w, ox + sw)
        if ey > oy and ex > ox:
            shadow_canvas[oy:ey, ox:ex] = card_mask[: ey - oy, : ex - ox]
        shadow_blur = cv2.GaussianBlur(shadow_canvas[:, :, 0], (31, 31), 9.0)[:, :, None] * 0.52
        out[sy0:sy1, sx0:sx1] = np.clip(
            out[sy0:sy1, sx0:sx1].astype(np.float32) * (1.0 - shadow_blur),
            0,
            255,
        ).astype(np.uint8)

    roi = out[y0 : y0 + sh, x0 : x0 + sw].astype(np.float32)
    blended = roi * (1.0 - card_mask) + fg.astype(np.float32) * card_mask
    out[y0 : y0 + sh, x0 : x0 + sw] = np.clip(blended, 0, 255).astype(np.uint8)

    # Crisp rounded luminous accent border matching the rounded corners
    if opacity > 0.35:
        border_img = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        bdraw = ImageDraw.Draw(border_img)
        bdraw.rounded_rectangle(
            [(1, 1), (sw - 2, sh - 2)],
            radius=radius,
            outline=(56, 189, 248, int(235 * opacity)),
            width=3,
        )
        out[y0 : y0 + sh, x0 : x0 + sw] = alpha_comp_fn(
            out[y0 : y0 + sh, x0 : x0 + sw],
            np.array(border_img),
        )

    badge = player.get_topic_badge(sw - 24)
    if badge is not None and opacity > 0.35:
        bh, bw = badge.shape[:2]
        bx = x0 + 16
        by = y0 + 14
        if by + bh < h and bx + bw < w:
            b_roi = out[by : by + bh, bx : bx + bw]
            out[by : by + bh, bx : bx + bw] = alpha_comp_fn(b_roi, badge)

    return out
