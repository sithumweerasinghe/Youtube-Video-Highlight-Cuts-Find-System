"""Custom Sinhala + English graphic overlay and bounce caption renderer using Pillow + libraqm/HarfBuzz."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, features

from app.config import settings

_RAQM_AVAILABLE = features.check("raqm")
_EMOJI_STRIP_RE = re.compile(r"[\U00010000-\U0010FFFF\u2600-\u27BF\uFE0F]")

# Maps user-selectable caption_font preset -> (font filename in data/fonts, variable weight bold, variable weight regular)
FONT_PRESETS: dict[str, tuple[str, bytes | None, bytes | None]] = {
    "modern_sans": ("NotoSansSinhala-Bold.ttf", b"ExtraBold", b"Medium"),
    "viral_display": ("GemunuLibre-ExtraBold.ttf", b"ExtraBold", b"SemiBold"),
    "editorial_serif": ("AbhayaLibre-ExtraBold.ttf", None, None),
    "rounded_clean": ("Yaldevi-Bold.ttf", b"Bold", b"Medium"),
    "cinema_serif": ("NotoSerifSinhala-Bold.ttf", b"Bold", b"Medium"),
}


def _clean_render_text(text: str) -> str:
    """Remove unsupported color emojis that render as tofu boxes while keeping Sinhala ZWJ intact."""
    cleaned = _EMOJI_STRIP_RE.sub("", text or "")
    return re.sub(r"\s+", " ", cleaned).strip()


def is_raqm_enabled() -> bool:
    """Return True if Pillow has libraqm/HarfBuzz complex shaping enabled for Sinhala script."""
    return bool(features.check("raqm"))


def _contains_sinhala(text: str) -> bool:
    return any("\u0D80" <= ch <= "\u0DFF" for ch in text)


@lru_cache(maxsize=96)
def _load_font(font_path: str, size: int, var_name: bytes | None = None) -> ImageFont.FreeTypeFont:
    layout = ImageFont.Layout.RAQM if is_raqm_enabled() else ImageFont.Layout.BASIC
    if font_path and Path(font_path).exists():
        try:
            fnt = ImageFont.truetype(font_path, size=size, layout_engine=layout)
            if var_name:
                try:
                    fnt.set_variation_by_name(var_name)
                except Exception:
                    pass
            return fnt
        except Exception:
            try:
                return ImageFont.truetype(font_path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _pick_font(text: str, size: int, bold: bool = True, caption_font: str = "modern_sans") -> ImageFont.FreeTypeFont:
    preset = FONT_PRESETS.get(caption_font)
    if preset:
        fname, bold_var, reg_var = preset
        ttf_path = settings.fonts_dir / fname
        if ttf_path.exists():
            return _load_font(str(ttf_path), max(12, int(size)), bold_var if bold else reg_var)

    if _contains_sinhala(text):
        path = settings.sinhala_font_bold if bold else settings.sinhala_font_regular
    else:
        path = settings.latin_font_bold if bold else settings.sinhala_font_regular
    return _load_font(path, max(12, int(size)))


def _measure_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    stroke_width: int = 0,
) -> tuple[int, int]:
    if not text:
        return 0, 0
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
    return max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])


def _ease_out_back(t: float) -> float:
    """Overshoot spring easing for crisp viral bounce animations."""
    t = max(0.0, min(1.0, t))
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)


def _word_bounce_scale(elapsed: float, enabled: bool) -> float:
    if not enabled or elapsed < 0:
        return 1.0
    if elapsed <= 0.16:
        p = _ease_out_back(elapsed / 0.16)
        return 0.86 + 0.24 * p
    return 1.08


def _wrap_text(text: str, font: ImageFont.FreeTypeFont, max_width: int, draw: ImageDraw.ImageDraw) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        w, _ = _measure_text(draw, candidate, font)
        if w <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _apply_alpha_scale(img: Image.Image, opacity: float) -> Image.Image:
    if opacity >= 0.99:
        return img
    opacity = max(0.0, min(1.0, opacity))
    r, g, b, a = img.split()
    a = a.point(lambda p: int(p * opacity))
    return Image.merge("RGBA", (r, g, b, a))


def render_hook_banner_rgba(
    width: int,
    height: int,
    *,
    hook_en: str,
    hook_si: str,
    wow_factor_en: str = "",
    wow_factor_si: str = "",
    caption_language: str = "bilingual",
    caption_font: str = "modern_sans",
    bounce_animation: bool = True,
    elapsed: float = 0.5,
    opacity: float = 1.0,
) -> Image.Image:
    """Render an eye-catching top Hook / Highlight banner with spring bounce entrance & smooth opacity."""
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    if opacity <= 0.01:
        return canvas

    draw = ImageDraw.Draw(canvas)
    is_portrait = height > width
    max_card_w = int(width * (0.90 if is_portrait else 0.62))
    pad_x = int(width * 0.032)
    pad_y = int(height * 0.011)

    if caption_language == "sinhala":
        headline = _clean_render_text(hook_si or hook_en)
        subline = _clean_render_text(wow_factor_si or wow_factor_en)
    elif caption_language == "bilingual":
        headline = _clean_render_text(hook_si or hook_en)
        subline = _clean_render_text(hook_en if hook_si and hook_en != hook_si else wow_factor_en)
    else:
        headline = _clean_render_text(hook_en or hook_si)
        subline = _clean_render_text(wow_factor_en or wow_factor_si)

    badge_text = (
        "HIGHLIGHT HOOK  •  සුවිශේෂී තැන"
        if caption_language == "bilingual"
        else ("සුවිශේෂී HOOK එක" if caption_language == "sinhala" else "VIRAL HOOK POINT")
    )

    badge_font = _pick_font(badge_text, max(15, int(width * 0.021)), bold=True, caption_font=caption_font)
    head_font = _pick_font(headline, max(22, int(width * (0.036 if is_portrait else 0.024))), bold=True, caption_font=caption_font)
    sub_font = _pick_font(subline, max(17, int(width * (0.024 if is_portrait else 0.016))), bold=False, caption_font=caption_font)

    head_lines = _wrap_text(headline, head_font, max_card_w - pad_x * 2, draw)[:2]
    sub_lines = _wrap_text(subline, sub_font, max_card_w - pad_x * 2, draw)[:2] if subline else []

    bw, bh = _measure_text(draw, badge_text, badge_font)
    line_gap = 7
    content_h = bh + 18
    for ln in head_lines:
        _, lh = _measure_text(draw, ln, head_font)
        content_h += lh + line_gap
    for ln in sub_lines:
        _, lh = _measure_text(draw, ln, sub_font)
        content_h += lh + 4

    card_w = max_card_w
    card_h = content_h + pad_y * 2

    card_img = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(card_img)

    cdraw.rounded_rectangle(
        [(0, 0), (card_w - 1, card_h - 1)],
        radius=26,
        fill=(11, 15, 28, 228),
        outline=(251, 191, 36, 235),
        width=3,
    )

    pill_w = min(card_w - pad_x * 2, bw + 34)
    pill_h = bh + 14
    pill_x = (card_w - pill_w) // 2
    pill_y = pad_y
    cdraw.rounded_rectangle(
        [(pill_x, pill_y), (pill_x + pill_w, pill_y + pill_h)],
        radius=pill_h // 2,
        fill=(244, 63, 94, 255),
    )
    cdraw.text(
        (pill_x + (pill_w - bw) // 2, pill_y + 5),
        badge_text,
        font=badge_font,
        fill=(255, 255, 255, 255),
    )

    y_cursor = pill_y + pill_h + 12
    for ln in head_lines:
        lw, lh = _measure_text(cdraw, ln, head_font)
        cdraw.text(((card_w - lw) // 2, y_cursor), ln, font=head_font, fill=(255, 255, 255, 255))
        y_cursor += lh + line_gap

    for ln in sub_lines:
        lw, lh = _measure_text(cdraw, ln, sub_font)
        cdraw.text(((card_w - lw) // 2, y_cursor), ln, font=sub_font, fill=(186, 230, 253, 240))
        y_cursor += lh + 4

    scale = 1.0
    if bounce_animation and elapsed < 0.42:
        scale = 0.65 + 0.35 * _ease_out_back(elapsed / 0.42)
        scale = max(0.55, min(1.12, scale))

    if abs(scale - 1.0) > 0.01:
        sw = max(1, int(card_w * scale))
        sh = max(1, int(card_h * scale))
        card_img = card_img.resize((sw, sh), Image.Resampling.LANCZOS)
    else:
        sw, sh = card_w, card_h

    if opacity < 0.99:
        card_img = _apply_alpha_scale(card_img, opacity)

    target_x = (width - sw) // 2
    target_y = int(height * (0.032 if is_portrait else 0.035))
    canvas.alpha_composite(card_img, (max(0, target_x), max(0, target_y)))
    return canvas


def render_caption_overlay_rgba(
    width: int,
    height: int,
    *,
    cue: dict[str, Any],
    active_word_idx: int,
    word_elapsed: float,
    caption_style: str = "bounce_pop",
    caption_font: str = "modern_sans",
    caption_scale: float = 1.0,
    caption_position: str = "bottom",
    bounce_animation: bool = True,
    show_wow_badge: bool = True,
    progress_ratio: float = 0.0,
) -> Image.Image:
    """
    Render word-by-word animated bounce captions (Sinhala + English) onto a transparent RGBA frame
    with configurable caption_scale (size) and caption_position.
    """
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    is_portrait = height > width
    safe_max_w = int(width * (0.88 if is_portrait else 0.74))
    raw_words = cue.get("words") or []
    primary_words = [
        {**w, "word": _clean_render_text(str(w.get("word", "")))}
        for w in raw_words
        if _clean_render_text(str(w.get("word", "")))
    ]
    primary_text = _clean_render_text(cue.get("primary_text") or "")
    secondary_text = _clean_render_text(cue.get("secondary_text") or "")

    clamped_scale = max(0.55, min(2.0, float(caption_scale)))
    base_size = max(20, int(width * (0.044 if is_portrait else 0.030) * clamped_scale))
    sec_size = max(14, int(base_size * 0.56))

    primary_font = _pick_font(primary_text, base_size, bold=True, caption_font=caption_font)
    sec_font = _pick_font(secondary_text, sec_size, bold=False, caption_font=caption_font)

    if caption_style == "neon_pill":
        active_fill = (0, 255, 190, 255)
        idle_fill = (255, 255, 255, 255)
        stroke_fill = (8, 12, 24, 255)
        box_fill = (10, 14, 30, 220)
        box_outline = (34, 211, 238, 225)
        sec_fill = (195, 242, 255, 245)
    elif caption_style == "gold_cinema":
        active_fill = (255, 212, 102, 255)
        idle_fill = (255, 255, 255, 255)
        stroke_fill = (14, 10, 6, 255)
        box_fill = (12, 9, 5, 195)
        box_outline = (255, 212, 102, 190)
        sec_fill = (245, 236, 214, 242)
    elif caption_style == "minimal":
        active_fill = (125, 211, 252, 255)
        idle_fill = (248, 250, 252, 255)
        stroke_fill = (15, 23, 42, 255)
        box_fill = (15, 23, 42, 165)
        box_outline = (255, 255, 255, 80)
        sec_fill = (226, 232, 240, 240)
    else:  # bounce_pop
        active_fill = (255, 230, 0, 255)
        idle_fill = (255, 255, 255, 255)
        stroke_fill = (0, 0, 0, 255)
        box_fill = (0, 0, 0, 0)
        box_outline = (0, 0, 0, 0)
        sec_fill = (238, 246, 255, 250)

    stroke_w = max(3, int(base_size * 0.11))

    if not primary_words:
        primary_words = [{"word": w} for w in primary_text.split() if w]

    space_w, _ = _measure_text(draw, " ", primary_font, stroke_width=stroke_w)
    space_w = max(9, space_w)

    rows: list[list[tuple[int, str, int, int]]] = []
    cur_row: list[tuple[int, str, int, int]] = []
    cur_row_w = 0

    for idx, wobj in enumerate(primary_words):
        wtxt = str(wobj["word"])
        ww, wh = _measure_text(draw, wtxt, primary_font, stroke_width=stroke_w)
        added = ww if not cur_row else space_w + ww
        if cur_row and cur_row_w + added > safe_max_w:
            rows.append(cur_row)
            cur_row = [(idx, wtxt, ww, wh)]
            cur_row_w = ww
        else:
            cur_row.append((idx, wtxt, ww, wh))
            cur_row_w += added
    if cur_row:
        rows.append(cur_row)

    sec_lines = _wrap_text(secondary_text, sec_font, safe_max_w, draw)[:2] if secondary_text else []

    row_gap = max(10, int(base_size * 0.25))
    total_h = sum(max((h for _, _, _, h in r), default=base_size) for r in rows) + max(0, len(rows) - 1) * row_gap
    sec_h = 0
    if sec_lines:
        sec_h = 12 + sum(_measure_text(draw, ln, sec_font, stroke_width=2)[1] + 5 for ln in sec_lines)

    max_row_w = 0
    for r in rows:
        rw = sum(w for _, _, w, _ in r) + max(0, len(r) - 1) * space_w
        max_row_w = max(max_row_w, rw)
    for ln in sec_lines:
        sw, _ = _measure_text(draw, ln, sec_font, stroke_width=2)
        max_row_w = max(max_row_w, sw)

    if caption_position == "center":
        anchor_ratio = 0.50
    elif caption_position == "lower_third":
        anchor_ratio = 0.70 if is_portrait else 0.74
    else:  # bottom
        anchor_ratio = 0.80 if is_portrait else 0.82

    block_h = total_h + sec_h
    anchor_y = int(height * anchor_ratio)
    block_top = max(24, min(height - block_h - 36, anchor_y - block_h // 2))

    if box_fill[3] > 0 and max_row_w > 0:
        pad_x, pad_y = 26, 16
        bx1 = max(12, (width - max_row_w) // 2 - pad_x)
        by1 = max(12, block_top - pad_y)
        bx2 = min(width - 12, (width + max_row_w) // 2 + pad_x)
        by2 = min(height - 22, block_top + block_h + pad_y)
        draw.rounded_rectangle([(bx1, by1), (bx2, by2)], radius=22, fill=box_fill, outline=box_outline, width=2)

    y_cursor = block_top
    for r in rows:
        row_w = sum(w for _, _, w, _ in r) + max(0, len(r) - 1) * space_w
        row_h = max((h for _, _, _, h in r), default=base_size)
        x_cursor = (width - row_w) // 2

        for idx, wtxt, ww, wh in r:
            is_active = idx == active_word_idx
            fill_color = active_fill if is_active else idle_fill

            if is_active and bounce_animation:
                scale = _word_bounce_scale(word_elapsed, enabled=True)
                pop_pad_x = 12
                pop_pad_y = 8
                w_img = Image.new("RGBA", (ww + pop_pad_x * 2, wh + pop_pad_y * 2), (0, 0, 0, 0))
                w_draw = ImageDraw.Draw(w_img)

                if caption_style == "neon_pill":
                    w_draw.rounded_rectangle(
                        [(1, 1), (ww + pop_pad_x * 2 - 2, wh + pop_pad_y * 2 - 2)],
                        radius=12,
                        fill=(244, 63, 94, 240),
                    )
                    w_fill = (255, 255, 255, 255)
                else:
                    w_fill = fill_color

                w_draw.text(
                    (pop_pad_x + 3, pop_pad_y + 4),
                    wtxt,
                    font=primary_font,
                    fill=(0, 0, 0, 195),
                    stroke_width=stroke_w,
                    stroke_fill=(0, 0, 0, 225),
                )
                w_draw.text(
                    (pop_pad_x, pop_pad_y),
                    wtxt,
                    font=primary_font,
                    fill=w_fill,
                    stroke_width=stroke_w,
                    stroke_fill=stroke_fill,
                )

                sw = max(1, int(w_img.width * scale))
                sh = max(1, int(w_img.height * scale))
                scaled = w_img.resize((sw, sh), Image.Resampling.LANCZOS)
                bounce_lift = int((scale - 1.0) * 26)
                px = x_cursor + (ww - sw) // 2
                py = y_cursor + (wh - sh) // 2 - max(0, bounce_lift)
                canvas.alpha_composite(scaled, (max(0, px), max(0, py)))
            else:
                draw.text(
                    (x_cursor + 3, y_cursor + 4),
                    wtxt,
                    font=primary_font,
                    fill=(0, 0, 0, 180),
                    stroke_width=stroke_w,
                    stroke_fill=(0, 0, 0, 205),
                )
                draw.text(
                    (x_cursor, y_cursor),
                    wtxt,
                    font=primary_font,
                    fill=fill_color,
                    stroke_width=stroke_w,
                    stroke_fill=stroke_fill,
                )

            x_cursor += ww + space_w
        y_cursor += row_h + row_gap

    if sec_lines:
        y_cursor += 4
        for ln in sec_lines:
            lw, lh = _measure_text(draw, ln, sec_font, stroke_width=2)
            draw.text(
                ((width - lw) // 2, y_cursor),
                ln,
                font=sec_font,
                fill=sec_fill,
                stroke_width=3,
                stroke_fill=(0, 0, 0, 235),
            )
            y_cursor += lh + 5

    if show_wow_badge:
        bar_h = 8
        bar_y = height - bar_h
        draw.rectangle([(0, bar_y), (width, height)], fill=(255, 255, 255, 40))
        fill_w = max(0, min(width, int(width * max(0.0, min(1.0, progress_ratio)))))
        if fill_w > 0:
            draw.rectangle([(0, bar_y), (fill_w, height)], fill=(255, 205, 0, 240))

    return canvas


def build_progress_overlay_only(width: int, height: int, progress_ratio: float) -> Image.Image:
    """Lightweight bottom progress bar overlay when no spoken caption cue is active."""
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    bar_h = 8
    bar_y = height - bar_h
    draw.rectangle([(0, bar_y), (width, height)], fill=(255, 255, 255, 40))
    fill_w = max(0, min(width, int(width * max(0.0, min(1.0, progress_ratio)))))
    if fill_w > 0:
        draw.rectangle([(0, bar_y), (fill_w, height)], fill=(255, 205, 0, 240))
    return canvas


def render_sinhala_test_card(out_path: str, sample_text: str) -> dict[str, Any]:
    """Utility to test Sinhala font rendering + libraqm status and write a sample PNG."""
    img = Image.new("RGBA", (1080, 360), (16, 20, 34, 255))
    draw = ImageDraw.Draw(img)
    cleaned = _clean_render_text(sample_text)
    font = _pick_font(cleaned, 48, bold=True)
    w, h = _measure_text(draw, cleaned, font, stroke_width=4)
    draw.text(
        ((1080 - w) // 2, (360 - h) // 2),
        cleaned,
        font=font,
        fill=(255, 230, 0, 255),
        stroke_width=4,
        stroke_fill=(0, 0, 0, 255),
    )
    img.save(out_path)
    return {
        "raqm_enabled": is_raqm_enabled(),
        "font_used": settings.sinhala_font_bold,
        "output_path": out_path,
    }
