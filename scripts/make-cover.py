#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Make the MyHeritic cover and thumbnail.

Two images, built from the repository's own artwork:

    site/img/cover.png      1200x630   the social card, the Gumroad cover
    site/img/thumbnail.png  1200x1200  the square Gumroad thumbnail

The hero banner is the artwork; the type is set over a darkened copy of it in
the product's own palette - the cyan and the magenta out of the banner, not
the palette of some other product.

Run it with the project's own interpreter, which has Pillow:

    .venv/bin/python scripts/make-cover.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
except ImportError:  # pragma: no cover
    print("this needs Pillow: pip install pillow", file=sys.stderr)
    raise SystemExit(1)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "site" / "img"

# The banner's own colours, and the dark it is drawn on.
BG = (6, 7, 14)
FG = (238, 244, 252)
DIM = (150, 162, 184)
CYAN = (0, 229, 255)
MAGENTA = (255, 45, 176)

MONO = [
    "/System/Library/Fonts/SFNSMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Supplemental/PTMono.ttc",
]
SANS = [
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
]


def font(paths: list[str], size: int) -> ImageFont.FreeTypeFont:
    for p in paths:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def tracked(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str,
            f: ImageFont.FreeTypeFont, fill: tuple[int, int, int],
            spacing: float) -> int:
    """Draw text with extra letter spacing. Returns the width."""
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=f, fill=fill)
        x += draw.textlength(ch, font=f) + spacing
    return x - xy[0] - spacing


def cover_background(size: tuple[int, int], hero: Image.Image) -> Image.Image:
    """The hero art, cropped to fill, darkened on the left for the type."""
    w, h = size
    scale = max(w / hero.width, h / hero.height)
    art = hero.resize((max(1, int(hero.width * scale)), max(1, int(hero.height * scale))),
                       Image.LANCZOS)
    left = (art.width - w) // 2
    top = (art.height - h) // 2
    art = art.crop((left, top, left + w, top + h))

    # A gradient of darkness over the art, heaviest on the left.
    shade = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(shade)
    for x in range(w):
        t = x / max(1, w - 1)
        d.line([(x, 0), (x, h)], fill=int(238 * (1 - t) ** 1.5))
    shade = shade.filter(ImageFilter.GaussianBlur(24))
    dark = Image.new("RGB", (w, h), BG)
    return Image.composite(dark, art, shade)


def build(width: int, height: int, hero: Image.Image, square: bool) -> Image.Image:
    canvas = cover_background((width, height), hero)
    d = ImageDraw.Draw(canvas)

    mark = font(MONO, 56 if not square else 66)
    headline = font(SANS, 30 if not square else 36)
    small = font(MONO, 17 if not square else 20)

    pad = 64 if not square else 78
    top = 74 if not square else 96

    # ── the mark ──
    tracked(d, (pad, top), "MYHERITIC", mark, FG, 6.5)

    # ── a two-colour rule under it ──
    rule_y = top + (72 if not square else 86)
    d.rectangle([pad, rule_y, pad + 62, rule_y + 4], fill=CYAN)
    d.rectangle([pad + 70, rule_y, pad + 112, rule_y + 4], fill=MAGENTA)

    # ── the headline ──
    y = rule_y + 36
    lines = ["A 26-tool autonomous agent for your local models,",
             "and a 6-mode parallel unlocker for the weights."]
    if square:
        lines = ["A 26-tool autonomous agent for your local models,",
                 "and a 6-mode parallel unlocker",
                 "for the weights."]
    for line in lines:
        d.text((pad, y), line, font=headline, fill=(206, 216, 232))
        y += 40 if not square else 48

    # ── the facts ──
    y += 20 if not square else 28
    facts = [("26 tools", CYAN), ("6 modes", MAGENTA), ("AGPL-3.0", DIM), ("macOS", DIM)]
    x = pad
    for text, colour in facts:
        d.text((x, y), text, font=small, fill=colour)
        x += d.textlength(text, font=small) + 22

    # ── the price, bottom right ──
    price = font(MONO, 26 if not square else 30)
    label = "£5"
    w_lab = d.textlength(label, font=price)
    bx1 = width - pad
    bx0 = int(bx1 - w_lab - 34)
    by1 = height - (52 if not square else 66)
    by0 = by1 - 44
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=9, fill=CYAN)
    d.text((bx0 + 17, by0 + 8), label, font=price, fill=BG)

    cap = "source + install"
    cf = font(MONO, 15 if not square else 18)
    cw = d.textlength(cap, font=cf)
    d.text((bx0 - cw - 14, by0 + 14), cap, font=cf, fill=DIM)

    return canvas


def main() -> int:
    hero_path = ROOT / "docs" / "showcase" / "hero-banner.png"
    if not hero_path.exists():
        print("missing", hero_path)
        return 1
    hero = Image.open(hero_path).convert("RGB")

    OUT.mkdir(parents=True, exist_ok=True)

    cover = build(1200, 630, hero, square=False)
    cover.save(OUT / "cover.png", optimize=True)
    print("wrote", OUT / "cover.png", cover.size)

    thumb = build(1200, 1200, hero, square=True)
    thumb.save(OUT / "thumbnail.png", optimize=True)
    print("wrote", OUT / "thumbnail.png", thumb.size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
