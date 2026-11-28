#!/usr/bin/env python3
"""Resize an image to what the engine expects and write it as a binary PPM.

Sides become multiples of 32 (patch 16 x merge 2) and the pixel count is kept inside [min, max], the same
rule as the Qwen3-VL image processor (smart_resize). Bicubic resampling.

  python3 tools/to_ppm.py photo.jpg photo.ppm [--max-pixels 200704]
"""
import argparse, math
from PIL import Image

FACTOR = 32


def smart_resize(h, w, min_pixels, max_pixels):
    hb, wb = round(h / FACTOR) * FACTOR, round(w / FACTOR) * FACTOR
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb, wb = math.floor(h / beta / FACTOR) * FACTOR, math.floor(w / beta / FACTOR) * FACTOR
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = math.ceil(h * beta / FACTOR) * FACTOR, math.ceil(w * beta / FACTOR) * FACTOR
    return max(hb, FACTOR), max(wb, FACTOR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--max-pixels", type=int, default=448 * 448, help="more pixels = more image tokens = slower")
    ap.add_argument("--min-pixels", type=int, default=65536)
    a = ap.parse_args()
    im = Image.open(a.src).convert("RGB")
    h, w = smart_resize(im.height, im.width, a.min_pixels, a.max_pixels)
    im = im.resize((w, h), Image.BICUBIC)
    im.save(a.dst, format="PPM")
    print(f"{a.dst}: {w}x{h}, {w // FACTOR * (h // FACTOR)} image tokens")


if __name__ == "__main__":
    main()
