#!/usr/bin/env python3
"""Generate crisp industrial signage, console telemetry UI, sorting mat, and bin badge textures."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
GEN_TEX_DIR = REPO_ROOT / "temp" / "cache" / "generated_textures"
GEN_TEX_DIR.mkdir(parents=True, exist_ok=True)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ):
        if os.path.isfile(candidate):
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
    return ImageFont.load_default()


def main() -> int:
    # 1. Main interior overhead sign
    img = Image.new("RGB", (1024, 256), (14, 18, 24))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 1014, 246], outline=(58, 178, 198), width=4)
    draw.rectangle([22, 22, 1002, 234], outline=(38, 48, 60), width=2)
    for i in range(6):
        y0 = 36 + i * 32
        draw.rectangle([36, y0, 56, y0 + 18], fill=(235, 168, 46))
        draw.rectangle([968, y0, 988, y0 + 18], fill=(235, 168, 46))
    draw.text((86, 54), "ALICE SORTING FACTORY", fill=(232, 244, 250), font=_load_font(58))
    draw.text((88, 140), "STATION-01  //  AUTONOMOUS VLA DISPATCH BAY", fill=(86, 214, 226), font=_load_font(28))
    draw.rectangle([88, 194, 420, 206], fill=(235, 174, 52))
    draw.rectangle([438, 194, 710, 206], fill=(64, 198, 216))
    img.save(GEN_TEX_DIR / "factory_main_sign.png")

    # 2. Airlock exterior lightbox sign
    air = Image.new("RGB", (1024, 256), (12, 16, 22))
    da = ImageDraw.Draw(air)
    da.rectangle([8, 8, 1016, 248], outline=(235, 170, 48), width=5)
    da.rectangle([24, 24, 1000, 232], fill=(18, 24, 32), outline=(60, 180, 200), width=2)
    for i in range(-2, 10):
        x0 = 34 + i * 24
        da.polygon([(x0, 228), (x0 + 12, 228), (x0 + 26, 200), (x0 + 14, 200)], fill=(232, 165, 42))
    da.text((64, 44), "ALICE SORTING FACTORY", fill=(242, 248, 252), font=_load_font(60))
    da.text((66, 128), "BAY 01  ·  SO-101 CYBER SORTING UNIT  ·  ACCESS OPEN", fill=(240, 182, 62), font=_load_font(27))
    air.save(GEN_TEX_DIR / "airlock_sign.png")

    # 3. Desk recessed telemetry tablet UI
    pad = Image.new("RGB", (512, 512), (12, 19, 27))
    dp = ImageDraw.Draw(pad)
    dp.rectangle([10, 10, 502, 502], outline=(52, 182, 204), width=4)
    dp.text((28, 26), "STATION-01 TELEMETRY", fill=(102, 224, 236), font=_load_font(28))
    dp.text((28, 72), "POLICY: SMOLVLA-SORT-EN3", fill=(238, 184, 68), font=_load_font(22))
    for idx, (label, col) in enumerate(
        [("BIN-01 LEFT   : MACADAMIA", (184, 122, 82)),
         ("BIN-02 MIDDLE : PUMPKIN", (82, 192, 128)),
         ("BIN-03 RIGHT  : TWIST", (236, 184, 62))]
    ):
        y = 138 + idx * 78
        dp.rectangle([28, y, 484, y + 58], fill=(18, 28, 38), outline=col, width=3)
        dp.rectangle([38, y + 12, 56, y + 46], fill=col)
        dp.text((74, y + 16), label, fill=(224, 236, 244), font=_load_font(22))
    dp.rectangle([28, 396, 484, 476], fill=(16, 30, 36), outline=(66, 202, 212), width=2)
    dp.text((44, 418), "30 HZ CLOSED LOOP · READY", fill=(94, 234, 192), font=_load_font(26))
    pad.save(GEN_TEX_DIR / "desk_pad_ui.png")

    # 4. Green A3 cutting mat texture
    mat = Image.new("RGB", (1024, 680), (26, 98, 66))
    rng = np.random.default_rng(42)
    arr = np.clip(np.array(mat, dtype=np.int16) + rng.integers(-6, 7, size=(680, 1024, 1)), 0, 255).astype(np.uint8)
    mat = Image.fromarray(arr)
    dm = ImageDraw.Draw(mat)
    for x in range(32, 1000, 32):
        dm.line([(x, 28), (x, 652)], fill=(195, 228, 208), width=2 if (x - 32) % 160 == 0 else 1)
    for y in range(28, 660, 32):
        dm.line([(32, y), (992, y)], fill=(195, 228, 208), width=2 if (y - 28) % 160 == 0 else 1)
    dm.rectangle([32, 28, 992, 652], outline=(228, 242, 234), width=3)
    dm.text((46, 616), "SO-101 CYBER SORTING WORKSPACE  450 x 300 mm", fill=(224, 240, 230), font=_load_font(20))
    mat.save(GEN_TEX_DIR / "sorting_mat_green.png")

    # 5. Bin label badges
    for key, title, sub, accent in (
        ("bin_left", "BIN-01", "LEFT · MACADAMIA", (176, 114, 72)),
        ("bin_middle", "BIN-02", "MIDDLE · PUMPKIN", (76, 178, 118)),
        ("bin_right", "BIN-03", "RIGHT · TWIST", (232, 176, 52)),
    ):
        bimg = Image.new("RGB", (512, 256), (26, 32, 40))
        bd = ImageDraw.Draw(bimg)
        bd.rectangle([8, 8, 504, 248], outline=accent, width=6)
        bd.rectangle([20, 20, 492, 54], fill=accent)
        bd.text((34, 82), title, fill=(240, 246, 250), font=_load_font(62))
        bd.text((34, 168), sub, fill=accent, font=_load_font(34))
        bimg.save(GEN_TEX_DIR / f"{key}_badge.png")

    # 6. Hazard stripe texture
    haz = Image.new("RGB", (512, 128), (30, 34, 40))
    dh = ImageDraw.Draw(haz)
    for i in range(-4, 16):
        x0 = i * 48
        dh.polygon([(x0, 128), (x0 + 24, 128), (x0 + 56, 0), (x0 + 32, 0)], fill=(214, 154, 42))
    haz.save(GEN_TEX_DIR / "hazard_stripe.png")
    print(f"[gen-tex] Generated 8 industrial signage & mat textures in {GEN_TEX_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
