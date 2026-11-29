#!/usr/bin/env python3
"""AAA PBR material & signage synthesizer for Phase 2A Gate S1 (v3 AAA).

Composites photo-scanned 2K CC0 Poly Haven PBR packs (`metal_plate_02`, `corrugated_iron_02`,
`factory_wall`, `concrete_floor_worn_001`, `asphalt_05`, `container_side`, `rubber_tiles`)
with subtle physical weathering, micro-roughness breakup, edge-wear grime, and cinema-grade
industrial/cyberpunk signage into `temp/cache/v2_textures/` (gitignored build intermediate).
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
CC0_TEX = REPO_ROOT / "assets" / "textures"
OUT_DIR = REPO_ROOT / "temp" / "cache" / "v2_textures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _load_font(size: int, *, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        ]
    )
    for c in candidates:
        if os.path.isfile(c):
            try:
                return ImageFont.truetype(c, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _load_cjk_font(size: int, *, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for c in candidates:
        if os.path.isfile(c):
            try:
                return ImageFont.truetype(c, size)
            except OSError:
                continue
    return _load_font(size, bold=bold)


def _load_rgb(path: Path, size: int = 1024) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255.0


def _load_gray(path: Path, size: int = 1024) -> np.ndarray:
    img = Image.open(path).convert("L").resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255.0


def _save_rgb_jpg(rgb: np.ndarray, path: Path, quality: int = 92) -> None:
    u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path, format="JPEG", quality=quality, optimize=True)


def _height_to_normal_gl(height: np.ndarray, strength: float = 4.5) -> np.ndarray:
    gy, gx = np.gradient(height.astype(np.float32))
    nx = np.clip(-gx * strength, -0.85, 0.85)
    ny = np.clip(gy * strength, -0.85, 0.85)
    nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.08))
    return np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)


def _blend_normals(n1: np.ndarray, n2: np.ndarray, w2: float = 0.5) -> np.ndarray:
    v1 = n1 * 2.0 - 1.0
    v2 = n2 * 2.0 - 1.0
    v = np.stack([v1[:, :, 0] + v2[:, :, 0] * w2, v1[:, :, 1] + v2[:, :, 1] * w2, v1[:, :, 2]], axis=-1)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    v = v / np.maximum(norm, 1e-5)
    return np.clip(v * 0.5 + 0.5, 0.0, 1.0)


def _smooth_noise(rng: np.random.Generator, low_res: int, target_res: int) -> np.ndarray:
    raw = rng.normal(0.0, 1.0, (low_res, low_res)).astype(np.float32)
    raw = (raw - raw.min()) / max(float(raw.max() - raw.min()), 1e-6)
    img = Image.fromarray(np.clip(raw * 255.0, 0, 255).astype(np.uint8)).resize(
        (target_res, target_res), Image.Resampling.BICUBIC
    )
    return np.asarray(img, dtype=np.float32) / 255.0


def build_aaa_wet_asphalt_maps() -> None:
    """Photo-scanned CC0 `asphalt_05` enhanced with realistic rain-slick water sheen & fine puddle basins.

    Uses the real photographic asphalt roughness & height to govern where rain pools (natural
    micro-depressions & tire-track streaks -> zero cartoonish cow-spot camo blobs!).
    """
    res = 1024
    base_dir = CC0_TEX / "asphalt_05"
    diff = _load_rgb(base_dir / "asphalt_05_Diffuse.jpg", res)
    rough = _load_gray(base_dir / "asphalt_05_Rough.jpg", res)
    nor = _load_rgb(base_dir / "asphalt_05_nor_gl.jpg", res)

    rng = np.random.default_rng(20261129)
    n_broad = _smooth_noise(rng, 7, res)
    n_med = _smooth_noise(rng, 22, res)
    # Use photo-scanned luminance lows (cracks/depressions) + gentle broad wet rain gradient
    photo_luma = 0.299 * diff[:, :, 0] + 0.587 * diff[:, :, 1] + 0.114 * diff[:, :, 2]
    photo_dep = np.clip(1.0 - (photo_luma - photo_luma.min()) / max(float(photo_luma.max() - photo_luma.min()), 1e-4), 0.0, 1.0)
    wet_field = 0.48 * n_broad + 0.24 * n_med + 0.28 * photo_dep
    # Smooth realistic rain film across entire apron + mirror-slick puddles in shallow basins
    puddle = np.clip((wet_field - 0.52) / 0.22, 0.0, 1.0)
    puddle = puddle * puddle * (3.0 - 2.0 * puddle)

    # Subtle concrete/asphalt slab expansion seams (thin dark tar lines)
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u, v = xx / res, yy / res
    tar_seam = ((np.abs((u * 2.0) % 1.0 - 0.5) > 0.4955) | (np.abs((v * 2.0) % 1.0 - 0.5) > 0.4955)).astype(np.float32)

    # Deep wet cyberpunk night asphalt albedo (damp stone darkens naturally ~0.55x, cool blue-slate night shift)
    wet_diff = np.power(np.clip(diff, 0.01, 1.0), 1.38) * np.array([0.46, 0.50, 0.58], dtype=np.float32)[None, None, :]
    wet_diff = wet_diff * (1.0 - 0.34 * puddle[:, :, None]) * (1.0 - 0.65 * tar_seam[:, :, None])
    _save_rgb_jpg(np.clip(wet_diff, 0.02, 0.28), OUT_DIR / "wet_concrete_diff.jpg", quality=92)

    # Roughness: damp asphalt stone 0.34..0.56 transitioning seamlessly into 0.07..0.14 mirror rain film!
    r_base = np.clip(0.32 + (rough - rough.mean()) * 0.65 + 0.16 * (1.0 - wet_field), 0.24, 0.66)
    r_final = r_base * (1.0 - puddle) + (0.065 + 0.055 * (1.0 - photo_dep)) * puddle
    r_final = r_final * (1.0 - tar_seam) + 0.22 * tar_seam
    _save_rgb_jpg(np.repeat(np.clip(r_final, 0.05, 0.85)[:, :, None], 3, axis=-1), OUT_DIR / "wet_concrete_rough.jpg", quality=90)

    # Normal: flatten stone micro-grain smoothly inside water puddles -> crisp glass-like neon reflection!
    flat_n = np.array([0.5, 0.5, 1.0], dtype=np.float32)[None, None, :]
    nor_wet = nor * (1.0 - 0.82 * puddle[:, :, None]) + flat_n * (0.82 * puddle[:, :, None])
    _save_rgb_jpg(np.clip(nor_wet, 0.0, 1.0), OUT_DIR / "wet_concrete_nor.jpg", quality=92)


def build_aaa_workshop_floor_maps() -> None:
    """Photo-scanned CC0 `concrete_floor_worn_001` sealed as dark satin industrial epoxy workshop floor."""
    res = 1024
    base_dir = CC0_TEX / "concrete_floor_worn_001"
    diff = _load_rgb(base_dir / "concrete_floor_worn_001_Diffuse.jpg", res)
    rough = _load_gray(base_dir / "concrete_floor_worn_001_Rough.jpg", res)
    nor = _load_rgb(base_dir / "concrete_floor_worn_001_nor_gl.jpg", res)

    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u, v = xx / res, yy / res
    seam = ((np.abs((u * 2.0) % 1.0 - 0.5) > 0.495) | (np.abs((v * 2.0) % 1.0 - 0.5) > 0.495)).astype(np.float32)

    # Deep dark slate epoxy concrete with natural aggregate & trowel variations preserved
    d = np.power(np.clip(diff, 0.01, 1.0), 1.48) * np.array([0.36, 0.40, 0.46], dtype=np.float32)[None, None, :]
    d = d * (1.0 - 0.58 * seam[:, :, None])
    _save_rgb_jpg(np.clip(d, 0.025, 0.24), OUT_DIR / "workshop_floor_diff.jpg", quality=92)

    # Satin epoxy sheen (0.20..0.48) so warm pendant lamps & cyan conveyor LED cast rich soft floor reflections!
    r_norm = (rough - rough.min()) / max(float(rough.max() - rough.min()), 1e-4)
    r_final = np.clip(0.18 + r_norm * 0.34, 0.16, 0.56) * (1.0 - seam) + 0.84 * seam
    _save_rgb_jpg(np.repeat(r_final[:, :, None], 3, axis=-1), OUT_DIR / "workshop_floor_rough.jpg", quality=90)
    _save_rgb_jpg(nor, OUT_DIR / "workshop_floor_nor.jpg", quality=92)


def build_aaa_metal_cladding_and_armor_maps() -> None:
    """Photo-scanned CC0 `corrugated_iron_02` (ribbed architectural steel) + `metal_plate_02` (weathered armor)
    + `container_side` (molded ribbed logistics totes) + `factory_wall` (weathered bunker concrete).
    """
    res = 1024

    # 1. Ribbed dark charcoal architectural steel cladding (`corrugated_iron_02`)
    cd = CC0_TEX / "corrugated_iron_02"
    c_diff = _load_rgb(cd / "corrugated_iron_02_Diffuse.jpg", res)
    c_rough = _load_gray(cd / "corrugated_iron_02_Rough.jpg", res)
    c_nor = _load_rgb(cd / "corrugated_iron_02_nor_gl.jpg", res)
    c_out = np.power(np.clip(c_diff, 0.01, 1.0), 1.45) * np.array([0.34, 0.40, 0.48], dtype=np.float32)[None, None, :]
    _save_rgb_jpg(np.clip(c_out, 0.025, 0.26), OUT_DIR / "metal_cladding_diff.jpg", quality=92)
    cr = (c_rough - c_rough.min()) / max(float(c_rough.max() - c_rough.min()), 1e-4)
    _save_rgb_jpg(np.repeat(np.clip(0.24 + cr * 0.40, 0.22, 0.68)[:, :, None], 3, axis=-1), OUT_DIR / "metal_cladding_rough.jpg", quality=90)
    _save_rgb_jpg(c_nor, OUT_DIR / "metal_cladding_nor.jpg", quality=92)

    # 2. Heavy weathered gunmetal armor steel (`metal_plate_02` — real rolled mill-scale & micro-scratches!)
    md = CC0_TEX / "metal_plate_02"
    m_diff = _load_rgb(md / "metal_plate_02_Diffuse.jpg", res)
    m_rough = _load_gray(md / "metal_plate_02_Rough.jpg", res)
    m_nor = _load_rgb(md / "metal_plate_02_nor_gl.jpg", res)
    m_dark = np.power(np.clip(m_diff, 0.01, 1.0), 1.38) * np.array([0.42, 0.47, 0.55], dtype=np.float32)[None, None, :]
    _save_rgb_jpg(np.clip(m_dark, 0.03, 0.36), OUT_DIR / "armor_steel_diff.jpg", quality=92)
    mr = (m_rough - m_rough.min()) / max(float(m_rough.max() - m_rough.min()), 1e-4)
    _save_rgb_jpg(np.repeat(np.clip(0.20 + mr * 0.42, 0.18, 0.66)[:, :, None], 3, axis=-1), OUT_DIR / "armor_steel_rough.jpg", quality=90)
    _save_rgb_jpg(m_nor, OUT_DIR / "armor_steel_nor.jpg", quality=92)

    # Lighter weathered brushed titanium-steel variant for trim/bezels/hydraulics
    m_bright = np.power(np.clip(m_diff, 0.01, 1.0), 0.95) * np.array([0.78, 0.82, 0.88], dtype=np.float32)[None, None, :]
    _save_rgb_jpg(np.clip(m_bright, 0.16, 0.78), OUT_DIR / "brushed_steel_diff.jpg", quality=92)
    _save_rgb_jpg(np.repeat(np.clip(0.14 + mr * 0.28, 0.12, 0.46)[:, :, None], 3, axis=-1), OUT_DIR / "brushed_steel_rough.jpg", quality=90)

    # 3. Weathered industrial bunker concrete (`factory_wall`)
    fd = CC0_TEX / "factory_wall"
    f_diff = _load_rgb(fd / "factory_wall_Diffuse.jpg", res)
    f_rough = _load_gray(fd / "factory_wall_Rough.jpg", res)
    f_nor = _load_rgb(fd / "factory_wall_nor_gl.jpg", res)
    f_out = np.power(np.clip(f_diff, 0.01, 1.0), 1.42) * np.array([0.36, 0.40, 0.46], dtype=np.float32)[None, None, :]
    _save_rgb_jpg(np.clip(f_out, 0.03, 0.28), OUT_DIR / "factory_concrete_diff.jpg", quality=92)
    fr = (f_rough - f_rough.min()) / max(float(f_rough.max() - f_rough.min()), 1e-4)
    _save_rgb_jpg(np.repeat(np.clip(0.56 + fr * 0.34, 0.52, 0.92)[:, :, None], 3, axis=-1), OUT_DIR / "factory_concrete_rough.jpg", quality=90)
    _save_rgb_jpg(f_nor, OUT_DIR / "factory_concrete_nor.jpg", quality=92)

    # 4. Textured ribbed logistics tote shells (`container_side` — ZERO flat untextured plastic boxes!)
    td = CC0_TEX / "container_side"
    t_diff = _load_rgb(td / "container_side_Diffuse.jpg", res)
    t_rough = _load_gray(td / "container_side_Rough.jpg", res)
    t_nor = _load_rgb(td / "container_side_nor_gl.jpg", res)
    t_luma = 0.299 * t_diff[:, :, 0] + 0.587 * t_diff[:, :, 1] + 0.114 * t_diff[:, :, 2]
    t_luma_n = np.clip((t_luma - t_luma.min()) / max(float(t_luma.max() - t_luma.min()), 1e-4), 0.0, 1.0)
    t_shade = 0.42 + 0.58 * t_luma_n[:, :, None]

    # Finish A: Deep weathered industrial charcoal-slate tote
    tote_dark = np.clip(t_shade * np.array([0.16, 0.20, 0.26], dtype=np.float32)[None, None, :], 0.03, 0.30)
    _save_rgb_jpg(tote_dark, OUT_DIR / "tote_dark_diff.jpg", quality=92)
    # Finish B: Weathered industrial ochre-amber polymer/steel tote (rich scuffed variation, never flat yellow!)
    tote_ochre = np.clip(t_shade * np.array([0.56, 0.38, 0.13], dtype=np.float32)[None, None, :], 0.08, 0.62)
    _save_rgb_jpg(tote_ochre, OUT_DIR / "tote_ochre_diff.jpg", quality=92)
    tr = (t_rough - t_rough.min()) / max(float(t_rough.max() - t_rough.min()), 1e-4)
    _save_rgb_jpg(np.repeat(np.clip(0.36 + tr * 0.38, 0.32, 0.78)[:, :, None], 3, axis=-1), OUT_DIR / "tote_rough.jpg", quality=90)
    _save_rgb_jpg(t_nor, OUT_DIR / "tote_nor.jpg", quality=92)


def build_aaa_conveyor_belt_maps() -> None:
    """Photo-scanned rubber grain + deep vulcanized EPDM chevron cleats + metallic splice fasteners + center wear."""
    res = 1024
    rub_dir = CC0_TEX / "rubber_tiles"
    rub_diff = _load_rgb(rub_dir / "rubber_tiles_Diffuse.jpg", res)
    rub_nor = _load_rgb(rub_dir / "rubber_tiles_nor_gl.jpg", res)
    rub_rough = _load_gray(rub_dir / "rubber_tiles_Rough.jpg", res)

    rng = np.random.default_rng(9093)
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = xx / res  # travel direction X
    v = yy / res  # belt width Z

    v_sym = np.abs(v - 0.5) * 2.0
    phase = (u * 10.0 + v_sym * 0.42) % 1.0
    in_track = ((v > 0.068) & (v < 0.932)).astype(np.float32)
    rib = np.exp(-(((phase - 0.5) / 0.088) ** 2)) * in_track
    # Subtle metallic belt-splice seam every 1.0 U cycle (authentic heavy factory conveyor detail!)
    splice = ((np.abs(u - 0.02) < 0.008) & (v > 0.05) & (v < 0.95)).astype(np.float32)
    staples = splice * (np.sin(v * math.pi * 24.0) > 0.35).astype(np.float32)
    # Center wear/scuff track where packages slide
    center_wear = np.exp(-(((v - 0.5) / 0.26) ** 2)) * (0.4 + 0.6 * _smooth_noise(rng, 24, res))
    edge_line = (((v > 0.028) & (v < 0.056)) | ((v > 0.944) & (v < 0.972))).astype(np.float32)

    rub_luma = 0.299 * rub_diff[:, :, 0] + 0.587 * rub_diff[:, :, 1] + 0.114 * rub_diff[:, :, 2]
    rub_var = (rub_luma - rub_luma.mean()) * 0.045

    base = np.clip(0.038 + 0.026 * rib + 0.014 * center_wear + rub_var, 0.018, 0.11)
    rgb = np.stack([base * 0.92, base * 0.97, base * 1.08], axis=-1)
    # Muted weathered safety amber guide stripe along belt outer borders
    amber_edge = np.array([0.46, 0.31, 0.09], dtype=np.float32)[None, None, :] * (0.75 + 0.25 * _smooth_noise(rng, 40, res)[:, :, None])
    rgb = rgb * (1.0 - edge_line[:, :, None] * 0.62) + amber_edge * (edge_line[:, :, None] * 0.62)
    # Brushed steel splice fasteners
    steel_staple = np.array([0.42, 0.45, 0.50], dtype=np.float32)[None, None, :]
    rgb = rgb * (1.0 - staples[:, :, None]) + steel_staple * staples[:, :, None]
    _save_rgb_jpg(np.clip(rgb, 0.015, 0.65), OUT_DIR / "conveyor_belt_diff.jpg", quality=92)

    # Roughness: scuffed polished center wear & ribs (~0.42) vs matte vulcanized rubber (~0.78) vs steel staples (~0.24)
    rr = (rub_rough - rub_rough.min()) / max(float(rub_rough.max() - rub_rough.min()), 1e-4)
    rough = np.clip(0.76 - 0.18 * rib - 0.14 * center_wear + (rr - 0.5) * 0.14, 0.36, 0.86)
    rough = rough * (1.0 - staples) + 0.24 * staples
    _save_rgb_jpg(np.repeat(rough[:, :, None], 3, axis=-1), OUT_DIR / "conveyor_belt_rough.jpg", quality=90)

    h_cleat = 0.82 * rib + 0.35 * staples - 0.20 * splice
    nor_cleat = _height_to_normal_gl(h_cleat, strength=9.5)
    nor_final = _blend_normals(nor_cleat, rub_nor, w2=0.45)
    _save_rgb_jpg(nor_final, OUT_DIR / "conveyor_belt_nor.jpg", quality=92)


def build_aaa_signage_and_decals() -> None:
    """Cinema-grade weathered industrial signage, cyberpunk backlit marquees & worn hazard chevrons."""
    rng = np.random.default_rng(55129)

    # 1. Exterior Cyberpunk Neon Marquee (`ALICE SORTING FACTORY // GATE-01`)
    w, h = 1536, 384
    img = Image.new("RGB", (w, h), (7, 10, 17))
    draw = ImageDraw.Draw(img)
    # Micro brushed-metal / dark carbon diffuser scanline texture
    for y in range(0, h, 4):
        c = 11 if (y // 4) % 2 == 0 else 7
        draw.line([(0, y), (w, y)], fill=(c, c + 3, c + 8), width=1)
    for x in range(0, w, 48):
        draw.line([(x, 0), (x, h)], fill=(13, 19, 30), width=1)
    # Dual-tone neon perimeter & chamfered technical corner ticks
    draw.rectangle([14, 14, w - 15, h - 15], outline=(38, 224, 246), width=6)
    draw.rectangle([28, 28, w - 29, h - 29], outline=(232, 52, 142), width=3)
    for cx0, cx1 in ((42, 134), (w - 134, w - 42)):
        draw.rectangle([cx0, 44, cx1, 56], fill=(244, 178, 48))
        draw.rectangle([cx0, h - 56, cx1, h - 44], fill=(244, 178, 48))
    # Tiny authentic industrial serial codes in corners
    f_micro = _load_font(18, bold=True)
    draw.text((46, 66), "SECTOR-04 // UNIT-SO101", font=f_micro, fill=(92, 152, 172))
    draw.text((w - 280, 66), "VLA-SYS REV 2.4", font=f_micro, fill=(92, 152, 172))

    glow = Image.new("RGB", (w, h), (0, 0, 0))
    gd = ImageDraw.Draw(glow)
    f_main = _load_font(94, bold=True)
    f_sub = _load_font(40, bold=True)
    f_cn = _load_cjk_font(34, bold=True)

    title = "ALICE SORTING FACTORY"
    sub = "GATE-01  //  SECURITY CHECKPOINT"
    cn = "赛博智能分拣工厂 · 1号安检闸门"

    tb = gd.textbbox((0, 0), title, font=f_main)
    tx = (w - (tb[2] - tb[0])) // 2
    gd.text((tx, 66), title, font=f_main, fill=(24, 210, 242))
    sb = gd.textbbox((0, 0), sub, font=f_sub)
    sx = (w - (sb[2] - sb[0])) // 2
    gd.text((sx, 198), sub, font=f_sub, fill=(246, 58, 152))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=10))

    comp = np.clip(np.asarray(img, dtype=np.float32) + np.asarray(glow, dtype=np.float32) * 0.78, 0, 255).astype(np.uint8)
    img = Image.fromarray(comp, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.text((tx, 66), title, font=f_main, fill=(218, 250, 255))
    draw.text((sx, 198), sub, font=f_sub, fill=(255, 190, 224))
    cb = draw.textbbox((0, 0), cn, font=f_cn)
    draw.text(((w - (cb[2] - cb[0])) // 2, 276), cn, font=f_cn, fill=(250, 202, 102))
    img.save(OUT_DIR / "cyber_gate_marquee.jpg", format="JPEG", quality=94)

    # 2. Exterior Side Vertical Neon Sign ("赛博分拣工厂 / GATE-01")
    vw, vh = 320, 1024
    vimg = Image.new("RGB", (vw, vh), (8, 11, 20))
    vd = ImageDraw.Draw(vimg)
    for y in range(0, vh, 5):
        vd.line([(0, y), (vw, y)], fill=(12, 16, 28), width=1)
    vd.rectangle([14, 14, vw - 15, vh - 15], outline=(240, 56, 148), width=6)
    vd.rectangle([28, 28, vw - 29, vh - 29], outline=(42, 222, 246), width=3)
    f_vert = _load_cjk_font(78, bold=True)
    f_vtag = _load_font(34, bold=True)
    vglow = Image.new("RGB", (vw, vh), (0, 0, 0))
    vgd = ImageDraw.Draw(vglow)
    chars = ["赛", "博", "分", "拣", "工", "厂"]
    for i, ch in enumerate(chars):
        bb = vgd.textbbox((0, 0), ch, font=f_vert)
        cx = (vw - (bb[2] - bb[0])) // 2
        cy = 82 + i * 124
        gcol = (28, 210, 242) if i < 4 else (246, 178, 52)
        vgd.text((cx, cy), ch, font=f_vert, fill=gcol)
    vglow = vglow.filter(ImageFilter.GaussianBlur(radius=9))
    vcomp = np.clip(np.asarray(vimg, dtype=np.float32) + np.asarray(vglow, dtype=np.float32) * 0.72, 0, 255).astype(np.uint8)
    vimg = Image.fromarray(vcomp, mode="RGB")
    vd = ImageDraw.Draw(vimg)
    for i, ch in enumerate(chars):
        bb = vd.textbbox((0, 0), ch, font=f_vert)
        cx = (vw - (bb[2] - bb[0])) // 2
        cy = 82 + i * 124
        col = (206, 248, 255) if i < 4 else (255, 214, 126)
        vd.text((cx, cy), ch, font=f_vert, fill=col)
    tag = "GATE-01"
    tb2 = vd.textbbox((0, 0), tag, font=f_vtag)
    vd.text(((vw - (tb2[2] - tb2[0])) // 2, 886), tag, font=f_vtag, fill=(255, 118, 188))
    vimg.save(OUT_DIR / "cyber_gate_vertical_neon.jpg", format="JPEG", quality=93)

    # 3. Exterior Security Access Kiosk Screen
    kw, kh = 512, 768
    kimg = Image.new("RGB", (kw, kh), (8, 14, 22))
    kd = ImageDraw.Draw(kimg)
    for y in range(0, kh, 6):
        kd.line([(0, y), (kw, y)], fill=(12, 20, 30), width=1)
    kd.rectangle([16, 16, kw - 17, kh - 17], outline=(42, 218, 240), width=5)
    kd.rectangle([34, 34, kw - 35, 126], fill=(14, 28, 42), outline=(244, 180, 54), width=3)
    kd.text((58, 56), "GATE-01 ACCESS", font=_load_font(42, bold=True), fill=(246, 212, 122))
    lines = [
        ("SYSTEM CHECKLIST", (96, 232, 246), 168),
        ("• config/config.yaml", (206, 228, 240), 232),
        ("• .api.key/.env", (206, 228, 240), 288),
        ("• AI System-2 Brain", (206, 228, 240), 344),
        ("• Voice 4-Tier Engine", (206, 228, 240), 400),
        ("• SO-101 Serial + VLA", (206, 228, 240), 456),
        ("• TOP / WRIST / MAIN", (206, 228, 240), 512),
    ]
    for txt, col, y in lines:
        kd.text((52, y), txt, font=_load_font(28, bold=(y == 168)), fill=col)
    kd.rectangle([48, 594, kw - 48, 706], fill=(12, 42, 44), outline=(38, 236, 184), width=3)
    kd.text((88, 628), "SECURITY SCAN", font=_load_font(38, bold=True), fill=(116, 250, 214))
    kimg.save(OUT_DIR / "cyber_kiosk_screen.jpg", format="JPEG", quality=92)

    # 4. Exterior Frosted Industrial Bay Window (subtle dark ribbed glass glow with deep contrast)
    gw, gh = 512, 512
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    u = xx / (gw - 1.0)
    v = yy / (gh - 1.0)
    flute = 0.048 * np.sin(u * 2.0 * math.pi * 28.0)
    cyan_glow = 0.34 * np.exp(-(((u - 0.28) / 0.24) ** 2 + ((v - 0.32) / 0.26) ** 2)) + 0.08
    amber_glow = 0.46 * np.exp(-(((u - 0.72) / 0.22) ** 2 + ((v - 0.46) / 0.24) ** 2))
    rib_shadow = 0.22 * (np.abs(u - 0.50) < 0.045).astype(np.float32)
    r = np.clip(0.05 + amber_glow * 0.94 + cyan_glow * 0.12 + flute - rib_shadow, 0.02, 0.88)
    g = np.clip(0.08 + amber_glow * 0.62 + cyan_glow * 0.72 + flute - rib_shadow, 0.03, 0.88)
    b = np.clip(0.12 + amber_glow * 0.20 + cyan_glow * 0.92 + flute - rib_shadow, 0.04, 0.92)
    _save_rgb_jpg(np.stack([r, g, b], axis=-1), OUT_DIR / "cyber_frosted_bay_window.jpg", quality=92)

    # 5. Interior Workshop Overhead Bay Sign (`ALICE SORTING FACTORY // STATION-01`)
    iw, ih = 1536, 320
    iimg = Image.new("RGB", (iw, ih), (8, 12, 19))
    idraw = ImageDraw.Draw(iimg)
    for y in range(0, ih, 4):
        idraw.line([(0, y), (iw, y)], fill=(11, 16, 25), width=1)
    idraw.rectangle([12, 12, iw - 13, ih - 13], outline=(44, 206, 232), width=6)
    idraw.rectangle([26, 26, iw - 27, ih - 27], outline=(36, 52, 70), width=2)
    for k in range(5):
        y0 = 44 + k * 46
        idraw.rectangle([42, y0, 68, y0 + 26], fill=(242, 174, 48))
        idraw.rectangle([iw - 68, y0, iw - 42, y0 + 26], fill=(242, 174, 48))
    f_imain = _load_font(78, bold=True)
    f_isub = _load_font(34, bold=True)
    t_main = "ALICE SORTING FACTORY"
    t_sub = "STATION-01  //  AUTOMATED CONVEYOR & VLA SORTING BAY"
    mb = idraw.textbbox((0, 0), t_main, font=f_imain)
    sb2 = idraw.textbbox((0, 0), t_sub, font=f_isub)
    idraw.text(((iw - (mb[2] - mb[0])) // 2, 58), t_main, font=f_imain, fill=(224, 244, 252))
    idraw.text(((iw - (sb2[2] - sb2[0])) // 2, 178), t_sub, font=f_isub, fill=(84, 222, 238))
    idraw.rectangle([320, 246, 760, 260], fill=(244, 178, 52))
    idraw.rectangle([786, 246, 1216, 260], fill=(52, 212, 234))
    iimg.save(OUT_DIR / "workshop_overhead_sign.jpg", format="JPEG", quality=94)

    # 6. Weathered Scuffed Hazard Chevron Stripe Texture (realistic paint chips & grime, never flat MS-Paint!)
    hw, hh = 512, 128
    himg = Image.new("RGB", (hw, hh), (20, 24, 30))
    hd = ImageDraw.Draw(himg)
    for x0 in range(-128, hw + 128, 64):
        hd.polygon([(x0, hh), (x0 + 30, hh), (x0 + 66, 0), (x0 + 36, 0)], fill=(214, 154, 34))
    harr = np.asarray(himg, dtype=np.float32) / 255.0
    scuff = _smooth_noise(rng, 48, 512)[:hh, :hw]
    grime = _smooth_noise(rng, 16, 512)[:hh, :hw]
    chip = (scuff > 0.78).astype(np.float32) * 0.48
    harr = harr * (0.76 + 0.24 * grime[:, :, None]) * (1.0 - chip[:, :, None]) + 0.08 * chip[:, :, None]
    _save_rgb_jpg(np.clip(harr, 0.02, 0.88), OUT_DIR / "hazard_chevron.jpg", quality=92)

    # 7. Industrial Tote Box Weathered Barcode & Zone Label Decals
    for tag, code, title, accent in [
        ("tote_bin_01", "BIN-01", "LEFT · MACADAMIA", (204, 126, 74)),
        ("tote_bin_02", "BIN-02", "MIDDLE · PUMPKIN", (64, 198, 134)),
        ("tote_bin_03", "BIN-03", "RIGHT · TWIST", (238, 180, 52)),
    ]:
        timg = Image.new("RGB", (512, 256), (16, 22, 30))
        td = ImageDraw.Draw(timg)
        td.rectangle([10, 10, 502, 246], outline=accent, width=6)
        td.rectangle([20, 20, 492, 60], fill=accent)
        td.text((34, 24), "STATION-01 LOGISTICS TOTE", font=_load_font(24, bold=True), fill=(14, 18, 24))
        td.text((34, 82), code, font=_load_font(62, bold=True), fill=(232, 242, 250))
        td.text((34, 166), title, font=_load_font(30, bold=True), fill=accent)
        for bx in range(326, 474, 8):
            bw = 4 if (bx // 8) % 3 == 0 else 2
            td.rectangle([bx, 88, bx + bw, 152], fill=(216, 226, 236))
        tarr = np.asarray(timg, dtype=np.float32) / 255.0
        tgrime = _smooth_noise(rng, 20, 512)[:256, :512]
        tarr = tarr * (0.84 + 0.16 * tgrime[:, :, None])
        _save_rgb_jpg(np.clip(tarr, 0.02, 0.94), OUT_DIR / f"{tag}.jpg", quality=92)

    # 8. Standby Industrial Monitor OLED Graphic
    mw, mh = 640, 480
    mimg = Image.new("RGB", (mw, mh), (8, 13, 20))
    md = ImageDraw.Draw(mimg)
    for x in range(32, mw, 32):
        md.line([(x, 0), (x, mh)], fill=(15, 26, 38), width=1)
    for y in range(32, mh, 32):
        md.line([(0, y), (mw, y)], fill=(15, 26, 38), width=1)
    md.rectangle([16, 16, mw - 17, mh - 17], outline=(48, 212, 236), width=4)
    md.rectangle([28, 28, mw - 29, 82], fill=(14, 28, 42), outline=(48, 212, 236), width=2)
    md.text((44, 42), "CAM-MAIN  //  SO-101 LINE", font=_load_font(24, bold=True), fill=(108, 238, 248))
    md.ellipse([mw - 68, 44, mw - 48, 64], fill=(42, 236, 156))
    md.rectangle([82, 120, 558, 368], fill=(14, 44, 34), outline=(72, 214, 164), width=2)
    for bx, label, col in [(106, "BIN-01 L", (196, 128, 80)), (256, "BIN-02 M", (76, 198, 134)), (406, "BIN-03 R", (242, 186, 56))]:
        md.rectangle([bx, 136, bx + 128, 206], fill=(16, 24, 34), outline=col, width=3)
        md.text((bx + 16, 158), label, font=_load_font(20, bold=True), fill=col)
    md.text((130, 404), "LIVE THIRD-PERSON FEED  ·  CLICK TO EXPAND", font=_load_font(18, bold=True), fill=(242, 192, 78))
    mimg.save(OUT_DIR / "monitor_standby_oled.jpg", format="JPEG", quality=92)

    # 9. Indoor Workshop Left-Wall PLC Production Board (768x512 landscape)
    pw, ph = 768, 512
    pimg = Image.new("RGB", (pw, ph), (8, 13, 21))
    pd = ImageDraw.Draw(pimg)
    for x in range(32, pw, 32):
        pd.line([(x, 0), (x, ph)], fill=(14, 24, 36), width=1)
    for y in range(32, ph, 32):
        pd.line([(0, y), (pw, y)], fill=(14, 24, 36), width=1)
    pd.rectangle([14, 14, pw - 15, ph - 15], outline=(44, 210, 234), width=5)
    pd.rectangle([28, 28, pw - 29, 98], fill=(14, 28, 42), outline=(244, 182, 54), width=3)
    pd.text((46, 46), "PLC-01  //  SORTING LINE TELEMETRY", font=_load_font(30, bold=True), fill=(246, 214, 126))
    bars = [
        ("BIN-01  MACADAMIA", 0.74, (204, 128, 76), 132),
        ("BIN-02  PUMPKIN", 0.58, (68, 204, 138), 204),
        ("BIN-03  TWIST", 0.82, (242, 184, 54), 276),
    ]
    for label, ratio, col, y0 in bars:
        pd.text((48, y0), label, font=_load_font(22, bold=True), fill=(212, 232, 244))
        pd.rectangle([326, y0 + 2, 712, y0 + 30], fill=(16, 26, 38), outline=(56, 78, 98), width=2)
        pd.rectangle([330, y0 + 6, 330 + int(378 * ratio), y0 + 26], fill=col)
    pd.rectangle([44, 356, 724, 468], fill=(10, 22, 32), outline=(48, 198, 220), width=2)
    pd.text((62, 368), "SO-101 6-DOF SERVO BUS · SYSTEM-0 SAFE HOLD · 30.0 Hz", font=_load_font(20, bold=True), fill=(104, 238, 248))
    pts = []
    for xi in range(64, 706, 8):
        t = (xi - 64) / 642.0
        yv = int(432 + 18 * math.sin(t * 22.0) * math.cos(t * 5.0))
        pts.append((xi, yv))
    pd.line(pts, fill=(68, 236, 178), width=3)
    pimg.save(OUT_DIR / "workshop_plc_screen.jpg", format="JPEG", quality=92)


def main() -> int:
    build_aaa_wet_asphalt_maps()
    build_aaa_workshop_floor_maps()
    build_aaa_metal_cladding_and_armor_maps()
    build_aaa_conveyor_belt_maps()
    build_aaa_signage_and_decals()
    print(f"[v3-aaa-tex] Synthesized all photo-scanned CC0 PBR maps & signage in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
