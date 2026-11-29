#!/usr/bin/env python3
"""Reproducible Blender 5.2.1 build script for `alice-wasteland-v1.vrm` (Alice Style 2 · Wasteland Workwear).

Preserves 100% of Alice Style 2's identity from `Alice-Snack-Bar` (read-only helper import,
NEVER modifying `Alice-Snack-Bar/`):
- Genuine native VRoid VRM 1.0 quad base (`VRM1_Constraint_Twist_Sample.vrm`, VRM Public
  License 1.0, pixiv Inc.): preserves Face quad topology, all 58 native facial shape keys,
  148/148 skinned `leftEye`/`rightEye` bones, 30 finger bones, and all 14 twist constraints.
- Non-destructive anime smooth face normals (`mix_factor=0.58`), Style 2 honey-amber irises,
  soft honey-chestnut brows/lashes, coral-rose lips, fresh peach cheek blush, and silky
  honey-caramel high single ponytail + 5-bone ponytail & sidelock SpringBones.
- Swaps ONLY the uniform to a bespoke pure-quad Wasteland Utility Workwear set (`废土工装服`):
  1. Dark charcoal ribbed inner utility henley (`#2E2D30`) with brass snaps
  2. Cropped weathered olive-khaki canvas work jacket (`#6A624B`) with open front,
     stand/turned collar, reinforced shoulder/elbow pads (`#4D483A`), twin bellows chest
     pockets, brass zipper track, and double-rolled 3/4 sleeves with roll-tab straps
  3. Weathered saddle-brown leather cross-body harness + waist utility belt (`#5A3C26`) with
     brass buckle, hip tool pouches, shoulder comms clip, and engraved `ALICE` brass badge
  4. Fitted weathered charcoal-khaki cargo work trousers (`#3A3732`) with articulated knee
     patches & outer thigh bellows cargo pockets (strict L/R weight isolation)
  5. Grounded distressed dark-leather laced industrial combat boots (`minZ = 0.000 m`) with
     lugged rubber outsoles, brass lace eyelets, laces, and ankle buckle straps
- Pure-quad Style 2 hair accessories re-tinted to wasteland leather/antique-brass (`velvet_gold_ponytail_cuff_clean.glb`,
  `star_wing_barrette_clean.glb`, `brass_name_badge_clean.glb`) + dainty brass ear studs.
- Automatic `unlock_vrm_expressions.py` post-pass unlocking all 12 custom decoupled expressions.

Run with:
  BLENDER_VRM_AUTOMATIC_LICENSE_CONFIRMATION=true blender -b \
    --python-exit-code 1 --python scripts/assets/build_alice_wasteland_v1.py
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

REPO_ROOT = Path(__file__).resolve().parents[2]
SNACK_BAR_ROOT = REPO_ROOT.parent / "Alice-Snack-Bar"
SNACK_BAR_ASSETS = SNACK_BAR_ROOT / "scripts" / "assets"
if str(SNACK_BAR_ASSETS) not in sys.path:
    sys.path.insert(0, str(SNACK_BAR_ASSETS))

import build_alice_bartender_v2 as v2  # noqa: E402
import build_alice_style2 as s2  # noqa: E402
from finish_alice_vroid_v5 import (  # noqa: E402
    apply_non_destructive_anime_face_normals,
    make_matcap_image as make_acc_matcap,
    mount_rigid_accessory_glb,
    raycast_surface,
)
from unlock_vrm_expressions import unlock_vrm_file, verify_vrm_file  # noqa: E402

BASE_VRM = Path(
    os.environ.get(
        "ALICE_BASE_VRM",
        str(SNACK_BAR_ROOT / "temp" / "vrm_base" / "VRM1_Constraint_Twist_Sample.vrm"),
    )
)
ACC_DIR = SNACK_BAR_ROOT / "assets" / "alice" / "accessories"
WORK_DIR = REPO_ROOT / "temp" / "alice-wasteland-build"
TEX_DIR = WORK_DIR / "textures"
OUT_BLEND = WORK_DIR / "alice-wasteland-v1.blend"
OUT_VRM = WORK_DIR / "alice-wasteland-v1.vrm"
PUB_VRM = REPO_ROOT / "frontend" / "public" / "models" / "vrm" / "alice-wasteland-v1.vrm"

TEX_DIR.mkdir(parents=True, exist_ok=True)
OUT_BLEND.parent.mkdir(parents=True, exist_ok=True)
PUB_VRM.parent.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Wasteland Workwear Procedural PBR/MToon Texture Generators (Canvas / Rib / Leather)
# ---------------------------------------------------------------------------

def build_weathered_canvas_texture(
    name: str,
    fname: str,
    base_hex: str,
    *,
    weave_freq: int = 165,
    weather_strength: float = 0.09,
    seam_u: tuple[float, ...] = (),
    stitch_v: float | None = None,
    size: int = 1024,
) -> tuple[bpy.types.Image, bpy.types.Image]:
    """Heavy duck-canvas / ripstop workwear fabric with subtle dust patina, edge wear & saddle stitching."""
    h_str = base_hex.lstrip("#")
    base_rgb = np.array([int(h_str[0:2], 16), int(h_str[2:4], 16), int(h_str[4:6], 16)], dtype=np.float32) / 255.0

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size
    v = yy / size

    # Crosshatch heavy duck canvas weave + subtle ripstop grid
    w1 = np.sin(2.0 * math.pi * weave_freq * u) * np.cos(2.0 * math.pi * weave_freq * v)
    w2 = np.sin(2.0 * math.pi * (weave_freq * 0.5) * (u + v))
    rip_u = np.exp(-(((u * 42.0) % 1.0 - 0.5) / 0.06) ** 2)
    rip_v = np.exp(-(((v * 42.0) % 1.0 - 0.5) / 0.06) ** 2)
    ripstop = np.maximum(rip_u, rip_v) * 0.025
    weave = 0.55 * w1 + 0.45 * w2

    # Organic low-frequency wasteland dust/sun-fade weathering (multi-octave trigonometric field)
    patina = (
        0.50 * np.sin(2.0 * math.pi * (2.0 * u + 1.5 * v) + 0.4)
        + 0.30 * np.cos(2.0 * math.pi * (5.0 * u - 3.0 * v) + 1.2)
        + 0.20 * np.sin(2.0 * math.pi * (9.0 * u + 7.0 * v) + 2.3)
    )
    # Slightly dustier along bottom hem (v near 0)
    hem_dust = np.exp(-((v / 0.14) ** 2)) * 0.075
    dust_rgb = np.array([0.52, 0.46, 0.36], dtype=np.float32)

    shade_mod = 1.0 + 0.028 * weave + ripstop + weather_strength * patina
    rgb = np.clip(base_rgb[None, None, :] * shade_mod[:, :, None], 0.0, 0.85)
    rgb = rgb * (1.0 - hem_dust[:, :, None]) + dust_rgb[None, None, :] * hem_dust[:, :, None]

    # Subtle tan saddle-stitch seam lines
    stitch_col = np.array([0.62, 0.54, 0.38], dtype=np.float32)
    for su in seam_u:
        d = np.abs(u - su)
        seam_groove = np.exp(-((d / 0.0032) ** 2))
        rgb = rgb * (1.0 - 0.22 * seam_groove[:, :, None])
        dash = (np.sin(2.0 * math.pi * 120.0 * v) > 0.15).astype(np.float32)
        st_l = np.exp(-(((np.abs(u - (su - 0.0055))) / 0.0014) ** 2)) * dash
        st_r = np.exp(-(((np.abs(u - (su + 0.0055))) / 0.0014) ** 2)) * dash
        st = np.clip(st_l + st_r, 0.0, 1.0) * 0.55
        rgb = rgb * (1.0 - st[:, :, None]) + stitch_col[None, None, :] * st[:, :, None]

    if stitch_v is not None:
        dash_u = (np.sin(2.0 * math.pi * 120.0 * u) > 0.15).astype(np.float32)
        stv = np.exp(-(((np.abs(v - stitch_v)) / 0.0018) ** 2)) * dash_u * 0.52
        rgb = rgb * (1.0 - stv[:, :, None]) + stitch_col[None, None, :] * stv[:, :, None]

    rgb = np.clip(rgb, 0.0, 0.86)
    col_arr = np.concatenate([rgb, np.ones((size, size, 1), dtype=np.float32)], axis=2)
    col_img = v2.np_to_packed_image(col_arr, name, TEX_DIR / fname)

    # Normal map from weave + ripstop
    h_field = 0.025 * weave + 0.015 * ripstop
    gy, gx = np.gradient(h_field)
    nx = -gx * 16.0
    ny = -gy * 16.0
    nz = np.ones_like(nx)
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nml = np.stack(
        [0.5 + 0.5 * nx * inv_l, 0.5 + 0.5 * ny * inv_l, 0.5 + 0.5 * nz * inv_l, np.ones_like(nx)],
        axis=2,
    )
    nml_img = v2.np_to_packed_image(nml, name + "_Nml", TEX_DIR / fname.replace(".png", "_nml.png"), colorspace="Non-Color")
    return col_img, nml_img


def build_weathered_leather_texture(
    name: str,
    fname: str,
    base_hex: str,
    size: int = 512,
) -> tuple[bpy.types.Image, bpy.types.Image]:
    """Distressed saddle-brown / dark-espresso full-grain leather with subtle crease & burnished edges."""
    h_str = base_hex.lstrip("#")
    base_rgb = np.array([int(h_str[0:2], 16), int(h_str[2:4], 16), int(h_str[4:6], 16)], dtype=np.float32) / 255.0

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size
    v = yy / size

    grain = (
        0.45 * np.sin(2.0 * math.pi * 48.0 * u + 1.2 * np.cos(2.0 * math.pi * 42.0 * v))
        + 0.35 * np.cos(2.0 * math.pi * 76.0 * v + 0.9 * np.sin(2.0 * math.pi * 64.0 * u))
        + 0.20 * np.sin(2.0 * math.pi * 11.0 * (u - 0.6 * v))
    )
    scuff = 0.07 * np.sin(2.0 * math.pi * 3.0 * u + 0.7) * np.cos(2.0 * math.pi * 4.0 * v + 1.1)
    edge_burnish = 0.14 * (np.exp(-((u / 0.08) ** 2)) + np.exp(-(((1.0 - u) / 0.08) ** 2)))

    rgb = base_rgb[None, None, :] * (1.0 + 0.045 * grain[:, :, None] + scuff[:, :, None] - edge_burnish[:, :, None])
    rgb = np.clip(rgb, 0.0, 0.80)

    col_arr = np.concatenate([rgb, np.ones((size, size, 1), dtype=np.float32)], axis=2)
    col_img = v2.np_to_packed_image(col_arr, name, TEX_DIR / fname)

    gy, gx = np.gradient(0.022 * grain)
    nx, ny, nz = -gx * 14.0, -gy * 14.0, np.ones_like(gx)
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nml = np.stack(
        [0.5 + 0.5 * nx * inv_l, 0.5 + 0.5 * ny * inv_l, 0.5 + 0.5 * nz * inv_l, np.ones_like(nx)],
        axis=2,
    )
    nml_img = v2.np_to_packed_image(nml, name + "_Nml", TEX_DIR / fname.replace(".png", "_nml.png"), colorspace="Non-Color")
    return col_img, nml_img


def build_natural_body_skin_texture(orig_img: bpy.types.Image) -> bpy.types.Image:
    """Warm peach-ivory body skin matching Style 2 face (NO tights — she wears full cargo trousers!)."""
    arr = v2.image_to_np(orig_img)
    h, w, _ = arr.shape
    rgb = arr[:, :, :3].copy()

    lum = rgb[:, :, 0] * 0.299 + rgb[:, :, 1] * 0.587 + rgb[:, :, 2] * 0.114
    skin_ref = np.median(rgb[lum > 0.75], axis=0) if np.any(lum > 0.75) else np.array([0.97, 0.89, 0.85], dtype=np.float32)
    dark_mask = v2.smoothstep(0.38, 0.16, lum)
    rgb = rgb * (1.0 - dark_mask[:, :, None]) + skin_ref[None, None, :] * dark_mask[:, :, None]
    rgb = v2.grade_skin_rgb(rgb)
    # Match Style 2 face lift
    rgb[:, :, 0] = np.clip(rgb[:, :, 0] * 1.018 + 0.004, 0.0, 0.945)
    rgb[:, :, 1] = np.clip(rgb[:, :, 1] * 1.015 + 0.004, 0.0, 0.875)
    rgb[:, :, 2] = np.clip(rgb[:, :, 2] * 1.012 + 0.003, 0.0, 0.810)

    vv_g, uu_g = np.mgrid[0:h, 0:w].astype(np.float32)
    uu_g /= (w - 1.0)
    vv_g /= (h - 1.0)
    neck_box = (
        v2.smoothstep(0.40, 0.44, uu_g) * (1.0 - v2.smoothstep(0.56, 0.60, uu_g))
        * v2.smoothstep(0.72, 0.78, vv_g) * (1.0 - v2.smoothstep(0.88, 0.93, vv_g))
    )
    ref_slice = rgb[int(0.865 * h) : int(0.895 * h), int(0.47 * w) : int(0.53 * w), :]
    clav_ref = np.median(ref_slice.reshape(-1, 3), axis=0)
    rgb = rgb * (1.0 - 0.85 * neck_box[:, :, None]) + clav_ref[None, None, :] * (0.85 * neck_box[:, :, None])

    out = np.concatenate([np.clip(rgb, 0.0, 0.945), arr[:, :, 3:4]], axis=2)
    return v2.np_to_packed_image(out, "AliceWL_Body_Skin_2k", TEX_DIR / "alicewl_body_skin_2k.png")


# ---------------------------------------------------------------------------
# Pure-Quad Wasteland Workwear Garment Builders
# ---------------------------------------------------------------------------

def _henley_scoop_half_angle(z: float) -> float:
    """Clean utility henley scoop neckline exposing seamless collarbone above z=1.236."""
    if z <= 1.236:
        return 0.0
    t = (z - 1.236) / (1.304 - 1.236)
    return 0.46 * (t ** 0.72)


def build_wasteland_henley(
    henley_mat: bpy.types.Material,
    brass_mat: bpy.types.Material,
) -> bpy.types.Object:
    """Dark charcoal ribbed utility henley inner top with 3 antique-brass snap buttons."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    n_z = 28
    n_t = 44
    z_min, z_max = 0.925, 1.304
    grid = []
    for iz in range(n_z):
        vz = iz / (n_z - 1)
        z = z_min + vz * (z_max - z_min)
        th_v = _henley_scoop_half_angle(z)
        row = []
        for it in range(n_t + 1):
            ut = it / n_t
            th_full = th_v + ut * (2.0 * math.pi - 2.0 * th_v)
            th = math.atan2(math.sin(th_full), math.cos(th_full))
            p = v2.eval_torso_point(z, th, offset=0.0036)
            if vz > 0.86:
                sh_t = (vz - 0.86) / 0.14
                side_w = math.sin(th) ** 2
                p.z = min(1.300, p.z - 0.011 * side_w * sh_t)
            row.append((bm.verts.new(p), ut, vz))
        grid.append(row)

    for iz in range(n_z - 1):
        for it in range(n_t):
            v00, u00, w00 = grid[iz][it]
            v01, u01, w01 = grid[iz][it + 1]
            v11, u11, w11 = grid[iz + 1][it + 1]
            v10, u10, w10 = grid[iz + 1][it]
            f = bm.faces.new((v00, v01, v11, v10))
            for lp, uv in zip(f.loops, ((u00, w00), (u01, w01), (u11, w11), (u10, w10))):
                lp[uv_layer].uv = uv

    weld_v = []
    for iz in range(n_z):
        z = z_min + (iz / (n_z - 1)) * (z_max - z_min)
        if z <= 1.237:
            weld_v.append(grid[iz][0][0])
            weld_v.append(grid[iz][n_t][0])
    bmesh.ops.remove_doubles(bm, verts=weld_v, dist=0.003)

    # Ribbed neckline trim band
    rib_rows = []
    for k, off_r in enumerate((0.0046, 0.0056)):
        r = []
        for it in range(n_t + 1):
            ut = it / n_t
            z_base = 1.236 + 0.062 * (1.0 - math.exp(-((abs(ut - 0.5) * 2.0) ** 1.4)))
            th_full = 0.0 + ut * 2.0 * math.pi
            th = math.atan2(math.sin(th_full), math.cos(th_full))
            # Follow scoop curve in front, back collar in rear
            frontness = max(0.0, math.cos(th))
            z_edge = (1.236 + 0.066 * (1.0 - frontness ** 1.35)) - k * 0.007
            p = v2.eval_torso_point(z_edge, th, offset=off_r)
            r.append((bm.verts.new(p), ut, k))
        rib_rows.append(r)
    for it in range(n_t):
        v00, u00, w00 = rib_rows[0][it]
        v01, u01, w01 = rib_rows[0][it + 1]
        v11, u11, w11 = rib_rows[1][it + 1]
        v10, u10, w10 = rib_rows[1][it]
        f = bm.faces.new((v00, v01, v11, v10))
        for lp, uv in zip(f.loops, ((u00, 0.1), (u01, 0.1), (u11, 0.2), (u10, 0.2))):
            lp[uv_layer].uv = uv

    # Front henley placket strip (z=1.145..1.240)
    plack_rows = []
    for iz in range(7):
        vz = iz / 6.0
        z = 1.145 + vz * (1.240 - 1.145)
        row = []
        for ix, x_off in enumerate((-0.011, 0.0, 0.011)):
            p = v2.eval_torso_point(z, x_off / 0.12, offset=0.0054)
            row.append((bm.verts.new(p), ix / 2.0, vz))
        plack_rows.append(row)
    for iz in range(6):
        for ix in range(2):
            v00, u00, w00 = plack_rows[iz][ix]
            v01, u01, w01 = plack_rows[iz][ix + 1]
            v11, u11, w11 = plack_rows[iz + 1][ix + 1]
            v10, u10, w10 = plack_rows[iz + 1][ix]
            f = bm.faces.new((v00, v01, v11, v10))
            for lp, uv in zip(f.loops, ((u00 * 0.1, w00), (u01 * 0.1, w01), (u11 * 0.1, w11), (u10 * 0.1, w10))):
                lp[uv_layer].uv = uv

    # Short inner cap sleeves tucked safely INSIDE jacket armhole
    cap_prof = [(0.098, 0.042, 0.034, -0.014), (0.145, 0.045, 0.040, -0.008), (0.210, 0.041, 0.038, -0.004)]
    n_seg = 18
    for side in (1.0, -1.0):
        s_rings = []
        for idx, (xa, ry, rz, zd) in enumerate(cap_prof):
            row = []
            for k in range(n_seg):
                phi = (k / n_seg) * 2.0 * math.pi
                row.append(bm.verts.new(Vector((side * xa, 0.0255 + math.cos(phi) * ry, 1.2742 + zd + math.sin(phi) * rz))))
            s_rings.append((row, idx / 2.0))
        for idx in range(len(s_rings) - 1):
            r0, v0 = s_rings[idx]
            r1, v1 = s_rings[idx + 1]
            for k in range(n_seg):
                k2 = (k + 1) % n_seg
                vs = (r0[k], r0[k2], r1[k2], r1[k]) if side > 0 else (r0[k2], r0[k], r1[k], r1[k2])
                f = bm.faces.new(vs)
                for lp in f.loops:
                    lp[uv_layer].uv = (0.5, 0.5)

    henley_obj = v2.create_mesh_object("Alice_Wasteland_Henley", bm, henley_mat)
    v2.recalc_normals_outward(henley_obj)

    # 3 antique-brass henley snap buttons down center placket
    bm_b = bmesh.new()
    uv_b = bm_b.loops.layers.uv.new("UVMap")
    for bz in (1.224, 1.192, 1.160):
        pc = v2.eval_torso_point(bz, 0.0, offset=0.0068)
        m_loc = Matrix.Translation(pc) @ Matrix.Rotation(math.radians(90.0), 4, "X")
        bmesh.ops.create_cone(
            bm_b, cap_ends=True, cap_tris=False, segments=12,
            radius1=0.0040, radius2=0.0036, depth=0.0020, matrix=m_loc,
        )
    for f in bm_b.faces:
        for lp in f.loops:
            lp[uv_b].uv = (0.5, 0.5)
    btn_obj = v2.create_mesh_object("Alice_HenleySnaps", bm_b, brass_mat)

    v2.set_active_and_select(henley_obj)
    btn_obj.select_set(True)
    bpy.ops.object.join()
    v2.recalc_normals_outward(henley_obj)
    return henley_obj


def _jacket_front_open_half_angle(z: float) -> float:
    """Crisp open-front cropped utility work jacket opening (shows dark henley & brass snaps cleanly!)."""
    if z <= 1.00:
        return 0.22
    if z <= 1.24:
        t = (z - 1.00) / 0.24
        return 0.22 + 0.08 * t
    t = (z - 1.24) / (1.32 - 1.24)
    return 0.30 + 0.14 * t


def build_wasteland_work_jacket(
    canvas_mat: bpy.types.Material,
    pad_mat: bpy.types.Material,
    brass_mat: bpy.types.Material,
) -> bpy.types.Object:
    """Cropped weathered olive-khaki wasteland workwear jacket with stand collar, reinforced shoulder/elbow pads,
    twin bellows chest pockets, brass zipper track, and double-rolled 3/4 sleeves with roll-tabs."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # 1. Open-Front Cropped Utility Jacket Bodice (z=0.962..1.318)
    n_z = 30
    n_t = 54
    z_bot_base = 0.962
    z_top_base = 1.318
    grid = []
    for iz in range(n_z):
        vz = iz / (n_z - 1)
        z_est = z_bot_base + vz * (z_top_base - z_bot_base)
        th_open = _jacket_front_open_half_angle(z_est)
        row = []
        for it in range(n_t + 1):
            ut = it / n_t
            th_full = th_open + ut * (2.0 * math.pi - 2.0 * th_open)
            th = math.atan2(math.sin(th_full), math.cos(th_full))
            # Slightly longer structured back hem (cropped bomber/work-jacket profile)
            backness = max(0.0, -math.cos(th))
            zb = z_bot_base - 0.014 * backness
            # Smooth contoured armhole arch & shoulder coverage
            d_arm = abs(abs(th) - math.pi * 0.5)
            zt = z_top_base - (0.040 * (math.cos((d_arm / 0.42) * math.pi * 0.5) ** 1.3) if d_arm < 0.42 else 0.0)
            z = zb + vz * (zt - zb)
            # Subtle boxy workwear ease at waist & gentle fold modulation
            waist_ease = 0.0055 * (1.0 - vz) ** 1.2
            fold = 0.0012 * math.sin(th * 8.0 + vz * 4.5) * math.sin(vz * math.pi)
            p = v2.eval_torso_point(z, th, offset=0.0094 + waist_ease + fold)
            row.append((bm.verts.new(p), ut, vz))
        grid.append(row)

    for iz in range(n_z - 1):
        for it in range(n_t):
            v00, u00, w00 = grid[iz][it]
            v01, u01, w01 = grid[iz][it + 1]
            v11, u11, w11 = grid[iz + 1][it + 1]
            v10, u10, w10 = grid[iz + 1][it]
            f = bm.faces.new((v00, v01, v11, v10))
            for lp, uv in zip(f.loops, ((u00, w00), (u01, w01), (u11, w11), (u10, w10))):
                lp[uv_layer].uv = uv

    # Close top shoulder bridge cleanly across trapezius
    top_row = grid[-1]
    for side_idx in range(1, 10):
        l_f0, l_f1 = top_row[side_idx][0], top_row[side_idx + 1][0]
        l_b0, l_b1 = top_row[n_t // 2 - side_idx][0], top_row[n_t // 2 - side_idx - 1][0]
        if l_f0 != l_b0 and l_f1 != l_b1:
            try:
                f = bm.faces.new((l_f0, l_f1, l_b1, l_b0))
                for lp in f.loops:
                    lp[uv_layer].uv = (0.5, 0.95)
            except ValueError:
                pass
        r_f0, r_f1 = top_row[n_t - side_idx][0], top_row[n_t - side_idx - 1][0]
        r_b0, r_b1 = top_row[n_t // 2 + side_idx][0], top_row[n_t // 2 + side_idx + 1][0]
        if r_f0 != r_b0 and r_f1 != r_b1:
            try:
                f = bm.faces.new((r_f1, r_f0, r_b0, r_b1))
                for lp in f.loops:
                    lp[uv_layer].uv = (0.5, 0.95)
            except ValueError:
                pass

    # 2. Rugged Wasteland Stand-and-Turn Workwear Collar (z=1.300..1.352, opens cleanly at front throat)
    neck_cy = 0.022
    n_c = 38
    th_start = 0.44
    th_end = 2.0 * math.pi - 0.44
    collar_rings = []
    for k in range(5):
        ring = []
        for ic in range(n_c):
            u = ic / (n_c - 1)
            th = th_start + u * (th_end - th_start)
            frontness = max(0.0, math.cos(th))
            side_sgn = 1.0 if math.sin(th) >= 0.0 else -1.0
            tip_flare = max(0.0, 1.0 - min(u, 1.0 - u) / 0.25) ** 1.15
            rx_s = 0.049 + 0.008 * frontness
            ry_s = 0.050 + 0.007 * frontness
            if k == 0:
                rx, ry, z = rx_s, ry_s, 1.304 - 0.004 * frontness
                x, y = math.sin(th) * rx, neck_cy - math.cos(th) * ry
            elif k == 1:
                rx, ry, z = rx_s + 0.004, ry_s + 0.004, 1.348 - 0.005 * frontness
                x, y = math.sin(th) * rx, neck_cy - math.cos(th) * ry
            elif k == 2:
                rx, ry, z = rx_s + 0.012, ry_s + 0.011, 1.352 - 0.006 * frontness
                x, y = math.sin(th) * rx, neck_cy - math.cos(th) * ry
            elif k == 3:
                rx, ry = rx_s + 0.024 + 0.008 * tip_flare, ry_s + 0.021 + 0.007 * tip_flare
                z = 1.342 - 0.012 * frontness - 0.008 * tip_flare
                x = math.sin(th) * rx + side_sgn * 0.006 * tip_flare
                y = neck_cy - math.cos(th) * ry - 0.014 * frontness
            else:
                rx, ry = rx_s + 0.032 + 0.011 * tip_flare, ry_s + 0.026 + 0.010 * tip_flare
                z = 1.330 - 0.018 * frontness - 0.016 * tip_flare
                x = math.sin(th) * rx + side_sgn * 0.010 * tip_flare
                y = neck_cy - math.cos(th) * ry - 0.022 * frontness
            ring.append((bm.verts.new(Vector((x, y, z))), u, k / 4.0))
        collar_rings.append(ring)
    for k in range(4):
        for ic in range(n_c - 1):
            v00, u00, w00 = collar_rings[k][ic]
            v01, u01, w01 = collar_rings[k][ic + 1]
            v11, u11, w11 = collar_rings[k + 1][ic + 1]
            v10, u10, w10 = collar_rings[k + 1][ic]
            f = bm.faces.new((v00, v01, v11, v10))
            for lp, uv in zip(f.loops, ((u00, w00), (u01, w01), (u11, w11), (u10, w10))):
                lp[uv_layer].uv = uv

    # 3. Tailored Workwear 3/4 Sleeves + Dense Elbow Loops + Double-Rolled Canvas Cuffs
    sleeve_profile = [
        (0.098, 0.050, 0.044, -0.012),
        (0.128, 0.055, 0.050, -0.007),
        (0.162, 0.057, 0.052, -0.005),
        (0.202, 0.054, 0.050, -0.004),
        (0.244, 0.052, 0.048, -0.003),
        (0.282, 0.050, 0.047, -0.002),
        (0.300, 0.050, 0.047, -0.002),  # elbow loop 1
        (0.316, 0.051, 0.048, -0.002),  # elbow loop 2
        (0.330, 0.051, 0.048, -0.002),  # elbow axis
        (0.346, 0.051, 0.048, -0.002),  # elbow loop 3
        (0.364, 0.051, 0.048, -0.002),  # elbow loop 4
        (0.386, 0.053, 0.050, -0.002),  # sleeve gather above cuff
        (0.398, 0.043, 0.042, -0.001),  # cuff crease
        (0.399, 0.049, 0.048, -0.001),  # roll tier 1
        (0.415, 0.052, 0.050, -0.001),
        (0.420, 0.046, 0.045, -0.001),  # mid-roll groove
        (0.423, 0.051, 0.049, -0.001),  # roll tier 2
        (0.436, 0.049, 0.048, -0.001),
        (0.434, 0.039, 0.038, -0.001),  # inner lip
        (0.408, 0.034, 0.033, -0.001),  # closed recess
    ]
    n_arm_seg = 24
    for side in (1.0, -1.0):
        s_rings = []
        for idx, (xa, ry, rz, z_drop) in enumerate(sleeve_profile):
            vp = idx / (len(sleeve_profile) - 1)
            row = []
            for k in range(n_arm_seg):
                phi = (k / n_arm_seg) * 2.0 * math.pi
                fold = 0.0024 * math.sin(phi * 5.0 + idx * 0.7) if (3 <= idx <= 11) else 0.0
                y = 0.0255 + math.cos(phi) * (ry + fold)
                z = 1.2742 + z_drop + math.sin(phi) * (rz + fold)
                if idx <= 12 and math.sin(phi) < 0.0:
                    z += 0.0055 * math.sin(phi) * math.sin(vp * math.pi)
                row.append(bm.verts.new(Vector((side * xa, y, z))))
            s_rings.append((row, vp))
        for idx in range(len(s_rings) - 1):
            r0, v0 = s_rings[idx]
            r1, v1 = s_rings[idx + 1]
            for k in range(n_arm_seg):
                k2 = (k + 1) % n_arm_seg
                vs = (r0[k], r0[k2], r1[k2], r1[k]) if side > 0 else (r0[k2], r0[k], r1[k], r1[k2])
                f = bm.faces.new(vs)
                u0, u1 = k / n_arm_seg, (k + 1) / n_arm_seg
                for lp, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    lp[uv_layer].uv = uv

    jacket_obj = v2.create_mesh_object("Alice_Wasteland_Jacket", bm, canvas_mat)
    v2.add_and_apply_solidify(jacket_obj, thickness=0.0026, offset=1.0, use_rim=True)
    v2.recalc_normals_outward(jacket_obj)

    # 4. Darker Reinforced Utility Details (Mat 1: shoulder epaulettes, elbow patches, twin bellows chest pockets, roll-tabs)
    bm_pad = bmesh.new()
    uv_pad = bm_pad.loops.layers.uv.new("UVMap")

    def add_torso_patch(z0: float, z1: float, th0: float, th1: float, offset: float, thick: float, nz: int = 8, nt: int = 8):
        front_g = []
        back_g = []
        for iz in range(nz):
            vz = iz / (nz - 1)
            z = z0 + vz * (z1 - z0)
            rf, rb = [], []
            for it in range(nt):
                ut = it / (nt - 1)
                th = th0 + ut * (th1 - th0)
                rf.append((bm_pad.verts.new(v2.eval_torso_point(z, th, offset=offset + thick)), ut, vz))
                rb.append((bm_pad.verts.new(v2.eval_torso_point(z, th, offset=offset)), ut, vz))
            front_g.append(rf)
            back_g.append(rb)
        for iz in range(nz - 1):
            for it in range(nt - 1):
                for g_ref, rev in ((front_g, False), (back_g, True)):
                    v00, u00, w00 = g_ref[iz][it]
                    v01, u01, w01 = g_ref[iz][it + 1]
                    v11, u11, w11 = g_ref[iz + 1][it + 1]
                    v10, u10, w10 = g_ref[iz + 1][it]
                    vs = (v00, v10, v11, v01) if rev else (v00, v01, v11, v10)
                    f = bm_pad.faces.new(vs)
                    for lp, uv in zip(f.loops, ((u00, w00), (u01, w01), (u11, w11), (u10, w10))):
                        lp[uv_pad].uv = uv
        # Stitch 4 side rims
        for it in range(nt - 1):
            bm_pad.faces.new((back_g[0][it][0], back_g[0][it + 1][0], front_g[0][it + 1][0], front_g[0][it][0]))
            bm_pad.faces.new((front_g[-1][it][0], front_g[-1][it + 1][0], back_g[-1][it + 1][0], back_g[-1][it][0]))
        for iz in range(nz - 1):
            bm_pad.faces.new((back_g[iz][0][0], front_g[iz][0][0], front_g[iz + 1][0][0], back_g[iz + 1][0][0]))
            bm_pad.faces.new((front_g[iz][-1][0], back_g[iz][-1][0], back_g[iz + 1][-1][0], front_g[iz + 1][-1][0]))

    # Twin bellows chest pockets + angled top flaps (left & right chest!)
    for side in (1.0, -1.0):
        t_a, t_b = (0.34, 0.72) if side > 0 else (-0.72, -0.34)
        add_torso_patch(1.115, 1.192, t_a, t_b, offset=0.0128, thick=0.0046, nz=6, nt=6)
        # Flap overlapping pocket top
        add_torso_patch(1.178, 1.208, t_a - 0.015, t_b + 0.015, offset=0.0168, thick=0.0026, nz=4, nt=6)
        # Waist hem utility welt pockets
        add_torso_patch(0.992, 1.058, t_a + 0.06 * side, t_b + 0.06 * side, offset=0.0145, thick=0.0038, nz=5, nt=5)

    # Reinforced canvas shoulder pads (draping over deltoid cap |x|=0.11..0.21) + elbow pads (|x|=0.29..0.37)
    for side in (1.0, -1.0):
        # Shoulder pad cap (clean +5.5mm outward offset over jacket sleeve to eliminate z-fighting)
        sh_xs = [0.106, 0.136, 0.170, 0.202]
        sh_rings = []
        for ix, xa in enumerate(sh_xs):
            row = []
            for k in range(11):
                phi = math.radians(15.0 + k * 15.0)  # clean upper-outer shoulder arc
                r_pad = 0.0622 + 0.0025 * math.sin(ix / 3.0 * math.pi)
                y = 0.0255 + math.cos(phi) * r_pad
                z = 1.2742 - 0.004 + math.sin(phi) * (r_pad - 0.002)
                row.append((bm_pad.verts.new(Vector((side * xa, y, z))), k / 10.0, ix / 3.0))
            sh_rings.append(row)
        for ix in range(len(sh_rings) - 1):
            for k in range(10):
                v00, u00, w00 = sh_rings[ix][k]
                v01, u01, w01 = sh_rings[ix][k + 1]
                v11, u11, w11 = sh_rings[ix + 1][k + 1]
                v10, u10, w10 = sh_rings[ix + 1][k]
                vs = (v00, v01, v11, v10) if side > 0 else (v01, v00, v10, v11)
                f = bm_pad.faces.new(vs)
                for lp, uv in zip(f.loops, ((u00, w00), (u01, w01), (u11, w11), (u10, w10))):
                    lp[uv_pad].uv = uv

        # Sleeve roll-up tab strap across rolled cuff (|x|=0.355..0.425, outer-top arm)
        tab_xs = [0.352, 0.378, 0.404, 0.426]
        tab_rows = []
        for ix, xa in enumerate(tab_xs):
            row = []
            for kp, phi_d in enumerate((76.0, 90.0, 104.0)):
                phi = math.radians(phi_d)
                r_t = 0.0542
                y = 0.0255 + math.cos(phi) * r_t
                z = 1.2742 - 0.001 + math.sin(phi) * r_t
                row.append((bm_pad.verts.new(Vector((side * xa, y, z))), kp / 2.0, ix / 3.0))
            tab_rows.append(row)
        for ix in range(len(tab_rows) - 1):
            for kp in range(2):
                v00, u00, w00 = tab_rows[ix][kp]
                v01, u01, w01 = tab_rows[ix][kp + 1]
                v11, u11, w11 = tab_rows[ix + 1][kp + 1]
                v10, u10, w10 = tab_rows[ix + 1][kp]
                vs = (v00, v01, v11, v10) if side > 0 else (v01, v00, v10, v11)
                f = bm_pad.faces.new(vs)
                for lp, uv in zip(f.loops, ((u00, w00), (u01, w01), (u11, w11), (u10, w10))):
                    lp[uv_pad].uv = uv

    for f in bm_pad.faces:
        for lp in f.loops:
            if lp[uv_pad].uv.length < 1e-6:
                lp[uv_pad].uv = (0.5, 0.5)
    pad_obj = v2.create_mesh_object("Alice_Wasteland_JacketPads", bm_pad, pad_mat)
    v2.add_and_apply_solidify(pad_obj, thickness=0.0022, offset=1.0, use_rim=True)
    v2.recalc_normals_outward(pad_obj)

    # 5. Antique-Brass Hardware (pocket snap buttons, shoulder rivets, sleeve tab snaps, front zipper track)
    bm_hw = bmesh.new()
    uv_hw = bm_hw.loops.layers.uv.new("UVMap")

    def add_rivet(pos: Vector, rot_mat: Matrix, r: float = 0.0044, h: float = 0.0022):
        bmesh.ops.create_cone(
            bm_hw, cap_ends=True, cap_tris=False, segments=10,
            radius1=r, radius2=r * 0.88, depth=h, matrix=Matrix.Translation(pos) @ rot_mat,
        )

    rx90 = Matrix.Rotation(math.radians(90.0), 4, "X")
    for side in (1.0, -1.0):
        # Chest pocket snap button
        add_rivet(v2.eval_torso_point(1.186, side * 0.53, offset=0.0205), rx90, r=0.0048)
        # Shoulder epaulette brass snap
        add_rivet(Vector((side * 0.140, 0.024, 1.326)), Matrix.Identity(4), r=0.0045)
        # Sleeve roll-tab brass button
        add_rivet(Vector((side * 0.366, 0.026, 1.329)), Matrix.Identity(4), r=0.0045)
        # Front heavy-duty brass zipper teeth track along open jacket edges
        for iz in range(16):
            z_zip = 0.974 + (iz / 15.0) * (1.258 - 0.974)
            th_z = side * (_jacket_front_open_half_angle(z_zip) + 0.014)
            pz = v2.eval_torso_point(z_zip, th_z, offset=0.0132 + 0.003 * max(0.0, 1.0 - (z_zip - 0.97) / 0.25))
            bmesh.ops.create_cube(bm_hw, size=1.0, matrix=Matrix.Translation(pz) @ Matrix.Diagonal((0.0048, 0.0035, 0.0072, 1.0)))

    for f in bm_hw.faces:
        for lp in f.loops:
            lp[uv_hw].uv = (0.5, 0.5)
    hw_obj = v2.create_mesh_object("Alice_Wasteland_JacketHardware", bm_hw, brass_mat)

    v2.set_active_and_select(jacket_obj)
    pad_obj.select_set(True)
    hw_obj.select_set(True)
    bpy.ops.object.join()
    v2.recalc_normals_outward(jacket_obj)
    return jacket_obj


def build_wasteland_leather_harness(
    leather_mat: bpy.types.Material,
    brass_mat: bpy.types.Material,
    accent_mat: bpy.types.Material,
    jacket_obj: bpy.types.Object,
    henley_obj: bpy.types.Object,
) -> bpy.types.Object:
    """Weathered saddle-brown leather waist utility belt, asymmetric cross-body tool harness strap,
    brass roller buckle, twin hip tool pouches, and right-chest tactical comms clip."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # 1. Heavy Waist Utility Belt (z = 0.922 .. 0.968) sitting cleanly over top of cargo trousers
    n_b = 52
    belt_rows = []
    for kz, zb in enumerate((0.922, 0.945, 0.968)):
        row = []
        for it in range(n_b):
            u = it / n_b
            th = -math.pi + u * 2.0 * math.pi
            p = v2.eval_torso_point(zb, th, offset=0.0165)
            row.append((bm.verts.new(p), u, kz / 2.0))
        belt_rows.append(row)
    for kz in range(2):
        for it in range(n_b):
            it2 = (it + 1) % n_b
            v00, u00, w00 = belt_rows[kz][it]
            v01, u01, w01 = belt_rows[kz][it2]
            v11, u11, w11 = belt_rows[kz + 1][it2]
            v10, u10, w10 = belt_rows[kz + 1][it]
            f = bm.faces.new((v00, v01, v11, v10))
            for lp, uv in zip(f.loops, ((u00, w00), (u01, w01), (u11, w11), (u10, w10))):
                lp[uv_layer].uv = uv

    # 2. Asymmetric Cross-Body Leather Harness Strap (from right shoulder x=-0.088 across chest to left hip x=+0.118)
    dg = bpy.context.evaluated_depsgraph_get()
    bvh_j = BVHTree.FromObject(jacket_obj, dg)
    bvh_h = BVHTree.FromObject(henley_obj, dg)

    def surf_front_or_back(x: float, z: float, is_front: bool, extra: float) -> Vector:
        y_start = -0.38 if is_front else +0.38
        ray_dir = Vector((0.0, 1.0, 0.0)) if is_front else Vector((0.0, -1.0, 0.0))
        best_hit = None
        best_n = None
        best_d = 999.0
        for bvh in (bvh_j, bvh_h):
            hit, nrm, _, dist = bvh.ray_cast(Vector((x, y_start, z)), ray_dir)
            if hit is not None and dist < best_d:
                best_d = dist
                best_hit = hit
                best_n = nrm
        if best_hit is not None and best_n is not None:
            if (is_front and best_n.y > 0) or (not is_front and best_n.y < 0):
                best_n = -best_n
            return best_hit + best_n.normalized() * extra
        th = math.atan2(x, 0.11) if is_front else (math.pi - math.atan2(x, 0.11))
        return v2.eval_torso_point(z, th, offset=0.017 + extra)

    def add_strap_ribbon(pts: list[Vector], half_w: float, out_hint: Vector):
        rows = []
        n_p = len(pts)
        for i, cp in enumerate(pts):
            tang = (pts[min(n_p - 1, i + 1)] - pts[max(0, i - 1)]).normalized()
            side_v = tang.cross(out_hint)
            if side_v.length < 1e-4:
                side_v = Vector((1.0, 0.0, 0.0))
            else:
                side_v.normalize()
            rows.append((bm.verts.new(cp - side_v * half_w), bm.verts.new(cp + side_v * half_w), i / max(1, n_p - 1)))
        for i in range(n_p - 1):
            a0, b0, t0 = rows[i]
            a1, b1, t1 = rows[i + 1]
            f = bm.faces.new((a0, b0, b1, a1))
            for lp, uv in zip(f.loops, ((0.0, t0), (1.0, t0), (1.0, t1), (0.0, t1))):
                lp[uv_layer].uv = uv

    # Front diagonal strap (right shoulder -> left waist belt)
    front_pts = []
    for i in range(20):
        t = i / 19.0
        sx = -0.090 + t * (0.118 - (-0.090))
        sz = 1.312 - t * (1.312 - 0.946)
        front_pts.append(surf_front_or_back(sx, sz, is_front=True, extra=0.0042))
    add_strap_ribbon(front_pts, half_w=0.0145, out_hint=Vector((0.0, -1.0, 0.15)).normalized())

    # Back diagonal strap (left hip back -> right shoulder)
    back_pts = []
    for i in range(20):
        t = i / 19.0
        sx = 0.114 + t * (-0.090 - 0.114)
        sz = 0.946 + t * (1.312 - 0.946)
        back_pts.append(surf_front_or_back(sx, sz, is_front=False, extra=0.0042))
    add_strap_ribbon(back_pts, half_w=0.0145, out_hint=Vector((0.0, 1.0, 0.15)).normalized())

    # 3. Twin 3D Leather Hip Utility Tool Pouches hung cleanly off left/right waist belt!
    for side, z_mid, w_p, h_p, d_p in ((1.0, 0.892, 0.068, 0.094, 0.036), (-1.0, 0.896, 0.056, 0.084, 0.032)):
        th_p = side * 1.24
        anchor = v2.eval_torso_point(z_mid, th_p, offset=0.028)
        rot_p = Matrix.Rotation(th_p, 4, "Z")
        sub = bmesh.new()
        bmesh.ops.create_cube(sub, size=1.0)
        bmesh.ops.scale(sub, vec=Vector((w_p, d_p, h_p)), verts=sub.verts)
        bmesh.ops.bevel(sub, geom=list(sub.edges), offset=0.005, segments=2, profile=0.5, affect="EDGES", clamp_overlap=True)
        bmesh.ops.transform(sub, matrix=Matrix.Translation(anchor) @ rot_p, verts=sub.verts)
        vmap = {v: bm.verts.new(v.co) for v in sub.verts}
        for sf in sub.faces:
            nf = bm.faces.new([vmap[v] for v in sf.verts])
            for lp in nf.loops:
                lp[uv_layer].uv = (0.5, 0.5)
        sub.free()

    harness_obj = v2.create_mesh_object("Alice_Wasteland_Harness", bm, leather_mat)
    v2.add_and_apply_solidify(harness_obj, thickness=0.0032, offset=1.0, use_rim=True)
    v2.recalc_normals_outward(harness_obj)

    # 4. Brushed-Brass Belt Buckle, Harness D-Ring, Rivets & Right-Strap Comms Clip
    bm_br = bmesh.new()
    uv_br = bm_br.loops.layers.uv.new("UVMap")
    # Center front rectangular brass belt buckle
    bk_c = v2.eval_torso_point(0.945, 0.0, offset=0.0225)
    for bx, bz, sx, sz in (
        (-0.024, 0.0, 0.007, 0.052),
        (+0.024, 0.0, 0.007, 0.052),
        (0.0, +0.022, 0.054, 0.007),
        (0.0, -0.022, 0.054, 0.007),
        (-0.004, 0.0, 0.004, 0.042),
    ):
        bmesh.ops.create_cube(
            bm_br, size=1.0,
            matrix=Matrix.Translation(bk_c + Vector((bx, -0.001, bz))) @ Matrix.Diagonal((sx, 0.007, sz, 1.0)),
        )
    # Brass strap adjuster buckle on upper right chest harness (t=0.22)
    adj_c = front_pts[4] + Vector((0.0, -0.003, 0.0))
    bmesh.ops.create_cube(
        bm_br, size=1.0,
        matrix=Matrix.Translation(adj_c) @ Matrix.Rotation(math.radians(-30.0), 4, "Y") @ Matrix.Diagonal((0.036, 0.008, 0.022, 1.0)),
    )
    # Brass grommets along waist belt
    for gx_th in (-0.36, -0.26, -0.16, 0.18, 0.30):
        gp = v2.eval_torso_point(0.945, gx_th, offset=0.0205)
        bmesh.ops.create_cone(
            bm_br, cap_ends=True, cap_tris=False, segments=10,
            radius1=0.0038, radius2=0.0038, depth=0.003,
            matrix=Matrix.Translation(gp) @ Matrix.Rotation(math.radians(90.0), 4, "X"),
        )
    for f in bm_br.faces:
        for lp in f.loops:
            lp[uv_br].uv = (0.5, 0.5)
    buckle_obj = v2.create_mesh_object("Alice_Wasteland_HarnessBrass", bm_br, brass_mat)

    # Compact industrial radio/comms transceiver clipped to upper right harness strap (t=0.14)
    bm_cm = bmesh.new()
    uv_cm = bm_cm.loops.layers.uv.new("UVMap")
    cm_c = front_pts[2] + Vector((-0.002, -0.008, 0.004))
    bmesh.ops.create_cube(
        bm_cm, size=1.0,
        matrix=Matrix.Translation(cm_c) @ Matrix.Rotation(math.radians(-22.0), 4, "Y") @ Matrix.Diagonal((0.026, 0.014, 0.044, 1.0)),
    )
    for f in bm_cm.faces:
        for lp in f.loops:
            lp[uv_cm].uv = (0.5, 0.5)
    comms_obj = v2.create_mesh_object("Alice_Wasteland_CommsClip", bm_cm, accent_mat)

    v2.set_active_and_select(harness_obj)
    buckle_obj.select_set(True)
    comms_obj.select_set(True)
    bpy.ops.object.join()
    v2.recalc_normals_outward(harness_obj)
    return harness_obj


def _sample_leg_stations(donor_obj: bpy.types.Object, side: float) -> list[tuple[float, float, float, float, float]]:
    """Measure exact anatomical `(z, cx, cy, rx, ry)` cross-sections directly from Body_00_SKIN leg vertices."""
    zs = np.linspace(0.140, 0.785, 22)
    pts = [
        donor_obj.matrix_world @ v.co
        for v in donor_obj.data.vertices
        if 0.11 <= (donor_obj.matrix_world @ v.co).z <= 0.82 and ((donor_obj.matrix_world @ v.co).x * side) > 0.008
    ]
    stations: list[tuple[float, float, float, float, float]] = []
    for z in zs:
        band = [p for p in pts if abs(p.z - z) <= 0.026]
        if len(band) >= 6:
            xs = [p.x for p in band]
            ys = [p.y for p in band]
            cx = 0.5 * (min(xs) + max(xs))
            cy = 0.5 * (min(ys) + max(ys))
            rx = max(0.036, 0.5 * (max(xs) - min(xs)))
            ry = max(0.038, 0.5 * (max(ys) - min(ys)))
            stations.append((float(z), float(cx), float(cy), float(rx), float(ry)))
        elif stations:
            prev = stations[-1]
            stations.append((float(z), prev[1], prev[2], prev[3], prev[4]))
        else:
            stations.append((float(z), side * 0.080, 0.015, 0.045, 0.048))
    return stations


def build_wasteland_cargo_trousers(
    trouser_mat: bpy.types.Material,
    pad_mat: bpy.types.Material,
    brass_mat: bpy.types.Material,
    donor_obj: bpy.types.Object,
) -> bpy.types.Object:
    """Fitted weathered charcoal-khaki cargo work trousers with knee reinforcement patches & thigh cargo pockets."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # 1. Upper Waist & Hip Yoke (z = 0.780 .. 0.966)
    n_yz = 12
    n_yt = 48
    yoke_grid = []
    for iz in range(n_yz):
        vz = iz / (n_yz - 1)
        z = 0.780 + vz * (0.966 - 0.780)
        row = []
        for it in range(n_yt):
            u = it / n_yt
            th = -math.pi + u * 2.0 * math.pi
            # Smooth fitted hip ease (+8mm)
            p = v2.eval_torso_point(z, th, offset=0.0082)
            row.append((bm.verts.new(p), u, vz * 0.25))
        yoke_grid.append(row)
    for iz in range(n_yz - 1):
        for it in range(n_yt):
            it2 = (it + 1) % n_yt
            v00, u00, w00 = yoke_grid[iz][it]
            v01, u01, w01 = yoke_grid[iz][it2]
            v11, u11, w11 = yoke_grid[iz + 1][it2]
            v10, u10, w10 = yoke_grid[iz + 1][it]
            f = bm.faces.new((v00, v01, v11, v10))
            for lp, uv in zip(f.loops, ((u00, w00), (u01, w01), (u11, w11), (u10, w10))):
                lp[uv_layer].uv = uv

    # Close crotch saddle floor cleanly across z=0.780 so zero gap appears from steep/low angles!
    bot_r = yoke_grid[0]
    c_mid = bm.verts.new(Vector((0.0, 0.005, 0.752)))
    for it in range(n_yt):
        it2 = (it + 1) % n_yt
        f = bm.faces.new((bot_r[it2][0], bot_r[it][0], c_mid))
        for lp in f.loops:
            lp[uv_layer].uv = (0.5, 0.25)

    # 2. Left & Right Tailored Cargo Trouser Legs measured directly from native leg anatomy (z = 0.140 .. 0.790)
    n_lseg = 28
    leg_stations_by_side: dict[float, list[tuple[float, float, float, float, float]]] = {}
    for side in (1.0, -1.0):
        stns = _sample_leg_stations(donor_obj, side)
        leg_stations_by_side[side] = stns
        leg_rings = []
        for iz, (z, cx, cy, rx, ry) in enumerate(stns):
            vz = iz / (len(stns) - 1)
            # Cargo trouser silhouette: slightly relaxed thigh/knee (+11..13mm), tapers cleanly into boot cuff (+6.5mm)
            ease = 0.0065 + 0.0065 * math.sin(min(1.0, vz * 1.15) * math.pi * 0.85)
            if 0.42 <= z <= 0.56:
                ease += 0.0025  # subtle knee articulation room
            row = []
            for k in range(n_lseg):
                ang = (k / n_lseg) * 2.0 * math.pi
                fold = 0.0014 * math.sin(ang * 5.0 + vz * 8.0) * math.sin(vz * math.pi)
                x = cx + math.sin(ang) * (rx + ease + fold)
                # Keep inner seam strictly clear of midline (|x| >= 0.004) so L/R legs NEVER cross-clip!
                if side > 0:
                    x = max(0.004, x)
                else:
                    x = min(-0.004, x)
                y = cy - math.cos(ang) * (ry + ease + fold)
                row.append((bm.verts.new(Vector((x, y, z))), k / n_lseg, vz))
            leg_rings.append(row)
        for iz in range(len(leg_rings) - 1):
            for k in range(n_lseg):
                k2 = (k + 1) % n_lseg
                v00, u00, w00 = leg_rings[iz][k]
                v01, u01, w01 = leg_rings[iz][k2]
                v11, u11, w11 = leg_rings[iz + 1][k2]
                v10, u10, w10 = leg_rings[iz + 1][k]
                f = bm.faces.new((v00, v01, v11, v10))
                for lp, uv in zip(f.loops, ((u00, w00), (u01, w01), (u11, w11), (u10, w10))):
                    lp[uv_layer].uv = uv

    trousers_obj = v2.create_mesh_object("Alice_Wasteland_Trousers", bm, trouser_mat)
    v2.add_and_apply_solidify(trousers_obj, thickness=0.0022, offset=1.0, use_rim=True)
    v2.recalc_normals_outward(trousers_obj)

    # 3. Reinforced Articulated Knee Patches + Outer Thigh Bellows Cargo Pockets (pad_mat)
    bm_kp = bmesh.new()
    uv_kp = bm_kp.loops.layers.uv.new("UVMap")
    bm_br = bmesh.new()
    uv_br = bm_br.loops.layers.uv.new("UVMap")

    for side in (1.0, -1.0):
        stns = leg_stations_by_side[side]
        # Articulated knee pad patch (stations covering z in [0.43, 0.54], front arc)
        knee_stns = [s for s in stns if 0.42 <= s[0] <= 0.55]
        if len(knee_stns) >= 2:
            kp_rows = []
            for iz, (z, cx, cy, rx, ry) in enumerate(knee_stns):
                row = []
                for k in range(9):
                    ang = math.radians(-52.0 + k * 13.0)
                    x = cx + math.sin(ang) * (rx + 0.0175)
                    y = cy - math.cos(ang) * (ry + 0.0175)
                    row.append((bm_kp.verts.new(Vector((x, y, z))), k / 8.0, iz / (len(knee_stns) - 1)))
                kp_rows.append(row)
            for iz in range(len(kp_rows) - 1):
                for k in range(8):
                    v00, u00, w00 = kp_rows[iz][k]
                    v01, u01, w01 = kp_rows[iz][k + 1]
                    v11, u11, w11 = kp_rows[iz + 1][k + 1]
                    v10, u10, w10 = kp_rows[iz + 1][k]
                    f = bm_kp.faces.new((v00, v01, v11, v10))
                    for lp, uv in zip(f.loops, ((u00, w00), (u01, w01), (u11, w11), (u10, w10))):
                        lp[uv_kp].uv = uv

        # Flush contoured outer-thigh bellows cargo pocket (hugs thigh contour with zero horizontal wing gap)
        thigh_stns = [s for s in stns if 0.56 <= s[0] <= 0.69]
        if len(thigh_stns) >= 2:
            pk_rows = []
            for iz, (z, cx, cy, rx, ry) in enumerate(thigh_stns):
                row = []
                for k in range(7):
                    ang = math.radians(side * (62.0 + k * 9.5))
                    # Hug trouser outer shell cleanly (+16mm = ~4mm outside trouser fabric)
                    x = cx + math.sin(ang) * (rx + 0.0165)
                    y = cy - math.cos(ang) * (ry + 0.0165)
                    row.append((bm_kp.verts.new(Vector((x, y, z))), k / 6.0, iz / (len(thigh_stns) - 1)))
                pk_rows.append(row)
            for iz in range(len(pk_rows) - 1):
                for k in range(6):
                    v00, u00, w00 = pk_rows[iz][k]
                    v01, u01, w01 = pk_rows[iz][k + 1]
                    v11, u11, w11 = pk_rows[iz + 1][k + 1]
                    v10, u10, w10 = pk_rows[iz + 1][k]
                    vs = (v00, v01, v11, v10) if side > 0 else (v01, v00, v10, v11)
                    f = bm_kp.faces.new(vs)
                    for lp, uv in zip(f.loops, ((u00, w00), (u01, w01), (u11, w11), (u10, w10))):
                        lp[uv_kp].uv = uv

            ref_s = thigh_stns[-1]
            z_pk, cx_pk, cy_pk, rx_pk, ry_pk = ref_s
            snap_ang = math.radians(side * 90.0)
            snap_p = Vector((cx_pk + math.sin(snap_ang) * (rx_pk + 0.0195), cy_pk - math.cos(snap_ang) * (ry_pk + 0.0195), z_pk - 0.022))
            bmesh.ops.create_cone(
                bm_br, cap_ends=True, cap_tris=False, segments=10,
                radius1=0.0044, radius2=0.0038, depth=0.0024,
                matrix=Matrix.Translation(snap_p) @ Matrix.Rotation(math.radians(90.0), 4, "Y"),
            )

    kp_obj = v2.create_mesh_object("Alice_Wasteland_TrouserPads", bm_kp, pad_mat)
    v2.add_and_apply_solidify(kp_obj, thickness=0.0022, offset=1.0, use_rim=True)
    v2.recalc_normals_outward(kp_obj)

    for f in bm_br.faces:
        for lp in f.loops:
            lp[uv_br].uv = (0.5, 0.5)
    tbr_obj = v2.create_mesh_object("Alice_Wasteland_TrouserBrass", bm_br, brass_mat)

    v2.set_active_and_select(trousers_obj)
    kp_obj.select_set(True)
    tbr_obj.select_set(True)
    bpy.ops.object.join()
    v2.recalc_normals_outward(trousers_obj)
    return trousers_obj


def enforce_bilateral_leg_weight_isolation(obj: bpy.types.Object) -> None:
    """Guarantee zero left/right cross-leg weight contamination below z=0.77 on trousers."""
    l_indices = {vg.index for vg in obj.vertex_groups if "_L_" in vg.name}
    r_indices = {vg.index for vg in obj.vertex_groups if "_R_" in vg.name}
    for v in obj.data.vertices:
        if v.co.z >= 0.77:
            continue
        if v.co.x > 0.003:
            for r_idx in r_indices:
                obj.vertex_groups[r_idx].remove([v.index])
        elif v.co.x < -0.003:
            for l_idx in l_indices:
                obj.vertex_groups[l_idx].remove([v.index])
    v2.set_active_and_select(obj)
    bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
    bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
    bpy.ops.object.mode_set(mode="OBJECT")


def build_wasteland_combat_boots(
    leather_mat: bpy.types.Material,
    sole_mat: bpy.types.Material,
    brass_mat: bpy.types.Material,
    arm_obj: bpy.types.Object,
) -> bpy.types.Object:
    """Grounded distressed dark-leather laced industrial combat boots (`minZ = 0.0000 m`) with lugged outsoles,
    padded ankle collars, brass D-ring eyelets, crisscross laces, and ankle strap buckles."""
    bm_upper = bmesh.new()
    uv_u = bm_upper.loops.layers.uv.new("UVMap")
    bm_sole = bmesh.new()
    uv_s = bm_sole.loops.layers.uv.new("UVMap")
    bm_hw = bmesh.new()
    uv_h = bm_hw.loops.layers.uv.new("UVMap")

    # Contoured combat boot stations (z, y_front, y_back, rx, cx_off)
    boot_stations = [
        (0.020, -0.156,  0.072, 0.047, 0.000),  # welt seam above outsole
        (0.042, -0.154,  0.074, 0.048, 0.000),  # steel-toe box height
        (0.068, -0.126,  0.070, 0.045, 0.000),  # vamp arch rise
        (0.095, -0.078,  0.062, 0.042, 0.000),  # instep throat
        (0.128, -0.056,  0.056, 0.043, 0.000),  # ankle bend
        (0.162, -0.052,  0.056, 0.046, 0.000),  # mid boot shaft (encloses trouser hem cleanly!)
        (0.186, -0.050,  0.058, 0.050, 0.000),  # padded leather boot collar lip
        (0.194, -0.048,  0.057, 0.047, 0.000),  # collar top roll
        (0.188, -0.042,  0.050, 0.039, 0.000),  # inner shaft tuck
    ]
    n_seg = 24

    for side in (1.0, -1.0):
        cx_foot = side * 0.0785
        # 1. Leather Boot Upper & Padded Shaft
        rings = []
        for iz, (z, yf, yb, rx, cx_o) in enumerate(boot_stations):
            yc = 0.5 * (yf + yb)
            ry = 0.5 * (yb - yf)
            vz = iz / (len(boot_stations) - 1)
            row = []
            for k in range(n_seg):
                ang = (k / n_seg) * 2.0 * math.pi
                # Slightly squarer industrial toe box at front
                sq = 0.86 if (iz <= 2 and math.cos(ang) > 0) else 0.96
                x = cx_foot + cx_o + math.copysign(abs(math.sin(ang)) ** sq, math.sin(ang)) * rx
                y = yc - math.copysign(abs(math.cos(ang)) ** sq, math.cos(ang)) * ry
                row.append((bm_upper.verts.new(Vector((x, y, z))), k / n_seg, vz))
            rings.append(row)
        for iz in range(len(rings) - 1):
            for k in range(n_seg):
                k2 = (k + 1) % n_seg
                v00, u00, w00 = rings[iz][k]
                v01, u01, w01 = rings[iz][k2]
                v11, u11, w11 = rings[iz + 1][k2]
                v10, u10, w10 = rings[iz + 1][k]
                f = bm_upper.faces.new((v00, v01, v11, v10))
                for lp, uv in zip(f.loops, ((u00, w00), (u01, w01), (u11, w11), (u10, w10))):
                    lp[uv_u].uv = uv
        # Close bottom of boot upper cleanly
        bot_c = bm_upper.verts.new(Vector((cx_foot, -0.042, 0.020)))
        for k in range(n_seg):
            k2 = (k + 1) % n_seg
            f = bm_upper.faces.new((rings[0][k2][0], rings[0][k][0], bot_c))
            for lp in f.loops:
                lp[uv_u].uv = (0.5, 0.0)

        # 2. Grounded Heavy Lugged Rubber Outsole (`z = 0.0000 .. 0.024` -> exact minZ == 0.000 m!)
        sole_rings = []
        for kz, (zs, pad) in enumerate(((0.0000, 0.002), (0.008, 0.0045), (0.023, 0.0040))):
            yc = 0.5 * (-0.160 + 0.076)
            ry = 0.5 * (0.076 - (-0.160)) + pad
            rx_s = 0.050 + pad
            row = []
            for k in range(n_seg):
                ang = (k / n_seg) * 2.0 * math.pi
                sq = 0.84
                x = cx_foot + math.copysign(abs(math.sin(ang)) ** sq, math.sin(ang)) * rx_s
                y = yc - math.copysign(abs(math.cos(ang)) ** sq, math.cos(ang)) * ry
                row.append(bm_sole.verts.new(Vector((x, y, zs))))
            sole_rings.append(row)
        for kz in range(2):
            for k in range(n_seg):
                k2 = (k + 1) % n_seg
                f = bm_sole.faces.new((sole_rings[kz][k], sole_rings[kz][k2], sole_rings[kz + 1][k2], sole_rings[kz + 1][k]))
                for lp in f.loops:
                    lp[uv_s].uv = (k / n_seg, kz / 2.0)
        # Flat grounded bottom sole face at z = 0.0000 & top welt cap at z = 0.023
        sc_bot = bm_sole.verts.new(Vector((cx_foot, -0.042, 0.0000)))
        sc_top = bm_sole.verts.new(Vector((cx_foot, -0.042, 0.023)))
        for k in range(n_seg):
            k2 = (k + 1) % n_seg
            fb = bm_sole.faces.new((sole_rings[0][k2], sole_rings[0][k], sc_bot))
            ft = bm_sole.faces.new((sole_rings[2][k], sole_rings[2][k2], sc_top))
            for lp in list(fb.loops) + list(ft.loops):
                lp[uv_s].uv = (0.5, 0.5)

        # 3. Brass Lace Eyelets + Crisscross Front Laces + Ankle Buckle
        lace_zs = [0.088, 0.106, 0.124, 0.142, 0.160]
        lace_ys = [-0.086, -0.072, -0.060, -0.056, -0.054]
        for lz, ly in zip(lace_zs, lace_ys):
            for ex in (-0.017, 0.017):
                bmesh.ops.create_cone(
                    bm_hw, cap_ends=True, cap_tris=False, segments=8,
                    radius1=0.0032, radius2=0.0032, depth=0.0035,
                    matrix=Matrix.Translation(Vector((cx_foot + ex, ly - 0.001, lz))) @ Matrix.Rotation(math.radians(90.0), 4, "X"),
                )
            # Horizontal lace bar across boot tongue
            bmesh.ops.create_cube(
                bm_sole, size=1.0,
                matrix=Matrix.Translation(Vector((cx_foot, ly - 0.0025, lz))) @ Matrix.Diagonal((0.032, 0.004, 0.004, 1.0)),
            )
        # Outer ankle brass buckle
        bmesh.ops.create_cube(
            bm_hw, size=1.0,
            matrix=Matrix.Translation(Vector((cx_foot + side * 0.048, -0.006, 0.168))) @ Matrix.Diagonal((0.007, 0.024, 0.018, 1.0)),
        )

    for f in bm_sole.faces:
        for lp in f.loops:
            lp[uv_s].uv = (0.5, 0.5)
    for f in bm_hw.faces:
        for lp in f.loops:
            lp[uv_h].uv = (0.5, 0.5)

    upper_obj = v2.create_mesh_object("Alice_Wasteland_Boots", bm_upper, leather_mat)
    sole_obj = v2.create_mesh_object("Alice_Wasteland_BootSoles", bm_sole, sole_mat)
    hw_obj = v2.create_mesh_object("Alice_Wasteland_BootBrass", bm_hw, brass_mat)

    v2.set_active_and_select(upper_obj)
    sole_obj.select_set(True)
    hw_obj.select_set(True)
    bpy.ops.object.join()
    v2.recalc_normals_outward(upper_obj)

    # Clean anatomical L/R LowerLeg + Foot + ToeBase weighting (strictly bilateral isolated!)
    upper_obj.vertex_groups.clear()
    vg_ll = upper_obj.vertex_groups.new(name="J_Bip_L_LowerLeg")
    vg_lf = upper_obj.vertex_groups.new(name="J_Bip_L_Foot")
    vg_lt = upper_obj.vertex_groups.new(name="J_Bip_L_ToeBase")
    vg_rl = upper_obj.vertex_groups.new(name="J_Bip_R_LowerLeg")
    vg_rf = upper_obj.vertex_groups.new(name="J_Bip_R_Foot")
    vg_rt = upper_obj.vertex_groups.new(name="J_Bip_R_ToeBase")

    for v in upper_obj.data.vertices:
        is_left = v.co.x >= 0.0
        g_leg, g_foot, g_toe = (vg_ll, vg_lf, vg_lt) if is_left else (vg_rl, vg_rf, vg_rt)
        if v.co.z > 0.105:
            lw = float(np.clip((v.co.z - 0.105) / 0.055, 0.0, 1.0))
            g_leg.add([v.index], lw, "REPLACE")
            if lw < 0.99:
                g_foot.add([v.index], 1.0 - lw, "REPLACE")
        else:
            tw = float(np.clip((-0.075 - v.co.y) / 0.036, 0.0, 1.0)) * 0.55
            g_foot.add([v.index], 1.0 - tw, "REPLACE")
            if tw > 0.01:
                g_toe.add([v.index], tw, "REPLACE")

    upper_obj.parent = arm_obj
    am = upper_obj.modifiers.new("Armature", "ARMATURE")
    am.object = arm_obj
    return upper_obj


# ---------------------------------------------------------------------------
# Main Assembly Pipeline
# ---------------------------------------------------------------------------

def main() -> int:
    v2.TEX_DIR = TEX_DIR
    s2.TEX_DIR = TEX_DIR

    for col in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.images):
        for item in list(col):
            col.remove(item, do_unlink=True)

    print("[wasteland-alice] STEP 1: Importing genuine native VRoid VRM 1.0 base:", BASE_VRM)
    bpy.ops.import_scene.vrm(filepath=str(BASE_VRM))

    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    ext = arm.data.vrm_addon_extension
    body_obj = bpy.data.objects["Body"]
    face_obj = bpy.data.objects["Face"]
    old_hair_obj = bpy.data.objects["Hair"]

    # Build clean humanoid-only weight donor BEFORE stripping base clothing / hidden leg skin
    donor_obj = body_obj.copy()
    donor_obj.data = body_obj.data.copy()
    donor_obj.name = "Temp_WeightDonor"
    bpy.context.collection.objects.link(donor_obj)
    bm_d = bmesh.new()
    bm_d.from_mesh(donor_obj.data)
    dmats = donor_obj.data.materials
    d_del = []
    for f in bm_d.faces:
        mname = dmats[f.material_index].name
        if mname in ("HairBack_00_HAIR", "Shoes_01_CLOTH"):
            d_del.append(f)
        elif mname == "Tops_01_CLOTH":
            c = f.calc_center_median()
            if abs(c.x) > 0.112 or c.z > 1.245:
                d_del.append(f)
    if d_del:
        bmesh.ops.delete(bm_d, geom=d_del, context="FACES")
    bm_d.to_mesh(donor_obj.data)
    bm_d.free()
    for vg in list(donor_obj.vertex_groups):
        if vg.name.startswith("J_Sec_") or "TopsUpperArm" in vg.name:
            donor_obj.vertex_groups.remove(vg)
    v2.set_active_and_select(donor_obj)
    bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
    bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    bpy.data.objects.remove(old_hair_obj, do_unlink=True)

    print("[wasteland-alice] STEP 2: Preserving 100% Alice Style 2 face/eyes/hair + crafting Wasteland Workwear fabrics")
    face_skin_mat = bpy.data.materials["Face_00_SKIN"]
    body_skin_mat = bpy.data.materials["Body_00_SKIN"]
    eye_iris_mat = bpy.data.materials["EyeIris_00_EYE"]
    eye_white_mat = bpy.data.materials["EyeWhite_00_EYE"]
    brow_mat = bpy.data.materials["FaceBrow_00_FACE"]
    eyeline_mat = bpy.data.materials["FaceEyeline_00_FACE"]
    mouth_mat = bpy.data.materials["FaceMouth_00_FACE"]

    old_imgs_to_purge = []
    for m_ref in (face_skin_mat, body_skin_mat, eye_iris_mat, brow_mat, eyeline_mat):
        mt = m_ref.vrm_addon_extension.mtoon1
        for img_cand in (
            mt.pbr_metallic_roughness.base_color_texture.index.source,
            mt.extensions.vrmc_materials_mtoon.shade_multiply_texture.index.source,
        ):
            if img_cand is not None:
                old_imgs_to_purge.append(img_cand.name)

    new_face_img = s2.build_style2_face_texture(face_skin_mat.vrm_addon_extension.mtoon1.pbr_metallic_roughness.base_color_texture.index.source)
    new_body_img = build_natural_body_skin_texture(body_skin_mat.vrm_addon_extension.mtoon1.pbr_metallic_roughness.base_color_texture.index.source)
    new_iris_img = s2.build_style2_hazel_amber_iris(eye_iris_mat.vrm_addon_extension.mtoon1.pbr_metallic_roughness.base_color_texture.index.source)
    new_brow_img = s2.build_style2_honey_brow_lash(
        brow_mat.vrm_addon_extension.mtoon1.pbr_metallic_roughness.base_color_texture.index.source,
        "AliceWL_FaceBrow", "alicewl_face_brow.png", warmth=1.15,
    )
    new_lash_img = s2.build_style2_honey_brow_lash(
        eyeline_mat.vrm_addon_extension.mtoon1.pbr_metallic_roughness.base_color_texture.index.source,
        "AliceWL_FaceEyeline", "alicewl_face_eyeline.png", warmth=0.55,
    )

    for smat, simg in [(face_skin_mat, new_face_img), (body_skin_mat, new_body_img)]:
        m1 = smat.vrm_addon_extension.mtoon1
        m1.pbr_metallic_roughness.base_color_factor = (1.0, 1.0, 1.0, 1.0)
        m1.pbr_metallic_roughness.base_color_texture.index.source = simg
        m1.emissive_factor = (0.0, 0.0, 0.0)
        m1.emissive_texture.index.source = None
        m1.extensions.khr_materials_emissive_strength.emissive_strength = 0.0
        ext_m = m1.extensions.vrmc_materials_mtoon
        ext_m.shade_multiply_texture.index.source = simg
        ext_m.shade_color_factor = (0.80, 0.55, 0.50)
        ext_m.shading_toony_factor = 0.76
        ext_m.shading_shift_factor = -0.10
        ext_m.gi_equalization_factor = 0.62
        ext_m.outline_width_factor = 0.00075
        ext_m.outline_color_factor = (0.10, 0.050, 0.038)
        ext_m.outline_lighting_mix_factor = 0.25

    mouth_mat.vrm_addon_extension.mtoon1.extensions.vrmc_materials_mtoon.shade_color_factor = (0.80, 0.52, 0.48)
    mouth_mat.vrm_addon_extension.mtoon1.extensions.vrmc_materials_mtoon.gi_equalization_factor = 0.62

    for emat, eimg in [(eye_iris_mat, new_iris_img), (brow_mat, new_brow_img), (eyeline_mat, new_lash_img)]:
        m1 = emat.vrm_addon_extension.mtoon1
        m1.pbr_metallic_roughness.base_color_texture.index.source = eimg
        m1.extensions.vrmc_materials_mtoon.shade_multiply_texture.index.source = eimg
        m1.emissive_factor = (0.0, 0.0, 0.0)
        m1.emissive_texture.index.source = None
        m1.extensions.khr_materials_emissive_strength.emissive_strength = 0.0
    eye_white_mat.vrm_addon_extension.mtoon1.pbr_metallic_roughness.base_color_factor = (0.94, 0.93, 0.92, 1.0)

    sn_rep = apply_non_destructive_anime_face_normals(face_obj, mix_factor=0.58)
    print("[wasteland-alice] Smooth face normals:", json.dumps(sn_rep))

    # Matcaps
    matcap_hair = v2.make_matcap_image(
        "AliceWL_Matcap_Hair", TEX_DIR / "alicewl_matcap_hair.png",
        (0.05, 0.032, 0.018), (0.84, 0.66, 0.46), (0.32, 0.22, 0.14), spec_power=11.0, aniso_y=0.28,
    )
    matcap_brass = v2.make_matcap_image(
        "AliceWL_Matcap_Brass", TEX_DIR / "alicewl_matcap_brass.png",
        (0.11, 0.075, 0.030), (0.86, 0.70, 0.38), (0.40, 0.28, 0.12), spec_power=15.0,
    )
    matcap_leather = v2.make_matcap_image(
        "AliceWL_Matcap_Leather", TEX_DIR / "alicewl_matcap_leather.png",
        (0.03, 0.022, 0.018), (0.46, 0.38, 0.32), (0.18, 0.14, 0.12), spec_power=12.0,
    )
    matcap_gold_acc = make_acc_matcap(
        "AliceWL_Matcap_GoldAcc", (0.11, 0.078, 0.032), (0.88, 0.72, 0.40), (0.42, 0.30, 0.14), spec_power=16.0,
    )
    matcap_pearl_acc = make_acc_matcap(
        "AliceWL_Matcap_PearlAcc", (0.10, 0.092, 0.084), (0.80, 0.76, 0.70), (0.36, 0.33, 0.30), spec_power=12.0,
    )

    # Honey-caramel hair material (100% Style 2)
    hair_col_img, hair_nml_img = s2.build_honey_caramel_hair_textures()
    mat_hair = v2.create_mtoon1_material(
        "Mat_Hair_HoneyCaramel",
        base_img=hair_col_img,
        shade_color_linear=(0.64, 0.48, 0.36),
        normal_img=hair_nml_img,
        normal_scale=0.10,
        matcap_img=matcap_hair,
        matcap_factor=(0.18, 0.14, 0.095),
        shading_toony=0.72,
        shading_shift=-0.08,
        outline_width=0.0,
        outline_color_linear=(0.24, 0.15, 0.09),
        double_sided=True,
    )

    # Wasteland Workwear Material Stack (all MToon 1.0, weathered canvas + leather + aged brass)
    henley_img, henley_nml = v2.build_fabric_texture("AliceWL_Henley_Charcoal_1k", "alicewl_henley_1k.png", "#2E2D30", weave_amp=0.032, weave_freq=190)
    jacket_img, jacket_nml = build_weathered_canvas_texture(
        "AliceWL_Jacket_OliveKhaki_1k", "alicewl_jacket_khaki_1k.png", "#6A624B",
        weave_freq=160, weather_strength=0.09, seam_u=(0.24, 0.50, 0.76), stitch_v=0.05,
    )
    pad_img, pad_nml = build_weathered_canvas_texture(
        "AliceWL_JacketPad_OliveDrab_1k", "alicewl_pad_drab_1k.png", "#4D483A",
        weave_freq=145, weather_strength=0.10, stitch_v=0.08, size=512,
    )
    trouser_img, trouser_nml = build_weathered_canvas_texture(
        "AliceWL_Trouser_CargoKhaki_1k", "alicewl_trouser_cargo_1k.png", "#3A3732",
        weave_freq=155, weather_strength=0.085, seam_u=(0.25, 0.75), stitch_v=0.04,
    )
    harness_img, harness_nml = build_weathered_leather_texture("AliceWL_Harness_SaddleLeather_512", "alicewl_harness_leather_512.png", "#5A3C26")
    boot_img, boot_nml = build_weathered_leather_texture("AliceWL_Boot_DarkLeather_512", "alicewl_boot_leather_512.png", "#2B221D")
    sole_img, sole_nml = build_weathered_leather_texture("AliceWL_Boot_LugRubber_512", "alicewl_boot_sole_512.png", "#1B1918")
    brass_img = v2.build_brushed_brass_texture()

    mat_henley = v2.create_mtoon1_material(
        "Mat_WL_Henley_Charcoal",
        base_img=henley_img,
        shade_color_linear=(0.48, 0.47, 0.50),
        normal_img=henley_nml,
        normal_scale=0.34,
        shading_toony=0.75,
        shading_shift=-0.06,
        outline_width=0.00060,
        outline_color_linear=(0.02, 0.02, 0.022),
        double_sided=True,
    )
    mat_jacket = v2.create_mtoon1_material(
        "Mat_WL_Jacket_OliveKhaki",
        base_img=jacket_img,
        shade_color_linear=(0.50, 0.46, 0.38),
        normal_img=jacket_nml,
        normal_scale=0.42,
        shading_toony=0.72,
        shading_shift=-0.07,
        outline_width=0.00085,
        outline_color_linear=(0.055, 0.048, 0.036),
        double_sided=True,
    )
    mat_pad = v2.create_mtoon1_material(
        "Mat_WL_CanvasPad_OliveDrab",
        base_img=pad_img,
        shade_color_linear=(0.46, 0.43, 0.36),
        normal_img=pad_nml,
        normal_scale=0.45,
        shading_toony=0.72,
        shading_shift=-0.06,
        outline_width=0.00075,
        outline_color_linear=(0.040, 0.036, 0.028),
    )
    mat_trouser = v2.create_mtoon1_material(
        "Mat_WL_Trousers_CargoCharcoal",
        base_img=trouser_img,
        shade_color_linear=(0.46, 0.44, 0.42),
        normal_img=trouser_nml,
        normal_scale=0.42,
        shading_toony=0.74,
        shading_shift=-0.06,
        outline_width=0.00082,
        outline_color_linear=(0.025, 0.023, 0.021),
    )
    mat_harness = v2.create_mtoon1_material(
        "Mat_WL_Harness_SaddleLeather",
        base_img=harness_img,
        shade_color_linear=(0.48, 0.36, 0.28),
        normal_img=harness_nml,
        normal_scale=0.38,
        matcap_img=matcap_leather,
        matcap_factor=(0.22, 0.17, 0.13),
        shading_toony=0.70,
        shading_shift=-0.05,
        outline_width=0.00070,
        outline_color_linear=(0.040, 0.025, 0.016),
    )
    mat_boot = v2.create_mtoon1_material(
        "Mat_WL_Boots_DarkLeather",
        base_img=boot_img,
        shade_color_linear=(0.44, 0.38, 0.34),
        normal_img=boot_nml,
        normal_scale=0.40,
        matcap_img=matcap_leather,
        matcap_factor=(0.26, 0.22, 0.20),
        shading_toony=0.72,
        shading_shift=-0.05,
        outline_width=0.00080,
        outline_color_linear=(0.020, 0.016, 0.014),
    )
    mat_sole = v2.create_mtoon1_material(
        "Mat_WL_Boots_LugRubber",
        base_img=sole_img,
        shade_color_linear=(0.42, 0.40, 0.40),
        normal_img=sole_nml,
        normal_scale=0.45,
        shading_toony=0.76,
        shading_shift=-0.05,
        outline_width=0.00075,
        outline_color_linear=(0.014, 0.014, 0.014),
    )
    mat_brass = v2.create_mtoon1_material(
        "Mat_WL_Hardware_AgedBrass",
        base_img=brass_img,
        shade_color_linear=(0.54, 0.43, 0.28),
        matcap_img=matcap_brass,
        matcap_factor=(0.38, 0.30, 0.18),
        shading_toony=0.66,
        shading_shift=-0.04,
        outline_width=0.0,
    )
    mat_comms = v2.create_mtoon1_material(
        "Mat_WL_Comms_Gunmetal",
        base_img=None,
        base_color_hex="#263038",
        shade_color_linear=(0.44, 0.50, 0.55),
        matcap_img=matcap_leather,
        matcap_factor=(0.24, 0.28, 0.30),
        outline_width=0.0,
    )

    print("[wasteland-alice] STEP 3: Cleaning Body, welding seamless collarbone & stripping hidden leg skin")
    bm_weld = bmesh.new()
    bm_weld.from_mesh(body_obj.data)
    bmesh.ops.remove_doubles(bm_weld, verts=bm_weld.verts[:], dist=1e-5)
    bm_weld.to_mesh(body_obj.data)
    bm_weld.free()
    body_obj.data.update()
    v2.clean_body_and_weld_collarbone(body_obj, body_skin_mat)

    # Also remove hidden lower-body leg skin strictly enclosed by opaque cargo trousers + combat boots (z < 0.78)
    bm_leg = bmesh.new()
    bm_leg.from_mesh(body_obj.data)
    leg_del = [f for f in bm_leg.faces if f.calc_center_median().z < 0.78]
    if leg_del:
        bmesh.ops.delete(bm_leg, geom=leg_del, context="FACES")
    bm_leg.to_mesh(body_obj.data)
    bm_leg.free()
    body_obj.data.update()

    print("[wasteland-alice] STEP 4: Configuring 5-bone High Ponytail + SideLocks SpringBones")
    s2.configure_style2_springs(arm)

    print("[wasteland-alice] STEP 5: Building Style 2 honey-caramel high ponytail hair")
    hair_obj = s2.build_style2_high_ponytail_hair(mat_hair, arm)

    print("[wasteland-alice] STEP 6: Building Wasteland Workwear uniform (henley, canvas jacket, leather harness, cargo trousers, combat boots)")
    henley_obj = build_wasteland_henley(mat_henley, mat_brass)
    jacket_obj = build_wasteland_work_jacket(mat_jacket, mat_pad, mat_brass)
    harness_obj = build_wasteland_leather_harness(mat_harness, mat_brass, mat_comms, jacket_obj, henley_obj)
    trousers_obj = build_wasteland_cargo_trousers(mat_trouser, mat_pad, mat_brass, donor_obj)
    boots_obj = build_wasteland_combat_boots(mat_boot, mat_sole, mat_brass, arm)

    for garment in (henley_obj, jacket_obj, harness_obj, trousers_obj):
        v2.transfer_smooth_weights(garment, donor_obj, arm, smooth_factor=0.35, smooth_repeat=2)
    enforce_bilateral_leg_weight_isolation(trousers_obj)

    # Dainty aged-brass ear studs
    bm_st = bmesh.new()
    uv_st = bm_st.loops.layers.uv.new("UVMap")
    for ep in (Vector((0.0940, 0.0365, 1.4115)), Vector((-0.0940, 0.0365, 1.4115))):
        bmesh.ops.create_uvsphere(bm_st, u_segments=10, v_segments=6, radius=0.0022, matrix=Matrix.Translation(ep))
    for f in bm_st.faces:
        for lp in f.loops:
            lp[uv_st].uv = (0.5, 0.5)
    studs_obj = v2.create_mesh_object("Alice_EarStuds", bm_st, mat_brass)
    v2.recalc_normals_outward(studs_obj)
    v2.assign_rigid_weight(studs_obj, "J_Bip_C_Head", arm)

    print("[wasteland-alice] STEP 7: Mounting pure-quad hair & chest accessories (re-tinted to wasteland palette)")
    cuff_rot = Euler((math.radians(-35.0), 0.0, 0.0), "XYZ").to_matrix()
    cuff_obj = mount_rigid_accessory_glb(
        ACC_DIR / "velvet_gold_ponytail_cuff_clean.glb",
        "Alice_WastelandPonytailCuff",
        "J_Bip_C_Head",
        arm,
        s2.PONY_TIE_POS + Vector((0.0, 0.004, 0.004)),
        cuff_rot,
        scale=1.28,
        matcap_gold=matcap_gold_acc,
        matcap_pearl=matcap_pearl_acc,
    )
    # Re-tint ponytail cuff band to weathered saddle-brown leather matching harness
    for cm in cuff_obj.data.materials:
        if cm and "velvet" in cm.name.lower():
            cm1 = cm.vrm_addon_extension.mtoon1
            cm1.pbr_metallic_roughness.base_color_factor = (0.095, 0.048, 0.022, 1.0)
            cm1.extensions.vrmc_materials_mtoon.shade_color_factor = (0.44, 0.34, 0.26)

    hit_b, nrm_b = raycast_surface([hair_obj], Vector((+0.28, -0.034, 1.520)), Vector((-1.0, 0.0, 0.0)))
    if hit_b is not None and nrm_b is not None:
        barrette_pos = hit_b + Vector((0.0065, -0.0040, 0.0020))
        z_ax = (nrm_b * 0.60 + Vector((0.76, -0.58, 0.14)).normalized() * 0.40).normalized()
        back_up = Vector((-0.24, 0.88, 0.36)).normalized()
        x_ax = (back_up - z_ax * back_up.dot(z_ax)).normalized()
        y_ax = z_ax.cross(x_ax).normalized()
        barrette_rot = Matrix((x_ax, y_ax, z_ax)).transposed()
    else:
        barrette_pos = Vector((0.106, -0.038, 1.520))
        barrette_rot = Euler((math.radians(80.0), math.radians(14.0), math.radians(122.0)), "XYZ").to_matrix()
    mount_rigid_accessory_glb(
        ACC_DIR / "star_wing_barrette_clean.glb",
        "Alice_StarWingBarrette",
        "J_Bip_C_Head",
        arm,
        barrette_pos,
        barrette_rot,
        scale=1.10,
        matcap_gold=matcap_gold_acc,
        matcap_pearl=matcap_pearl_acc,
    )

    # Mount engraved brass ALICE badge proudly on left chest pocket flap of wasteland work jacket
    v2.mount_brass_name_badge(jacket_obj, arm, matcap_brass)

    bpy.data.objects.remove(donor_obj, do_unlink=True)

    # Grounding & Hygiene Assertions
    boot_min_z = min((boots_obj.matrix_world @ v.co).z for v in boots_obj.data.vertices)
    assert abs(boot_min_z) < 0.004, f"Combat boots grounding off: minZ={boot_min_z:.5f}"
    print(f"[wasteland-alice] Grounding verified: combat boots minZ = {boot_min_z:.5f} m (limit < 0.005 m)")

    for gobj in (henley_obj, jacket_obj, harness_obj, trousers_obj):
        bad_vgs = [vg.name for vg in gobj.vertex_groups if "TopsUpperArm" in vg.name or vg.name.startswith("J_Sec_")]
        assert not bad_vgs, f"{gobj.name} contaminated with wrong vertex groups: {bad_vgs}"
    assert len(face_obj.data.shape_keys.key_blocks) == 58, "Face shape key count changed!"

    # Purge unused materials & legacy base textures
    used_mats = {m.name for o in bpy.data.objects if o.type == "MESH" for m in o.data.materials if m}
    for m in list(bpy.data.materials):
        if m.name not in used_mats and not m.name.startswith("MToon Outline"):
            bpy.data.materials.remove(m, do_unlink=True)

    v1 = ext.vrm1
    meta = v1.meta
    if meta.thumbnail_image and meta.thumbnail_image.name == "Thumbnail":
        old_imgs_to_purge.append("Thumbnail")
        meta.thumbnail_image = None
    for iname in set(old_imgs_to_purge) | {"Tops_01", "Bottoms_01", "Shoes_01", "HairBack_00", "HairBack_00_nml", "Hair_00_spe", "Hair_00", "Hair_00_nml"}:
        img = bpy.data.images.get(iname)
        if img is not None:
            try:
                bpy.data.images.remove(img, do_unlink=True)
            except Exception:
                pass
    for _ in range(2):
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=False, do_recursive=True)

    print("[wasteland-alice] STEP 8: Configuring VRM 1.0 Meta, LookAt & FirstPerson Annotations")
    meta.vrm_name = "Alice Wasteland Workwear"
    meta.version = "1.4.0"
    meta.authors.clear()
    a0 = meta.authors.add()
    a0.value = "Yanshi Robotics"
    meta.copyright_information = "(c) 2026 Yanshi Robotics"
    meta.commercial_usage = "corporation"
    meta.allow_redistribution = True
    meta.modification = "allowModificationRedistribution"
    meta.credit_notation = "unnecessary"
    meta.avatar_permission = "everyone"
    meta.other_license_url = ""
    meta.third_party_licenses = (
        "Base anime quad face/body rig derived from VRM1_Constraint_Twist_Sample "
        "(VRM Public License 1.0, pixiv Inc.); Alice Style 2 honey-caramel high-ponytail hair, "
        "pure-quad hair accessories, and bespoke wasteland utility workwear uniform "
        "(henley, weathered olive-khaki canvas jacket, leather cross-body harness, cargo work trousers, "
        "laced combat boots) authored by Yanshi Robotics."
    )
    v1.look_at.type = "bone"
    v1.look_at.offset_from_head_bone = (0.0, 0.06, 0.0)

    v1.first_person.mesh_annotations.clear()
    total_tris = 0
    for m_obj in [o for o in bpy.data.objects if o.type == "MESH"]:
        ann = v1.first_person.mesh_annotations.add()
        ann.node.mesh_object_name = m_obj.name
        ann.type = "auto"
        tris = sum(max(1, len(p.vertices) - 2) for p in m_obj.data.polygons)
        total_tris += tris
        print(f"  MESH {m_obj.name:30s}: verts={len(m_obj.data.vertices):5d}, tris={tris:5d}")
    print(f"[wasteland-alice] TOTAL TRIANGLES: {total_tris}")

    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    v2.set_active_and_select(arm)
    val_res = bpy.ops.vrm.model_validate(armature_object_name=arm.name, show_successful_message=False)
    print("[wasteland-alice] VRM model_validate:", val_res)
    exp_res = bpy.ops.export_scene.vrm(filepath=str(OUT_VRM), armature_object_name=arm.name, ignore_warning=False)
    print("[wasteland-alice] VRM export_scene.vrm:", exp_res)

    shutil.copy2(OUT_VRM, PUB_VRM)
    unlock_rep = unlock_vrm_file(PUB_VRM)
    verify_rep = verify_vrm_file(PUB_VRM)
    assert verify_rep["ok"], f"Expression unlock failed: {verify_rep['errors']}"

    raw = PUB_VRM.read_bytes()
    print(
        json.dumps(
            {
                "status": "ok",
                "published_vrm": str(PUB_VRM),
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "total_tris": total_tris,
                "custom_expressions": unlock_rep["custom_count"],
                "happy_override_mouth": verify_rep["happy_override_mouth"],
                "happy_override_blink": verify_rep["happy_override_blink"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
