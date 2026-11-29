#!/usr/bin/env python3
"""AAA Security Control-Room 3-Screen Industrial Monitor Rig (`tri-monitor-console-v1.glb`).

Layout (A2 approved — mirroring Phase 1 Debug Console spatial hierarchy):
- Outer-left dual-stacked column (canted inward +10° toward operator):
  - Top screen:    `Monitor_Screen_Top`   (0.220 x 0.165 m, 4:3, overhead TOP camera)
  - Bottom screen: `Monitor_Screen_Wrist` (0.220 x 0.165 m, 4:3, WRIST camera)
- Inner-right hero bay (0° local yaw):
  - Main screen:   `Monitor_Screen_Main`  (0.336 x 0.252 m, 4:3, third-person MAIN camera)

All 3 screen meshes are exported as dedicated flat 4:3 quad objects with:
- Exact upright non-mirrored glTF [0,1]x[0,1] UVs
- Exact local outward +Z normal (avgNz == +1.0)
- Independent materials so Three.js runtime can map 3 simultaneous live CanvasTextures.

Uses 100% photo-scanned CC0 PBR textures (`metal_plate_02` gunmetal, `Metal049A` brushed steel,
`rubber_tiles` bumpers) and passes S61 `audit_scene_glb.py` with 0 errors and 0 warnings.
"""
from __future__ import annotations

import math
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

REPO_ROOT = Path(__file__).resolve().parents[2]
CC0_TEX = REPO_ROOT / "assets" / "textures"
V2_TEX = REPO_ROOT / "temp" / "cache" / "v2_textures"
OUT_GLB = REPO_ROOT / "frontend" / "public" / "models" / "factory" / "tri-monitor-console-v1.glb"

# Inner-right hero MAIN monitor (local glTF coords)
# Tall 4:3 hero display aligned flush with TOP bezel height while keeping right edge pinned at +0.312 m
MAIN_CAB_CX = 0.048
MAIN_CAB_CY = 0.236
MAIN_CAB_W = 0.528
MAIN_CAB_H = 0.398
MAIN_CAB_D = 0.118
MAIN_SCREEN_W = 0.476
MAIN_SCREEN_H = 0.357
MAIN_SCREEN_CX = 0.036
MAIN_SCREEN_CY = 0.236
MAIN_SCREEN_Z = MAIN_CAB_D * 0.5 - 0.005

# Outer-left dual-stacked column (TOP + WRIST), shifted left to make room for enlarged MAIN screen
AUX_COL_PX = -0.368
AUX_COL_PZ = 0.018
AUX_COL_YAW_DEG = 8.0
AUX_CAB_W = 0.258
AUX_CAB_H = 0.194
AUX_CAB_D = 0.096
AUX_SCREEN_W = 0.220
AUX_SCREEN_H = 0.165
AUX_SCREEN_Z_LOCAL = AUX_CAB_D * 0.5 - 0.0045
TOP_CY = 0.336
WRIST_CY = 0.124


def g2b(x: float, y: float, z: float) -> Vector:
    return Vector((x, -z, y))


def _load_image(path: Path, colorspace: str = "sRGB", max_dim: int = 1024) -> bpy.types.Image:
    img = bpy.data.images.load(str(path), check_existing=False)
    img.colorspace_settings.name = colorspace
    w, h = img.size[0], img.size[1]
    if max(w, h) > max_dim:
        sc = max_dim / float(max(w, h))
        img.scale(max(1, int(w * sc)), max(1, int(h * sc)))
    img.pack()
    return img


def make_mat(
    name: str,
    *,
    diff: Path | None = None,
    nor: Path | None = None,
    rough: Path | None = None,
    base_color: tuple[float, float, float] = (0.14, 0.16, 0.20),
    metallic: float = 0.0,
    roughness: float = 0.45,
    normal_strength: float = 0.55,
    emissive: Path | None = None,
    emissive_color: tuple[float, float, float] | None = None,
    emissive_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_backface_culling = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if diff is not None:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = _load_image(diff, "sRGB", max_dim=1024)
        nt.links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
    if nor is not None:
        ntex = nt.nodes.new("ShaderNodeTexImage")
        ntex.image = _load_image(nor, "Non-Color", max_dim=1024)
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = normal_strength
        nt.links.new(ntex.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if rough is not None:
        rtex = nt.nodes.new("ShaderNodeTexImage")
        rtex.image = _load_image(rough, "Non-Color", max_dim=1024)
        nt.links.new(rtex.outputs["Color"], bsdf.inputs["Roughness"])
    if emissive is not None and emissive_strength > 0:
        et = nt.nodes.new("ShaderNodeTexImage")
        et.image = _load_image(emissive, "sRGB", max_dim=640)
        nt.links.new(et.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emissive_strength
    elif emissive_color is not None and emissive_strength > 0:
        bsdf.inputs["Emission Color"].default_value = (*emissive_color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emissive_strength
    return mat


def _box_uv(bm: bmesh.types.BMesh, uv_scale: float = 2.6) -> None:
    uv = bm.loops.layers.uv.verify()
    for f in bm.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for lp in f.loops:
            co = lp.vert.co
            if az >= ax and az >= ay:
                lp[uv].uv = (co.x * uv_scale, co.y * uv_scale)
            elif ay >= ax:
                lp[uv].uv = (co.x * uv_scale, co.z * uv_scale)
            else:
                lp[uv].uv = (co.y * uv_scale, co.z * uv_scale)


def _merge(dst: bmesh.types.BMesh, sub: bmesh.types.BMesh, mat_idx: int, smooth: bool = False) -> None:
    duv = dst.loops.layers.uv.verify()
    suv = sub.loops.layers.uv.verify()
    vmap = {v: dst.verts.new(v.co) for v in sub.verts}
    for f in sub.faces:
        nf = dst.faces.new([vmap[v] for v in f.verts])
        nf.material_index = mat_idx
        nf.smooth = smooth
        for dl, sl in zip(nf.loops, f.loops):
            dl[duv].uv = sl[suv].uv


def _xf_mat(center_g: tuple[float, float, float], rot_x_deg: float = 0.0, rot_y_deg: float = 0.0) -> Matrix:
    rot = Euler((math.radians(rot_x_deg), 0.0, math.radians(rot_y_deg)), "XYZ").to_matrix().to_4x4()
    return Matrix.Translation(g2b(*center_g)) @ rot


def add_box(
    bm: bmesh.types.BMesh,
    center_g: tuple[float, float, float],
    size_g: tuple[float, float, float],
    mat_idx: int,
    *,
    bevel: float = 0.0035,
    rot_x_deg: float = 0.0,
    rot_y_deg: float = 0.0,
    parent_mat: Matrix | None = None,
) -> None:
    sx, sy, sz = size_g
    sub = bmesh.new()
    bmesh.ops.create_cube(sub, size=1.0)
    bmesh.ops.scale(sub, vec=Vector((sx, sz, sy)), verts=sub.verts)
    if bevel > 0 and min(sx, sy, sz) > bevel * 2.4:
        bmesh.ops.bevel(sub, geom=list(sub.edges), offset=bevel, segments=2, profile=0.5, affect="EDGES", clamp_overlap=True)
    _box_uv(sub)
    mat = _xf_mat(center_g, rot_x_deg=rot_x_deg, rot_y_deg=rot_y_deg)
    if parent_mat is not None:
        mat = parent_mat @ mat
    bmesh.ops.transform(sub, matrix=mat, verts=sub.verts)
    bmesh.ops.recalc_face_normals(sub, faces=sub.faces)
    _merge(bm, sub, mat_idx=mat_idx, smooth=False)
    sub.free()


def add_cyl(
    bm: bmesh.types.BMesh,
    center_g: tuple[float, float, float],
    radius: float,
    depth: float,
    mat_idx: int,
    *,
    axis: str = "z",
    segments: int = 18,
    parent_mat: Matrix | None = None,
) -> None:
    sub = bmesh.new()
    bmesh.ops.create_cone(sub, cap_ends=True, cap_tris=False, segments=segments, radius1=radius, radius2=radius, depth=depth)
    if axis == "z":
        rot = Euler((math.radians(90.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4()
    elif axis == "x":
        rot = Euler((0.0, math.radians(90.0), 0.0), "XYZ").to_matrix().to_4x4()
    else:
        rot = Matrix.Identity(4)
    _box_uv(sub)
    mat = Matrix.Translation(g2b(*center_g)) @ rot
    if parent_mat is not None:
        mat = parent_mat @ mat
    bmesh.ops.transform(sub, matrix=mat, verts=sub.verts)
    bmesh.ops.recalc_face_normals(sub, faces=sub.faces)
    _merge(bm, sub, mat_idx=mat_idx, smooth=True)
    sub.free()


def add_cable_tube(
    bm: bmesh.types.BMesh,
    pts_g: list[tuple[float, float, float]],
    radius: float,
    mat_idx: int,
    segs: int = 10,
) -> None:
    sub = bmesh.new()
    rings: list[list[bmesh.types.BMVert]] = []
    pts = [g2b(*p) for p in pts_g]
    for i, p in enumerate(pts):
        if i == 0:
            tang = (pts[1] - pts[0]).normalized()
        elif i == len(pts) - 1:
            tang = (pts[-1] - pts[-2]).normalized()
        else:
            tang = (pts[i + 1] - pts[i - 1]).normalized()
        up = Vector((0, 0, 1)) if abs(tang.z) < 0.92 else Vector((1, 0, 0))
        side = tang.cross(up).normalized()
        binorm = side.cross(tang).normalized()
        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            offset = (side * math.cos(ang) + binorm * math.sin(ang)) * radius
            ring.append(sub.verts.new(p + offset))
        rings.append(ring)
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            sub.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
    _box_uv(sub, uv_scale=4.0)
    bmesh.ops.recalc_face_normals(sub, faces=sub.faces)
    _merge(bm, sub, mat_idx=mat_idx, smooth=True)
    sub.free()


def add_chamfered_bezel(
    bm: bmesh.types.BMesh,
    cx: float,
    cy: float,
    inner_w: float,
    inner_h: float,
    outer_w: float,
    outer_h: float,
    z_front: float,
    z_back: float,
    chamfer: float,
    mat_idx: int,
    *,
    parent_mat: Matrix | None = None,
) -> None:
    sub = bmesh.new()
    ihw, ihh = inner_w * 0.5, inner_h * 0.5
    ohw, ohh = outer_w * 0.5, outer_h * 0.5
    rings = [
        [(-ohw, -ohh, z_back), (ohw, -ohh, z_back), (ohw, ohh, z_back), (-ohw, ohh, z_back)],
        [(-ohw, -ohh, z_front), (ohw, -ohh, z_front), (ohw, ohh, z_front), (-ohw, ohh, z_front)],
        [
            (-(ihw + chamfer), -(ihh + chamfer), z_front),
            (ihw + chamfer, -(ihh + chamfer), z_front),
            (ihw + chamfer, ihh + chamfer, z_front),
            (-(ihw + chamfer), ihh + chamfer, z_front),
        ],
        [(-ihw, -ihh, z_back), (ihw, -ihh, z_back), (ihw, ihh, z_back), (-ihw, ihh, z_back)],
    ]
    v_rings = [[sub.verts.new(g2b(cx + x, cy + y, z)) for (x, y, z) in ring] for ring in rings]
    for r in range(len(v_rings) - 1):
        a, b = v_rings[r], v_rings[r + 1]
        for i in range(4):
            j = (i + 1) % 4
            sub.faces.new((a[i], a[j], b[j], b[i]))
    _box_uv(sub, uv_scale=3.0)
    if parent_mat is not None:
        bmesh.ops.transform(sub, matrix=parent_mat, verts=sub.verts)
    bmesh.ops.recalc_face_normals(sub, faces=sub.faces)
    _merge(bm, sub, mat_idx=mat_idx, smooth=False)
    sub.free()


def bmesh_to_obj(name: str, bm: bmesh.types.BMesh, mats: list[bpy.types.Material]) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for m in mats:
        mesh.materials.append(m)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def create_screen_quad_obj(
    name: str,
    width: float,
    height: float,
    loc_g: tuple[float, float, float],
    rot_y_deg: float,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    """Create a dedicated flat 4:3 screen mesh with pure local +Z normal and upright [0,1] glTF UVs."""
    bms = bmesh.new()
    uvs = bms.loops.layers.uv.new("UVMap")
    hw, hh = width * 0.5, height * 0.5
    v_bl = bms.verts.new(g2b(-hw, -hh, 0.0))
    v_br = bms.verts.new(g2b(+hw, -hh, 0.0))
    v_tr = bms.verts.new(g2b(+hw, +hh, 0.0))
    v_tl = bms.verts.new(g2b(-hw, +hh, 0.0))
    face = bms.faces.new((v_bl, v_br, v_tr, v_tl))
    face.material_index = 0
    face.smooth = False
    uv_coords = [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]
    for lp, (u, v) in zip(face.loops, uv_coords):
        lp[uvs].uv = (u, v)
    bms.normal_update()
    assert face.normal.y < -0.999, f"Unexpected local screen normal in Blender space: {face.normal}"
    obj = bmesh_to_obj(name, bms, [mat])
    obj.location = g2b(*loc_g)
    obj.rotation_euler = Euler((0.0, 0.0, math.radians(rot_y_deg)), "XYZ")
    return obj


def _build_aux_monitor(
    bm: bmesh.types.BMesh,
    *,
    cy: float,
    parent_mat: Matrix,
    led_mat_idx: int,
) -> None:
    """Build one ruggedized auxiliary monitor enclosure (TOP or WRIST) in aux-column local coords."""
    z_front = AUX_CAB_D * 0.5
    z_back = -AUX_CAB_D * 0.5
    # Armored enclosure body
    add_box(bm, (0.0, cy, -0.004), (AUX_CAB_W, AUX_CAB_H, AUX_CAB_D - 0.010), mat_idx=0, bevel=0.005, parent_mat=parent_mat)
    # Chamfered brushed-titanium front bezel
    add_chamfered_bezel(
        bm,
        0.0,
        cy,
        AUX_SCREEN_W,
        AUX_SCREEN_H,
        AUX_SCREEN_W + 0.018,
        AUX_SCREEN_H + 0.018,
        z_front + 0.002,
        AUX_SCREEN_Z_LOCAL,
        0.005,
        mat_idx=1,
        parent_mat=parent_mat,
    )
    # Top & side anti-glare hood visor
    add_box(bm, (0.0, cy + AUX_CAB_H * 0.5 - 0.004, z_front + 0.013), (AUX_SCREEN_W + 0.022, 0.009, 0.028), mat_idx=0, bevel=0.0015, parent_mat=parent_mat)
    for sx in (-1.0, 1.0):
        add_box(bm, (sx * (AUX_SCREEN_W * 0.5 + 0.010), cy + 0.022, z_front + 0.010), (0.008, AUX_SCREEN_H * 0.68, 0.022), mat_idx=0, bevel=0.0015, parent_mat=parent_mat)
    # 4 corner shock-absorber rubber bumpers + Torx bolts
    for cx in (-AUX_CAB_W * 0.5 + 0.010, AUX_CAB_W * 0.5 - 0.010):
        for dy in (-AUX_CAB_H * 0.5 + 0.010, AUX_CAB_H * 0.5 - 0.010):
            add_box(bm, (cx, cy + dy, 0.001), (0.026, 0.026, AUX_CAB_D + 0.004), mat_idx=2, bevel=0.003, parent_mat=parent_mat)
            add_cyl(bm, (cx * 0.93, cy + dy, z_front + 0.004), 0.0035, 0.004, mat_idx=1, axis="z", segments=6, parent_mat=parent_mat)
    # Active tally LED bar on top bezel + rear heatsink fins + VESA plate
    add_box(bm, (0.0, cy + AUX_CAB_H * 0.5 - 0.009, z_front + 0.005), (0.026, 0.005, 0.005), mat_idx=led_mat_idx, bevel=0.001, parent_mat=parent_mat)
    add_box(bm, (0.0, cy, z_back - 0.006), (0.095, 0.095, 0.010), mat_idx=1, bevel=0.002, parent_mat=parent_mat)
    for fx in np.linspace(-0.088, 0.088, 7):
        add_box(bm, (float(fx), cy + 0.006, z_back - 0.003), (0.005, 0.125, 0.010), mat_idx=1, bevel=0.001, parent_mat=parent_mat)
    add_cyl(bm, (0.042, cy - 0.056, z_back - 0.008), 0.0065, 0.014, mat_idx=1, axis="z", segments=12, parent_mat=parent_mat)


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)

    mat_gunmetal = make_mat(
        "Mat_TriMon_ArmorGunmetal",
        diff=V2_TEX / "armor_steel_diff.jpg",
        nor=V2_TEX / "armor_steel_nor.jpg",
        rough=V2_TEX / "armor_steel_rough.jpg",
        metallic=0.88,
        normal_strength=0.68,
    )
    mat_steel = make_mat(
        "Mat_TriMon_BrushedTitanium",
        diff=V2_TEX / "brushed_steel_diff.jpg",
        nor=V2_TEX / "armor_steel_nor.jpg",
        rough=V2_TEX / "brushed_steel_rough.jpg",
        metallic=0.92,
        normal_strength=0.52,
    )
    mat_rubber = make_mat(
        "Mat_TriMon_RubberBumper",
        diff=CC0_TEX / "rubber_tiles" / "rubber_tiles_Diffuse.jpg",
        nor=CC0_TEX / "rubber_tiles" / "rubber_tiles_nor_gl.jpg",
        rough=CC0_TEX / "rubber_tiles" / "rubber_tiles_Rough.jpg",
        metallic=0.0,
        normal_strength=0.55,
    )
    mat_led_cyan = make_mat("Mat_TriMon_LED_Cyan", base_color=(0.08, 0.84, 0.96), roughness=0.16, emissive_color=(0.10, 0.90, 1.0), emissive_strength=2.6)
    mat_led_amber = make_mat("Mat_TriMon_LED_Amber", base_color=(0.94, 0.68, 0.16), roughness=0.18, emissive_color=(1.00, 0.82, 0.24), emissive_strength=2.2)
    mat_led_emerald = make_mat("Mat_TriMon_LED_Emerald", base_color=(0.12, 0.88, 0.56), roughness=0.16, emissive_color=(0.14, 0.96, 0.62), emissive_strength=2.4)

    mat_screen_main = make_mat(
        "Mat_TriMon_Screen_Main",
        diff=V2_TEX / "monitor_standby_oled.jpg",
        roughness=0.18,
        metallic=0.02,
        emissive=V2_TEX / "monitor_standby_oled.jpg",
        emissive_strength=0.90,
    )
    mat_screen_top = make_mat(
        "Mat_TriMon_Screen_Top",
        diff=V2_TEX / "monitor_standby_oled.jpg",
        roughness=0.18,
        metallic=0.02,
        emissive=V2_TEX / "monitor_standby_oled.jpg",
        emissive_strength=0.90,
    )
    mat_screen_wrist = make_mat(
        "Mat_TriMon_Screen_Wrist",
        diff=V2_TEX / "monitor_standby_oled.jpg",
        roughness=0.18,
        metallic=0.02,
        emissive=V2_TEX / "monitor_standby_oled.jpg",
        emissive_strength=0.90,
    )

    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")

    # 1. Heavy Bolted Dual-Post Control-Room Base Plate (grounded flush at y = 0.000)
    add_box(bm, (-0.095, 0.012, -0.014), (0.780, 0.014, 0.210), mat_idx=0, bevel=0.003)
    add_box(bm, (-0.095, 0.020, -0.014), (0.740, 0.004, 0.175), mat_idx=1, bevel=0.001)
    for fx in (-0.435, -0.095, 0.245):
        for fz in (-0.092, 0.064):
            add_box(bm, (fx, 0.003, fz), (0.036, 0.006, 0.028), mat_idx=2, bevel=0.001)
            add_cyl(bm, (fx, 0.024, fz), 0.0065, 0.007, mat_idx=1, axis="y", segments=6)

    # 2. Structural Spine: Left Vertical Mast + Right Dual-Yoke Pedestal + Horizontal Cross-Bridge
    mast_x, mast_z = -0.386, -0.058
    add_box(bm, (mast_x, 0.218, mast_z), (0.044, 0.396, 0.044), mat_idx=0, bevel=0.004)
    add_box(bm, (mast_x, 0.040, mast_z), (0.092, 0.036, 0.088), mat_idx=1, bevel=0.003)
    # VESA cantilever arms from mast to TOP (0.336) and WRIST (0.124)
    for ay in (TOP_CY, WRIST_CY):
        add_box(bm, (mast_x + 0.012, ay, mast_z + 0.024), (0.036, 0.038, 0.056), mat_idx=1, bevel=0.003, rot_y_deg=AUX_COL_YAW_DEG)
        add_cyl(bm, (mast_x, ay, mast_z - 0.024), 0.008, 0.012, mat_idx=1, axis="z", segments=6)

    # Right MAIN dual-yoke brackets
    for yx in (MAIN_CAB_CX - 0.155, MAIN_CAB_CX + 0.155):
        add_box(bm, (yx, 0.030, -0.008), (0.028, 0.024, 0.088), mat_idx=1, bevel=0.002)
        add_cyl(bm, (yx, 0.032, 0.022), 0.0065, 0.010, mat_idx=1, axis="z", segments=6)

    # Horizontal brushed-steel structural bridge linking Left Mast to Right MAIN rear VESA
    add_box(bm, (-0.169, 0.124, -0.068), (0.440, 0.032, 0.026), mat_idx=1, bevel=0.003)
    add_box(bm, (MAIN_CAB_CX, 0.124, -0.064), (0.140, 0.096, 0.014), mat_idx=1, bevel=0.002)

    # 3. Inner-Right Hero Monitor Cabinet (MAIN)
    z_front = MAIN_CAB_D * 0.5
    z_back = -MAIN_CAB_D * 0.5
    add_box(bm, (MAIN_CAB_CX, MAIN_CAB_CY, -0.005), (MAIN_CAB_W, MAIN_CAB_H, MAIN_CAB_D - 0.012), mat_idx=0, bevel=0.006)
    add_chamfered_bezel(
        bm,
        MAIN_SCREEN_CX,
        MAIN_SCREEN_CY,
        MAIN_SCREEN_W,
        MAIN_SCREEN_H,
        MAIN_SCREEN_W + 0.022,
        MAIN_SCREEN_H + 0.022,
        z_front + 0.003,
        MAIN_SCREEN_Z,
        0.006,
        mat_idx=1,
    )
    # Anti-glare hood visor on MAIN
    add_box(bm, (MAIN_SCREEN_CX, MAIN_CAB_CY + MAIN_CAB_H * 0.5 - 0.005, z_front + 0.016), (MAIN_SCREEN_W + 0.028, 0.010, 0.034), mat_idx=0, bevel=0.002)
    for sx in (-1.0, 1.0):
        add_box(bm, (MAIN_SCREEN_CX + sx * (MAIN_SCREEN_W * 0.5 + 0.012), MAIN_SCREEN_CY + 0.032, z_front + 0.012), (0.009, MAIN_SCREEN_H * 0.70, 0.026), mat_idx=0, bevel=0.002)
    # Corner rubber bumpers + Torx screws
    for cx in (MAIN_CAB_CX - MAIN_CAB_W * 0.5 + 0.013, MAIN_CAB_CX + MAIN_CAB_W * 0.5 - 0.013):
        for dy in (-MAIN_CAB_H * 0.5 + 0.013, MAIN_CAB_H * 0.5 - 0.013):
            add_box(bm, (cx, MAIN_CAB_CY + dy, 0.001), (0.032, 0.032, MAIN_CAB_D + 0.006), mat_idx=2, bevel=0.004)
            add_cyl(bm, (cx, MAIN_CAB_CY + dy, z_front + 0.005), 0.004, 0.005, mat_idx=1, axis="z", segments=6)
    # Right control strip (rotary dials, emerald+amber tally LEDs, speaker louvers)
    fx_strip = MAIN_CAB_CX + MAIN_CAB_W * 0.5 - 0.016
    add_box(bm, (fx_strip, MAIN_CAB_CY, z_front - 0.001), (0.022, 0.312, 0.007), mat_idx=1, bevel=0.0015)
    add_cyl(bm, (fx_strip, MAIN_CAB_CY + 0.092, z_front + 0.008), 0.0085, 0.014, mat_idx=1, axis="z", segments=20)
    add_cyl(bm, (fx_strip, MAIN_CAB_CY + 0.056, z_front + 0.008), 0.0075, 0.012, mat_idx=0, axis="z", segments=20)
    add_box(bm, (fx_strip, MAIN_CAB_CY + 0.006, z_front + 0.005), (0.012, 0.006, 0.005), mat_idx=5, bevel=0.001)
    add_box(bm, (fx_strip, MAIN_CAB_CY - 0.012, z_front + 0.005), (0.012, 0.006, 0.005), mat_idx=4, bevel=0.001)
    for si in range(7):
        add_box(bm, (fx_strip, MAIN_CAB_CY - 0.044 - si * 0.012, z_front + 0.003), (0.014, 0.003, 0.004), mat_idx=0, bevel=0.0005)
    # Top grab bar & rear cooling fins
    add_box(bm, (MAIN_CAB_CX, MAIN_CAB_CY + MAIN_CAB_H * 0.5 + 0.016, -0.008), (0.260, 0.010, 0.020), mat_idx=1, bevel=0.0025)
    for hx in (MAIN_CAB_CX - 0.115, MAIN_CAB_CX + 0.115):
        add_box(bm, (hx, MAIN_CAB_CY + MAIN_CAB_H * 0.5 + 0.007, -0.008), (0.016, 0.016, 0.022), mat_idx=0, bevel=0.002)
    for rx in np.linspace(MAIN_CAB_CX - 0.175, MAIN_CAB_CX + 0.175, 15):
        add_box(bm, (float(rx), MAIN_CAB_CY + 0.014, z_back - 0.004), (0.005, 0.225, 0.012), mat_idx=1, bevel=0.001)
    for bx in (MAIN_CAB_CX - 0.05, MAIN_CAB_CX - 0.015, MAIN_CAB_CX + 0.02):
        add_cyl(bm, (bx, MAIN_CAB_CY - 0.148, z_back - 0.009), 0.007, 0.016, mat_idx=1, axis="z", segments=12)

    # 4. Outer-Left Dual-Stacked Cabinets (TOP on top + WRIST below, canted +10° inward)
    aux_parent = Matrix.Translation(g2b(AUX_COL_PX, 0.0, AUX_COL_PZ)) @ Euler((0.0, 0.0, math.radians(AUX_COL_YAW_DEG)), "XYZ").to_matrix().to_4x4()
    _build_aux_monitor(bm, cy=TOP_CY, parent_mat=aux_parent, led_mat_idx=3)
    _build_aux_monitor(bm, cy=WRIST_CY, parent_mat=aux_parent, led_mat_idx=4)

    # 5. Armored Coaxial Telemetry Cables looping cleanly from all 3 monitors down to base deck
    add_cable_tube(
        bm,
        [
            (MAIN_CAB_CX - 0.015, MAIN_CAB_CY - 0.148, z_back - 0.012),
            (MAIN_CAB_CX - 0.015, 0.068, z_back - 0.052),
            (MAIN_CAB_CX - 0.040, 0.024, z_back - 0.044),
            (MAIN_CAB_CX - 0.055, 0.014, z_back - 0.018),
        ],
        radius=0.0075,
        mat_idx=2,
        segs=10,
    )
    add_cable_tube(
        bm,
        [
            (AUX_COL_PX + 0.032, TOP_CY - 0.056, AUX_COL_PZ - 0.054),
            (AUX_COL_PX + 0.020, 0.220, -0.072),
            (AUX_COL_PX + 0.012, 0.088, -0.076),
            (AUX_COL_PX + 0.025, 0.016, -0.054),
        ],
        radius=0.0065,
        mat_idx=2,
        segs=10,
    )
    add_cable_tube(
        bm,
        [
            (AUX_COL_PX + 0.032, WRIST_CY - 0.056, AUX_COL_PZ - 0.054),
            (AUX_COL_PX + 0.034, 0.048, -0.078),
            (AUX_COL_PX + 0.042, 0.016, -0.050),
        ],
        radius=0.0065,
        mat_idx=2,
        segs=10,
    )

    bmesh_to_obj(
        "Tri_Monitor_Console_Chassis",
        bm,
        [mat_gunmetal, mat_steel, mat_rubber, mat_led_cyan, mat_led_amber, mat_led_emerald],
    )

    # 6. Dedicated Flat 4:3 Screen Quads with exact local +Z normal and upright [0,1]x[0,1] glTF UVs
    create_screen_quad_obj(
        "Monitor_Screen_Main",
        MAIN_SCREEN_W,
        MAIN_SCREEN_H,
        (MAIN_SCREEN_CX, MAIN_SCREEN_CY, MAIN_SCREEN_Z + 0.0008),
        0.0,
        mat_screen_main,
    )

    yaw_rad = math.radians(AUX_COL_YAW_DEG)
    z_off = AUX_SCREEN_Z_LOCAL + 0.0008
    aux_screen_x = AUX_COL_PX + z_off * math.sin(yaw_rad)
    aux_screen_z = AUX_COL_PZ + z_off * math.cos(yaw_rad)
    create_screen_quad_obj(
        "Monitor_Screen_Top",
        AUX_SCREEN_W,
        AUX_SCREEN_H,
        (aux_screen_x, TOP_CY, aux_screen_z),
        AUX_COL_YAW_DEG,
        mat_screen_top,
    )
    create_screen_quad_obj(
        "Monitor_Screen_Wrist",
        AUX_SCREEN_W,
        AUX_SCREEN_H,
        (aux_screen_x, WRIST_CY, aux_screen_z),
        AUX_COL_YAW_DEG,
        mat_screen_wrist,
    )

    OUT_GLB.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(
        filepath=str(OUT_GLB),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_normals=True,
        export_texcoords=True,
        export_materials="EXPORT",
        export_image_format="JPEG",
        export_image_quality=92,
    )
    print(f"[OK] Exported {OUT_GLB} ({OUT_GLB.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
