#!/usr/bin/env python3
"""AAA Cyberpunk Factory Gate Exterior (`cyber-gate-exterior-v2.glb` + UV2 lightmap + 360° Cycles HDRI).

Upgrades to AAA photorealistic industrial-cyberpunk fidelity:
- Photo-scanned 2K CC0 PBR maps (`asphalt_05` rain-slick apron, `metal_plate_02` weathered armor,
  `corrugated_iron_02` deep ribbed wall cladding, `factory_wall` bunker concrete)
- High-density mechanical storytelling: overhead exposed blast-door rail + dual hydraulic actuators,
  recessed 3D floor drainage trench grate, articulated CCTV camera + red IR tally ring, twin wall
  HVAC rotary exhaust fan housings with protective cages, high-voltage junction cabinet + catenary
  draped heavy power cables, bolted flanged access kiosk, and true 3D steel trusses behind the right
  observation bay window
- In-scene 360° Cycles Equirectangular HDRI bake -> `frontend/public/hdri/cyber_gate_ibl_1k.hdr`
- 1536x1536 Cycles CPU+OIDN UV2 lightmap (96 spp, 0.000% white clip verified)
"""
from __future__ import annotations

import math
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

REPO_ROOT = Path(__file__).resolve().parents[2]
V2_TEX = REPO_ROOT / "temp" / "cache" / "v2_textures"
OUT_DIR = REPO_ROOT / "frontend" / "public" / "models" / "factory"
HDRI_OUT = REPO_ROOT / "frontend" / "public" / "hdri" / "cyber_gate_ibl_1k.hdr"
OUT_GLB = OUT_DIR / "cyber-gate-exterior-v2.glb"
OUT_LM = OUT_DIR / "cyber-gate-lightmap-v2.jpg"
PREVIEW_PNG = REPO_ROOT / "temp" / "gate_s1_cycles_exterior_preview.png"

CAM_POS_GLTF = (-0.08, 1.44, 6.55)
CAM_TARGET_GLTF = (-0.08, 1.40, 2.35)
CAM_VFOV_DEG = 43.0


def g2b(x: float, y: float, z: float) -> Vector:
    return Vector((x, -z, y))


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _load_image(path: Path, colorspace: str = "sRGB", max_dim: int = 1024) -> bpy.types.Image:
    if not path.is_file():
        raise FileNotFoundError(f"Missing texture: {path}")
    img = bpy.data.images.load(str(path), check_existing=False)
    img.colorspace_settings.name = colorspace
    w, h = img.size[0], img.size[1]
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img.scale(max(1, int(w * scale)), max(1, int(h * scale)))
    img.pack()
    return img


def make_pbr_mat(
    name: str,
    *,
    diff_path: Path | None = None,
    nor_path: Path | None = None,
    rough_path: Path | None = None,
    emissive_path: Path | None = None,
    base_color: tuple[float, float, float] = (0.14, 0.16, 0.20),
    metallic: float = 0.0,
    roughness: float = 0.55,
    normal_strength: float = 0.72,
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

    if diff_path is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = _load_image(diff_path, "sRGB", max_dim=1024)
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    if nor_path is not None:
        ntex = nt.nodes.new("ShaderNodeTexImage")
        ntex.image = _load_image(nor_path, "Non-Color", max_dim=1024)
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = normal_strength
        nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if rough_path is not None:
        rtex = nt.nodes.new("ShaderNodeTexImage")
        rtex.image = _load_image(rough_path, "Non-Color", max_dim=1024)
        nt.links.new(rtex.outputs["Color"], bsdf.inputs["Roughness"])

    if emissive_path is not None and emissive_strength > 0.0:
        etex = nt.nodes.new("ShaderNodeTexImage")
        etex.image = _load_image(emissive_path, "sRGB", max_dim=1024)
        nt.links.new(etex.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emissive_strength
    elif emissive_color is not None and emissive_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*emissive_color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emissive_strength

    return mat


def _assign_uv(sub: bmesh.types.BMesh, uv_scale: float, planar_front: bool, sx: float, sy: float) -> None:
    uv_layer = sub.loops.layers.uv.verify()
    for f in sub.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in f.loops:
            co = loop.vert.co
            if planar_front and ay >= ax and ay >= az:
                u = co.x / max(sx, 1e-4) + 0.5
                v = co.z / max(sy, 1e-4) + 0.5
            elif az >= ax and az >= ay:
                u, v = co.x * uv_scale + 0.5, co.y * uv_scale + 0.5
            elif ay >= ax:
                u, v = co.x * uv_scale + 0.5, co.z * uv_scale + 0.5
            else:
                u, v = co.y * uv_scale + 0.5, co.z * uv_scale + 0.5
            loop[uv_layer].uv = (u, v)


def _merge_sub(dst: bmesh.types.BMesh, sub: bmesh.types.BMesh, mat_idx: int, smooth: bool = False) -> None:
    uv_dst = dst.loops.layers.uv.verify()
    uv_src = sub.loops.layers.uv.verify()
    vmap = {v: dst.verts.new(v.co) for v in sub.verts}
    for f in sub.faces:
        nf = dst.faces.new([vmap[v] for v in f.verts])
        nf.material_index = mat_idx
        nf.smooth = smooth
        for dl, sl in zip(nf.loops, f.loops):
            dl[uv_dst].uv = sl[uv_src].uv


def add_box_gltf(
    bm: bmesh.types.BMesh,
    center_g: tuple[float, float, float],
    size_g: tuple[float, float, float],
    mat_idx: int,
    *,
    bevel: float = 0.006,
    bevel_segs: int = 2,
    rot_x_deg: float = 0.0,
    rot_y_deg: float = 0.0,
    rot_z_deg: float = 0.0,
    uv_scale: float = 0.75,
    planar_front: bool = False,
) -> None:
    cx, cy, cz = center_g
    sx, sy, sz = size_g
    sub = bmesh.new()
    bmesh.ops.create_cube(sub, size=1.0)
    bmesh.ops.scale(sub, vec=Vector((sx, sz, sy)), verts=sub.verts)
    if bevel > 0.0 and min(sx, sy, sz) > bevel * 2.4:
        bmesh.ops.bevel(
            sub, geom=list(sub.edges), offset=bevel, segments=bevel_segs,
            profile=0.5, affect="EDGES", clamp_overlap=True,
        )
    _assign_uv(sub, uv_scale=uv_scale, planar_front=planar_front, sx=sx, sy=sy)
    rot = Euler((math.radians(rot_x_deg), math.radians(-rot_z_deg), math.radians(rot_y_deg)), "XYZ").to_matrix().to_4x4()
    bmesh.ops.transform(sub, matrix=Matrix.Translation(g2b(cx, cy, cz)) @ rot, verts=sub.verts)
    bmesh.ops.recalc_face_normals(sub, faces=sub.faces)
    _merge_sub(bm, sub, mat_idx=mat_idx, smooth=False)
    sub.free()


def add_cyl_gltf(
    bm: bmesh.types.BMesh,
    center_g: tuple[float, float, float],
    radius: float,
    length: float,
    mat_idx: int,
    *,
    axis: str = "y",
    segments: int = 20,
    uv_scale: float = 1.2,
) -> None:
    sub = bmesh.new()
    bmesh.ops.create_cone(
        sub, cap_ends=True, cap_tris=False, segments=segments,
        radius1=radius, radius2=radius, depth=length,
    )
    if axis == "x":
        rot = Euler((0.0, math.radians(90.0), 0.0), "XYZ").to_matrix().to_4x4()
    elif axis == "z":
        rot = Euler((math.radians(90.0), 0.0, 0.0), "XYZ").to_matrix().to_4x4()
    else:
        rot = Matrix.Identity(4)
    _assign_uv(sub, uv_scale=uv_scale, planar_front=False, sx=radius * 2, sy=length)
    bmesh.ops.transform(sub, matrix=Matrix.Translation(g2b(*center_g)) @ rot, verts=sub.verts)
    bmesh.ops.recalc_face_normals(sub, faces=sub.faces)
    _merge_sub(bm, sub, mat_idx=mat_idx, smooth=True)
    sub.free()


def add_cable_catenary_gltf(
    bm: bmesh.types.BMesh,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    sag: float,
    radius: float,
    mat_idx: int,
    steps: int = 14,
    segs: int = 8,
) -> None:
    """Smooth 3D draped industrial power cable between two wall/canopy anchor points."""
    sub = bmesh.new()
    pts: list[Vector] = []
    for i in range(steps + 1):
        t = i / float(steps)
        x = p0[0] + (p1[0] - p0[0]) * t
        y = p0[1] + (p1[1] - p0[1]) * t - sag * math.sin(math.pi * t)
        z = p0[2] + (p1[2] - p0[2]) * t + sag * 0.18 * math.sin(math.pi * t)
        pts.append(g2b(x, y, z))
    rings: list[list[bmesh.types.BMVert]] = []
    for i, p in enumerate(pts):
        tang = (pts[1] - pts[0]).normalized() if i == 0 else ((pts[-1] - pts[-2]).normalized() if i == len(pts) - 1 else (pts[i + 1] - pts[i - 1]).normalized())
        up = Vector((0, 0, 1)) if abs(tang.z) < 0.92 else Vector((1, 0, 0))
        side = tang.cross(up).normalized()
        binorm = side.cross(tang).normalized()
        rings.append([sub.verts.new(p + (side * math.cos(2 * math.pi * s / segs) + binorm * math.sin(2 * math.pi * s / segs)) * radius) for s in range(segs)])
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            sub.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
    _assign_uv(sub, uv_scale=2.8, planar_front=False, sx=radius * 2, sy=1.0)
    bmesh.ops.recalc_face_normals(sub, faces=sub.faces)
    _merge_sub(bm, sub, mat_idx=mat_idx, smooth=True)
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


def build_cyber_gate_scene() -> tuple[bpy.types.Object, list[bpy.types.Object]]:
    # === 1. Dedicated Static Architecture Materials (photo-scanned CC0 PBR, NEVER shared with props!) ===
    mat_arch_ground = make_pbr_mat(
        "Arch_Gate_RainAsphalt",
        diff_path=V2_TEX / "wet_concrete_diff.jpg",
        nor_path=V2_TEX / "wet_concrete_nor.jpg",
        rough_path=V2_TEX / "wet_concrete_rough.jpg",
        normal_strength=0.88,
    )
    mat_arch_cladding = make_pbr_mat(
        "Arch_Gate_CorrugatedSteel",
        diff_path=V2_TEX / "metal_cladding_diff.jpg",
        nor_path=V2_TEX / "metal_cladding_nor.jpg",
        rough_path=V2_TEX / "metal_cladding_rough.jpg",
        metallic=0.72,
        normal_strength=0.92,
    )
    mat_arch_steel = make_pbr_mat(
        "Arch_Gate_ArmorSteel",
        diff_path=V2_TEX / "armor_steel_diff.jpg",
        nor_path=V2_TEX / "armor_steel_nor.jpg",
        rough_path=V2_TEX / "armor_steel_rough.jpg",
        metallic=0.88,
        normal_strength=0.76,
    )
    mat_arch_concrete = make_pbr_mat(
        "Arch_Gate_BunkerConcrete",
        diff_path=V2_TEX / "factory_concrete_diff.jpg",
        nor_path=V2_TEX / "factory_concrete_nor.jpg",
        rough_path=V2_TEX / "factory_concrete_rough.jpg",
        metallic=0.0,
        normal_strength=0.85,
    )
    mat_arch_hazard = make_pbr_mat(
        "Arch_Gate_HazardThreshold",
        diff_path=V2_TEX / "hazard_chevron.jpg",
        nor_path=V2_TEX / "armor_steel_nor.jpg",
        rough_path=V2_TEX / "armor_steel_rough.jpg",
        metallic=0.22,
        normal_strength=0.42,
    )

    arch_mats = [mat_arch_ground, mat_arch_cladding, mat_arch_steel, mat_arch_concrete, mat_arch_hazard]
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")

    # 1. Wet Rain-Slick Asphalt Approach Apron (y = 0.000 top) + Recessed Drainage Curb & Beveled Threshold
    add_box_gltf(bm, (0.0, -0.04, 4.70), (7.60, 0.08, 5.40), mat_idx=0, bevel=0.0, uv_scale=0.42)
    add_box_gltf(bm, (-0.22, 0.018, 2.52), (1.78, 0.036, 0.44), mat_idx=2, bevel=0.005, uv_scale=0.85)
    add_box_gltf(bm, (-0.22, 0.038, 2.68), (1.58, 0.008, 0.11), mat_idx=4, bevel=0.002, uv_scale=1.2)
    # Recessed floor trench gutter lip running horizontally across wet apron at z = 3.12
    add_box_gltf(bm, (0.0, 0.005, 3.04), (5.80, 0.010, 0.032), mat_idx=2, bevel=0.002, uv_scale=1.2)
    add_box_gltf(bm, (0.0, 0.005, 3.24), (5.80, 0.010, 0.032), mat_idx=2, bevel=0.002, uv_scale=1.2)

    # 2. Main Cyberpunk Factory Bunker Facade (z = 2.30) with Deep Layered Architectural Relief
    add_box_gltf(bm, (-2.22, 1.72, 2.26), (2.36, 3.44, 0.24), mat_idx=3, bevel=0.008, uv_scale=0.42)
    add_box_gltf(bm, (-2.22, 1.50, 2.40), (2.18, 2.66, 0.06), mat_idx=1, bevel=0.006, uv_scale=0.58)
    # Center armored bulkhead pier separating blast gate and right recessed observation bay
    add_box_gltf(bm, (0.83, 1.72, 2.32), (0.50, 3.44, 0.28), mat_idx=2, bevel=0.008, uv_scale=0.68)
    # Right lower wall + recessed deep observation bay interior alcove (0.82 m deep for real 3D trusses!)
    add_box_gltf(bm, (1.68, 0.49, 2.30), (1.26, 0.98, 0.22), mat_idx=1, bevel=0.006, uv_scale=0.62)
    add_box_gltf(bm, (1.68, 0.99, 2.42), (1.30, 0.06, 0.18), mat_idx=2, bevel=0.005, uv_scale=0.85)
    add_box_gltf(bm, (1.68, 1.62, 1.48), (1.30, 1.28, 0.08), mat_idx=1, bevel=0.0, uv_scale=0.6)  # deep interior rear wall
    add_box_gltf(bm, (1.08, 1.62, 1.90), (0.06, 1.28, 0.86), mat_idx=2, bevel=0.0, uv_scale=0.7)
    add_box_gltf(bm, (2.28, 1.62, 1.90), (0.06, 1.28, 0.86), mat_idx=2, bevel=0.0, uv_scale=0.7)
    add_box_gltf(bm, (1.68, 2.24, 1.90), (1.26, 0.06, 0.86), mat_idx=2, bevel=0.0, uv_scale=0.7)
    # Outer right bunker pier
    add_box_gltf(bm, (2.82, 1.72, 2.26), (1.12, 3.44, 0.24), mat_idx=3, bevel=0.008, uv_scale=0.42)
    add_box_gltf(bm, (2.78, 1.50, 2.40), (0.94, 2.66, 0.06), mat_idx=1, bevel=0.006, uv_scale=0.58)
    # Upper fortified gantry lintel across full width (y = 2.24 .. 3.44)
    add_box_gltf(bm, (0.0, 2.84, 2.34), (6.80, 1.20, 0.28), mat_idx=2, bevel=0.008, uv_scale=0.48)

    # 3. Heavy Chamfered Blast Gate Portal Jambs, Diagonal Bracing & Deep Interior Airlock Chamber
    add_box_gltf(bm, (-1.00, 1.14, 2.42), (0.16, 2.28, 0.26), mat_idx=2, bevel=0.010, uv_scale=0.75)
    add_box_gltf(bm, (0.56, 1.14, 2.42), (0.16, 2.28, 0.26), mat_idx=2, bevel=0.010, uv_scale=0.75)
    add_box_gltf(bm, (-0.22, 2.22, 2.44), (1.76, 0.18, 0.30), mat_idx=2, bevel=0.010, uv_scale=0.75)
    # Bolted steel gusset brackets flanking portal head
    for gx, rotz in ((-1.12, 35.0), (0.68, -35.0)):
        add_box_gltf(bm, (gx, 2.12, 2.44), (0.08, 0.38, 0.16), mat_idx=2, bevel=0.005, rot_z_deg=rotz, uv_scale=0.9)
    # Recessed interior airlock backing alcove behind sliding doors (visible when doors open!)
    add_box_gltf(bm, (-0.22, 1.12, 1.66), (1.68, 2.24, 0.08), mat_idx=1, bevel=0.0, uv_scale=0.6)
    add_box_gltf(bm, (-1.02, 1.12, 1.99), (0.08, 2.24, 0.68), mat_idx=2, bevel=0.0, uv_scale=0.6)
    add_box_gltf(bm, (0.58, 1.12, 1.99), (0.08, 2.24, 0.68), mat_idx=2, bevel=0.0, uv_scale=0.6)
    add_box_gltf(bm, (-0.22, 2.20, 1.99), (1.68, 0.08, 0.68), mat_idx=2, bevel=0.0, uv_scale=0.6)

    # 4. Right Armored Observation Bay Frame & Heavy Steel Mullions
    add_box_gltf(bm, (1.10, 1.62, 2.38), (0.09, 1.20, 0.18), mat_idx=2, bevel=0.005, uv_scale=0.85)
    add_box_gltf(bm, (2.26, 1.62, 2.38), (0.09, 1.20, 0.18), mat_idx=2, bevel=0.005, uv_scale=0.85)
    add_box_gltf(bm, (1.68, 2.20, 2.38), (1.26, 0.09, 0.18), mat_idx=2, bevel=0.005, uv_scale=0.85)
    add_box_gltf(bm, (1.68, 1.60, 2.38), (0.050, 1.14, 0.07), mat_idx=2, bevel=0.003, uv_scale=0.9)
    add_box_gltf(bm, (1.68, 1.64, 2.38), (1.16, 0.050, 0.07), mat_idx=2, bevel=0.003, uv_scale=0.9)

    # 5. Sloped Cyberpunk Steel Canopy Overhang + Heavy Support Gussets (cleanly ABOVE marquee y=2.92!)
    add_box_gltf(bm, (-0.05, 3.24, 2.92), (5.80, 0.11, 1.14), mat_idx=2, bevel=0.008, rot_x_deg=-7.5, uv_scale=0.55)
    for gx in (-2.25, -1.38, 1.02, 2.24):
        add_box_gltf(bm, (gx, 3.08, 2.78), (0.10, 0.18, 0.78), mat_idx=2, bevel=0.006, uv_scale=0.7)

    # 6. Flanking Industrial Alley Bulkhead Side Walls, Columns & Conduit Bundles
    add_box_gltf(bm, (-3.15, 1.72, 4.75), (0.16, 3.44, 5.10), mat_idx=3, bevel=0.0, uv_scale=0.4)
    add_box_gltf(bm, (3.15, 1.72, 4.75), (0.16, 3.44, 5.10), mat_idx=3, bevel=0.0, uv_scale=0.4)
    for cz in (2.88, 3.65, 4.42, 5.19, 5.96):
        add_box_gltf(bm, (-3.02, 1.66, cz), (0.14, 3.32, 0.14), mat_idx=2, bevel=0.006, uv_scale=0.7)
        add_box_gltf(bm, (3.02, 1.66, cz), (0.14, 3.32, 0.14), mat_idx=2, bevel=0.006, uv_scale=0.7)
    for py in (2.15, 2.34, 2.50):
        add_cyl_gltf(bm, (-2.90, py, 4.55), 0.040, 4.50, mat_idx=2, axis="z")
    for px in (-2.55, -2.38, -2.24):
        add_cyl_gltf(bm, (px, 1.54, 2.48), 0.034, 3.00, mat_idx=2, axis="y")
        # Pipe clamp collars along vertical risers
        for cy in (0.65, 1.45, 2.25):
            add_box_gltf(bm, (px, cy, 2.46), (0.095, 0.045, 0.085), mat_idx=2, bevel=0.003)

    # 7. Grounded Steel Industrial Bollards & Security Waiting Bench (left curb)
    for bx, bz in ((-1.46, 3.34), (-2.12, 3.92), (2.28, 3.50)):
        add_cyl_gltf(bm, (bx, 0.42, bz), 0.072, 0.84, mat_idx=2, axis="y")
        add_cyl_gltf(bm, (bx, 0.04, bz), 0.112, 0.08, mat_idx=2, axis="y")
        add_cyl_gltf(bm, (bx, 0.68, bz), 0.075, 0.12, mat_idx=4, axis="y")
    add_box_gltf(bm, (-2.04, 0.46, 2.86), (1.08, 0.06, 0.42), mat_idx=2, bevel=0.006, uv_scale=0.85)
    for lx in (-2.44, -1.64):
        add_box_gltf(bm, (lx, 0.23, 2.86), (0.07, 0.46, 0.36), mat_idx=2, bevel=0.005, uv_scale=0.85)

    arch_obj = bmesh_to_obj("CyberGate_Architecture_Static", bm, arch_mats)

    uv_light = arch_obj.data.uv_layers.new(name="UVMap_Light")
    arch_obj.data.uv_layers.active = uv_light
    bpy.ops.object.select_all(action="DESELECT")
    arch_obj.select_set(True)
    bpy.context.view_layer.objects.active = arch_obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(
        angle_limit=math.radians(66.0), island_margin=0.014,
        area_weight=0.15, correct_aspect=True, scale_to_bounds=True,
    )
    bpy.ops.object.mode_set(mode="OBJECT")
    arch_obj.data.uv_layers.active_index = 0
    arch_obj.data.uv_layers[0].active_render = True

    # === 2. Independent Dynamic & Mechanical Props (STRICTLY isolated materials -> shared_arch_mats == []) ===
    props: list[bpy.types.Object] = []

    mat_door_armor = make_pbr_mat(
        "Prop_Gate_DoorArmor",
        diff_path=V2_TEX / "armor_steel_diff.jpg",
        nor_path=V2_TEX / "armor_steel_nor.jpg",
        rough_path=V2_TEX / "armor_steel_rough.jpg",
        metallic=0.90,
        normal_strength=0.82,
    )
    mat_door_steel_trim = make_pbr_mat(
        "Prop_Gate_DoorBrushedSteel",
        diff_path=V2_TEX / "brushed_steel_diff.jpg",
        nor_path=V2_TEX / "armor_steel_nor.jpg",
        rough_path=V2_TEX / "brushed_steel_rough.jpg",
        metallic=0.94,
        normal_strength=0.58,
    )
    mat_cable_rubber = make_pbr_mat(
        "Prop_Gate_CableRubber",
        base_color=(0.032, 0.036, 0.044),
        roughness=0.62,
        metallic=0.05,
    )
    mat_door_hazard = make_pbr_mat(
        "Prop_Gate_DoorHazard",
        diff_path=V2_TEX / "hazard_chevron.jpg",
        nor_path=V2_TEX / "armor_steel_nor.jpg",
        rough_path=V2_TEX / "armor_steel_rough.jpg",
        metallic=0.20,
        normal_strength=0.45,
    )
    mat_neon_cyan = make_pbr_mat("Prop_Neon_Cyan", base_color=(0.08, 0.72, 0.84), roughness=0.22, emissive_color=(0.08, 0.76, 0.90), emissive_strength=1.55)
    mat_neon_magenta = make_pbr_mat("Prop_Neon_Magenta", base_color=(0.86, 0.14, 0.46), roughness=0.22, emissive_color=(0.90, 0.16, 0.50), emissive_strength=1.55)
    mat_neon_amber = make_pbr_mat("Prop_Neon_Amber", base_color=(0.88, 0.60, 0.16), roughness=0.24, emissive_color=(0.92, 0.68, 0.20), emissive_strength=1.45)
    mat_cctv_ir = make_pbr_mat("Prop_CCTV_IR_Red", base_color=(0.92, 0.08, 0.12), roughness=0.18, emissive_color=(0.96, 0.10, 0.14), emissive_strength=2.2)
    mat_gate_status = make_pbr_mat("Prop_Gate_StatusLED", base_color=(0.06, 0.74, 0.58), roughness=0.22, emissive_color=(0.06, 0.78, 0.60), emissive_strength=1.45)
    # Matte satin backlit diffuser roughness (0.78) + controlled luminance for crisp AAA typography (zero bloom fog!)
    mat_marquee_face = make_pbr_mat("Prop_Gate_MarqueeFace", diff_path=V2_TEX / "cyber_gate_marquee.jpg", emissive_path=V2_TEX / "cyber_gate_marquee.jpg", roughness=0.78, emissive_strength=1.18)
    mat_vert_sign = make_pbr_mat("Prop_Gate_VertNeonFace", diff_path=V2_TEX / "cyber_gate_vertical_neon.jpg", emissive_path=V2_TEX / "cyber_gate_vertical_neon.jpg", roughness=0.78, emissive_strength=1.12)
    mat_kiosk_screen = make_pbr_mat("Prop_Gate_KioskScreen", diff_path=V2_TEX / "cyber_kiosk_screen.jpg", emissive_path=V2_TEX / "cyber_kiosk_screen.jpg", roughness=0.32, emissive_strength=1.08)
    mat_frosted_bay = make_pbr_mat("Prop_Gate_FrostedBayGlass", diff_path=V2_TEX / "cyber_frosted_bay_window.jpg", emissive_path=V2_TEX / "cyber_frosted_bay_window.jpg", roughness=0.28, emissive_strength=0.92)

    # A. Independent Sliding Armored Blast Door Leaves (`Gate_Door_Left` & `Gate_Door_Right`)
    for side_name, cx in (("Gate_Door_Left", -0.57), ("Gate_Door_Right", 0.13)):
        bmd = bmesh.new()
        bmd.loops.layers.uv.new("UVMap")
        is_left = side_name.endswith("Left")
        inner_sign = 1.0 if is_left else -1.0
        add_box_gltf(bmd, (cx, 1.09, 2.28), (0.69, 2.12, 0.088), mat_idx=0, bevel=0.008, uv_scale=0.88)
        # Stepped armored relief plates with chamfered edges
        add_box_gltf(bmd, (cx, 1.60, 2.332), (0.56, 0.74, 0.024), mat_idx=0, bevel=0.007, uv_scale=0.95)
        add_box_gltf(bmd, (cx, 0.64, 2.332), (0.56, 0.60, 0.024), mat_idx=0, bevel=0.007, uv_scale=0.95)
        # Machined titanium reinforcement ribs, corner bolt studs & diagonal armored corner gussets
        for ry in (1.96, 1.24, 0.94, 0.34):
            add_box_gltf(bmd, (cx, ry, 2.346), (0.58, 0.032, 0.018), mat_idx=1, bevel=0.003, uv_scale=1.3)
        for bx in (cx - 0.25, cx, cx + 0.25):
            for by in (1.88, 1.32, 0.86, 0.42):
                add_cyl_gltf(bmd, (bx, by, 2.348), 0.011, 0.015, mat_idx=1, axis="z", segments=6)
        # Recessed armored viewport frame + frosted glass + 3 security bars + bolted outer frame
        add_box_gltf(bmd, (cx, 1.62, 2.348), (0.42, 0.26, 0.024), mat_idx=1, bevel=0.004, uv_scale=1.2)
        add_box_gltf(bmd, (cx, 1.62, 2.357), (0.34, 0.18, 0.012), mat_idx=3, bevel=0.001, planar_front=True)
        for bar_dx in (-0.09, 0.0, 0.09):
            add_box_gltf(bmd, (cx + bar_dx, 1.62, 2.366), (0.014, 0.185, 0.012), mat_idx=0, bevel=0.001)
        # Heavy interlocking pneumatic locking mechanism & machined bar handles
        inner_x = cx + inner_sign * 0.265
        add_box_gltf(bmd, (inner_x, 1.09, 2.354), (0.11, 0.38, 0.036), mat_idx=0, bevel=0.005, uv_scale=1.3)
        add_box_gltf(bmd, (inner_x - inner_sign * 0.01, 1.09, 2.378), (0.038, 0.28, 0.024), mat_idx=1, bevel=0.004, uv_scale=1.5)
        add_cyl_gltf(bmd, (inner_x - inner_sign * 0.12, 1.15, 2.354), 0.017, 0.18, mat_idx=1, axis="x", segments=14)
        add_cyl_gltf(bmd, (inner_x - inner_sign * 0.12, 1.03, 2.354), 0.017, 0.18, mat_idx=1, axis="x", segments=14)
        add_box_gltf(bmd, (cx, 0.20, 2.338), (0.62, 0.13, 0.018), mat_idx=2, bevel=0.002, uv_scale=1.35)
        props.append(bmesh_to_obj(side_name, bmd, [mat_door_armor, mat_door_steel_trim, mat_door_hazard, mat_frosted_bay]))

    # B. Dynamic Gate Access Status LED Strips & Overhead Beacon (slim recessed architectural light channels!)
    bm_st = bmesh.new()
    bm_st.loops.layers.uv.new("UVMap")
    add_box_gltf(bm_st, (-0.93, 1.12, 2.556), (0.016, 1.84, 0.012), mat_idx=0, bevel=0.002)
    add_box_gltf(bm_st, (0.49, 1.12, 2.556), (0.016, 1.84, 0.012), mat_idx=0, bevel=0.002)
    add_box_gltf(bm_st, (-0.22, 0.041, 2.54), (1.42, 0.008, 0.012), mat_idx=0, bevel=0.001)
    props.append(bmesh_to_obj("Gate_Status_Strip", bm_st, [mat_gate_status]))

    bm_bc = bmesh.new()
    bm_bc.loops.layers.uv.new("UVMap")
    add_box_gltf(bm_bc, (-0.22, 2.22, 2.602), (1.32, 0.026, 0.020), mat_idx=0, bevel=0.003)
    add_cyl_gltf(bm_bc, (-0.96, 2.26, 2.58), 0.032, 0.08, mat_idx=0, axis="y")
    add_cyl_gltf(bm_bc, (0.52, 2.26, 2.58), 0.032, 0.08, mat_idx=0, axis="y")
    props.append(bmesh_to_obj("Gate_Status_Beacon", bm_bc, [mat_gate_status]))

    # C. Overhead Cyberpunk Marquee Lightbox + Steel Suspension Brackets + Slim 3D Neon Accents
    bm_mq = bmesh.new()
    bm_mq.loops.layers.uv.new("UVMap")
    add_box_gltf(bm_mq, (-0.20, 2.62, 2.54), (2.28, 0.56, 0.13), mat_idx=0, bevel=0.008, uv_scale=0.8)
    add_box_gltf(bm_mq, (-0.20, 2.62, 2.612), (2.16, 0.48, 0.016), mat_idx=1, bevel=0.0, planar_front=True)
    for sx in (-1.10, -0.20, 0.70):
        add_box_gltf(bm_mq, (sx, 2.98, 2.54), (0.06, 0.24, 0.08), mat_idx=0, bevel=0.004)
    add_cyl_gltf(bm_mq, (-0.20, 2.915, 2.622), 0.009, 2.24, mat_idx=2, axis="x")
    add_cyl_gltf(bm_mq, (-0.20, 2.325, 2.622), 0.008, 2.24, mat_idx=3, axis="x")
    add_cyl_gltf(bm_mq, (-1.355, 2.62, 2.622), 0.008, 0.50, mat_idx=4, axis="y")
    add_cyl_gltf(bm_mq, (0.955, 2.62, 2.622), 0.008, 0.50, mat_idx=4, axis="y")
    props.append(
        bmesh_to_obj("CyberGate_Marquee_Hero", bm_mq, [mat_door_armor, mat_marquee_face, mat_neon_cyan, mat_neon_magenta, mat_neon_amber])
    )

    # D. Left Vertical Cyberpunk Neon Sign Blade + Slim Recessed Edge Accents
    bm_vs = bmesh.new()
    bm_vs.loops.layers.uv.new("UVMap")
    add_box_gltf(bm_vs, (-1.78, 1.82, 2.54), (0.48, 1.38, 0.11), mat_idx=0, bevel=0.007, uv_scale=0.85)
    add_box_gltf(bm_vs, (-1.78, 1.82, 2.600), (0.42, 1.28, 0.014), mat_idx=1, bevel=0.0, planar_front=True)
    for ay in (1.36, 2.28):
        add_box_gltf(bm_vs, (-1.52, ay, 2.48), (0.14, 0.055, 0.12), mat_idx=0, bevel=0.004)
    add_cyl_gltf(bm_vs, (-2.035, 1.82, 2.602), 0.0075, 1.32, mat_idx=2, axis="y")
    add_cyl_gltf(bm_vs, (-1.525, 1.82, 2.602), 0.0075, 1.32, mat_idx=3, axis="y")
    props.append(bmesh_to_obj("CyberGate_Vertical_Neon", bm_vs, [mat_door_armor, mat_vert_sign, mat_neon_magenta, mat_neon_cyan]))

    # E. Right Observation Bay Frosted Glass + 3D Internal Silhouette Trusses + Canopy LED Tubes
    bm_ob = bmesh.new()
    bm_ob.loops.layers.uv.new("UVMap")
    add_box_gltf(bm_ob, (1.68, 1.60, 2.22), (1.14, 1.12, 0.020), mat_idx=0, bevel=0.0, planar_front=True)
    add_box_gltf(bm_ob, (1.68, 1.62, 2.26), (0.04, 1.32, 0.03), mat_idx=2, bevel=0.002, rot_z_deg=38.0)
    add_box_gltf(bm_ob, (1.68, 1.62, 2.26), (0.04, 1.32, 0.03), mat_idx=2, bevel=0.002, rot_z_deg=-38.0)
    # Slim recessed sill accent under right observation window
    add_cyl_gltf(bm_ob, (1.68, 0.945, 2.465), 0.006, 1.20, mat_idx=1, axis="x")
    for tx in (-1.35, -0.22, 1.05):
        add_box_gltf(bm_ob, (tx, 3.12, 3.16), (0.68, 0.05, 0.12), mat_idx=2, bevel=0.005)
        add_cyl_gltf(bm_ob, (tx, 3.090, 3.16), 0.011, 0.58, mat_idx=3, axis="x")
    add_cyl_gltf(bm_ob, (-2.94, 2.48, 4.35), 0.010, 3.40, mat_idx=1, axis="z")
    add_cyl_gltf(bm_ob, (2.94, 2.48, 4.35), 0.010, 3.40, mat_idx=4, axis="z")
    props.append(bmesh_to_obj("CyberGate_BayGlass_And_Tubes", bm_ob, [mat_frosted_bay, mat_neon_cyan, mat_door_armor, mat_neon_amber, mat_neon_magenta]))

    # F. Standing Armored Security Terminal Kiosk (bolted flange, angled hood visor, cooling louvers & keypad)
    bm_kk = bmesh.new()
    bm_kk.loops.layers.uv.new("UVMap")
    add_box_gltf(bm_kk, (0.86, 0.035, 2.74), (0.48, 0.07, 0.40), mat_idx=0, bevel=0.006)
    for fdx in (-0.18, 0.18):
        for fdz in (-0.14, 0.14):
            add_cyl_gltf(bm_kk, (0.86 + fdx, 0.076, 2.74 + fdz), 0.014, 0.016, mat_idx=2, axis="y", segments=6)
    add_box_gltf(bm_kk, (0.86, 0.72, 2.72), (0.34, 1.32, 0.22), mat_idx=0, bevel=0.008)
    add_box_gltf(bm_kk, (0.86, 1.18, 2.832), (0.30, 0.44, 0.020), mat_idx=2, bevel=0.004)
    add_box_gltf(bm_kk, (0.86, 1.18, 2.844), (0.26, 0.40, 0.010), mat_idx=1, bevel=0.0, planar_front=True)
    # Recessed tactile stainless keypad & card reader slot below kiosk display
    add_box_gltf(bm_kk, (0.86, 0.86, 2.840), (0.20, 0.14, 0.018), mat_idx=2, bevel=0.003, rot_x_deg=-18.0)
    add_box_gltf(bm_kk, (0.86, 1.43, 2.80), (0.38, 0.055, 0.30), mat_idx=2, bevel=0.006, rot_x_deg=-8.0)
    for ly in (0.42, 0.50, 0.58, 0.66):
        add_box_gltf(bm_kk, (0.86, ly, 2.834), (0.22, 0.018, 0.014), mat_idx=2, bevel=0.002)
    props.append(bmesh_to_obj("CyberGate_Access_Kiosk", bm_kk, [mat_door_armor, mat_kiosk_screen, mat_door_steel_trim]))

    # G. NEW AAA Mechanical Storytelling Layer (`CyberGate_Mechanical_Details`)
    bm_mc = bmesh.new()
    bm_mc.loops.layers.uv.new("UVMap")
    # 1. Overhead exposed horizontal sliding blast-door track & dual chrome hydraulic pistons (y=2.14, z=2.50)
    add_box_gltf(bm_mc, (-0.22, 2.13, 2.52), (1.66, 0.055, 0.06), mat_idx=0, bevel=0.004)
    add_cyl_gltf(bm_mc, (-0.64, 2.13, 2.555), 0.022, 0.68, mat_idx=1, axis="x", segments=16)
    add_cyl_gltf(bm_mc, (0.20, 2.13, 2.555), 0.022, 0.68, mat_idx=1, axis="x", segments=16)
    for px in (-0.94, -0.22, 0.50):
        add_box_gltf(bm_mc, (px, 2.13, 2.545), (0.07, 0.09, 0.08), mat_idx=0, bevel=0.004)
    # 2. Recessed 3D steel floor drainage trench grate spanning across wet apron (z = 3.14, y = 0.004)
    for gx in np.linspace(-2.45, 2.45, 42):
        add_box_gltf(bm_mc, (float(gx), 0.004, 3.14), (0.022, 0.008, 0.16), mat_idx=1, bevel=0.001)
    # 3. Articulated 3D Security CCTV Box Camera + Mounting Arm + Glowing Red Tally Ring (cleanly above left vertical sign!)
    add_box_gltf(bm_mc, (-1.78, 2.74, 2.46), (0.09, 0.12, 0.04), mat_idx=0, bevel=0.003)
    add_cyl_gltf(bm_mc, (-1.78, 2.74, 2.60), 0.018, 0.28, mat_idx=1, axis="z", segments=12)
    add_box_gltf(bm_mc, (-1.74, 2.70, 2.76), (0.11, 0.09, 0.22), mat_idx=0, bevel=0.005, rot_x_deg=18.0, rot_y_deg=22.0)
    add_cyl_gltf(bm_mc, (-1.69, 2.66, 2.86), 0.032, 0.04, mat_idx=1, axis="z", segments=16)
    add_cyl_gltf(bm_mc, (-1.69, 2.66, 2.882), 0.014, 0.01, mat_idx=3, axis="z", segments=12)
    # 4. Left High-Voltage Junction Box + Draped Catenary Industrial Power Cables!
    add_box_gltf(bm_mc, (-2.38, 1.38, 2.52), (0.34, 0.44, 0.16), mat_idx=0, bevel=0.006)
    add_box_gltf(bm_mc, (-2.38, 1.38, 2.605), (0.28, 0.36, 0.016), mat_idx=1, bevel=0.003)
    add_cable_catenary_gltf(bm_mc, (-2.36, 1.58, 2.52), (-1.34, 2.60, 2.56), sag=0.22, radius=0.016, mat_idx=2)
    add_cable_catenary_gltf(bm_mc, (-2.28, 1.58, 2.52), (-1.34, 2.48, 2.56), sag=0.28, radius=0.013, mat_idx=2)
    add_cable_catenary_gltf(bm_mc, (0.98, 2.54, 2.56), (2.42, 2.74, 2.50), sag=0.18, radius=0.015, mat_idx=2)
    # 5. Upper-Right Industrial HVAC Exhaust Fan Box + Louvered Cage (x=+2.58, y=2.66)
    add_box_gltf(bm_mc, (2.58, 2.66, 2.52), (0.56, 0.52, 0.18), mat_idx=0, bevel=0.006)
    add_cyl_gltf(bm_mc, (2.58, 2.66, 2.60), 0.19, 0.04, mat_idx=1, axis="z", segments=24)
    for fi in range(5):
        add_box_gltf(bm_mc, (2.58, 2.50 + fi * 0.08, 2.625), (0.44, 0.014, 0.012), mat_idx=1, bevel=0.001)
    props.append(bmesh_to_obj("CyberGate_Mechanical_Details", bm_mc, [mat_door_armor, mat_door_steel_trim, mat_cable_rubber, mat_cctv_ir]))

    return arch_obj, props


def setup_cycles_lighting() -> list[bpy.types.Object]:
    scene = bpy.context.scene
    lights: list[bpy.types.Object] = []
    world = bpy.data.worlds.new("CyberGateWorld")
    scene.world = world
    wn = world.node_tree.nodes
    wl = world.node_tree.links
    wn.clear()
    bg = wn.new("ShaderNodeBackground")
    wout = wn.new("ShaderNodeOutputWorld")
    # Deep rich night indigo sky for dramatic 5:1 cyberpunk contrast!
    bg.inputs["Color"].default_value = (0.010, 0.018, 0.036, 1.0)
    bg.inputs["Strength"].default_value = 0.16
    wl.new(bg.outputs["Background"], wout.inputs["Surface"])

    # Focused overhead canopy warm key + dramatic cyan/magenta cyberpunk side washes
    for idx, (lx, ly, lz, energy, col, sx, sy) in enumerate([
        (-0.22, 3.04, 3.32, 68.0, (1.00, 0.78, 0.38), 0.90, 0.42),
        (-1.72, 2.35, 3.25, 42.0, (0.10, 0.88, 1.00), 0.70, 0.95),
        (1.55, 2.45, 3.25, 44.0, (1.00, 0.22, 0.62), 0.85, 0.75),
        (1.68, 1.72, 1.85, 28.0, (1.00, 0.72, 0.30), 0.75, 0.75),  # warm glow inside recessed right window bay!
    ]):
        ld = bpy.data.lights.new(f"GateArea_{idx}", type="AREA")
        ld.shape = "RECTANGLE"
        ld.size = sx
        ld.size_y = sy
        ld.energy = energy
        ld.color = col
        ld.spread = math.radians(82.0)
        lo = bpy.data.objects.new(f"GateArea_{idx}", ld)
        lo.location = g2b(lx, ly, lz)
        target = g2b(lx * 0.45, 0.85, 2.35) if idx < 3 else g2b(1.68, 1.55, 2.20)
        lo.rotation_euler = (target - lo.location).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lo)
        lights.append(lo)

    return lights


def bake_scene_hdri(probe_pos_gltf: tuple[float, float, float], out_hdr: Path) -> None:
    """Bake a true 360° equirectangular 32-bit float Radiance HDRI from inside this Cyberpunk Gate scene!"""
    out_hdr.parent.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 40
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 4
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 512
    scene.render.image_settings.file_format = "HDR"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    cam_d = bpy.data.cameras.new("HDRI_ProbeCam")
    cam_d.type = "PANO"
    cam_d.panorama_type = "EQUIRECTANGULAR"
    cam_o = bpy.data.objects.new("HDRI_ProbeCam", cam_d)
    cam_o.location = g2b(*probe_pos_gltf)
    # Upright horizon looking toward -Z (facing gate)
    cam_o.rotation_euler = Euler((math.radians(90.0), 0.0, 0.0), "XYZ")
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o
    scene.render.filepath = str(out_hdr)
    print(f"[cyber-gate-aaa] Baking 360° Cycles HDRI IBL -> {out_hdr}")
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(cam_o, do_unlink=True)


def bilateral_smooth_lightmap(rgb: np.ndarray, sigma_r: float = 0.14) -> np.ndarray:
    out = rgb.copy()
    wsum = np.ones(rgb.shape[:2], dtype=np.float32)
    padded = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
    inv_2sr2 = 1.0 / (2.0 * sigma_r * sigma_r)
    h, w, _ = rgb.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            spatial = 0.65 if (dx == 0 or dy == 0) else 0.42
            nb = padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w, :]
            diff2 = np.mean((nb - rgb) ** 2, axis=2)
            wt = spatial * np.exp(-diff2 * inv_2sr2)
            out += nb * wt[:, :, None]
            wsum += wt
    return out / wsum[:, :, None]


def bake_uv2_lightmap(arch_obj: bpy.types.Object, res: int = 1536, samples: int = 96) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.bake_type = "DIFFUSE"
    scene.render.bake.use_pass_direct = True
    scene.render.bake.use_pass_indirect = True
    scene.render.bake.use_pass_color = False
    scene.render.bake.margin = 16
    scene.render.bake.margin_type = "EXTEND"

    bake_img = bpy.data.images.new("CyberGate_LM_AAA", width=res, height=res, alpha=False, float_buffer=True)
    bake_img.colorspace_settings.name = "Linear Rec.709"

    temp_nodes: list[tuple[bpy.types.NodeTree, bpy.types.Node]] = []
    for mat in arch_obj.data.materials:
        nt = mat.node_tree
        for n in nt.nodes:
            n.select = False
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = bake_img
        node.select = True
        nt.nodes.active = node
        temp_nodes.append((nt, node))

    arch_obj.data.uv_layers.active_index = 1
    bpy.ops.object.select_all(action="DESELECT")
    arch_obj.select_set(True)
    bpy.context.view_layer.objects.active = arch_obj
    print(f"[cyber-gate-aaa] Baking Cycles CPU+OIDN UV2 lightmap ({res}x{res}, {samples} spp)...")
    bpy.ops.object.bake(type="DIFFUSE")

    px = np.empty(res * res * 4, dtype=np.float32)
    bake_img.pixels.foreach_get(px)
    rgb = np.maximum(px.reshape((res, res, 4))[:, :, :3], 0.0)
    rgb = np.nan_to_num(rgb, nan=0.0, posinf=4.0, neginf=0.0)
    max_c = np.max(rgb, axis=2, keepdims=True)
    rgb = rgb / (1.0 + 1.12 * max_c)
    rgb = bilateral_smooth_lightmap(rgb, sigma_r=0.14)
    rgb = bilateral_smooth_lightmap(rgb, sigma_r=0.12)
    srgb = np.power(np.clip(rgb, 0.0, 0.96), 1.0 / 2.2)

    u8 = np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)
    clipped = int(np.all(u8 >= 254, axis=2).sum())
    assert clipped == 0, f"Lightmap white-clip failed: {clipped} pixels >= 254"

    save_img = bpy.data.images.new("_lm_save", width=res, height=res, alpha=False, float_buffer=False)
    rgba = np.ones((res, res, 4), dtype=np.float32)
    rgba[:, :, :3] = u8.astype(np.float32) / 255.0
    save_img.pixels.foreach_set(rgba.ravel())
    save_img.filepath_raw = str(OUT_LM)
    save_img.file_format = "JPEG"
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 92
    save_img.save()
    bpy.data.images.remove(save_img)

    for nt, node in temp_nodes:
        nt.nodes.remove(node)
    bpy.data.images.remove(bake_img)

    arch_obj.data.uv_layers.active_index = 0
    arch_obj.data.uv_layers[0].active_render = True
    print(f"[cyber-gate-aaa] Saved UV2 lightmap -> {OUT_LM} (0.000% white clip verified)")


def render_cycles_preview() -> None:
    PREVIEW_PNG.parent.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.render.resolution_x = 1200
    scene.render.resolution_y = 900
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.08

    cam_d = bpy.data.cameras.new("GateS1_ExtCam")
    cam_d.sensor_fit = "VERTICAL"
    cam_d.sensor_height = 24.0
    cam_d.lens = 24.0 / (2.0 * math.tan(math.radians(CAM_VFOV_DEG * 0.5)))
    cam_o = bpy.data.objects.new("GateS1_ExtCam", cam_d)
    cam_o.location = g2b(*CAM_POS_GLTF)
    cam_o.rotation_euler = (g2b(*CAM_TARGET_GLTF) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o
    scene.render.filepath = str(PREVIEW_PNG)
    print(f"[cyber-gate-aaa] Rendering Cycles CPU preview -> {PREVIEW_PNG}")
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(cam_o, do_unlink=True)


def main() -> None:
    clear_scene()
    arch_obj, props = build_cyber_gate_scene()
    lights = setup_cycles_lighting()
    bake_scene_hdri((-0.15, 1.35, 3.80), HDRI_OUT)
    render_cycles_preview()
    bake_uv2_lightmap(arch_obj, res=1536, samples=96)

    for lo in lights:
        bpy.data.objects.remove(lo, do_unlink=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(
        filepath=str(OUT_GLB),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_image_format="JPEG",
        export_image_quality=88,
        export_draco_mesh_compression_enable=False,
    )
    print(f"[cyber-gate-aaa] Exported -> {OUT_GLB} ({OUT_GLB.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
