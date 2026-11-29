#!/usr/bin/env python3
"""AAA Ruggedized Brushed-Metal 3D Industrial Monitor (`industrial-monitor-v2.glb`, v3 AAA).

Uses photo-scanned CC0 `metal_plate_02` weathered gunmetal armor + `Metal049A` brushed titanium-steel:
- Grounded dual-yoke pedestal with rubber vibration-isolation pads
- Deep beveled sun/glare hood visor framing the 4:3 OLED pane
- Corner rubber shock bumpers, machined Torx/hex bezel bolts, knurled rotary dials & acoustic louvers
- Rear aluminum heatsink fins, coaxial BNC telemetry jacks & curved armored umbilical cable
- Dedicated `Industrial_Monitor_Screen` flat 4:3 mesh with exact upright [0,1]x[0,1] glTF UVs & +Z normal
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
OUT_GLB = REPO_ROOT / "frontend" / "public" / "models" / "factory" / "industrial-monitor-v2.glb"

SCREEN_W = 0.360
SCREEN_H = 0.270
SCREEN_CX = -0.022
SCREEN_CY = 0.190
CAB_W = 0.448
CAB_H = 0.326
CAB_D = 0.148
CAB_Y_BOT = 0.024
CAB_Y_MID = CAB_Y_BOT + CAB_H * 0.5
CAB_Y_TOP = CAB_Y_BOT + CAB_H
CAB_Z_FRONT = CAB_D * 0.5
CAB_Z_BACK = -CAB_D * 0.5
SCREEN_Z = CAB_Z_FRONT - 0.006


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


def _box_uv(bm: bmesh.types.BMesh, uv_scale: float = 2.4) -> None:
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


def add_box(
    bm: bmesh.types.BMesh,
    center_g: tuple[float, float, float],
    size_g: tuple[float, float, float],
    mat_idx: int,
    *,
    bevel: float = 0.004,
    rot_x_deg: float = 0.0,
) -> None:
    sx, sy, sz = size_g
    sub = bmesh.new()
    bmesh.ops.create_cube(sub, size=1.0)
    bmesh.ops.scale(sub, vec=Vector((sx, sz, sy)), verts=sub.verts)
    if bevel > 0 and min(sx, sy, sz) > bevel * 2.4:
        bmesh.ops.bevel(sub, geom=list(sub.edges), offset=bevel, segments=2, profile=0.5, affect="EDGES", clamp_overlap=True)
    _box_uv(sub)
    rot = Euler((math.radians(rot_x_deg), 0.0, 0.0), "XYZ").to_matrix().to_4x4()
    bmesh.ops.transform(sub, matrix=Matrix.Translation(g2b(*center_g)) @ rot, verts=sub.verts)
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
    segments: int = 20,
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
    bmesh.ops.transform(sub, matrix=Matrix.Translation(g2b(*center_g)) @ rot, verts=sub.verts)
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


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)

    mat_gunmetal = make_mat(
        "Mat_Mon_ArmorGunmetal",
        diff=V2_TEX / "armor_steel_diff.jpg",
        nor=V2_TEX / "armor_steel_nor.jpg",
        rough=V2_TEX / "armor_steel_rough.jpg",
        metallic=0.88,
        normal_strength=0.68,
    )
    mat_steel = make_mat(
        "Mat_Mon_BrushedTitanium",
        diff=V2_TEX / "brushed_steel_diff.jpg",
        nor=V2_TEX / "armor_steel_nor.jpg",
        rough=V2_TEX / "brushed_steel_rough.jpg",
        metallic=0.92,
        normal_strength=0.52,
    )
    mat_rubber = make_mat(
        "Mat_Mon_RubberBumper",
        diff=CC0_TEX / "rubber_tiles" / "rubber_tiles_Diffuse.jpg",
        nor=CC0_TEX / "rubber_tiles" / "rubber_tiles_nor_gl.jpg",
        rough=CC0_TEX / "rubber_tiles" / "rubber_tiles_Rough.jpg",
        metallic=0.0,
        normal_strength=0.55,
    )
    mat_led_cyan = make_mat("Mat_Mon_LED_Cyan", base_color=(0.08, 0.84, 0.96), roughness=0.16, emissive_color=(0.10, 0.90, 1.0), emissive_strength=2.6)
    mat_led_amber = make_mat("Mat_Mon_LED_Amber", base_color=(0.94, 0.68, 0.16), roughness=0.18, emissive_color=(1.00, 0.82, 0.24), emissive_strength=2.2)
    mat_screen = make_mat(
        "Mat_Mon_Screen",
        diff=V2_TEX / "monitor_standby_oled.jpg",
        roughness=0.18,
        metallic=0.02,
        emissive=V2_TEX / "monitor_standby_oled.jpg",
        emissive_strength=0.90,
    )

    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")

    # 1. Grounded heavy machined base flange & vibration-isolation feet (y = 0.000 .. 0.024)
    add_box(bm, (0.0, 0.010, 0.0), (0.330, 0.016, 0.128), mat_idx=0, bevel=0.003)
    for fx in (-0.142, 0.142):
        for fz in (-0.048, 0.048):
            add_box(bm, (fx, 0.003, fz), (0.036, 0.006, 0.028), mat_idx=2, bevel=0.001)
            add_cyl(bm, (fx, 0.020, fz), 0.006, 0.006, mat_idx=1, axis="y", segments=6)
    # Dual machined tilt yoke brackets with pivot bolts
    for yx in (-0.132, 0.132):
        add_box(bm, (yx, 0.022, -0.006), (0.026, 0.018, 0.092), mat_idx=1, bevel=0.002)
        add_cyl(bm, (yx, 0.028, 0.026), 0.007, 0.010, mat_idx=1, axis="z", segments=6)

    # 2. Ruggedized armored broadcast monitor enclosure
    add_box(bm, (0.0, CAB_Y_MID, -0.006), (CAB_W, CAB_H, CAB_D - 0.014), mat_idx=0, bevel=0.007)
    # Chamfered machined titanium front screen bezel
    add_chamfered_bezel(
        bm, SCREEN_CX, SCREEN_CY, SCREEN_W, SCREEN_H,
        SCREEN_W + 0.026, SCREEN_H + 0.026, CAB_Z_FRONT + 0.003, SCREEN_Z, 0.007, mat_idx=1,
    )
    # Deep cinema/industrial anti-glare hood visor protruding gently around top & sides of screen
    add_box(bm, (SCREEN_CX, CAB_Y_TOP - 0.006, CAB_Z_FRONT + 0.018), (SCREEN_W + 0.032, 0.012, 0.040), mat_idx=0, bevel=0.002)
    add_box(bm, (SCREEN_CX - SCREEN_W * 0.5 - 0.014, SCREEN_CY + 0.036, CAB_Z_FRONT + 0.014), (0.010, SCREEN_H * 0.72, 0.030), mat_idx=0, bevel=0.002)
    add_box(bm, (SCREEN_CX + SCREEN_W * 0.5 + 0.014, SCREEN_CY + 0.036, CAB_Z_FRONT + 0.014), (0.010, SCREEN_H * 0.72, 0.030), mat_idx=0, bevel=0.002)

    # Corner shock-absorber rubber bumpers + stainless corner Torx screws
    for cx in (-CAB_W * 0.5 + 0.014, CAB_W * 0.5 - 0.014):
        for cy in (CAB_Y_BOT + 0.014, CAB_Y_TOP - 0.014):
            add_box(bm, (cx, cy, 0.002), (0.038, 0.038, CAB_D + 0.008), mat_idx=2, bevel=0.005)
            add_cyl(bm, (cx * 0.94, cy, CAB_Z_FRONT + 0.006), 0.0045, 0.005, mat_idx=1, axis="z", segments=6)

    # Right-side brushed-titanium control fascia: knurled rotary dials, tally LEDs & micro-speaker louvers
    fascia_x = 0.188
    add_box(bm, (fascia_x, CAB_Y_MID, CAB_Z_FRONT - 0.001), (0.028, 0.264, 0.008), mat_idx=1, bevel=0.002)
    add_cyl(bm, (fascia_x, CAB_Y_MID + 0.072, CAB_Z_FRONT + 0.009), 0.010, 0.016, mat_idx=1, axis="z", segments=24)
    add_cyl(bm, (fascia_x, CAB_Y_MID + 0.034, CAB_Z_FRONT + 0.009), 0.009, 0.014, mat_idx=0, axis="z", segments=24)
    add_box(bm, (fascia_x, CAB_Y_MID - 0.012, CAB_Z_FRONT + 0.005), (0.014, 0.007, 0.006), mat_idx=3, bevel=0.001)
    add_box(bm, (fascia_x, CAB_Y_MID - 0.028, CAB_Z_FRONT + 0.005), (0.014, 0.007, 0.006), mat_idx=4, bevel=0.001)
    for si in range(6):
        add_box(bm, (fascia_x, CAB_Y_MID - 0.056 - si * 0.011, CAB_Z_FRONT + 0.003), (0.018, 0.0035, 0.004), mat_idx=0, bevel=0.0005)

    # Heavy top machined roll-bar handle & rear cooling fins + BNC jacks + curved umbilical power cable!
    add_box(bm, (0.0, CAB_Y_TOP + 0.022, -0.008), (0.24, 0.011, 0.022), mat_idx=1, bevel=0.003)
    for hx in (-0.104, 0.104):
        add_box(bm, (hx, CAB_Y_TOP + 0.010, -0.008), (0.018, 0.022, 0.024), mat_idx=0, bevel=0.002)
    for fx in np.linspace(-0.145, 0.145, 13):
        add_box(bm, (float(fx), CAB_Y_MID + 0.015, CAB_Z_BACK - 0.005), (0.006, 0.19, 0.014), mat_idx=1, bevel=0.001)
    # Coaxial BNC video connectors on lower rear backplate + curving braided armored cable down to conveyor deck
    for bx in (-0.06, -0.02, 0.02):
        add_cyl(bm, (bx, CAB_Y_BOT + 0.044, CAB_Z_BACK - 0.010), 0.008, 0.018, mat_idx=1, axis="z", segments=14)
    add_cable_tube(
        bm,
        [
            (-0.02, CAB_Y_BOT + 0.044, CAB_Z_BACK - 0.014),
            (-0.02, CAB_Y_BOT + 0.036, CAB_Z_BACK - 0.056),
            (-0.01, CAB_Y_BOT + 0.006, CAB_Z_BACK - 0.072),
            (0.01, 0.005, CAB_Z_BACK - 0.048),
        ],
        radius=0.0085,
        mat_idx=2,
        segs=10,
    )

    bmesh_to_obj("Industrial_Monitor_Chassis", bm, [mat_gunmetal, mat_steel, mat_rubber, mat_led_cyan, mat_led_amber])

    # 3. Dedicated Flat 4:3 Screen Mesh (`Industrial_Monitor_Screen`) with glTF-compensated upright [0,1] UVs & +Z normal
    bms = bmesh.new()
    uvs = bms.loops.layers.uv.new("UVMap")
    hw, hh = SCREEN_W * 0.5, SCREEN_H * 0.5
    v_bl = bms.verts.new(g2b(SCREEN_CX - hw, SCREEN_CY - hh, SCREEN_Z + 0.0008))
    v_br = bms.verts.new(g2b(SCREEN_CX + hw, SCREEN_CY - hh, SCREEN_Z + 0.0008))
    v_tr = bms.verts.new(g2b(SCREEN_CX + hw, SCREEN_CY + hh, SCREEN_Z + 0.0008))
    v_tl = bms.verts.new(g2b(SCREEN_CX - hw, SCREEN_CY + hh, SCREEN_Z + 0.0008))
    face = bms.faces.new((v_bl, v_br, v_tr, v_tl))
    face.material_index = 0
    face.smooth = False
    uv_coords = [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]
    for lp, (u, v) in zip(face.loops, uv_coords):
        lp[uvs].uv = (u, v)
    bms.normal_update()
    assert face.normal.y < -0.99, f"Unexpected screen normal in Blender space: {face.normal}"
    bmesh_to_obj("Industrial_Monitor_Screen", bms, [mat_screen])

    OUT_GLB.parent.mkdir(parents=True, exist_ok=True)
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
        export_image_quality=90,
        export_draco_mesh_compression_enable=False,
    )
    print(f"[industrial-monitor-v3-aaa] Exported -> {OUT_GLB} ({OUT_GLB.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
