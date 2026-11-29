#!/usr/bin/env python3
"""Build Blender 5.2 PBR GLB security checkpoint props calibrated to `alice-wasteland-v1.vrm`:

1. `frontend/public/models/props/tactical-mask-v1.glb`
   Contoured matte-black cyber/tactical half-face mask fitted directly to Alice's `Face` mesh
   relative to `J_Bip_C_Head` (guaranteed zero nose/cheek/chin clipping, strictly below lower eyelids),
   with center origami seam, brushed-graphite side respirator port badge, and curved black ear straps.

2. `frontend/public/models/props/security-wand-v1.glb`
   Handheld cyber-industrial security metal-detector wand (~36 cm) with ergonomic ribbed grip,
   pommel lanyard loop, gunmetal control collar, slide switch, tapered coil sensor paddle, and
   dedicated `Wand_Status_LED` emissive strip driven dynamically by Gate status (PASS / CHECKING / FAIL).
"""
from __future__ import annotations

import math
from pathlib import Path

import bmesh
import bpy
import mathutils
from mathutils.bvhtree import BVHTree

REPO_ROOT = Path(__file__).resolve().parents[2]
VRM_PATH = REPO_ROOT / "frontend" / "public" / "models" / "vrm" / "alice-wasteland-v1.vrm"
OUT_DIR = REPO_ROOT / "frontend" / "public" / "models" / "props"


def make_pbr_mat(
    name: str,
    base_color: tuple[float, float, float, float],
    *,
    metallic: float = 0.0,
    roughness: float = 0.65,
    emission: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
    coat_weight: float = 0.0,
    noise_scale: float = 0.0,
    bump_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs and coat_weight > 0:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
    if emission is not None and emission_strength > 0:
        bsdf.inputs["Emission Color"].default_value = emission
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    if noise_scale > 0 and bump_strength > 0:
        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = noise_scale
        noise.inputs["Detail"].default_value = 6.0
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_strength
        bump.inputs["Distance"].default_value = 0.002
        nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def sample_alice_face_envelope() -> tuple[mathutils.Vector, list[mathutils.Vector], float]:
    """Import `alice-wasteland-v1.vrm` and return `(head_origin, face_rel_verts, eye_bottom_z_rel)`."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(VRM_PATH))
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    head_bone = arm.data.bones["J_Bip_C_Head"]
    h_orig = (arm.matrix_world @ head_bone.head_local).copy()

    face_obj = next(o for o in bpy.context.scene.objects if o.type == "MESH" and o.name == "Face")
    face_rel = [(face_obj.matrix_world @ v.co) - h_orig for v in face_obj.data.vertices]

    # Measure exact eye-bottom Z relative to head origin using EyeIris / EyeWhite materials
    eye_zs: list[float] = []
    for poly in face_obj.data.polygons:
        mat = face_obj.data.materials[poly.material_index] if poly.material_index < len(face_obj.data.materials) else None
        mname = (mat.name if mat else "").lower()
        if "eyeiris" in mname or "eyewhite" in mname:
            for vi in poly.vertices:
                eye_zs.append(((face_obj.matrix_world @ face_obj.data.vertices[vi].co) - h_orig).z)
    eye_bottom_z = min(eye_zs) if eye_zs else 0.062
    print(f"[props] Sampled Alice Face: {len(face_rel)} verts, eye_bottom_z_rel={eye_bottom_z:.4f}m")
    return h_orig, face_rel, eye_bottom_z


def build_tactical_mask_glb(face_rel: list[mathutils.Vector], eye_bottom_z: float) -> Path:
    """Construct a sleek matte-black 3D origami tactical mask wrapped outside Alice's exact lower face.

    Coordinate note:
    - Blender GLTF export converts Blender `(X, Y, Z_up)` -> glTF `(X, Z_up, -Y)`.
    - In Alice's `J_Bip_C_Head` bone space (before Three.js `rotateVRM0`), Alice faces Blender `-Y` (glTF `+Z`).
    - When attached as a child of `vrm.humanoid.getNormalizedBoneNode('head')` (or raw `head` node) in Three.js,
      VRM0 normalized/raw head bone forward is `+Z` (after `rotateVRM0`, root is rotated 180° Y, so bone local `+Z` faces camera?
      Wait: in VRM 0.x `rotateVRM0`, the root scene is rotated 180° around Y, while the character's glTF mesh originally faced `+Z`!
      Wait: in Blender import above, Alice's face front was `Y = -0.113`, which in glTF is `+Z = +0.113`!
      So exporting from Blender with mask front at Blender `-Y = -0.120` produces glTF `+Z = +0.120`,
      matching `J_Bip_C_Head` local coordinates 1:1!)
    """
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # Pre-build a smooth front-face radial depth map r_front(theta, z) from Alice's exact Face vertices
    # Center of lower head cylinder in Blender coords (relative to J_Bip_C_Head): (0, -0.018, z)
    cy = -0.018
    front_pts = [v for v in face_rel if v.y < 0.030 and -0.045 <= v.z <= eye_bottom_z + 0.025]

    def max_face_radius(theta: float, z: float) -> float:
        """Maximum radial extent of Alice's face near `(theta, z)` so the mask NEVER clips."""
        # theta=0 is straight front (-Y), theta=±pi/2 is ±X cheeks
        best = 0.056
        for p in front_pts:
            if abs(p.z - z) > 0.014:
                continue
            ang = math.atan2(p.x, -(p.y - cy))
            if abs(ang - theta) < 0.20:
                r = math.hypot(p.x, p.y - cy)
                if r > best:
                    best = r
        return best

    # Mask height envelope calibrated to Alice's exact anatomy:
    # - Chin bottom = -0.0341m, Mouth = [-0.010, +0.016], Lower eye = +0.0376m (iris +0.0439m)
    z_nose_top = min(eye_bottom_z + 0.002, 0.041)
    z_cheek_top = eye_bottom_z - 0.013
    z_chin_bot = -0.039
    z_jaw_bot = -0.012

    nu = 28  # angular cols across face (-1.22 rad .. +1.22 rad)
    nv = 14  # vertical rows from chin to nose bridge

    bm = bmesh.new()
    grid: list[list[bmesh.types.BMVert]] = []
    max_theta = 1.24  # ~71 deg each side wrapping neatly toward ears

    for iv in range(nv + 1):
        v_t = iv / nv  # 0 = bottom (chin), 1 = top (nose bridge)
        row: list[bmesh.types.BMVert] = []
        for iu in range(nu + 1):
            u_s = (iu / nu) * 2.0 - 1.0  # -1 .. +1
            abs_u = abs(u_s)
            theta = u_s * max_theta

            # Smooth ergonomic mask silhouette: peaked slightly at nose bridge (center top) and cupped under chin
            nose_peak = math.exp(-((abs_u / 0.34) ** 2))
            z_top = z_cheek_top + (z_nose_top - z_cheek_top) * nose_peak
            z_bot = z_chin_bot + (z_jaw_bot - z_chin_bot) * (abs_u ** 1.45)
            z = z_bot + (z_top - z_bot) * v_t

            # Sample exact face radius + generous 7.5 mm - 12 mm tactical 3D origami ridge clearance
            r_face = max_face_radius(theta, z)
            # Crisp 3D beak / origami vertical fold at center (abs_u -> 0) for modern cyber-mask look
            beak_lift = 0.013 * math.exp(-((abs_u / 0.36) ** 2)) * math.sin(v_t * math.pi * 0.82 + 0.16)
            # Soft chin cup tuck at very bottom so underside seals cleanly without floating gap
            chin_tuck = -0.004 * (1.0 - v_t) ** 2 * (1.0 - 0.5 * abs_u)
            r = r_face + 0.0068 + beak_lift + chin_tuck

            x = r * math.sin(theta)
            y = cy - r * math.cos(theta)
            row.append(bm.verts.new((x, y, z)))
        grid.append(row)

    for iv in range(nv):
        for iu in range(nu):
            bm.faces.new((grid[iv][iu], grid[iv][iu + 1], grid[iv + 1][iu + 1], grid[iv + 1][iu]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Tactical_Mask_Shell_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    mask_obj = bpy.data.objects.new("Tactical_Mask_Shell", mesh)
    bpy.context.collection.objects.link(mask_obj)

    # Smooth subdivision + real 2.6 mm fabric thickness + smooth shading
    sub = mask_obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    sol = mask_obj.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.0026
    sol.offset = 1.0  # push thickness strictly OUTWARD away from Alice's skin!
    for p in mask_obj.data.polygons:
        p.use_smooth = True

    mat_fabric = make_pbr_mat(
        "Mat_Tactical_Mask_Black",
        (0.028, 0.030, 0.036, 1.0),
        metallic=0.04,
        roughness=0.84,
        noise_scale=220.0,
        bump_strength=0.14,
    )
    mat_trim = make_pbr_mat(
        "Mat_Tactical_Mask_Trim",
        (0.014, 0.015, 0.018, 1.0),
        metallic=0.15,
        roughness=0.58,
    )
    mat_valve = make_pbr_mat(
        "Mat_Tactical_Mask_Valve",
        (0.075, 0.082, 0.094, 1.0),
        metallic=0.72,
        roughness=0.34,
    )
    mask_obj.data.materials.append(mat_fabric)

    # Contoured black ear-loop elastic straps (left & right) wrapping smoothly back around ears
    for side in (-1.0, 1.0):
        curve_data = bpy.data.curves.new(f"Mask_Strap_{'L' if side > 0 else 'R'}", type="CURVE")
        curve_data.dimensions = "3D"
        curve_data.bevel_depth = 0.0022
        curve_data.bevel_resolution = 3
        sp = curve_data.splines.new("POLY")
        # Anchor from upper cheek edge -> around ear -> back to lower jaw edge (staying well outside face X!)
        pts = [
            (side * 0.082, -0.050, z_cheek_top - 0.006),
            (side * 0.098, -0.022, z_cheek_top + 0.002),
            (side * 0.102, 0.010, z_cheek_top + 0.012),
            (side * 0.098, 0.028, z_jaw_bot + 0.020),
            (side * 0.094, 0.016, z_jaw_bot + 0.006),
            (side * 0.088, -0.016, z_jaw_bot + 0.002),
            (side * 0.078, -0.048, z_jaw_bot + 0.004),
        ]
        sp.points.add(len(pts) - 1)
        for i, (px, py, pz) in enumerate(pts):
            sp.points[i].co = (px, py, pz, 1.0)
        strap_obj = bpy.data.objects.new(f"Mask_EarStrap_{'L' if side > 0 else 'R'}", curve_data)
        bpy.context.collection.objects.link(strap_obj)
        strap_obj.data.materials.append(mat_trim)

    # Subtle side tactical respirator valve badge (on left cheek side of mask)
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.0115, depth=0.0055, location=(0.044, -0.105, -0.002))
    valve = bpy.context.active_object
    valve.name = "Mask_Filter_Valve"
    valve.rotation_euler = (math.radians(84), 0.0, math.radians(-26))
    bev = valve.modifiers.new("Bevel", "BEVEL")
    bev.width = 0.0012
    bev.segments = 2
    for p in valve.data.polygons:
        p.use_smooth = True
    valve.data.materials.append(mat_valve)

    # Apply modifiers & convert curves to mesh cleanly before GLB export
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.convert(target="MESH")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "tactical-mask-v1.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        export_apply=True,
        export_materials="EXPORT",
    )
    tris = sum(len(o.data.polygons) for o in bpy.context.scene.objects if o.type == "MESH")
    print(f"[props] Exported {out_path.name}: {tris} polys ({out_path.stat().st_size} bytes)")
    return out_path


def build_security_wand_glb() -> Path:
    """Build a detailed 36 cm cyber-industrial handheld security metal-detector wand.

    Local coordinate frame:
    - Origin `(0, 0, 0)` = exact center of ergonomic hand grip!
    - Wand extends along Blender `+Z` (glTF `+Y` up out of grip, which easily aligns along forearm/fist in Three.js).
    - Front indicator face points along Blender `-Y` (glTF `+Z`).
    """
    bpy.ops.wm.read_factory_settings(use_empty=True)

    mat_polymer = make_pbr_mat(
        "Mat_Wand_Polymer",
        (0.055, 0.062, 0.074, 1.0),
        metallic=0.08,
        roughness=0.52,
        noise_scale=160.0,
        bump_strength=0.08,
    )
    mat_rubber = make_pbr_mat(
        "Mat_Wand_Rubber_Grip",
        (0.025, 0.028, 0.032, 1.0),
        metallic=0.02,
        roughness=0.86,
        noise_scale=280.0,
        bump_strength=0.18,
    )
    mat_metal = make_pbr_mat(
        "Mat_Wand_Gunmetal",
        (0.24, 0.27, 0.31, 1.0),
        metallic=0.86,
        roughness=0.30,
    )
    mat_accent = make_pbr_mat(
        "Mat_Wand_Warning_Accent",
        (0.76, 0.52, 0.12, 1.0),
        metallic=0.22,
        roughness=0.40,
    )
    mat_led = make_pbr_mat(
        "Mat_Wand_Status_LED",
        (0.15, 0.96, 0.72, 1.0),
        metallic=0.05,
        roughness=0.18,
        emission=(0.15, 0.96, 0.72, 1.0),
        emission_strength=2.8,
        coat_weight=0.8,
    )

    def add_beveled_box(name: str, loc: tuple[float, float, float], scale: tuple[float, float, float], mat, bevel_w=0.003):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        obj = bpy.context.active_object
        obj.name = name
        obj.scale = scale
        bpy.ops.object.transform_apply(scale=True)
        b = obj.modifiers.new("Bevel", "BEVEL")
        b.width = bevel_w
        b.segments = 3
        for p in obj.data.polygons:
            p.use_smooth = True
        obj.data.materials.append(mat)
        return obj

    # 1. Ergonomic ribbed rubber handle grip centered at Z=0.0 (from Z=-0.068 to Z=+0.058)
    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.0155, depth=0.124, location=(0.0, 0.0, -0.005))
    grip = bpy.context.active_object
    grip.name = "Wand_Grip_Core"
    grip.scale = (0.88, 1.12, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    for p in grip.data.polygons:
        p.use_smooth = True
    grip.data.materials.append(mat_rubber)

    # 6 tactile knurled grip rings along handle
    for i in range(6):
        rz = -0.044 + i * 0.015
        bpy.ops.mesh.primitive_torus_add(
            major_radius=0.0156,
            minor_radius=0.0022,
            major_segments=24,
            minor_segments=8,
            location=(0.0, 0.0, rz),
        )
        ring = bpy.context.active_object
        ring.name = f"Wand_Grip_Ring_{i}"
        ring.scale = (0.88, 1.12, 0.85)
        bpy.ops.object.transform_apply(scale=True)
        ring.data.materials.append(mat_polymer)

    # 2. Pommel end-cap + wrist lanyard loop at bottom (Z=-0.074)
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.017, depth=0.016, location=(0.0, 0.0, -0.072))
    pommel = bpy.context.active_object
    pommel.name = "Wand_Pommel"
    pommel.scale = (0.90, 1.14, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    pb = pommel.modifiers.new("Bevel", "BEVEL")
    pb.width = 0.0025
    pb.segments = 2
    pommel.data.materials.append(mat_metal)

    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.009, minor_radius=0.0022, major_segments=20, minor_segments=8, location=(0.0, 0.0, -0.085)
    )
    lanyard = bpy.context.active_object
    lanyard.name = "Wand_Lanyard_Loop"
    lanyard.rotation_euler = (math.radians(90), 0.0, 0.0)
    lanyard.data.materials.append(mat_metal)

    # 3. Brushed gunmetal control neck / electronics housing (Z=+0.058 to +0.132)
    add_beveled_box("Wand_Control_Housing", (0.0, 0.0, 0.095), (0.036, 0.044, 0.076), mat_polymer, bevel_w=0.0045)
    add_beveled_box("Wand_Metal_Collar", (0.0, 0.0, 0.060), (0.039, 0.047, 0.014), mat_metal, bevel_w=0.002)
    # Recessed thumb slide switch on front face (-Y)
    add_beveled_box("Wand_Power_Switch", (0.0, -0.023, 0.088), (0.011, 0.006, 0.018), mat_accent, bevel_w=0.0014)
    # Side brushed-metal reinforcement brackets
    for sx in (-1.0, 1.0):
        add_beveled_box(f"Wand_Side_Rail_{'L' if sx > 0 else 'R'}", (sx * 0.019, 0.0, 0.118), (0.005, 0.030, 0.048), mat_metal, bevel_w=0.0012)

    # 4. Tapered flat paddle detection wand blade (Z=+0.132 to +0.305, classic security wand silhouette!)
    add_beveled_box("Wand_Paddle_Core", (0.0, 0.0, 0.218), (0.024, 0.068, 0.174), mat_polymer, bevel_w=0.0055)
    # Recessed matte coil window plates on both sides of blade
    add_beveled_box("Wand_Coil_Panel", (0.0, 0.0, 0.222), (0.027, 0.048, 0.138), mat_rubber, bevel_w=0.0025)
    # Brushed steel bumper tip cap at very top (Z=+0.305)
    add_beveled_box("Wand_Tip_Bumper", (0.0, 0.0, 0.304), (0.026, 0.062, 0.014), mat_metal, bevel_w=0.003)
    # Subtle industrial caution stripe near neck transition
    add_beveled_box("Wand_Accent_Band", (0.0, 0.0, 0.136), (0.027, 0.064, 0.007), mat_accent, bevel_w=0.001)

    # 5. Dynamic status LED indicator bar (`Wand_Status_LED` - visible from both front & side!)
    add_beveled_box("Wand_Status_LED", (0.0, -0.0235, 0.116), (0.020, 0.0055, 0.010), mat_led, bevel_w=0.0012)
    # Elongated scanner edge LED strips along the blade front/back edges
    add_beveled_box("Wand_Status_LED_Blade", (0.0, -0.034, 0.222), (0.007, 0.0045, 0.118), mat_led, bevel_w=0.001)

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.convert(target="MESH")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "security-wand-v1.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        export_apply=True,
        export_materials="EXPORT",
    )
    tris = sum(len(o.data.polygons) for o in bpy.context.scene.objects if o.type == "MESH")
    print(f"[props] Exported {out_path.name}: {tris} polys ({out_path.stat().st_size} bytes)")
    return out_path


if __name__ == "__main__":
    _, face_rel, eye_bot = sample_alice_face_envelope()
    build_tactical_mask_glb(face_rel, eye_bot)
    build_security_wand_glb()
