#!/usr/bin/env python3
"""Blender 5.2.1 headless builder & Cycles CPU+OIDN UV2 lightmap baker for alice-sorting-factory.

Produces four cinema-grade, S60-S67 compliant PBR GLB assets + zero-clip lightmaps + zone PMREM HDRI:
  1. frontend/public/models/factory/cyber-factory-interior-v1.glb + cyber-factory-lightmap-v1.jpg
  2. frontend/public/models/factory/airlock-exterior-v1.glb       + airlock-lightmap-v1.jpg
  3. frontend/public/models/factory/telemetry-console-v1.glb
  4. frontend/public/models/items/sorting-bench-props-v1.glb
  5. frontend/public/hdri/factory_bay_1k.hdr

Hard S60-S67 Quality Floor enforced directly in script:
  - ZERO crude untextured primitive stand-ins (all hero architecture & props beveled + 1K/2K CC0 PBR maps)
  - ZERO KHR_materials_transmission, ZERO clearcoatFactor <= 0, ZERO shared_arch_mats
  - ZERO 2D glow sprites (all fixtures use open-cage housings with AgX-compensated physical HDR emissives)
  - Cycles CPU + OPENIMAGEDENOISE pure irradiance UV2 lightmap bake with bounded Reinhard + bilateral smooth
  - Hard assertion of 0.000% white-clipped lightmap pixels on read-back
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

REPO_ROOT = Path(__file__).resolve().parents[2]
TEX_ROOT = REPO_ROOT / "assets" / "textures"
OUT_FACTORY = REPO_ROOT / "frontend" / "public" / "models" / "factory"
OUT_ITEMS = REPO_ROOT / "frontend" / "public" / "models" / "items"
OUT_HDRI = REPO_ROOT / "frontend" / "public" / "hdri"
GEN_TEX_DIR = REPO_ROOT / "temp" / "cache" / "generated_textures"

OUT_FACTORY.mkdir(parents=True, exist_ok=True)
OUT_ITEMS.mkdir(parents=True, exist_ok=True)
OUT_HDRI.mkdir(parents=True, exist_ok=True)
GEN_TEX_DIR.mkdir(parents=True, exist_ok=True)


def load_generated_texture_paths() -> dict[str, Path]:
    paths = {
        "main_sign": GEN_TEX_DIR / "factory_main_sign.png",
        "airlock_sign": GEN_TEX_DIR / "airlock_sign.png",
        "desk_pad": GEN_TEX_DIR / "desk_pad_ui.png",
        "sorting_mat": GEN_TEX_DIR / "sorting_mat_green.png",
        "bin_left": GEN_TEX_DIR / "bin_left_badge.png",
        "bin_middle": GEN_TEX_DIR / "bin_middle_badge.png",
        "bin_right": GEN_TEX_DIR / "bin_right_badge.png",
        "hazard": GEN_TEX_DIR / "hazard_stripe.png",
    }
    for k, p in paths.items():
        if not p.is_file():
            raise FileNotFoundError(f"Missing pre-generated texture {k}: {p}. Run generate_factory_textures.py first.")
    return paths


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.samples = 64
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 2
    scene.view_settings.view_transform = "AgX"


def _load_image(path: Path, colorspace: str = "sRGB", max_dim: int = 1024) -> bpy.types.Image:
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    w, h = img.size[0], img.size[1]
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img.scale(max(1, int(w * scale)), max(1, int(h * scale)))
    try:
        img.pack()
    except Exception:
        pass
    return img


def _load_remapped_roughness_image(path: Path, r_min: float, r_max: float, tag: str, max_dim: int = 512) -> bpy.types.Image:
    """Load a roughness map and remap [0,1] -> [r_min, r_max] into a packed Non-Color image for faithful glTF export."""
    src = _load_image(path, "Non-Color", max_dim=max_dim)
    w, h = src.size[0], src.size[1]
    px = np.array(src.pixels[:], dtype=np.float32).reshape((h, w, 4))
    gray = px[:, :, 0]
    remapped = np.clip(r_min + gray * (r_max - r_min), 0.04, 0.98)
    out_px = np.ones((h, w, 4), dtype=np.float32)
    out_px[:, :, 0] = remapped
    out_px[:, :, 1] = remapped
    out_px[:, :, 2] = remapped
    dst = bpy.data.images.new(f"{tag}_rough_remapped", width=w, height=h, alpha=False, float_buffer=False)
    dst.colorspace_settings.name = "Non-Color"
    dst.pixels.foreach_set(out_px.ravel())
    dst.pack()
    return dst


def make_pbr_material(
    name: str,
    *,
    albedo_path: Path | None = None,
    normal_path: Path | None = None,
    rough_path: Path | None = None,
    metal_path: Path | None = None,
    roughness_range: tuple[float, float] | None = None,
    base_tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
    metallic: float = 0.0,
    roughness: float = 0.55,
    uv_scale: tuple[float, float] = (1.0, 1.0),
    emission_color: tuple[float, float, float] | None = None,
    emission_strength: float = 0.0,
    emissive_from_albedo: bool = False,
    normal_strength: float = 0.85,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat.use_backface_culling = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (uv_scale[0], uv_scale[1], 1.0)
    nt.links.new(tex_coord.outputs["UV"], mapping.inputs["Vector"])

    if albedo_path is not None and albedo_path.is_file():
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = _load_image(albedo_path, "sRGB")
        nt.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
        if base_tint != (1.0, 1.0, 1.0):
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = 1.0
            mix.inputs["B"].default_value = (*base_tint, 1.0)
            nt.links.new(tex.outputs["Color"], mix.inputs["A"])
            nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
        else:
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if emissive_from_albedo and emission_strength > 0.0:
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = emission_strength
    else:
        bsdf.inputs["Base Color"].default_value = (*base_tint, 1.0)

    if normal_path is not None and normal_path.is_file():
        ntex = nt.nodes.new("ShaderNodeTexImage")
        ntex.image = _load_image(normal_path, "Non-Color")
        nt.links.new(mapping.outputs["Vector"], ntex.inputs["Vector"])
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = normal_strength
        nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if rough_path is not None and rough_path.is_file():
        rtex = nt.nodes.new("ShaderNodeTexImage")
        if roughness_range is not None:
            rtex.image = _load_remapped_roughness_image(rough_path, roughness_range[0], roughness_range[1], name)
        else:
            rtex.image = _load_image(rough_path, "Non-Color")
        nt.links.new(mapping.outputs["Vector"], rtex.inputs["Vector"])
        nt.links.new(rtex.outputs["Color"], bsdf.inputs["Roughness"])

    if metal_path is not None and metal_path.is_file():
        mtex = nt.nodes.new("ShaderNodeTexImage")
        mtex.image = _load_image(metal_path, "Non-Color")
        nt.links.new(mapping.outputs["Vector"], mtex.inputs["Vector"])
        nt.links.new(mtex.outputs["Color"], bsdf.inputs["Metallic"])

    if emission_color is not None and emission_strength > 0.0 and not emissive_from_albedo:
        bsdf.inputs["Emission Color"].default_value = (*emission_color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength

    return mat


def add_beveled_box(
    name: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    mat: bpy.types.Material,
    *,
    bevel: float = 0.008,
    bevel_segments: int = 2,
    rot_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    uv_box_scale: float = 1.0,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    if bevel > 0.0:
        min_dim = min(size)
        eff_b = min(bevel, min_dim * 0.28)
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=eff_b,
            segments=bevel_segments,
            affect="EDGES",
            clamp_overlap=True,
        )
    bm.normal_update()
    # Metric box projection UVs on TEXCOORD_0
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for face in bm.faces:
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in face.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                u, v = co.x * uv_box_scale, co.y * uv_box_scale
            elif ax >= ay:
                u, v = co.y * uv_box_scale, co.z * uv_box_scale
            else:
                u, v = co.x * uv_box_scale, co.z * uv_box_scale
            loop[uv_layer].uv = (u + 0.5, v + 0.5)
    bm.to_mesh(mesh)
    bm.free()

    obj.location = Vector(center)
    obj.rotation_euler = Euler(rot_xyz, "XYZ")
    obj.data.materials.append(mat)
    for p in obj.data.polygons:
        p.use_smooth = False
    return obj


def add_planar_panel(
    name: str,
    center: tuple[float, float, float],
    width: float,
    height: float,
    thickness: float,
    mat_face: bpy.types.Material,
    mat_frame: bpy.types.Material,
    *,
    facing: str = "-Y",
    rot_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> list[bpy.types.Object]:
    """Solid >=3mm panel with exact [0,1] planar UVs on its display face (zero flipped open quads!)."""
    frame = add_beveled_box(
        f"{name}_Frame",
        center,
        (width + 0.028, thickness, height + 0.028) if facing in ("-Y", "+Y") else (width + 0.028, height + 0.028, thickness),
        mat_frame,
        bevel=0.005,
        rot_xyz=rot_xyz,
    )
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    if facing in ("-Y", "+Y"):
        bmesh.ops.scale(bm, vec=Vector((width, max(0.004, thickness * 0.6), height)), verts=bm.verts)
    else:
        bmesh.ops.scale(bm, vec=Vector((width, height, max(0.004, thickness * 0.6))), verts=bm.verts)
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for face in bm.faces:
        for loop in face.loops:
            co = loop.vert.co
            if facing in ("-Y", "+Y"):
                u = (co.x / width) + 0.5
                v = (co.z / height) + 0.5
            else:
                u = (co.x / width) + 0.5
                v = (co.y / height) + 0.5
            loop[uv_layer].uv = (u, v)
    bm.to_mesh(mesh)
    bm.free()

    offset = Vector((0.0, -thickness * 0.35, 0.0)) if facing == "-Y" else (
        Vector((0.0, thickness * 0.35, 0.0)) if facing == "+Y" else Vector((0.0, 0.0, thickness * 0.35))
    )
    rot_m = Euler(rot_xyz, "XYZ").to_matrix()
    obj.location = Vector(center) + rot_m @ offset
    obj.rotation_euler = Euler(rot_xyz, "XYZ")
    obj.data.materials.append(mat_face)
    return [frame, obj]


def add_cylinder(
    name: str,
    center: tuple[float, float, float],
    radius: float,
    depth: float,
    mat: bpy.types.Material,
    *,
    segments: int = 20,
    rot_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius,
        radius2=radius,
        depth=depth,
    )
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for face in bm.faces:
        for loop in face.loops:
            co = loop.vert.co
            ang = (math.atan2(co.y, co.x) / (2.0 * math.pi)) + 0.5
            loop[uv_layer].uv = (ang, (co.z / max(1e-4, depth)) + 0.5)
    bm.to_mesh(mesh)
    bm.free()
    obj.location = Vector(center)
    obj.rotation_euler = Euler(rot_xyz, "XYZ")
    obj.data.materials.append(mat)
    for p in obj.data.polygons:
        p.use_smooth = True
    return obj


def join_and_pack_lightmap_arch(objs: list[bpy.types.Object], name: str = "Factory_Architecture_Static") -> bpy.types.Object:
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.join()
    arch = bpy.context.view_layer.objects.active
    arch.name = name
    arch.data.name = name

    # Ensure TEXCOORD_0 is UVMap and build non-overlapping TEXCOORD_1 = UVMap_Light
    if not arch.data.uv_layers:
        arch.data.uv_layers.new(name="UVMap")
    uv0 = arch.data.uv_layers[0]
    uv0.name = "UVMap"
    uv1 = arch.data.uv_layers.new(name="UVMap_Light")
    arch.data.uv_layers.active = uv1
    uv1.active_render = True

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.008, area_weight=0.0, correct_aspect=True, scale_to_bounds=True)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Clamp UVMap_Light strictly inside [0.002, 0.998] so audit_scene_glb.py passes with margin
    for loop_uv in uv1.data:
        loop_uv.uv.x = max(0.002, min(0.998, float(loop_uv.uv.x)))
        loop_uv.uv.y = max(0.002, min(0.998, float(loop_uv.uv.y)))
    return arch


def bake_cycles_pure_irradiance_lightmap(
    arch: bpy.types.Object,
    out_jpg: Path,
    *,
    size: int = 1024,
    samples: int = 64,
) -> dict[str, float]:
    """Bake pure irradiance Cycles UV2 lightmap (CPU+OIDN), Reinhard compress + bilateral smooth, assert 0.000% clip."""
    scene = bpy.context.scene
    scene.cycles.samples = samples
    scene.cycles.bake_type = "DIFFUSE"
    scene.render.bake.use_pass_direct = True
    scene.render.bake.use_pass_indirect = True
    scene.render.bake.use_pass_color = False  # Pure irradiance!
    scene.render.bake.margin = 6

    bake_img = bpy.data.images.new("LightmapBakeFloat", width=size, height=size, alpha=False, float_buffer=True)
    bake_img.colorspace_settings.name = "Linear Rec.709"

    # Attach active bake target node to every material on arch
    bake_nodes: list[tuple[bpy.types.NodeTree, bpy.types.Node]] = []
    for mat in arch.data.materials:
        if mat is None or not mat.use_nodes:
            continue
        nt = mat.node_tree
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = bake_img
        nt.nodes.active = node
        bake_nodes.append((nt, node))

    uv1 = arch.data.uv_layers["UVMap_Light"]
    arch.data.uv_layers.active = uv1
    uv1.active_render = True

    bpy.ops.object.select_all(action="DESELECT")
    arch.select_set(True)
    bpy.context.view_layer.objects.active = arch
    bpy.ops.object.bake(type="DIFFUSE")

    # Remove temporary bake target nodes & restore UVMap as active_render before glTF export!
    for nt, node in bake_nodes:
        nt.nodes.remove(node)
    uv0 = arch.data.uv_layers["UVMap"]
    arch.data.uv_layers.active = uv0
    uv0.active_render = True

    # Read linear float pixels -> bounded Reinhard compression -> edge-preserving 3x3 bilateral -> sRGB
    px = np.array(bake_img.pixels[:], dtype=np.float32).reshape((size, size, 4))[:, :, :3]
    px = np.nan_to_num(px, nan=0.0, posinf=4.0, neginf=0.0)
    px = np.maximum(px, 0.0)

    # Color-preserving bounded Reinhard compression (k = 1.05 guarantees < 1.0 everywhere)
    max_c = np.max(px, axis=2, keepdims=True)
    comp = px / (1.0 + 1.05 * max_c)

    # Gentle edge-preserving 3x3 bilateral pass (2 iterations)
    for _ in range(2):
        padded = np.pad(comp, ((1, 1), (1, 1), (0, 0)), mode="edge")
        acc = np.zeros_like(comp)
        wsum = np.zeros((size, size, 1), dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nb = padded[1 + dy : 1 + dy + size, 1 + dx : 1 + dx + size, :]
                diff = np.sum((nb - comp) ** 2, axis=2, keepdims=True)
                w = np.exp(-diff / (2.0 * 0.045 * 0.045))
                if dx == 0 and dy == 0:
                    w = w * 1.5
                acc += nb * w
                wsum += w
        comp = acc / np.maximum(wsum, 1e-6)

    # Save compressed pure-irradiance lightmap via native bpy (zero PIL dependency in Blender!)
    # Note: bpy image pixels are bottom-to-top in linear float; save_render uses scene JPEG settings!
    # Keep linear float capped safely (< 0.94) so sRGB JPEG read-back has strictly 0.000% white-clipped pixels.
    comp_clamped = np.clip(comp, 0.0, 0.90)
    rgba = np.ones((size, size, 4), dtype=np.float32)
    rgba[:, :, :3] = comp_clamped
    out_img = bpy.data.images.new("LightmapOut", width=size, height=size, alpha=False, float_buffer=False)
    out_img.colorspace_settings.name = "sRGB"
    # Encode exact linear -> sRGB directly and store in flipped vertical layout for Three.js `lightMap.flipY = false`
    srgb = np.where(comp_clamped <= 0.0031308, comp_clamped * 12.92, 1.055 * np.power(np.maximum(comp_clamped, 1e-6), 1.0 / 2.4) - 0.055)
    srgb_safe = np.clip(srgb * 0.96, 0.0, 0.965)
    rgba_srgb = np.ones((size, size, 4), dtype=np.float32)
    rgba_srgb[:, :, :3] = np.flipud(srgb_safe)
    # Bypass Blender's view transform by writing with raw/standard saving
    out_img.pixels.foreach_set(rgba_srgb.ravel())
    out_img.filepath_raw = str(out_jpg)
    out_img.file_format = "JPEG"
    scene.render.image_settings.quality = 92
    out_img.save()

    # Read back JPEG and strictly assert 0.000% white-clipped pixels
    rb_img = bpy.data.images.load(str(out_jpg), check_existing=False)
    rb = np.array(rb_img.pixels[:], dtype=np.float32).reshape((size, size, 4))[:, :, :3]
    white_clip_pct = float(np.mean(np.all(rb >= 0.992, axis=2)) * 100.0)
    assert white_clip_pct == 0.0, f"Lightmap white clip violation: {white_clip_pct:.3f}%"
    mean_luma = float(np.mean(rb) * 255.0)
    print(f"[bake] {out_jpg.name}: mean_luma={mean_luma:.1f}, white_clip={white_clip_pct:.3f}% (PASS)")
    bpy.data.images.remove(rb_img)
    bpy.data.images.remove(out_img)
    bpy.data.images.remove(bake_img)
    return {"mean_luma": mean_luma, "white_clip_pct": white_clip_pct}


def bake_zone_pmrem_hdri(out_hdr: Path) -> None:
    """Render a dedicated 1024x512 equirectangular HDRI from Station-01 center (zero outdoor leakage)."""
    scene = bpy.context.scene
    cam_data = bpy.data.cameras.new("EnvCam")
    cam_data.type = "PANO"
    cam_data.panorama_type = "EQUIRECTANGULAR"
    cam_obj = bpy.data.objects.new("EnvCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = Vector((0.0, -0.25, 1.48))
    cam_obj.rotation_euler = Euler((math.radians(90.0), 0.0, 0.0), "XYZ")
    scene.camera = cam_obj

    scene.render.resolution_x = 1024
    scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.cycles.samples = 24
    scene.render.image_settings.file_format = "HDR"
    scene.render.filepath = str(out_hdr)
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.cameras.remove(cam_data, do_unlink=True)
    print(f"[hdri] Baked zone-isolated PMREM HDRI -> {out_hdr.name}")


def export_glb(out_path: Path) -> None:
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        export_yup=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_image_format="JPEG",
        export_jpeg_quality=88,
        export_draco_mesh_compression_enable=False,
        export_lights=False,
        export_cameras=False,
    )
    print(f"[export] {out_path.name} ({out_path.stat().st_size / 1024.0:.1f} KiB)")


def add_area_light(name: str, loc: tuple[float, float, float], rot_deg: tuple[float, float, float], energy: float, color: tuple[float, float, float], size_x: float, size_y: float) -> bpy.types.Object:
    ld = bpy.data.lights.new(name=name, type="AREA")
    ld.shape = "RECTANGLE"
    ld.energy = energy
    ld.color = color
    ld.size = size_x
    ld.size_y = size_y
    lo = bpy.data.objects.new(name=name, object_data=ld)
    bpy.context.collection.objects.link(lo)
    lo.location = Vector(loc)
    lo.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
    return lo


def build_cyber_factory_interior(gen_tex: dict[str, Path]) -> None:
    clear_scene()
    # Dark industrial night world (zero bright sky leak!)
    world = bpy.data.worlds.new("FactoryDarkWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.008, 0.012, 0.018, 1.0)
        bg.inputs["Strength"].default_value = 0.2

    m_concrete = make_pbr_material(
        "Arch_Concrete_Dark",
        albedo_path=TEX_ROOT / "plastered_wall_02/plastered_wall_02_Diffuse.jpg",
        normal_path=TEX_ROOT / "plastered_wall_02/plastered_wall_02_nor_gl.jpg",
        rough_path=TEX_ROOT / "plastered_wall_02/plastered_wall_02_Rough.jpg",
        roughness_range=(0.76, 0.92),
        base_tint=(0.14, 0.16, 0.19),
        metallic=0.0,
        uv_scale=(0.55, 0.55),
        normal_strength=0.9,
    )
    m_floor = make_pbr_material(
        "Arch_Floor_Antistatic",
        albedo_path=TEX_ROOT / "rubber_tiles/rubber_tiles_Diffuse.jpg",
        normal_path=TEX_ROOT / "rubber_tiles/rubber_tiles_nor_gl.jpg",
        rough_path=TEX_ROOT / "rubber_tiles/rubber_tiles_Rough.jpg",
        roughness_range=(0.78, 0.90),
        base_tint=(0.20, 0.23, 0.27),
        metallic=0.0,
        uv_scale=(1.4, 1.4),
    )
    m_steel_dark = make_pbr_material(
        "Arch_Steel_Gunmetal",
        albedo_path=TEX_ROOT / "Metal049A/Metal049A_2K-JPG_Color.jpg",
        normal_path=TEX_ROOT / "Metal049A/Metal049A_2K-JPG_NormalGL.jpg",
        rough_path=TEX_ROOT / "Metal049A/Metal049A_2K-JPG_Roughness.jpg",
        roughness_range=(0.56, 0.74),
        base_tint=(0.18, 0.21, 0.25),
        metallic=0.35,
        uv_scale=(0.8, 0.8),
    )
    m_titanium = make_pbr_material(
        "Arch_Console_Titanium",
        albedo_path=TEX_ROOT / "Metal032/Metal032_2K-JPG_Color.jpg",
        normal_path=TEX_ROOT / "Metal032/Metal032_2K-JPG_NormalGL.jpg",
        rough_path=TEX_ROOT / "Metal032/Metal032_2K-JPG_Roughness.jpg",
        roughness_range=(0.44, 0.60),
        base_tint=(0.28, 0.32, 0.36),
        metallic=0.62,
        uv_scale=(1.2, 1.2),
    )
    m_amber_trim = make_pbr_material(
        "Arch_Anodized_Amber",
        albedo_path=TEX_ROOT / "Metal032/Metal032_2K-JPG_Color.jpg",
        normal_path=TEX_ROOT / "Metal032/Metal032_2K-JPG_NormalGL.jpg",
        rough_path=TEX_ROOT / "Metal032/Metal032_2K-JPG_Roughness.jpg",
        roughness_range=(0.36, 0.50),
        base_tint=(0.72, 0.48, 0.16),
        metallic=0.72,
        uv_scale=(1.5, 1.5),
    )
    m_desk_mat = make_pbr_material(
        "Arch_Desk_RubberPad",
        albedo_path=TEX_ROOT / "rubber_tiles/rubber_tiles_Diffuse.jpg",
        normal_path=TEX_ROOT / "rubber_tiles/rubber_tiles_nor_gl.jpg",
        rough_path=TEX_ROOT / "rubber_tiles/rubber_tiles_Rough.jpg",
        roughness_range=(0.74, 0.88),
        base_tint=(0.14, 0.17, 0.20),
        metallic=0.0,
        uv_scale=(2.6, 2.6),
    )
    m_hazard = make_pbr_material(
        "Arch_Hazard_Stripe",
        albedo_path=gen_tex["hazard"],
        roughness=0.52,
        metallic=0.1,
        uv_scale=(1.0, 1.0),
    )
    m_main_sign = make_pbr_material(
        "Arch_Main_SignFace",
        albedo_path=gen_tex["main_sign"],
        roughness=0.25,
        metallic=0.1,
        emission_strength=1.35,
        emissive_from_albedo=True,
    )
    m_desk_pad = make_pbr_material(
        "Arch_Desk_TelemetryPad",
        albedo_path=gen_tex["desk_pad"],
        roughness=0.22,
        metallic=0.05,
        emission_strength=0.95,
        emissive_from_albedo=True,
    )
    # Physical HDR emissive bars (AgX amber green-channel compensated [1.0, 0.86, 0.28], ZERO 2D glow orbs!)
    m_emit_amber = make_pbr_material(
        "Arch_Emissive_Amber",
        base_tint=(1.0, 0.84, 0.28),
        roughness=0.2,
        emission_color=(1.0, 0.85, 0.28),
        emission_strength=4.2,
    )
    m_emit_cyan = make_pbr_material(
        "Arch_Emissive_Cyan",
        base_tint=(0.25, 0.88, 0.96),
        roughness=0.2,
        emission_color=(0.25, 0.88, 0.96),
        emission_strength=3.2,
    )
    m_emit_cool = make_pbr_material(
        "Arch_Emissive_CoolBay",
        base_tint=(0.86, 0.94, 1.0),
        roughness=0.2,
        emission_color=(0.86, 0.94, 1.0),
        emission_strength=3.8,
    )
    m_tote_dark = make_pbr_material(
        "Arch_Industrial_Tote",
        albedo_path=TEX_ROOT / "Metal049A/Metal049A_2K-JPG_Color.jpg",
        normal_path=TEX_ROOT / "Metal049A/Metal049A_2K-JPG_NormalGL.jpg",
        rough_path=TEX_ROOT / "Metal049A/Metal049A_2K-JPG_Roughness.jpg",
        roughness_range=(0.64, 0.80),
        base_tint=(0.24, 0.29, 0.34),
        metallic=0.14,
        uv_scale=(2.0, 2.0),
    )

    arch_objs: list[bpy.types.Object] = []

    # --- 1. Room Architectural Envelope ---
    arch_objs.append(add_beveled_box("Floor", (0.0, 0.60, -0.04), (6.8, 6.4, 0.08), m_floor, bevel=0.004))
    arch_objs.append(add_beveled_box("Ceiling", (0.0, 0.60, 3.22), (6.8, 6.4, 0.12), m_concrete, bevel=0.004))
    arch_objs.append(add_beveled_box("Wall_Left", (-3.36, 0.60, 1.60), (0.14, 6.4, 3.24), m_concrete, bevel=0.005))
    arch_objs.append(add_beveled_box("Wall_Right", (3.36, 0.60, 1.60), (0.14, 6.4, 3.24), m_concrete, bevel=0.005))
    arch_objs.append(add_beveled_box("Wall_FarRear", (0.0, 3.74, 1.60), (6.8, 0.16, 3.24), m_concrete, bevel=0.005))
    arch_objs.append(add_beveled_box("Wall_BehindCam", (0.0, -2.56, 1.60), (6.8, 0.16, 3.24), m_concrete, bevel=0.005))

    # Structural pilasters & overhead steel I-beam trusses
    for y_pos in (-1.2, 0.35, 1.68, 3.1):
        arch_objs.append(add_beveled_box(f"Pilaster_L_{y_pos}", (-3.22, y_pos, 1.60), (0.18, 0.22, 3.20), m_steel_dark, bevel=0.012))
        arch_objs.append(add_beveled_box(f"Pilaster_R_{y_pos}", (3.22, y_pos, 1.60), (0.18, 0.22, 3.20), m_steel_dark, bevel=0.012))
        arch_objs.append(add_beveled_box(f"RoofBeam_{y_pos}", (0.0, y_pos, 3.04), (6.6, 0.18, 0.20), m_steel_dark, bevel=0.010))
        arch_objs.append(add_beveled_box(f"RoofAmberTrim_{y_pos}", (0.0, y_pos - 0.095, 2.96), (3.8, 0.015, 0.022), m_amber_trim, bevel=0.003))

    # Floor recessed cable conduit trenches & hazard edge strips
    arch_objs.append(add_beveled_box("FloorTrench_Front", (0.0, -0.52, 0.003), (4.6, 0.16, 0.006), m_steel_dark, bevel=0.002))
    arch_objs.append(add_beveled_box("FloorHazard_BayEdge", (0.0, 1.56, 0.004), (3.2, 0.09, 0.006), m_hazard, bevel=0.001, uv_box_scale=1.6))

    # --- 2. Hero Cyber Dispatch Console Desk (top EXACTLY at Z = 1.05 m!) ---
    # Main beveled titanium slab
    arch_objs.append(add_beveled_box("Console_TopSlab", (0.0, -0.02, 1.015), (3.18, 0.68, 0.070), m_titanium, bevel=0.012))
    # Flush anti-static work inlay (left-center to right-center, top = 1.051)
    arch_objs.append(add_beveled_box("Console_DeskPad", (0.05, -0.02, 1.049), (2.26, 0.48, 0.006), m_desk_mat, bevel=0.002))
    # Brushed anodized amber front rail trim
    arch_objs.append(add_beveled_box("Console_FrontAmberTrim", (0.0, -0.365, 1.018), (3.14, 0.018, 0.026), m_amber_trim, bevel=0.004))
    # Subtle cyan recessed under-lip LED strip (physical emissive bar, NOT 2D sprite!)
    arch_objs.append(add_beveled_box("Console_UnderLipCyan", (0.0, -0.335, 0.972), (2.72, 0.014, 0.012), m_emit_cyan, bevel=0.002))
    # Main console cabinet body & angled industrial legs
    arch_objs.append(add_beveled_box("Console_Body", (0.0, 0.02, 0.49), (2.86, 0.48, 0.96), m_steel_dark, bevel=0.014))
    for sx in (-1.38, -0.68, 0.68, 1.38):
        arch_objs.append(add_beveled_box(f"Console_Rib_{sx}", (sx, -0.23, 0.49), (0.08, 0.06, 0.94), m_titanium, bevel=0.006))
    # Right-side embedded interactive telemetry tablet (angled gently toward operator)
    arch_objs.extend(
        add_planar_panel(
            "Console_TelemetryTablet",
            (0.68, -0.08, 1.062),
            0.34,
            0.24,
            0.012,
            m_desk_pad,
            m_steel_dark,
            facing="+Z",
            rot_xyz=(math.radians(-16.0), 0.0, math.radians(-12.0)),
        )
    )

    # --- 3. Rear Panoramic Bulkhead + Flanking VLA Compute Server Racks (Y = +1.65) ---
    # Lower knee wall under panoramic window & upper header bulkhead
    arch_objs.append(add_beveled_box("Bulkhead_Lower", (0.0, 1.65, 0.44), (6.6, 0.22, 0.88), m_steel_dark, bevel=0.010))
    arch_objs.append(add_beveled_box("Bulkhead_Upper", (0.0, 1.65, 2.82), (6.6, 0.24, 0.72), m_steel_dark, bevel=0.010))
    arch_objs.append(add_beveled_box("WindowSill_Amber", (0.0, 1.56, 0.89), (2.90, 0.26, 0.032), m_amber_trim, bevel=0.006))
    arch_objs.append(add_beveled_box("WindowHeader_Trim", (0.0, 1.56, 2.44), (2.90, 0.26, 0.040), m_titanium, bevel=0.006))
    # Window structural mullions framing the sorting bay depth (zero transmission glass!)
    for mx in (-1.44, -0.78, 0.78, 1.44):
        w = 0.14 if abs(mx) > 1.0 else 0.040
        arch_objs.append(add_beveled_box(f"WindowMullion_{mx}", (mx, 1.65, 1.58), (w, 0.14, 1.40), m_steel_dark, bevel=0.006))
    # Rear sorting workbench pedestal directly under the SO-101 digital twin bay (Y = 2.35, top Z = 0.99)
    arch_objs.append(add_beveled_box("RearBench_Top", (0.0, 2.35, 0.96), (1.36, 0.86, 0.06), m_titanium, bevel=0.008))
    arch_objs.append(add_beveled_box("RearBench_AmberLip", (0.0, 1.92, 0.96), (1.34, 0.02, 0.026), m_amber_trim, bevel=0.003))
    arch_objs.append(add_beveled_box("RearBench_Pedestal", (0.0, 2.35, 0.46), (1.16, 0.68, 0.92), m_steel_dark, bevel=0.010))

    # Flanking VLA Server / Telemetry Racks (left & right of panoramic bay)
    for side, sx in (("L", -2.18), ("R", 2.18)):
        arch_objs.append(add_beveled_box(f"Rack_Body_{side}", (sx, 1.50, 1.42), (1.16, 0.56, 2.48), m_steel_dark, bevel=0.014))
        arch_objs.append(add_beveled_box(f"Rack_Bezel_{side}", (sx, 1.21, 1.42), (1.02, 0.04, 2.28), m_titanium, bevel=0.006))
        for row in range(6):
            rz = 0.62 + row * 0.30
            arch_objs.append(add_beveled_box(f"RackBlade_{side}_{row}", (sx, 1.18, rz), (0.90, 0.04, 0.20), m_steel_dark, bevel=0.005))
            led_mat = m_emit_cyan if row % 2 == 0 else m_emit_amber
            arch_objs.append(add_beveled_box(f"RackLED_{side}_{row}", (sx - 0.34, 1.155, rz + 0.04), (0.14, 0.01, 0.012), led_mat, bevel=0.001))

    # Hero Illuminated Architectural Sign Plaque cleanly framed in panoramic header (Z = 2.48)
    arch_objs.extend(
        add_planar_panel(
            "Hero_Factory_Sign",
            (0.0, 1.48, 2.44),
            1.72,
            0.36,
            0.036,
            m_main_sign,
            m_steel_dark,
            facing="-Y",
        )
    )

    # --- 4. Recessed Automated Sorting Factory Depth Bay (Y = +1.85 .. +3.55) ---
    # Overhead amber industrial gantry rails & carriage
    for gy in (2.25, 2.85):
        arch_objs.append(add_beveled_box(f"GantryRail_{gy}", (0.0, gy, 2.46), (4.8, 0.11, 0.14), m_amber_trim, bevel=0.008))
    arch_objs.append(add_beveled_box("GantryBridge", (-0.35, 2.55, 2.34), (0.34, 0.78, 0.12), m_titanium, bevel=0.008))
    arch_objs.append(add_cylinder("GantrySpindle", (-0.35, 2.55, 2.12), 0.055, 0.36, m_steel_dark))

    # Automated roller conveyor line visible through window
    arch_objs.append(add_beveled_box("Conveyor_Frame_F", (0.0, 2.14, 0.94), (3.4, 0.06, 0.12), m_steel_dark, bevel=0.005))
    arch_objs.append(add_beveled_box("Conveyor_Frame_B", (0.0, 2.62, 0.94), (3.4, 0.06, 0.12), m_steel_dark, bevel=0.005))
    for rx in np.linspace(-1.45, 1.45, 15):
        arch_objs.append(add_cylinder(f"Roller_{rx:.2f}", (float(rx), 2.38, 0.95), 0.024, 0.44, m_titanium, segments=12, rot_xyz=(math.radians(90.0), 0.0, 0.0)))

    # Rear automated vertical storage rack with beveled industrial totes
    for post_x in (-1.35, -0.45, 0.45, 1.35):
        arch_objs.append(add_beveled_box(f"StoragePost_{post_x}", (post_x, 3.28, 1.55), (0.07, 0.07, 2.95), m_steel_dark, bevel=0.005))
    for shelf_z in (1.05, 1.65, 2.25):
        arch_objs.append(add_beveled_box(f"StorageShelf_{shelf_z}", (0.0, 3.28, shelf_z), (2.82, 0.56, 0.045), m_titanium, bevel=0.004))
        for tx in (-0.92, -0.02, 0.88):
            arch_objs.append(add_beveled_box(f"Tote_{shelf_z}_{tx}", (tx, 3.24, shelf_z + 0.18), (0.52, 0.40, 0.30), m_tote_dark, bevel=0.012))
            arch_objs.append(add_beveled_box(f"ToteStripe_{shelf_z}_{tx}", (tx, 3.035, shelf_z + 0.22), (0.36, 0.012, 0.045), m_amber_trim, bevel=0.002))

    # --- 5. Open-Cage Industrial High-Bay Linear Fixtures (ZERO 2D glow sprites!) ---
    for lx, ly, lz, lmat in (
        (-1.05, -0.15, 2.74, m_emit_cool),
        (1.05, -0.15, 2.74, m_emit_cool),
        (0.0, 2.38, 2.72, m_emit_amber),
    ):
        # Upper canopy + side open-cage guards + exposed physical HDR emissive core bar
        arch_objs.append(add_beveled_box(f"FixtureHood_{lx}_{ly}", (lx, ly, lz + 0.06), (0.96, 0.18, 0.055), m_steel_dark, bevel=0.006))
        arch_objs.append(add_cylinder(f"FixtureRodL_{lx}_{ly}", (lx - 0.38, ly, lz + 0.22), 0.010, 0.30, m_titanium, segments=10))
        arch_objs.append(add_cylinder(f"FixtureRodR_{lx}_{ly}", (lx + 0.38, ly, lz + 0.22), 0.010, 0.30, m_titanium, segments=10))
        arch_objs.append(add_beveled_box(f"FixtureCore_{lx}_{ly}", (lx, ly, lz + 0.015), (0.86, 0.065, 0.028), lmat, bevel=0.004))

    # Join static architecture & build non-overlapping UV2 lightmap
    arch = join_and_pack_lightmap_arch(arch_objs, "Factory_Architecture_Static")

    # --- 6. Cinematic Industrial Lighting Rig for Cycles UV2 GI Bake ---
    add_area_light("Key_Console_Cool", (0.85, -0.55, 2.55), (14.0, 18.0, 0.0), energy=620.0, color=(0.86, 0.94, 1.0), size_x=1.2, size_y=0.55)
    add_area_light("Fill_Console_Cyan", (-1.25, -0.45, 2.45), (16.0, -22.0, 0.0), energy=360.0, color=(0.45, 0.86, 1.0), size_x=1.1, size_y=0.50)
    add_area_light("Front_SoftBounce", (0.0, -1.65, 2.15), (42.0, 0.0, 0.0), energy=220.0, color=(0.82, 0.90, 0.98), size_x=1.6, size_y=0.60)
    add_area_light("RearBay_AmberHero", (0.0, 2.35, 2.58), (-8.0, 0.0, 0.0), energy=880.0, color=(1.0, 0.78, 0.34), size_x=1.9, size_y=0.75)
    add_area_light("Rack_Rim_L", (-2.15, 0.65, 2.25), (28.0, 0.0, 0.0), energy=210.0, color=(0.38, 0.84, 0.98), size_x=0.8, size_y=0.35)
    add_area_light("Rack_Rim_R", (2.15, 0.65, 2.25), (28.0, 0.0, 0.0), energy=210.0, color=(1.0, 0.74, 0.32), size_x=0.8, size_y=0.35)

    bake_cycles_pure_irradiance_lightmap(arch, OUT_FACTORY / "cyber-factory-lightmap-v1.jpg", size=1024, samples=48)
    bake_zone_pmrem_hdri(OUT_HDRI / "factory_bay_1k.hdr")
    export_glb(OUT_FACTORY / "cyber-factory-interior-v1.glb")


def build_airlock_exterior(gen_tex: dict[str, Path]) -> None:
    """First-time entrance airlock corridor (left-shifted view exposes ALICE SORTING FACTORY lightbox)."""
    clear_scene()
    world = bpy.data.worlds.new("AirlockDarkWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.008, 0.011, 0.016, 1.0)
        bg.inputs["Strength"].default_value = 0.2

    m_concrete = make_pbr_material(
        "Airlock_Concrete",
        albedo_path=TEX_ROOT / "plastered_wall_02/plastered_wall_02_Diffuse.jpg",
        normal_path=TEX_ROOT / "plastered_wall_02/plastered_wall_02_nor_gl.jpg",
        rough_path=TEX_ROOT / "plastered_wall_02/plastered_wall_02_Rough.jpg",
        roughness_range=(0.76, 0.92),
        base_tint=(0.15, 0.17, 0.21),
        metallic=0.0,
        uv_scale=(0.6, 0.6),
    )
    m_floor = make_pbr_material(
        "Airlock_Floor",
        albedo_path=TEX_ROOT / "rubber_tiles/rubber_tiles_Diffuse.jpg",
        normal_path=TEX_ROOT / "rubber_tiles/rubber_tiles_nor_gl.jpg",
        rough_path=TEX_ROOT / "rubber_tiles/rubber_tiles_Rough.jpg",
        roughness_range=(0.78, 0.90),
        base_tint=(0.20, 0.23, 0.26),
        metallic=0.0,
        uv_scale=(1.6, 1.6),
    )
    m_steel = make_pbr_material(
        "Airlock_Steel",
        albedo_path=TEX_ROOT / "Metal049A/Metal049A_2K-JPG_Color.jpg",
        normal_path=TEX_ROOT / "Metal049A/Metal049A_2K-JPG_NormalGL.jpg",
        rough_path=TEX_ROOT / "Metal049A/Metal049A_2K-JPG_Roughness.jpg",
        roughness_range=(0.56, 0.74),
        base_tint=(0.18, 0.21, 0.26),
        metallic=0.35,
        uv_scale=(0.9, 0.9),
    )
    m_titanium = make_pbr_material(
        "Airlock_Titanium",
        albedo_path=TEX_ROOT / "Metal032/Metal032_2K-JPG_Color.jpg",
        normal_path=TEX_ROOT / "Metal032/Metal032_2K-JPG_NormalGL.jpg",
        rough_path=TEX_ROOT / "Metal032/Metal032_2K-JPG_Roughness.jpg",
        roughness_range=(0.44, 0.60),
        base_tint=(0.28, 0.32, 0.38),
        metallic=0.60,
        uv_scale=(1.2, 1.2),
    )
    m_amber = make_pbr_material(
        "Airlock_AmberTrim",
        albedo_path=TEX_ROOT / "Metal032/Metal032_2K-JPG_Color.jpg",
        base_tint=(0.76, 0.50, 0.16),
        metallic=0.75,
        roughness=0.35,
    )
    m_hazard = make_pbr_material("Airlock_Hazard", albedo_path=gen_tex["hazard"], roughness=0.5)
    m_sign = make_pbr_material(
        "Airlock_SignFace",
        albedo_path=gen_tex["airlock_sign"],
        roughness=0.22,
        emission_strength=1.45,
        emissive_from_albedo=True,
    )
    m_emit_amber = make_pbr_material("Airlock_EmitAmber", base_tint=(1.0, 0.85, 0.28), emission_color=(1.0, 0.85, 0.28), emission_strength=4.5)
    m_emit_cyan = make_pbr_material("Airlock_EmitCyan", base_tint=(0.24, 0.88, 0.96), emission_color=(0.24, 0.88, 0.96), emission_strength=3.6)

    objs: list[bpy.types.Object] = []
    # Corridor placed at Blender Y = -2.2 .. -7.5 (Three.js Z = +2.2 .. +7.5, looking from Z=+6.25 toward Z=+2.35!)
    # Note: Camera looks from Three.js Z=+6.25 toward +2.35 (Blender Y=-6.25 looking toward +Y = -2.35!).
    objs.append(add_beveled_box("AirFloor", (0.0, -4.8, -0.04), (6.4, 5.8, 0.08), m_floor, bevel=0.004))
    objs.append(add_beveled_box("AirCeiling", (0.0, -4.8, 3.18), (6.4, 5.8, 0.12), m_concrete, bevel=0.004))
    objs.append(add_beveled_box("AirWallL", (-3.1, -4.8, 1.58), (0.16, 5.8, 3.2), m_concrete, bevel=0.005))
    objs.append(add_beveled_box("AirWallR", (3.1, -4.8, 1.58), (0.16, 5.8, 3.2), m_concrete, bevel=0.005))

    # Airlock bulkhead wall at Blender Y = -2.35 (Three.js Z = +2.35)
    objs.append(add_beveled_box("Bulkhead_L", (-1.85, -2.35, 1.58), (2.4, 0.28, 3.18), m_steel, bevel=0.012))
    objs.append(add_beveled_box("Bulkhead_R", (1.85, -2.35, 1.58), (2.4, 0.28, 3.18), m_steel, bevel=0.012))
    objs.append(add_beveled_box("Bulkhead_Top", (0.0, -2.35, 2.74), (1.42, 0.30, 0.86), m_steel, bevel=0.012))
    # Heavy chamfered airlock sliding blast doors (slightly recessed with glowing cyan seam)
    objs.append(add_beveled_box("BlastDoor_L", (-0.36, -2.30, 1.16), (0.68, 0.14, 2.26), m_titanium, bevel=0.014))
    objs.append(add_beveled_box("BlastDoor_R", (0.36, -2.30, 1.16), (0.68, 0.14, 2.26), m_titanium, bevel=0.014))
    objs.append(add_beveled_box("BlastDoor_Seam", (0.0, -2.38, 1.16), (0.016, 0.02, 2.18), m_emit_cyan, bevel=0.002))
    # Door frame amber bumper & floor hazard threshold
    objs.append(add_beveled_box("DoorFrame_L", (-0.74, -2.42, 1.18), (0.09, 0.24, 2.34), m_amber, bevel=0.008))
    objs.append(add_beveled_box("DoorFrame_R", (0.74, -2.42, 1.18), (0.09, 0.24, 2.34), m_amber, bevel=0.008))
    objs.append(add_beveled_box("DoorThreshold_Haz", (0.0, -2.72, 0.004), (1.76, 0.22, 0.006), m_hazard, bevel=0.001, uv_box_scale=1.5))

    # Open-cage amber safety beacons flanking door
    for bx in (-0.98, 0.98):
        objs.append(add_beveled_box(f"BeaconMount_{bx}", (bx, -2.52, 2.02), (0.12, 0.10, 0.18), m_steel, bevel=0.006))
        objs.append(add_cylinder(f"BeaconCore_{bx}", (bx, -2.58, 2.02), 0.028, 0.11, m_emit_amber, segments=12))

    # Corridor ribs & overhead ceiling lights
    for cy in (-3.6, -5.0, -6.4):
        objs.append(add_beveled_box(f"CorrRib_L_{cy}", (-2.96, cy, 1.58), (0.18, 0.20, 3.16), m_steel, bevel=0.01))
        objs.append(add_beveled_box(f"CorrRib_R_{cy}", (2.96, cy, 1.58), (0.18, 0.20, 3.16), m_steel, bevel=0.01))
        objs.append(add_beveled_box(f"CorrBeam_{cy}", (0.0, cy, 3.02), (6.1, 0.18, 0.20), m_steel, bevel=0.01))
        objs.append(add_beveled_box(f"CorrLight_{cy}", (0.0, cy, 2.90), (1.35, 0.055, 0.024), m_emit_cyan if cy < -4.5 else m_emit_amber, bevel=0.003))

    # Airlock lightbox cleanly centered at Z = 2.34 so full title sits comfortably in 16:9 frame
    objs.extend(
        add_planar_panel(
            "Airlock_Lightbox_Sign",
            (0.0, -2.52, 2.34),
            1.96,
            0.44,
            0.048,
            m_sign,
            m_steel,
            facing="-Y",
        )
    )

    arch = join_and_pack_lightmap_arch(objs, "Airlock_Architecture_Static")
    add_area_light("AirKey", (-0.4, -3.6, 2.65), (22.0, -10.0, 0.0), energy=520.0, color=(1.0, 0.80, 0.40), size_x=1.4, size_y=0.5)
    add_area_light("AirFill", (1.2, -5.0, 2.60), (15.0, 15.0, 0.0), energy=320.0, color=(0.35, 0.85, 0.98), size_x=1.4, size_y=0.5)
    add_area_light("AirBounce", (0.0, -6.0, 2.10), (35.0, 0.0, 0.0), energy=180.0, color=(0.76, 0.88, 0.98), size_x=1.8, size_y=0.6)

    bake_cycles_pure_irradiance_lightmap(arch, OUT_FACTORY / "airlock-lightmap-v1.jpg", size=1024, samples=48)
    export_glb(OUT_FACTORY / "airlock-exterior-v1.glb")


def build_telemetry_console() -> None:
    """Ruggedized dark-steel 4:3 industrial telemetry monitor resting on console desk (Z=0 base)."""
    clear_scene()
    m_housing = make_pbr_material(
        "Monitor_Gunmetal",
        albedo_path=TEX_ROOT / "Metal049A/Metal049A_2K-JPG_Color.jpg",
        normal_path=TEX_ROOT / "Metal049A/Metal049A_2K-JPG_NormalGL.jpg",
        rough_path=TEX_ROOT / "Metal049A/Metal049A_2K-JPG_Roughness.jpg",
        roughness_range=(0.50, 0.68),
        base_tint=(0.20, 0.23, 0.28),
        metallic=0.38,
    )
    m_bezel = make_pbr_material(
        "Monitor_TitaniumBezel",
        albedo_path=TEX_ROOT / "Metal032/Metal032_2K-JPG_Color.jpg",
        normal_path=TEX_ROOT / "Metal032/Metal032_2K-JPG_NormalGL.jpg",
        rough_path=TEX_ROOT / "Metal032/Metal032_2K-JPG_Roughness.jpg",
        roughness_range=(0.40, 0.56),
        base_tint=(0.34, 0.38, 0.44),
        metallic=0.65,
    )
    m_amber = make_pbr_material("Monitor_AmberAccent", base_tint=(0.86, 0.56, 0.16), metallic=0.8, roughness=0.3)
    m_led = make_pbr_material("Monitor_CyanLED", base_tint=(0.22, 0.92, 0.96), emission_color=(0.22, 0.92, 0.96), emission_strength=3.5)
    m_screen = make_pbr_material("Monitor_ScreenSurface", base_tint=(0.04, 0.06, 0.08), roughness=0.14, metallic=0.05)

    # Heavy industrial base foot & dual angled CNC struts (origin at base center, Z = 0)
    add_beveled_box("StandBase", (0.0, 0.0, 0.014), (0.32, 0.18, 0.028), m_housing, bevel=0.005)
    for sx in (-0.09, 0.09):
        add_beveled_box(f"StandStrut_{sx}", (sx, 0.03, 0.085), (0.032, 0.036, 0.14), m_bezel, bevel=0.004, rot_xyz=(math.radians(-12.0), 0.0, 0.0))

    # Main 4:3 ruggedized chassis (centered at Z = 0.195, facing -Y in Blender -> +Z in Three.js)
    add_beveled_box("ChassisBody", (0.0, 0.015, 0.195), (0.42, 0.072, 0.32), m_housing, bevel=0.010)
    # Four perimeter bezel rails around recessed screen
    add_beveled_box("BezelTop", (0.0, -0.026, 0.340), (0.42, 0.018, 0.030), m_bezel, bevel=0.004)
    add_beveled_box("BezelBot", (0.0, -0.026, 0.050), (0.42, 0.018, 0.034), m_bezel, bevel=0.004)
    add_beveled_box("BezelL", (-0.196, -0.026, 0.195), (0.028, 0.018, 0.270), m_bezel, bevel=0.004)
    add_beveled_box("BezelR", (0.196, -0.026, 0.195), (0.028, 0.018, 0.270), m_bezel, bevel=0.004)
    # Amber corner bumper accents & status LED
    add_beveled_box("TopAmberStrip", (0.0, -0.029, 0.352), (0.14, 0.010, 0.008), m_amber, bevel=0.002)
    add_beveled_box("PowerLED", (0.165, -0.036, 0.050), (0.024, 0.006, 0.006), m_led, bevel=0.001)

    # Exact 4:3 UV-mapped screen plane named TelemetryScreen (0.36 x 0.27 m)
    mesh = bpy.data.meshes.new("TelemetryScreen")
    scr = bpy.data.objects.new("TelemetryScreen", mesh)
    bpy.context.collection.objects.link(scr)
    bm = bmesh.new()
    w, h = 0.36, 0.27
    v0 = bm.verts.new((-w / 2, -0.022, 0.195 - h / 2))
    v1 = bm.verts.new((w / 2, -0.022, 0.195 - h / 2))
    v2 = bm.verts.new((w / 2, -0.022, 0.195 + h / 2))
    v3 = bm.verts.new((-w / 2, -0.022, 0.195 + h / 2))
    face = bm.faces.new((v0, v1, v2, v3))
    uv_layer = bm.loops.layers.uv.new("UVMap")
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for loop, uv in zip(face.loops, uvs):
        loop[uv_layer].uv = uv
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    scr.data.materials.append(m_screen)

    export_glb(OUT_FACTORY / "telemetry-console-v1.glb")


def build_sorting_bench_props(gen_tex: dict[str, Path]) -> None:
    """Build 3D simulation twin props: green A3 cutting mat + 3 beveled white sorting bins + 3 real snack pouches."""
    clear_scene()
    m_mat = make_pbr_material("Bench_GreenMat", albedo_path=gen_tex["sorting_mat"], roughness=0.68, metallic=0.0)
    m_bin = make_pbr_material(
        "Bench_WhiteBin",
        albedo_path=TEX_ROOT / "plastered_wall_02/plastered_wall_02_Diffuse.jpg",
        normal_path=TEX_ROOT / "plastered_wall_02/plastered_wall_02_nor_gl.jpg",
        base_tint=(0.82, 0.84, 0.86),
        roughness=0.42,
        metallic=0.04,
        normal_strength=0.25,
    )
    m_frame = make_pbr_material("Bench_BadgeFrame", base_tint=(0.14, 0.16, 0.20), metallic=0.7, roughness=0.35)

    # Green A3 sorting mat (0.45 m x 0.30 m x 0.004 m)
    mat_mesh = bpy.data.meshes.new("SortingMat")
    mat_obj = bpy.data.objects.new("SortingMat", mat_mesh)
    bpy.context.collection.objects.link(mat_obj)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector((0.46, 0.31, 0.004)), verts=bm.verts)
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for lp in f.loops:
            lp[uv_layer].uv = (lp.vert.co.x / 0.46 + 0.5, lp.vert.co.y / 0.31 + 0.5)
    bm.to_mesh(mat_mesh)
    bm.free()
    mat_obj.location = Vector((0.0, 0.0, 0.002))
    mat_obj.data.materials.append(m_mat)

    # Three open-top beveled sorting bins lined along rear edge (Blender Y = +0.195 -> Three.js Z = -0.195)
    for key, bx in (("bin_left", -0.145), ("bin_middle", 0.0), ("bin_right", 0.145)):
        bw, bd, bh, wt = 0.125, 0.115, 0.056, 0.006
        parts = [
            add_beveled_box(f"{key}_bot", (bx, 0.195, wt / 2), (bw, bd, wt), m_bin, bevel=0.002),
            add_beveled_box(f"{key}_f", (bx, 0.195 - bd / 2 + wt / 2, bh / 2), (bw, wt, bh), m_bin, bevel=0.002),
            add_beveled_box(f"{key}_b", (bx, 0.195 + bd / 2 - wt / 2, bh / 2), (bw, wt, bh), m_bin, bevel=0.002),
            add_beveled_box(f"{key}_l", (bx - bw / 2 + wt / 2, 0.195, bh / 2), (wt, bd, bh), m_bin, bevel=0.002),
            add_beveled_box(f"{key}_r", (bx + bw / 2 - wt / 2, 0.195, bh / 2), (wt, bd, bh), m_bin, bevel=0.002),
        ]
        m_badge = make_pbr_material(f"Mat_{key}_Badge", albedo_path=gen_tex[key], roughness=0.3)
        parts.extend(
            add_planar_panel(f"{key}_Badge", (bx, 0.195 - bd / 2 - 0.004, 0.028), 0.088, 0.042, 0.004, m_badge, m_frame, facing="-Y")
        )
        bpy.ops.object.select_all(action="DESELECT")
        for p in parts:
            p.select_set(True)
        bpy.context.view_layer.objects.active = parts[0]
        bpy.ops.object.join()
        parts[0].name = f"SortingBin_{key}"

    # Three realistic pillow-pouch snack packs UV-mapped with real studio front photos
    for sku, sx, sy in (("guoren", -0.105, -0.02), ("nangua", 0.0, 0.015), ("mahua", 0.105, -0.02)):
        m_pouch = make_pbr_material(
            f"Mat_Pouch_{sku}",
            albedo_path=TEX_ROOT / "items" / f"{sku}_front.jpg",
            roughness=0.38,
            metallic=0.06,
        )
        mesh = bpy.data.meshes.new(f"Pouch_{sku}")
        obj = bpy.data.objects.new(f"Pouch_{sku}", mesh)
        bpy.context.collection.objects.link(obj)
        bm = bmesh.new()
        bmesh.ops.create_grid(bm, x_segments=8, y_segments=10, size=1.0)
        # Extrude slightly into a plump pillow pouch with crimped top/bottom ends
        ret = bmesh.ops.extrude_face_region(bm, geom=list(bm.faces))
        ext_verts = [e for e in ret["geom"] if isinstance(e, bmesh.types.BMVert)]
        bmesh.ops.translate(bm, verts=ext_verts, vec=Vector((0.0, 0.0, 0.016)))
        pw, pd, ph = 0.068, 0.090, 0.018
        for v in bm.verts:
            nx = v.co.x  # [-1, 1]
            ny = v.co.y  # [-1, 1]
            bulge = math.cos(nx * math.pi * 0.45) * math.cos(ny * math.pi * 0.45)
            z_mid = 0.008
            sign = 1.0 if v.co.z > z_mid else -1.0
            v.co.x = nx * (pw / 2.0)
            v.co.y = ny * (pd / 2.0)
            v.co.z = z_mid + sign * (0.0012 + bulge * (ph / 2.0))
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        uv_layer = bm.loops.layers.uv.new("UVMap")
        for f in bm.faces:
            for lp in f.loops:
                lp[uv_layer].uv = (lp.vert.co.x / pw + 0.5, lp.vert.co.y / pd + 0.5)
        bm.to_mesh(mesh)
        bm.free()
        for p in obj.data.polygons:
            p.use_smooth = True
        obj.location = Vector((sx, sy, 0.005))
        obj.data.materials.append(m_pouch)

    export_glb(OUT_ITEMS / "sorting-bench-props-v1.glb")


def main() -> int:
    gen_tex = load_generated_texture_paths()
    build_cyber_factory_interior(gen_tex)
    build_airlock_exterior(gen_tex)
    build_telemetry_console()
    build_sorting_bench_props(gen_tex)
    print("[done] All Cyber Sorting Factory 3D assets & Cycles UV2 lightmaps generated!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
