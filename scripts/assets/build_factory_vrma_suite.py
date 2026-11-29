#!/usr/bin/env python3
"""Author bespoke 11-clip Cyber Sorting Factory `.vrma` animation suite for `alice-wasteland-v1.vrm`.

Produces 11 strictly single-slot Blender 5.2.1 VRM 1.0 `.vrma` clips with exact
world-delta -> bone-local quaternion conversion, `hips` X/Z locked to 0.0000 m,
and full 3-segment (proximal + intermediate + distal) feminine finger articulation:
  1.  `factory_idle.vrma`           (6.0s, 181 frames, seamless C1 workshop idle above y=1.05 conveyor)
  2.  `factory_listen_lean.vrma`    (3.0s,  91 frames, seamless attentive forward listening lean)
  3.  `factory_wave.vrma`           (2.5s,  76 frames, warm shoulder-height open-palm wave)
  4.  `factory_dispatch.vrma`       (2.8s,  85 frames, crisp operator dispatch sweep toward sorting bay)
  5.  `factory_point_monitors.vrma` (2.8s,  85 frames, open-hand presentation toward 3-screen wall)
  6.  `factory_celebrate.vrma`      (2.6s,  79 frames, joyful sorting-complete flourish)
  7.  `factory_think.vrma`          (2.8s,  85 frames, thoughtful chin-rest VLM scanning pose)
  8.  `factory_heart.vrma`          (2.6s,  79 frames, warm hand-over-heart empathetic nod)
  9.  `factory_shrug.vrma`          (2.5s,  76 frames, playful double-palm conversational flourish)
  10. `factory_gate_block.vrma`     (3.0s,  91 frames, seamless Cyber Gate SHALL NOT PASS halt stance)
  11. `factory_gate_welcome.vrma`   (2.8s,  85 frames, Cyber Gate PASS clearance welcome sweep)

Outputs to: `frontend/public/models/vrm/animations/{clip}.vrma`
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

REPO_ROOT = Path(__file__).resolve().parents[2]
VRM_PATH = REPO_ROOT / "frontend" / "public" / "models" / "vrm" / "alice-wasteland-v1.vrm"
PUB_ANIM_DIR = REPO_ROOT / "frontend" / "public" / "models" / "vrm" / "animations"
PUB_ANIM_DIR.mkdir(parents=True, exist_ok=True)


def clear_scene() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for act in list(bpy.data.actions):
        bpy.data.actions.remove(act, do_unlink=True)


def make_helpers(arm):
    def world_delta_to_bone_quat(bone_name: str, world_rot_mat: Matrix):
        r_rest = (arm.matrix_world @ arm.data.bones[bone_name].matrix_local).to_3x3()
        return (r_rest.inverted() @ world_rot_mat @ r_rest).to_quaternion()

    def world_delta_to_bone_loc(bone_name: str, world_vec: Vector):
        r_rest = (arm.matrix_world @ arm.data.bones[bone_name].matrix_local).to_3x3()
        return r_rest.inverted() @ world_vec

    return world_delta_to_bone_quat, world_delta_to_bone_loc


def collect_humanoid_bones(arm) -> dict[str, str]:
    hb = arm.data.vrm_addon_extension.vrm1.humanoid.human_bones
    keys = [
        "hips", "spine", "chest", "upper_chest", "neck", "head",
        "left_shoulder", "left_upper_arm", "left_lower_arm", "left_hand",
        "right_shoulder", "right_upper_arm", "right_lower_arm", "right_hand",
        "left_index_proximal", "left_index_intermediate", "left_index_distal",
        "left_middle_proximal", "left_middle_intermediate", "left_middle_distal",
        "left_ring_proximal", "left_ring_intermediate", "left_ring_distal",
        "left_little_proximal", "left_little_intermediate", "left_little_distal",
        "left_thumb_proximal", "left_thumb_distal",
        "right_index_proximal", "right_index_intermediate", "right_index_distal",
        "right_middle_proximal", "right_middle_intermediate", "right_middle_distal",
        "right_ring_proximal", "right_ring_intermediate", "right_ring_distal",
        "right_little_proximal", "right_little_intermediate", "right_little_distal",
        "right_thumb_proximal", "right_thumb_distal",
    ]
    out = {}
    for k in keys:
        prop = getattr(hb, k, None)
        if prop and prop.node.bone_name:
            out[k] = prop.node.bone_name
    return out


def set_finger_curl(pbones, bone_map, w2q, side: str, curl_deg: float, frame: int) -> None:
    sgn = 1.0 if side == "left" else -1.0
    for f_idx, fname in enumerate(("index", "middle", "ring", "little")):
        scale = 0.84 + 0.14 * f_idx
        for seg, mul in (("proximal", 1.0), ("intermediate", 0.88), ("distal", 0.68)):
            key = f"{side}_{fname}_{seg}"
            if key in pbones:
                rot = Matrix.Rotation(math.radians(sgn * curl_deg * scale * mul), 3, "Y")
                pbones[key].rotation_quaternion = w2q(bone_map[key], rot)
                pbones[key].keyframe_insert(data_path="rotation_quaternion", frame=frame)
    for seg, deg in (("proximal", curl_deg * 0.36), ("distal", curl_deg * 0.28)):
        key = f"{side}_thumb_{seg}"
        if key in pbones:
            rot = Matrix.Rotation(math.radians(sgn * deg), 3, "Z")
            pbones[key].rotation_quaternion = w2q(bone_map[key], rot)
            pbones[key].keyframe_insert(data_path="rotation_quaternion", frame=frame)


def build_clip(clip_name: str, num_intervals: int, fps: int = 30) -> None:
    clear_scene()
    bpy.ops.import_scene.vrm(filepath=str(VRM_PATH))
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]

    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm

    scene = bpy.context.scene
    scene.render.fps = fps
    scene.frame_start = 1
    scene.frame_end = num_intervals + 1

    if not arm.animation_data:
        arm.animation_data_create()

    # Strictly single-slot Action in Blender 5.2!
    action = bpy.data.actions.new(name=clip_name)
    slot = action.slots.new(id_type="OBJECT", name=arm.name)
    arm.animation_data.action = action
    arm.animation_data.action_slot = slot

    bone_map = collect_humanoid_bones(arm)
    w2q, w2l = make_helpers(arm)

    hips_rest = arm.matrix_world @ arm.data.bones[bone_map["hips"]].head_local
    hips_zero_xy = Vector((-hips_rest.x, -hips_rest.y, 0.0))

    bpy.ops.object.mode_set(mode="POSE")
    pbones = {k: arm.pose.bones[v] for k, v in bone_map.items()}
    for pb in pbones.values():
        pb.rotation_mode = "QUATERNION"

    def key_rot(key: str, world_rot: Matrix, frame: int) -> None:
        if key in pbones:
            pbones[key].rotation_quaternion = w2q(bone_map[key], world_rot)
            pbones[key].keyframe_insert(data_path="rotation_quaternion", frame=frame)

    for f in range(1, num_intervals + 2):
        t = (f - 1) / float(num_intervals)
        phase = t * 2.0 * math.pi
        scene.frame_set(f)

        breath = math.sin(phase * 2.0)
        sway = math.sin(phase)

        hip_vert = 0.0028 * breath if clip_name == "factory_idle" else 0.0020 * math.sin(phase)
        pbones["hips"].location = w2l(bone_map["hips"], hips_zero_xy + Vector((0.0, 0.0, hip_vert)))
        pbones["hips"].keyframe_insert(data_path="location", frame=f)

        # Base poised workshop operator idle (hands cleanly above y=1.05 conveyor, clear of 3-screen bay)
        hips_rot = Matrix.Rotation(math.radians(1.0 * sway), 3, "Z") @ Matrix.Rotation(math.radians(0.8 * sway), 3, "Y")
        spine_rot = Matrix.Rotation(math.radians(-1.2 * breath), 3, "X") @ Matrix.Rotation(math.radians(-1.2 * sway), 3, "Y")
        chest_rot = Matrix.Rotation(math.radians(-1.6 * breath), 3, "X") @ Matrix.Rotation(math.radians(0.8 * sway), 3, "Z")
        uchest_rot = Matrix.Rotation(math.radians(-1.0 * breath), 3, "X")
        neck_rot = Matrix.Rotation(math.radians(0.8 * breath), 3, "X") @ Matrix.Rotation(math.radians(-1.0 * sway), 3, "Z")
        head_rot = (
            Matrix.Rotation(math.radians(1.2 * breath), 3, "X")
            @ Matrix.Rotation(math.radians(-1.4 * sway), 3, "Z")
            @ Matrix.Rotation(math.radians(1.0 * math.sin(phase + 0.5)), 3, "Y")
        )
        lsh_rot = Matrix.Rotation(math.radians(5.0 - 0.8 * breath), 3, "Y")
        rsh_rot = Matrix.Rotation(math.radians(-5.0 + 0.8 * breath), 3, "Y")

        lua_rot = (
            Matrix.Rotation(math.radians(-22.0 - 1.5 * sway), 3, "Z")
            @ Matrix.Rotation(math.radians(58.0 - 1.6 * breath), 3, "Y")
            @ Matrix.Rotation(math.radians(38.0), 3, "X")
        )
        lla_rot = Matrix.Rotation(math.radians(-86.0 - 2.6 * breath), 3, "Z") @ Matrix.Rotation(math.radians(-16.0), 3, "X")
        lh_rot = Matrix.Rotation(math.radians(-6.0), 3, "Z") @ Matrix.Rotation(math.radians(12.0), 3, "Y")

        rua_rot = (
            Matrix.Rotation(math.radians(26.0 + 1.5 * sway), 3, "Z")
            @ Matrix.Rotation(math.radians(-54.0 + 1.6 * breath), 3, "Y")
            @ Matrix.Rotation(math.radians(-42.0), 3, "X")
        )
        rla_rot = Matrix.Rotation(math.radians(92.0 + 2.8 * breath), 3, "Z") @ Matrix.Rotation(math.radians(14.0), 3, "X")
        rh_rot = Matrix.Rotation(math.radians(6.0), 3, "Z") @ Matrix.Rotation(math.radians(-10.0), 3, "Y")

        l_curl = 18.0
        r_curl = 16.0

        if clip_name == "factory_wave":
            env = math.sin(math.pi * t) ** 0.80
            wave_osc = math.sin(t * math.pi * 5.0)
            hips_rot = Matrix.Rotation(math.radians(-2.2 * env), 3, "Z")
            spine_rot = Matrix.Rotation(math.radians(-2.0 * env), 3, "X") @ Matrix.Rotation(math.radians(2.2 * env), 3, "Y")
            chest_rot = Matrix.Rotation(math.radians(-2.4 * env), 3, "X") @ Matrix.Rotation(math.radians(-3.0 * env), 3, "Z")
            neck_rot = Matrix.Rotation(math.radians(2.0 * env), 3, "Z") @ Matrix.Rotation(math.radians(-2.0 * env), 3, "Y")
            head_rot = Matrix.Rotation(math.radians(3.2 * env), 3, "Z") @ Matrix.Rotation(math.radians(-4.2 * env), 3, "Y") @ Matrix.Rotation(math.radians(-2.0 * env), 3, "X")

            # Wave right hand near cheek/shoulder (tucked +46 deg Z so minRHandX > -0.05 m, 100% clear of 3-screen bay!)
            rua_rot = (
                Matrix.Rotation(math.radians(26.0 * (1.0 - env) + 46.0 * env), 3, "Z")
                @ Matrix.Rotation(math.radians(-54.0 * (1.0 - env) + (-24.0 + 2.2 * wave_osc) * env), 3, "Y")
                @ Matrix.Rotation(math.radians(-42.0 * (1.0 - env) + (-68.0) * env), 3, "X")
            )
            rla_rot = Matrix.Rotation(math.radians(92.0 * (1.0 - env) + (104.0 + 13.0 * wave_osc) * env), 3, "Z") @ Matrix.Rotation(math.radians(14.0 * (1.0 - env)), 3, "X")
            rh_rot = Matrix.Rotation(math.radians(6.0 * (1.0 - env) + (12.0 * math.sin(t * math.pi * 5.0 - 0.45)) * env), 3, "Z") @ Matrix.Rotation(math.radians(-10.0 * (1.0 - env)), 3, "Y")
            r_curl = 16.0 * (1.0 - env) + 5.0 * env

        elif clip_name == "factory_dispatch":
            env = math.sin(math.pi * t) ** 0.78
            hips_rot = Matrix.Rotation(math.radians(-3.8 * env), 3, "Z")
            spine_rot = Matrix.Rotation(math.radians(3.8 * env), 3, "X") @ Matrix.Rotation(math.radians(-4.8 * env), 3, "Z")
            chest_rot = Matrix.Rotation(math.radians(2.8 * env), 3, "X") @ Matrix.Rotation(math.radians(-5.5 * env), 3, "Z")
            neck_rot = Matrix.Rotation(math.radians(3.5 * env), 3, "X") @ Matrix.Rotation(math.radians(-4.8 * env), 3, "Z")
            head_rot = Matrix.Rotation(math.radians(4.5 * env), 3, "X") @ Matrix.Rotation(math.radians(-5.5 * env), 3, "Z")

            rua_rot = (
                Matrix.Rotation(math.radians(26.0 * (1.0 - env) + 50.0 * env), 3, "Z")
                @ Matrix.Rotation(math.radians(-54.0 * (1.0 - env) + (-28.0) * env), 3, "Y")
                @ Matrix.Rotation(math.radians(-42.0 * (1.0 - env) + (-56.0) * env), 3, "X")
            )
            rla_rot = Matrix.Rotation(math.radians(92.0 * (1.0 - env) + 74.0 * env), 3, "Z") @ Matrix.Rotation(math.radians(14.0 * (1.0 - env) + (-36.0) * env), 3, "X")
            rh_rot = Matrix.Rotation(math.radians(-10.0 * (1.0 - env) + 10.0 * env), 3, "Y") @ Matrix.Rotation(math.radians(6.0), 3, "Z")
            r_curl = 16.0 * (1.0 - env) + 8.0 * env

            lua_rot = (
                Matrix.Rotation(math.radians(-22.0 - 6.0 * env), 3, "Z")
                @ Matrix.Rotation(math.radians(58.0 - 2.0 * env), 3, "Y")
                @ Matrix.Rotation(math.radians(38.0 + 4.0 * env), 3, "X")
            )
            lla_rot = Matrix.Rotation(math.radians(-86.0 - 8.0 * env), 3, "Z") @ Matrix.Rotation(math.radians(-16.0), 3, "X")

        elif clip_name == "factory_listen_lean":
            gentle_breath = math.sin(phase)
            micro_nod = math.sin(phase * 2.0)
            hips_rot = Matrix.Rotation(math.radians(0.6 * gentle_breath), 3, "Z")
            spine_rot = Matrix.Rotation(math.radians(2.6 - 0.5 * gentle_breath), 3, "X") @ Matrix.Rotation(math.radians(0.6 * gentle_breath), 3, "Y")
            chest_rot = Matrix.Rotation(math.radians(2.4 - 0.6 * gentle_breath), 3, "X") @ Matrix.Rotation(math.radians(1.0), 3, "Z")
            uchest_rot = Matrix.Rotation(math.radians(0.5 - 0.4 * gentle_breath), 3, "X")
            neck_rot = Matrix.Rotation(math.radians(-1.4 + 0.5 * micro_nod), 3, "X") @ Matrix.Rotation(math.radians(2.0), 3, "Y")
            head_rot = Matrix.Rotation(math.radians(-1.8 + 0.9 * micro_nod), 3, "X") @ Matrix.Rotation(math.radians(4.8 + 0.8 * gentle_breath), 3, "Y") @ Matrix.Rotation(math.radians(-1.5), 3, "Z")

            lua_rot = (
                Matrix.Rotation(math.radians(-18.0 - 0.8 * gentle_breath), 3, "Z")
                @ Matrix.Rotation(math.radians(66.0 - 1.0 * gentle_breath), 3, "Y")
                @ Matrix.Rotation(math.radians(32.0), 3, "X")
            )
            lla_rot = Matrix.Rotation(math.radians(-74.0 - 1.5 * gentle_breath), 3, "Z") @ Matrix.Rotation(math.radians(-12.0), 3, "X")
            lh_rot = Matrix.Rotation(math.radians(-6.0), 3, "Z") @ Matrix.Rotation(math.radians(8.0), 3, "Y")

            rua_rot = (
                Matrix.Rotation(math.radians(20.0 + 0.8 * gentle_breath), 3, "Z")
                @ Matrix.Rotation(math.radians(-64.0 + 1.0 * gentle_breath), 3, "Y")
                @ Matrix.Rotation(math.radians(-34.0), 3, "X")
            )
            rla_rot = Matrix.Rotation(math.radians(78.0 + 1.5 * gentle_breath), 3, "Z") @ Matrix.Rotation(math.radians(12.0), 3, "X")
            rh_rot = Matrix.Rotation(math.radians(6.0), 3, "Z") @ Matrix.Rotation(math.radians(-8.0), 3, "Y")

        elif clip_name == "factory_celebrate":
            env = math.sin(math.pi * t) ** 0.78
            pulse = math.sin(t * math.pi * 2.0) * env
            hips_rot = Matrix.Rotation(math.radians(-2.2 * env), 3, "Z")
            spine_rot = Matrix.Rotation(math.radians(-2.5 * env), 3, "X") @ Matrix.Rotation(math.radians(2.2 * env), 3, "Y")
            chest_rot = Matrix.Rotation(math.radians(-3.2 * env - 1.0 * pulse), 3, "X") @ Matrix.Rotation(math.radians(-4.0 * env), 3, "Z")
            uchest_rot = Matrix.Rotation(math.radians(-1.6 * env), 3, "X")
            neck_rot = Matrix.Rotation(math.radians(-1.5 * env), 3, "X") @ Matrix.Rotation(math.radians(-2.4 * env), 3, "Y")
            head_rot = Matrix.Rotation(math.radians(-2.6 * env - 1.4 * pulse), 3, "X") @ Matrix.Rotation(math.radians(-4.2 * env), 3, "Y") @ Matrix.Rotation(math.radians(2.8 * env), 3, "Z")

            rua_rot = (
                Matrix.Rotation(math.radians(26.0 * (1.0 - env) + 50.0 * env), 3, "Z")
                @ Matrix.Rotation(math.radians(-54.0 * (1.0 - env) + (-18.0 + 4.0 * pulse) * env), 3, "Y")
                @ Matrix.Rotation(math.radians(-42.0 * (1.0 - env) + (-66.0) * env), 3, "X")
            )
            rla_rot = Matrix.Rotation(math.radians(92.0 * (1.0 - env) + (98.0 + 8.0 * pulse) * env), 3, "Z") @ Matrix.Rotation(math.radians(14.0 * (1.0 - env) + (-16.0) * env), 3, "X")
            rh_rot = Matrix.Rotation(math.radians(6.0 * (1.0 - env) + (6.0 * pulse) * env), 3, "Z") @ Matrix.Rotation(math.radians(-10.0 * (1.0 - env) + 12.0 * env), 3, "Y")
            r_curl = 16.0 * (1.0 - env) + 26.0 * env

            lua_rot = (
                Matrix.Rotation(math.radians(-22.0 * (1.0 - env) + (-26.0) * env), 3, "Z")
                @ Matrix.Rotation(math.radians(58.0 * (1.0 - env) + 46.0 * env), 3, "Y")
                @ Matrix.Rotation(math.radians(38.0 * (1.0 - env) + 44.0 * env), 3, "X")
            )
            lla_rot = Matrix.Rotation(math.radians(-86.0 * (1.0 - env) + (-84.0) * env), 3, "Z") @ Matrix.Rotation(math.radians(-16.0 * (1.0 - env) + 16.0 * env), 3, "X")
            lh_rot = Matrix.Rotation(math.radians(-6.0 * (1.0 - env) + 6.0 * env), 3, "Z") @ Matrix.Rotation(math.radians(10.0), 3, "Y")
            l_curl = 18.0 * (1.0 - env) + 10.0 * env

        elif clip_name == "factory_think":
            env = math.sin(math.pi * t) ** 0.72
            subtle = math.sin(t * math.pi * 2.0) * env
            hips_rot = Matrix.Rotation(math.radians(2.0 * env), 3, "Z")
            spine_rot = Matrix.Rotation(math.radians(1.8 * env), 3, "X") @ Matrix.Rotation(math.radians(-2.2 * env), 3, "Y")
            chest_rot = Matrix.Rotation(math.radians(1.5 * env), 3, "X") @ Matrix.Rotation(math.radians(3.0 * env), 3, "Z")
            neck_rot = Matrix.Rotation(math.radians(2.5 * env), 3, "Y")
            head_rot = Matrix.Rotation(math.radians(-2.5 * env + 1.2 * subtle), 3, "X") @ Matrix.Rotation(math.radians(7.5 * env), 3, "Y") @ Matrix.Rotation(math.radians(-4.0 * env), 3, "Z")

            rua_rot = (
                Matrix.Rotation(math.radians(26.0 * (1.0 - env) + 42.0 * env), 3, "Z")
                @ Matrix.Rotation(math.radians(-54.0 * (1.0 - env) + (-22.0 + 1.8 * subtle) * env), 3, "Y")
                @ Matrix.Rotation(math.radians(-42.0 * (1.0 - env) + (-62.0) * env), 3, "X")
            )
            rla_rot = Matrix.Rotation(math.radians(92.0 * (1.0 - env) + (118.0 + 3.0 * subtle) * env), 3, "Z") @ Matrix.Rotation(math.radians(14.0 * (1.0 - env) + 18.0 * env), 3, "X")
            rh_rot = Matrix.Rotation(math.radians(6.0 * (1.0 - env) + 14.0 * env), 3, "Z") @ Matrix.Rotation(math.radians(-16.0 * env), 3, "Y")
            r_curl = 16.0 * (1.0 - env) + 28.0 * env

            lua_rot = (
                Matrix.Rotation(math.radians(-22.0 * (1.0 - env) + (-34.0) * env), 3, "Z")
                @ Matrix.Rotation(math.radians(58.0 * (1.0 - env) + 52.0 * env), 3, "Y")
                @ Matrix.Rotation(math.radians(38.0 * (1.0 - env) + 34.0 * env), 3, "X")
            )
            lla_rot = Matrix.Rotation(math.radians(-86.0 * (1.0 - env) + (-102.0) * env), 3, "Z") @ Matrix.Rotation(math.radians(-16.0), 3, "X")
            l_curl = 18.0 * (1.0 - env) + 22.0 * env

        elif clip_name == "factory_heart":
            env = math.sin(math.pi * t) ** 0.74
            spine_rot = Matrix.Rotation(math.radians(2.8 * env), 3, "X")
            chest_rot = Matrix.Rotation(math.radians(2.2 * env), 3, "X") @ Matrix.Rotation(math.radians(-2.0 * env), 3, "Z")
            head_rot = Matrix.Rotation(math.radians(3.5 * env), 3, "X") @ Matrix.Rotation(math.radians(-4.0 * env), 3, "Y")

            rua_rot = (
                Matrix.Rotation(math.radians(26.0 * (1.0 - env) + 50.0 * env), 3, "Z")
                @ Matrix.Rotation(math.radians(-54.0 * (1.0 - env) + (-34.0) * env), 3, "Y")
                @ Matrix.Rotation(math.radians(-42.0 * (1.0 - env) + (-56.0) * env), 3, "X")
            )
            rla_rot = Matrix.Rotation(math.radians(92.0 * (1.0 - env) + 114.0 * env), 3, "Z") @ Matrix.Rotation(math.radians(14.0 * (1.0 - env) + 22.0 * env), 3, "X")
            rh_rot = Matrix.Rotation(math.radians(6.0 * (1.0 - env) - 10.0 * env), 3, "Z") @ Matrix.Rotation(math.radians(-10.0 * (1.0 - env) - 18.0 * env), 3, "Y")
            r_curl = 16.0 * (1.0 - env) + 10.0 * env

            lua_rot = (
                Matrix.Rotation(math.radians(-22.0 * (1.0 - env) + (-28.0) * env), 3, "Z")
                @ Matrix.Rotation(math.radians(58.0 * (1.0 - env) + 54.0 * env), 3, "Y")
                @ Matrix.Rotation(math.radians(38.0), 3, "X")
            )
            lla_rot = Matrix.Rotation(math.radians(-86.0 * (1.0 - env) + (-88.0) * env), 3, "Z") @ Matrix.Rotation(math.radians(-16.0), 3, "X")
            l_curl = 18.0 * (1.0 - env) + 14.0 * env

        elif clip_name == "factory_shrug":
            env = math.sin(math.pi * t) ** 0.72
            pulse = math.sin(t * math.pi * 2.0) * env
            hips_rot = Matrix.Rotation(math.radians(-2.0 * env), 3, "Z")
            spine_rot = Matrix.Rotation(math.radians(-1.5 * env), 3, "X") @ Matrix.Rotation(math.radians(3.0 * env), 3, "Y")
            chest_rot = Matrix.Rotation(math.radians(-2.0 * env), 3, "X") @ Matrix.Rotation(math.radians(-3.5 * env), 3, "Z")
            head_rot = Matrix.Rotation(math.radians(-1.5 * env), 3, "X") @ Matrix.Rotation(math.radians(-6.5 * env), 3, "Y") @ Matrix.Rotation(math.radians(3.0 * env), 3, "Z")
            lsh_rot = Matrix.Rotation(math.radians(5.0 * (1.0 - env) - 6.0 * env), 3, "Y")
            rsh_rot = Matrix.Rotation(math.radians(-5.0 * (1.0 - env) + 6.0 * env), 3, "Y")

            rua_rot = (
                Matrix.Rotation(math.radians(26.0 * (1.0 - env) + 46.0 * env), 3, "Z")
                @ Matrix.Rotation(math.radians(-54.0 * (1.0 - env) + (-34.0 + 3.0 * pulse) * env), 3, "Y")
                @ Matrix.Rotation(math.radians(-42.0 * (1.0 - env) + (-52.0) * env), 3, "X")
            )
            rla_rot = Matrix.Rotation(math.radians(92.0 * (1.0 - env) + (90.0 + 4.0 * pulse) * env), 3, "Z") @ Matrix.Rotation(math.radians(14.0 * (1.0 - env) - 38.0 * env), 3, "X")
            rh_rot = Matrix.Rotation(math.radians(6.0 * (1.0 - env) + 12.0 * env), 3, "Z") @ Matrix.Rotation(math.radians(-10.0 * (1.0 - env) + 14.0 * env), 3, "Y")
            r_curl = 16.0 * (1.0 - env) + 6.0 * env

            lua_rot = (
                Matrix.Rotation(math.radians(-22.0 * (1.0 - env) + (-26.0) * env), 3, "Z")
                @ Matrix.Rotation(math.radians(58.0 * (1.0 - env) + (36.0 - 3.0 * pulse) * env), 3, "Y")
                @ Matrix.Rotation(math.radians(38.0 * (1.0 - env) + 54.0 * env), 3, "X")
            )
            lla_rot = Matrix.Rotation(math.radians(-86.0 * (1.0 - env) + (-72.0 - 4.0 * pulse) * env), 3, "Z") @ Matrix.Rotation(math.radians(-16.0 * (1.0 - env) + 42.0 * env), 3, "X")
            lh_rot = Matrix.Rotation(math.radians(-6.0 * (1.0 - env) - 12.0 * env), 3, "Z") @ Matrix.Rotation(math.radians(12.0 * (1.0 - env) - 14.0 * env), 3, "Y")
            l_curl = 18.0 * (1.0 - env) + 6.0 * env

        elif clip_name == "factory_point_monitors":
            env = math.sin(math.pi * t) ** 0.74
            hips_rot = Matrix.Rotation(math.radians(-4.2 * env), 3, "Z")
            spine_rot = Matrix.Rotation(math.radians(2.8 * env), 3, "X") @ Matrix.Rotation(math.radians(-5.5 * env), 3, "Z")
            chest_rot = Matrix.Rotation(math.radians(2.4 * env), 3, "X") @ Matrix.Rotation(math.radians(-7.5 * env), 3, "Z")
            neck_rot = Matrix.Rotation(math.radians(2.8 * env), 3, "X") @ Matrix.Rotation(math.radians(-5.5 * env), 3, "Z")
            head_rot = Matrix.Rotation(math.radians(3.2 * env), 3, "X") @ Matrix.Rotation(math.radians(-7.5 * env), 3, "Z")

            rua_rot = (
                Matrix.Rotation(math.radians(26.0 * (1.0 - env) + 52.0 * env), 3, "Z")
                @ Matrix.Rotation(math.radians(-54.0 * (1.0 - env) + (-26.0) * env), 3, "Y")
                @ Matrix.Rotation(math.radians(-42.0 * (1.0 - env) + (-54.0) * env), 3, "X")
            )
            rla_rot = Matrix.Rotation(math.radians(92.0 * (1.0 - env) + 78.0 * env), 3, "Z") @ Matrix.Rotation(math.radians(14.0 * (1.0 - env) - 36.0 * env), 3, "X")
            rh_rot = Matrix.Rotation(math.radians(6.0 * (1.0 - env) + 10.0 * env), 3, "Z") @ Matrix.Rotation(math.radians(-10.0 * (1.0 - env) + 12.0 * env), 3, "Y")
            r_curl = 16.0 * (1.0 - env) + 8.0 * env

            lua_rot = (
                Matrix.Rotation(math.radians(-22.0 * (1.0 - env) + (-34.0) * env), 3, "Z")
                @ Matrix.Rotation(math.radians(58.0 * (1.0 - env) + 52.0 * env), 3, "Y")
                @ Matrix.Rotation(math.radians(38.0), 3, "X")
            )
            lla_rot = Matrix.Rotation(math.radians(-86.0 * (1.0 - env) + (-96.0) * env), 3, "Z") @ Matrix.Rotation(math.radians(-16.0), 3, "X")
            l_curl = 18.0 * (1.0 - env) + 16.0 * env

        elif clip_name == "factory_gate_block":
            # Exterior Cyber Gate SHALL NOT PASS stance (seamless loop):
            # Firm attentive posture, right palm raised forward in clear "hold / pass gate check first",
            # left hand poised near waist utility belt!
            b_slow = math.sin(phase)
            hips_rot = Matrix.Rotation(math.radians(-4.5 + 0.8 * b_slow), 3, "Z")
            spine_rot = Matrix.Rotation(math.radians(-1.8 + 0.6 * b_slow), 3, "X") @ Matrix.Rotation(math.radians(2.0), 3, "Z")
            chest_rot = Matrix.Rotation(math.radians(-2.0 + 0.8 * b_slow), 3, "X") @ Matrix.Rotation(math.radians(2.5), 3, "Z")
            neck_rot = Matrix.Rotation(math.radians(1.0), 3, "X")
            head_rot = Matrix.Rotation(math.radians(2.0 + 0.8 * b_slow), 3, "X") @ Matrix.Rotation(math.radians(2.5 * math.sin(phase)), 3, "Y")

            # Right arm lifted forward-out with open palm "STOP / CHECK CONFIG"
            rua_rot = (
                Matrix.Rotation(math.radians(52.0), 3, "Z")
                @ Matrix.Rotation(math.radians(-26.0 + 1.5 * b_slow), 3, "Y")
                @ Matrix.Rotation(math.radians(-58.0), 3, "X")
            )
            rla_rot = Matrix.Rotation(math.radians(74.0 + 2.0 * b_slow), 3, "Z") @ Matrix.Rotation(math.radians(-12.0), 3, "X")
            rh_rot = Matrix.Rotation(math.radians(18.0), 3, "Z") @ Matrix.Rotation(math.radians(-28.0), 3, "Y")
            r_curl = 4.0  # crisp open halt palm

            # Left arm relaxed down at side/utility belt
            lua_rot = (
                Matrix.Rotation(math.radians(-10.0), 3, "Z")
                @ Matrix.Rotation(math.radians(68.0 - 1.0 * b_slow), 3, "Y")
                @ Matrix.Rotation(math.radians(18.0), 3, "X")
            )
            lla_rot = Matrix.Rotation(math.radians(-38.0 - 1.5 * b_slow), 3, "Z") @ Matrix.Rotation(math.radians(-10.0), 3, "X")
            lh_rot = Matrix.Rotation(math.radians(-4.0), 3, "Z") @ Matrix.Rotation(math.radians(8.0), 3, "Y")
            l_curl = 22.0

        elif clip_name == "factory_gate_welcome":
            # Exterior Cyber Gate PASS welcome gesture: smooth welcoming right-arm invite sweep + warm nod!
            env = math.sin(math.pi * t) ** 0.76
            hips_rot = Matrix.Rotation(math.radians(3.5 * env), 3, "Z")
            spine_rot = Matrix.Rotation(math.radians(3.5 * env), 3, "X") @ Matrix.Rotation(math.radians(4.0 * env), 3, "Z")
            chest_rot = Matrix.Rotation(math.radians(3.0 * env), 3, "X") @ Matrix.Rotation(math.radians(5.0 * env), 3, "Z")
            neck_rot = Matrix.Rotation(math.radians(2.5 * env), 3, "X")
            head_rot = Matrix.Rotation(math.radians(4.5 * env), 3, "X") @ Matrix.Rotation(math.radians(-4.0 * env), 3, "Y")

            # Left arm sweeps gracefully inward toward the opening blast gate!
            lua_rot = (
                Matrix.Rotation(math.radians(-22.0 * (1.0 - env) + (-44.0) * env), 3, "Z")
                @ Matrix.Rotation(math.radians(58.0 * (1.0 - env) + 30.0 * env), 3, "Y")
                @ Matrix.Rotation(math.radians(38.0 * (1.0 - env) + 56.0 * env), 3, "X")
            )
            lla_rot = Matrix.Rotation(math.radians(-86.0 * (1.0 - env) + (-52.0) * env), 3, "Z") @ Matrix.Rotation(math.radians(-16.0 * (1.0 - env) + 38.0 * env), 3, "X")
            lh_rot = Matrix.Rotation(math.radians(-6.0 * (1.0 - env) - 10.0 * env), 3, "Z") @ Matrix.Rotation(math.radians(12.0 * (1.0 - env) - 12.0 * env), 3, "Y")
            l_curl = 18.0 * (1.0 - env) + 6.0 * env

            # Right hand rests warmly near collarbone/chest
            rua_rot = (
                Matrix.Rotation(math.radians(26.0 * (1.0 - env) + 46.0 * env), 3, "Z")
                @ Matrix.Rotation(math.radians(-54.0 * (1.0 - env) + (-38.0) * env), 3, "Y")
                @ Matrix.Rotation(math.radians(-42.0 * (1.0 - env) + (-50.0) * env), 3, "X")
            )
            rla_rot = Matrix.Rotation(math.radians(92.0 * (1.0 - env) + 108.0 * env), 3, "Z") @ Matrix.Rotation(math.radians(14.0 * (1.0 - env) + 16.0 * env), 3, "X")
            r_curl = 16.0 * (1.0 - env) + 10.0 * env

        key_rot("hips", hips_rot, f)
        key_rot("spine", spine_rot, f)
        key_rot("chest", chest_rot, f)
        key_rot("upper_chest", uchest_rot, f)
        key_rot("neck", neck_rot, f)
        key_rot("head", head_rot, f)
        key_rot("left_shoulder", lsh_rot, f)
        key_rot("right_shoulder", rsh_rot, f)
        key_rot("left_upper_arm", lua_rot, f)
        key_rot("left_lower_arm", lla_rot, f)
        key_rot("left_hand", lh_rot, f)
        key_rot("right_upper_arm", rua_rot, f)
        key_rot("right_lower_arm", rla_rot, f)
        key_rot("right_hand", rh_rot, f)
        set_finger_curl(pbones, bone_map, w2q, "left", l_curl, f)
        set_finger_curl(pbones, bone_map, w2q, "right", r_curl, f)

    bpy.ops.object.mode_set(mode="OBJECT")
    assert len(action.slots) == 1, f"Expected strictly 1 slot on {clip_name}, got {len(action.slots)}"

    out_pub = PUB_ANIM_DIR / f"{clip_name}.vrma"
    res = bpy.ops.export_scene.vrma(filepath=str(out_pub), armature_object_name=arm.name)
    print(f"EXPORTED {clip_name}.vrma: slots={len(action.slots)}, frames={num_intervals + 1}, bytes={out_pub.stat().st_size}, res={res}")


def main() -> None:
    all_clips = [
        ("factory_idle", 180, 30),
        ("factory_listen_lean", 90, 30),
        ("factory_wave", 75, 30),
        ("factory_dispatch", 84, 30),
        ("factory_point_monitors", 84, 30),
        ("factory_celebrate", 78, 30),
        ("factory_think", 84, 30),
        ("factory_heart", 78, 30),
        ("factory_shrug", 75, 30),
        ("factory_gate_block", 90, 30),
        ("factory_gate_welcome", 84, 30),
    ]
    only: set[str] | None = None
    if "--" in sys.argv:
        extra = [a for a in sys.argv[sys.argv.index("--") + 1 :] if not a.startswith("-")]
        if extra:
            only = set(extra)
    for name, frames, fps in all_clips:
        if only is not None and name not in only:
            continue
        build_clip(name, frames, fps=fps)


if __name__ == "__main__":
    main()
