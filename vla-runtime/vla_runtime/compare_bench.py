"""Sequential multi-policy VLA comparison engine for 16 GB GPUs (SmolVLA V2 / pi0.5 V2 / GR00T N1.7 V2).

Guarantees:
- STRICT SEQUENTIAL EXECUTION: NEVER loads 2 heavy VLA policies into VRAM simultaneously.
  For each model: load -> record load_ms & peak_vram_gib -> predict full chunk -> optional
  3-prompt counterfactual language probe on the exact frozen frame -> unload_policy() -> next model.
- Pure-CPU `mock_mode=True` for deterministic CI & unit testing (zero CUDA / zero weights required).
- Offline local `yanshi-robotics/so101-snack-sorting-v2-dev` sample loader (`list_v2_dev_samples` /
  `load_v2_dev_sample`) so Debug Compare works even with ZERO robot hardware connected.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .policy_loader import LoadedPolicyBundle, load_warm_policy, predict_full_chunk, unload_policy
from .rest_pose import DEFAULT_REST_POSE_DEG, JOINT_NAMES

DEFAULT_CANONICAL_PROMPTS: dict[str, str] = {
    "left_guoren": "Put the brown macadamia snack into the left box.",
    "middle_nangua": "Put the pumpkin seed crisp into the middle box.",
    "right_mahua": "Put the yellow twist snack into the right box.",
}

UNIFIED_HEAD_END = 15
UNIFIED_TAIL_START = 16
UNIFIED_TAIL_END = 40
MIN_LANG_DELTA_DEG = 3.0


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_rest_state_vec() -> list[float]:
    return [float(DEFAULT_REST_POSE_DEG[k]) for k in JOINT_NAMES]


def _encode_rgb_to_jpg_b64(rgb: np.ndarray, quality: int = 85) -> str:
    arr = np.asarray(rgb)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    try:
        import cv2

        bgr = cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if ok:
            return base64.b64encode(buf.tobytes()).decode("ascii")
    except Exception:
        pass
    from PIL import Image
    import io

    im = Image.fromarray(np.ascontiguousarray(arr), mode="RGB")
    out = io.BytesIO()
    im.save(out, format="JPEG", quality=int(quality))
    return base64.b64encode(out.getvalue()).decode("ascii")


def _decode_jpg_b64_to_rgb(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    try:
        import cv2

        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is not None:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        pass
    from PIL import Image
    import io

    with Image.open(io.BytesIO(raw)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _make_synthetic_rgb(role: str, width: int = 320, height: int = 240) -> np.ndarray:
    y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    img = np.zeros((height, width, 3), dtype=np.uint8)
    if role == "top":
        img[:, :, 0] = np.clip((0.12 + 0.25 * x) * 255, 0, 255).astype(np.uint8)
        img[:, :, 1] = np.clip((0.28 + 0.35 * y) * 255, 0, 255).astype(np.uint8)
        img[:, :, 2] = np.clip((0.18 + 0.20 * (1.0 - x)) * 255, 0, 255).astype(np.uint8)
    else:
        img[:, :, 0] = np.clip((0.22 + 0.30 * y) * 255, 0, 255).astype(np.uint8)
        img[:, :, 1] = np.clip((0.18 + 0.25 * x) * 255, 0, 255).astype(np.uint8)
        img[:, :, 2] = np.clip((0.30 + 0.28 * (1.0 - y)) * 255, 0, 255).astype(np.uint8)
    return img


def _resolve_v2_dev_dataset_dir(dev_dir: Path | str | None = None) -> Path | None:
    """Locate locally cached `yanshi-robotics/so101-snack-sorting-v2-dev` strictly offline."""
    if dev_dir is not None and str(dev_dir).strip():
        explicit = Path(dev_dir).expanduser()
        if explicit.is_dir() and ((explicit / "meta" / "info.json").is_file() or (explicit / "samples.json").is_file()):
            return explicit.resolve()
        return None
    candidates: list[Path] = []
    env_dir = (os.environ.get("ALICE_V2_DEV_DATASET_DIR") or "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())

    hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")).expanduser()
    candidates.append(hf_home / "lerobot" / "yanshi-robotics" / "so101-snack-sorting-v2-dev")

    hub_snaps = hf_home / "hub" / "datasets--yanshi-robotics--so101-snack-sorting-v2-dev" / "snapshots"
    if hub_snaps.is_dir():
        snaps = sorted(
            (p for p in hub_snaps.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        candidates.extend(snaps)

    candidates.append(_repo_root() / "temp" / "v2-dev")
    # Standard Season-1 monorepo sibling discovery (zero private path hardcoding)
    if len(_repo_root().parents) >= 2:
        candidates.append(
            _repo_root().parents[1]
            / "M1-Dataset"
            / "vla"
            / "2026-11-29-snack-sorting-task-v2"
            / "smolvla-and-groot"
            / "sort_dev"
        )

    for cand in candidates:
        if not cand.is_dir():
            continue
        if (cand / "meta" / "info.json").is_file() or (cand / "samples.json").is_file():
            return cand.resolve()
    return None


def _open_local_lerobot_dev_dataset(dev_root: Path) -> Any:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset(
        repo_id="yanshi-robotics/so101-snack-sorting-v2-dev",
        root=str(dev_root),
    )


def _short_task_tag(task: str) -> str:
    low = task.lower()
    if "left" in low or "macadamia" in low:
        return "left · macadamia"
    if "middle" in low or "pumpkin" in low:
        return "middle · pumpkin"
    if "right" in low or "twist" in low:
        return "right · twist"
    return task[:28]


def list_v2_dev_samples(dev_dir: Path | str | None = None, limit: int = 24) -> list[dict[str, Any]]:
    """List representative carry-phase (62.5%) dev frames from local `so101-snack-sorting-v2-dev` cache.

    Returns an empty list cleanly if the dataset is not cached locally (never triggers network downloads).
    """
    root = _resolve_v2_dev_dataset_dir(dev_dir)
    if root is None:
        return []

    # Lightweight fixture support (used in CPU unit tests & exported sample packs)
    fixture_json = root / "samples.json"
    if fixture_json.is_file():
        try:
            raw = json.loads(fixture_json.read_text(encoding="utf-8"))
            items = raw if isinstance(raw, list) else raw.get("samples", [])
            out: list[dict[str, Any]] = []
            for idx, item in enumerate(items[: max(1, int(limit))]):
                task = str(item.get("task") or DEFAULT_CANONICAL_PROMPTS["left_guoren"])
                ep_idx = int(item.get("episode_index", idx))
                prog = float(item.get("progress", 0.625))
                out.append(
                    {
                        "sample_idx": idx,
                        "episode_index": ep_idx,
                        "dataset_index": int(item.get("dataset_index", idx)),
                        "progress": round(prog, 3),
                        "task": task,
                        "label": str(item.get("label") or f"ep{ep_idx:02d} · {int(round(prog * 100))}% · {_short_task_tag(task)}"),
                    }
                )
            return out
        except Exception:
            return []

    try:
        ds = _open_local_lerobot_dev_dataset(root)
        total_ep = int(ds.meta.total_episodes)
        samples: list[dict[str, Any]] = []
        for ep_idx in range(min(total_ep, max(1, int(limit)))):
            ep_meta = ds.meta.episodes[ep_idx]
            lo = int(ep_meta["dataset_from_index"])
            hi = int(ep_meta["dataset_to_index"])
            span = max(1, hi - lo)
            carry_idx = min(hi - 1, lo + int(span * 0.625))
            tasks_field = ep_meta.get("tasks")
            if isinstance(tasks_field, list) and tasks_field:
                task = str(tasks_field[0])
            else:
                task = str(ds[carry_idx]["task"])
            prog = round(float((carry_idx - lo) / max(1, hi - lo - 1)), 3)
            samples.append(
                {
                    "sample_idx": ep_idx,
                    "episode_index": ep_idx,
                    "dataset_index": carry_idx,
                    "progress": prog,
                    "task": task,
                    "label": f"ep{ep_idx:02d} · {int(round(prog * 100))}% · {_short_task_tag(task)}",
                }
            )
        return samples
    except Exception:
        return []


def load_v2_dev_sample(sample_idx: int, dev_dir: Path | str | None = None) -> dict[str, Any]:
    """Load one frozen dev observation (TOP+WRIST images, 6-joint state, task, and 40-step GT chunk)."""
    root = _resolve_v2_dev_dataset_dir(dev_dir)
    if root is None:
        raise FileNotFoundError(
            "Local V2 dev dataset cache (yanshi-robotics/so101-snack-sorting-v2-dev) not found. "
            "Set ALICE_V2_DEV_DATASET_DIR or cache it locally."
        )

    fixture_json = root / "samples.json"
    if fixture_json.is_file():
        raw = json.loads(fixture_json.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else raw.get("samples", [])
        if not items:
            raise IndexError("V2 dev fixture contains no samples")
        idx = max(0, min(len(items) - 1, int(sample_idx)))
        item = items[idx]
        top_b64 = str(item.get("top_jpg_b64") or "")
        wrist_b64 = str(item.get("wrist_jpg_b64") or "")
        top_rgb = _decode_jpg_b64_to_rgb(top_b64) if top_b64 else _make_synthetic_rgb("top")
        wrist_rgb = _decode_jpg_b64_to_rgb(wrist_b64) if wrist_b64 else _make_synthetic_rgb("wrist")
        if not top_b64:
            top_b64 = _encode_rgb_to_jpg_b64(top_rgb)
        if not wrist_b64:
            wrist_b64 = _encode_rgb_to_jpg_b64(wrist_rgb)
        state = [float(v) for v in (item.get("state_deg") or _default_rest_state_vec())]
        gt_chunk = item.get("gt_chunk")
        return {
            "source": "v2_dev_sample",
            "sample_idx": idx,
            "episode_index": int(item.get("episode_index", idx)),
            "dataset_index": int(item.get("dataset_index", idx)),
            "progress": float(item.get("progress", 0.625)),
            "task": str(item.get("task") or DEFAULT_CANONICAL_PROMPTS["left_guoren"]),
            "state_deg": state,
            "top_rgb": top_rgb,
            "wrist_rgb": wrist_rgb,
            "top_jpg_b64": top_b64,
            "wrist_jpg_b64": wrist_b64,
            "gt_chunk": gt_chunk,
        }

    ds = _open_local_lerobot_dev_dataset(root)
    total_ep = int(ds.meta.total_episodes)
    if total_ep <= 0:
        raise IndexError("V2 dev dataset has zero episodes")
    ep_idx = max(0, min(total_ep - 1, int(sample_idx)))
    ep_meta = ds.meta.episodes[ep_idx]
    lo = int(ep_meta["dataset_from_index"])
    hi = int(ep_meta["dataset_to_index"])
    span = max(1, hi - lo)
    idx = min(hi - 1, lo + int(span * 0.625))
    item = ds[idx]

    def _to_uint8_rgb(tensor_img: Any) -> np.ndarray:
        arr = tensor_img.detach().cpu().numpy() if hasattr(tensor_img, "detach") else np.asarray(tensor_img)
        if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
            arr = np.transpose(arr, (1, 2, 0))
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)

    top_rgb = _to_uint8_rgb(item["observation.images.top"])
    wrist_rgb = _to_uint8_rgb(item["observation.images.wrist"])
    state_t = item["observation.state"]
    state_np = state_t.detach().cpu().float().numpy().reshape(-1) if hasattr(state_t, "detach") else np.asarray(state_t, dtype=np.float32).reshape(-1)

    end = min(hi, idx + UNIFIED_TAIL_END)
    gt_steps: list[list[float]] = []
    for k in range(idx, end):
        act = ds[k]["action"]
        vec = act.detach().cpu().float().numpy().reshape(-1) if hasattr(act, "detach") else np.asarray(act, dtype=np.float32).reshape(-1)
        gt_steps.append([round(float(x), 4) for x in vec.tolist()])
    while len(gt_steps) < UNIFIED_TAIL_END and gt_steps:
        gt_steps.append(list(gt_steps[-1]))

    prog = round(float((idx - lo) / max(1, hi - lo - 1)), 4)
    return {
        "source": "v2_dev_sample",
        "sample_idx": ep_idx,
        "episode_index": ep_idx,
        "dataset_index": idx,
        "progress": prog,
        "task": str(item["task"]),
        "state_deg": [round(float(x), 4) for x in state_np.tolist()],
        "top_rgb": top_rgb,
        "wrist_rgb": wrist_rgb,
        "top_jpg_b64": _encode_rgb_to_jpg_b64(top_rgb),
        "wrist_jpg_b64": _encode_rgb_to_jpg_b64(wrist_rgb),
        "gt_chunk": gt_steps,
    }


def _extract_slice(chunk: np.ndarray, start: int, end: int) -> np.ndarray:
    hi = min(chunk.shape[0], end)
    lo = min(start, max(0, hi - 1))
    return chunk[lo:hi]


def _compute_single_frame_language_probe(
    chunks_by_tag: dict[str, np.ndarray],
    *,
    min_lang_delta_deg: float = MIN_LANG_DELTA_DEG,
) -> dict[str, Any]:
    """Compute exact carry-phase counterfactual language probe metrics on `[16:40]` & `[0:15]`."""
    keys = ("left_guoren", "middle_nangua", "right_mahua")
    tails: dict[str, np.ndarray] = {}
    heads: dict[str, np.ndarray] = {}
    tail_pan: dict[str, float] = {}
    head_pan: dict[str, float] = {}

    for tag in keys:
        ch = chunks_by_tag[tag]
        tail = _extract_slice(ch, UNIFIED_TAIL_START, UNIFIED_TAIL_END)
        head = _extract_slice(ch, 0, UNIFIED_HEAD_END)
        tails[tag] = tail
        heads[tag] = head
        tail_pan[tag] = round(float(np.mean(tail[:, 0])), 3)
        head_pan[tag] = round(float(np.mean(head[:, 0])), 3)

    pan_l, pan_m, pan_r = tail_pan["left_guoren"], tail_pan["middle_nangua"], tail_pan["right_mahua"]
    pan_spread = round(max(pan_l, pan_m, pan_r) - min(pan_l, pan_m, pan_r), 3)
    pair_pan = {
        "LM": round(abs(pan_l - pan_m), 3),
        "MR": round(abs(pan_m - pan_r), 3),
        "LR": round(abs(pan_l - pan_r), 3),
    }

    def _pair_l1(a_key: str, b_key: str) -> float:
        a, b = tails[a_key], tails[b_key]
        mt = min(a.shape[0], b.shape[0])
        return round(float(np.mean(np.abs(a[:mt] - b[:mt]))), 3)

    pair_l1 = {
        "LM": _pair_l1("left_guoren", "middle_nangua"),
        "MR": _pair_l1("middle_nangua", "right_mahua"),
        "LR": _pair_l1("left_guoren", "right_mahua"),
    }
    monotonic_strict = bool((pan_l > pan_m > pan_r) or (pan_l < pan_m < pan_r))
    physical_order = bool(pan_l > pan_m > pan_r)
    pair_passed = {
        pk: bool((pair_pan[pk] >= min_lang_delta_deg) or (pair_l1[pk] >= min_lang_delta_deg))
        for pk in ("LM", "MR", "LR")
    }
    all_pairs = all(pair_passed.values())
    lr_ok = bool((pan_spread >= min_lang_delta_deg) or (pair_l1["LR"] >= min_lang_delta_deg))
    gate_passed = bool(all_pairs and monotonic_strict and lr_ok)

    return {
        "window": f"[{UNIFIED_TAIL_START}:{UNIFIED_TAIL_END}]",
        "head_window": f"[0:{UNIFIED_HEAD_END}]",
        "tail_pan_by_prompt": tail_pan,
        "head_pan_by_prompt": head_pan,
        "pan_spread_deg": pan_spread,
        "pan_monotonic_strict": monotonic_strict,
        "pan_physical_left_gt_mid_gt_right": physical_order,
        "l1_lr_deg": pair_l1["LR"],
        "pairwise_pan_tail_deg": pair_pan,
        "pairwise_l1_tail_deg": pair_l1,
        "pairwise_passed": pair_passed,
        "min_lang_delta_deg": min_lang_delta_deg,
        "language_gate_passed": gate_passed,
    }


def _compute_gt_metrics(pred_chunk: np.ndarray, gt_chunk: np.ndarray) -> dict[str, Any]:
    h_t0 = min(1, pred_chunk.shape[0], gt_chunk.shape[0])
    h15 = min(15, pred_chunk.shape[0], gt_chunk.shape[0])
    h40 = min(40, pred_chunk.shape[0], gt_chunk.shape[0])
    err_t0 = np.abs(pred_chunk[:h_t0] - gt_chunk[:h_t0])
    err_15 = np.abs(pred_chunk[:h15] - gt_chunk[:h15])
    err_40 = np.abs(pred_chunk[:h40] - gt_chunk[:h40])
    return {
        "t0_mae_deg": round(float(np.mean(err_t0)), 3),
        "t0_arm5_mae_deg": round(float(np.mean(err_t0[:, :5])), 3),
        "per_joint_t0_abs_err": [round(float(v), 3) for v in err_t0[0].tolist()],
        "h15_overall_mae_deg": round(float(np.mean(err_15)), 3),
        "h15_arm5_mae_deg": round(float(np.mean(err_15[:, :5])), 3),
        "h15_gripper_mae_pct": round(float(np.mean(err_15[:, 5])), 3) if err_15.shape[1] >= 6 else None,
        "h40_arm5_mae_deg": round(float(np.mean(err_40[:, :5])), 3),
        "h40_gripper_mae_pct": round(float(np.mean(err_40[:, 5])), 3) if err_40.shape[1] >= 6 else None,
    }


def _compute_pairwise_deltas(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ok_models = [r for r in results if r.get("ok") and r.get("t0") and r.get("h15_traj")]
    deltas: list[dict[str, Any]] = []
    for i in range(len(ok_models)):
        for j in range(i + 1, len(ok_models)):
            a, b = ok_models[i], ok_models[j]
            t0_a = np.asarray(a["t0"], dtype=np.float32)
            t0_b = np.asarray(b["t0"], dtype=np.float32)
            t0_diff = np.abs(t0_a - t0_b)

            h15_a = np.asarray(a["h15_traj"], dtype=np.float32)
            h15_b = np.asarray(b["h15_traj"], dtype=np.float32)
            mh = min(h15_a.shape[0], h15_b.shape[0])
            h15_diff = np.abs(h15_a[:mh] - h15_b[:mh])

            deltas.append(
                {
                    "model_a": a["policy_id"],
                    "model_b": b["policy_id"],
                    "t0_mae_deg": round(float(np.mean(t0_diff)), 3),
                    "t0_arm5_mae_deg": round(float(np.mean(t0_diff[:5])), 3),
                    "t0_per_joint_abs_diff": [round(float(v), 3) for v in t0_diff.tolist()],
                    "h15_mae_deg": round(float(np.mean(h15_diff)), 3),
                    "h15_arm5_mae_deg": round(float(np.mean(h15_diff[:, :5])), 3),
                    "h15_gripper_mae_pct": round(float(np.mean(h15_diff[:, 5])), 3) if h15_diff.shape[1] >= 6 else 0.0,
                }
            )
    return deltas


class _SyntheticMockPolicy:
    """Deterministic pure-CPU policy simulator for CI / unit tests / GPU-free UI previews."""

    def __init__(self, family: str, chunk_size: int) -> None:
        self.family = family
        self.chunk_size = chunk_size

    def reset(self) -> None:
        return None

    def predict_chunk(self, state_deg: np.ndarray, task: str, seed: int) -> np.ndarray:
        rng = np.random.default_rng(int(seed) + sum(ord(c) for c in self.family) * 31)
        h = self.chunk_size
        t_grid = np.linspace(0.0, 1.0, h, dtype=np.float32)
        low = task.lower()
        # Family-specific pan response matching real V2 qualitative behavior
        if self.family == "smolvla":
            pan_target = 6.5 if "left" in low else (-12.5 if "right" in low else -3.5)
            lift_amp, elbow_amp = 42.0, -34.0
        elif self.family == "pi05":
            pan_target = -5.4 if "left" in low else (-7.6 if "right" in low else -6.4)
            lift_amp, elbow_amp = 46.0, -37.0
        else:  # groot (chunk_size=40)
            pan_target = 1.5 if "left" in low else (-10.8 if "right" in low else -5.2)
            lift_amp, elbow_amp = 38.0, -30.0

        base = np.asarray(state_deg, dtype=np.float32).reshape(6)
        chunk = np.zeros((h, 6), dtype=np.float32)
        smooth = 0.5 - 0.5 * np.cos(np.pi * t_grid)
        chunk[:, 0] = base[0] + (pan_target - base[0]) * smooth
        chunk[:, 1] = base[1] + lift_amp * np.sin(np.pi * 0.65 * t_grid)
        chunk[:, 2] = base[2] + elbow_amp * np.sin(np.pi * 0.60 * t_grid)
        chunk[:, 3] = base[3] - 18.0 * smooth
        chunk[:, 4] = base[4] + (3.5 if self.family == "groot" else 1.5) * np.sin(np.pi * t_grid)
        chunk[:, 5] = np.clip(base[5] + 22.0 * np.sin(np.pi * t_grid), 0.5, 85.0)
        chunk += rng.normal(0.0, 0.08, size=chunk.shape).astype(np.float32)
        return chunk


def _load_manifest_specs(policy_ids: list[str] | None = None) -> list[dict[str, Any]]:
    manifest_path = _repo_root() / "policies" / "MANIFEST.json"
    if not manifest_path.is_file():
        return []
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    policies = raw.get("policies", [])
    if not policy_ids:
        selected = policies
    else:
        by_id = {p["id"]: p for p in policies}
        selected = [by_id[pid] for pid in policy_ids if pid in by_id]
    specs: list[dict[str, Any]] = []
    for p in selected:
        specs.append(
            {
                "policy_id": p["id"],
                "label": p.get("label", p["id"]),
                "family": p["family"],
                "checkpoint_path": str((_repo_root() / "policies" / p["local_subdir"]).resolve()),
                "chunk_size": int(p.get("chunk_size", 40 if p["family"] == "groot" else 50)),
                "n_action_steps": int(p.get("recommended_n_action_steps", 30)),
                "inference_precision": str(p.get("inference_precision", "")),
                "estimated_vram_gb": float(p.get("estimated_vram_gb", p.get("vram_estimate_gb", 0.0))),
                "offline_v2_metrics": p.get("offline_v2_metrics"),
            }
        )
    return specs


def run_sequential_comparison(
    request: dict[str, Any],
    *,
    loader_fn: Callable[..., LoadedPolicyBundle] | None = None,
    unloader_fn: Callable[[LoadedPolicyBundle | None], None] | None = None,
    predict_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute a strict 1-at-a-time multi-policy comparison on one frozen observation."""
    compare_id = str(request.get("compare_id") or f"cmp-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}")
    created_at_iso = datetime.now(timezone.utc).isoformat()
    mock_mode = bool(request.get("mock_mode", False))
    include_probe = bool(request.get("include_language_probe", True))
    seed = int(request.get("seed", 42))
    device = "cpu" if mock_mode else str(request.get("device") or "cuda")

    canonical_tasks = dict(DEFAULT_CANONICAL_PROMPTS)
    if isinstance(request.get("canonical_tasks"), dict):
        for k in ("left_guoren", "middle_nangua", "right_mahua"):
            if request["canonical_tasks"].get(k):
                canonical_tasks[k] = str(request["canonical_tasks"][k])

    obs_in = dict(request.get("observation") or {})
    source = str(obs_in.get("source") or request.get("source") or "inline")
    dev_dir = request.get("dev_dir")

    gt_chunk_np: np.ndarray | None = None
    if source == "v2_dev_sample" and not obs_in.get("top_jpg_b64"):
        sample_idx = int(obs_in.get("sample_idx", request.get("sample_idx", 0)))
        loaded = load_v2_dev_sample(sample_idx, dev_dir=dev_dir)
        top_rgb = loaded["top_rgb"]
        wrist_rgb = loaded["wrist_rgb"]
        top_b64 = loaded["top_jpg_b64"]
        wrist_b64 = loaded["wrist_jpg_b64"]
        state_deg = loaded["state_deg"]
        task = str(obs_in.get("task") or request.get("task") or loaded["task"])
        episode_index = loaded.get("episode_index")
        progress = loaded.get("progress")
        if loaded.get("gt_chunk") is not None:
            gt_chunk_np = np.asarray(loaded["gt_chunk"], dtype=np.float32)
    else:
        top_b64 = str(obs_in.get("top_jpg_b64") or "")
        wrist_b64 = str(obs_in.get("wrist_jpg_b64") or "")
        top_rgb = _decode_jpg_b64_to_rgb(top_b64) if top_b64 else _make_synthetic_rgb("top")
        wrist_rgb = _decode_jpg_b64_to_rgb(wrist_b64) if wrist_b64 else _make_synthetic_rgb("wrist")
        if not top_b64:
            top_b64 = _encode_rgb_to_jpg_b64(top_rgb)
        if not wrist_b64:
            wrist_b64 = _encode_rgb_to_jpg_b64(wrist_rgb)
        raw_state = obs_in.get("state_deg") or request.get("state_deg") or _default_rest_state_vec()
        state_deg = [round(float(v), 4) for v in raw_state]
        task = str(obs_in.get("task") or request.get("task") or canonical_tasks["left_guoren"])
        sample_idx = obs_in.get("sample_idx")
        episode_index = obs_in.get("episode_index")
        progress = obs_in.get("progress")
        if obs_in.get("gt_chunk") is not None:
            gt_chunk_np = np.asarray(obs_in["gt_chunk"], dtype=np.float32)

    state_arr = np.asarray(state_deg, dtype=np.float32)
    policy_specs = list(request.get("policy_specs") or [])
    if not policy_specs:
        policy_specs = _load_manifest_specs(request.get("policy_ids"))

    eff_loader = loader_fn or load_warm_policy
    eff_unloader = unloader_fn or unload_policy
    eff_predict = predict_fn or predict_full_chunk

    results: list[dict[str, Any]] = []
    for spec in policy_specs:
        pid = str(spec.get("policy_id") or spec.get("id") or "unknown")
        label = str(spec.get("label") or pid)
        family = str(spec.get("family") or spec.get("policy_family") or "smolvla").lower()
        chunk_hint = int(spec.get("chunk_size", 40 if family == "groot" else 50))
        precision_hint = str(spec.get("inference_precision") or "")
        offline_metrics = spec.get("offline_v2_metrics")

        bundle: LoadedPolicyBundle | None = None
        try:
            if mock_mode and loader_fn is None:
                t_load0 = time.perf_counter()
                mock_pol = _SyntheticMockPolicy(family=family, chunk_size=chunk_hint)
                load_ms = round((time.perf_counter() - t_load0) * 1000.0 + (12.0 if family == "smolvla" else 28.0), 2)
                t_inf0 = time.perf_counter()
                chunk = mock_pol.predict_chunk(state_arr, task, seed=seed)
                infer_ms = round((time.perf_counter() - t_inf0) * 1000.0 + (22.0 if family == "smolvla" else 74.0), 2)
                peak_vram = 0.0
                prec = precision_hint or {"smolvla": "fp32_expert", "pi05": "selective_bf16", "groot": "bf16_sdpa"}.get(
                    family, "mock_cpu"
                )
                probe_res: dict[str, Any] | None = None
                if include_probe:
                    probe_chunks = {
                        tag: mock_pol.predict_chunk(state_arr, prompt, seed=seed)
                        for tag, prompt in canonical_tasks.items()
                    }
                    probe_res = _compute_single_frame_language_probe(probe_chunks)
                eff_unloader(None)
            else:
                ckpt_path = Path(str(spec.get("checkpoint_path") or "")).expanduser()
                base_vlm_raw = spec.get("base_vlm_path")
                base_vlm_dir = Path(str(base_vlm_raw)).expanduser() if base_vlm_raw else None

                cuda_peak_track = False
                if device == "cuda":
                    with contextlib.suppress(Exception):
                        import torch

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                            torch.cuda.reset_peak_memory_stats()
                            cuda_peak_track = True

                t_load0 = time.perf_counter()
                with contextlib.redirect_stdout(sys.stderr):
                    bundle = eff_loader(
                        ckpt_path,
                        base_vlm_dir=base_vlm_dir,
                        device=device,
                        n_action_steps=int(spec.get("n_action_steps", 30)),
                    )
                load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)

                with contextlib.redirect_stdout(sys.stderr):
                    pred = eff_predict(bundle, state_arr, top_rgb, wrist_rgb, task, seed=seed)
                chunk = np.asarray(pred["chunk"], dtype=np.float32)
                infer_ms = float(pred["infer_ms"])
                prec = str(getattr(bundle, "inference_precision", precision_hint) or precision_hint)

                probe_res = None
                if include_probe:
                    probe_chunks = {}
                    for tag, prompt in canonical_tasks.items():
                        with contextlib.redirect_stdout(sys.stderr):
                            p_out = eff_predict(bundle, state_arr, top_rgb, wrist_rgb, prompt, seed=seed)
                        probe_chunks[tag] = np.asarray(p_out["chunk"], dtype=np.float32)
                    probe_res = _compute_single_frame_language_probe(probe_chunks)

                peak_vram = float(getattr(bundle, "vram_used_gb", 0.0))
                if cuda_peak_track:
                    with contextlib.suppress(Exception):
                        import torch

                        torch.cuda.synchronize()
                        peak_vram = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 3)

            h15 = chunk[: min(15, chunk.shape[0])]
            h40 = chunk[: min(40, chunk.shape[0])]
            gt_metrics = _compute_gt_metrics(chunk, gt_chunk_np) if gt_chunk_np is not None else None
            results.append(
                {
                    "policy_id": pid,
                    "label": label,
                    "policy_family": family,
                    "ok": True,
                    "error": None,
                    "load_ms": load_ms,
                    "infer_ms": infer_ms,
                    "peak_vram_gib": peak_vram,
                    "chunk_horizon": int(chunk.shape[0]),
                    "inference_precision": prec,
                    "t0": [round(float(v), 4) for v in chunk[0].tolist()],
                    "h15_traj": [[round(float(v), 4) for v in row] for row in h15.tolist()],
                    "h40_traj": [[round(float(v), 4) for v in row] for row in h40.tolist()],
                    "language_probe": probe_res,
                    "gt_metrics": gt_metrics,
                    "offline_v2_metrics": offline_metrics,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "policy_id": pid,
                    "label": label,
                    "policy_family": family,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "load_ms": 0.0,
                    "infer_ms": 0.0,
                    "peak_vram_gib": 0.0,
                    "chunk_horizon": 0,
                    "inference_precision": precision_hint,
                    "t0": [],
                    "h15_traj": [],
                    "h40_traj": [],
                    "language_probe": None,
                    "gt_metrics": None,
                    "offline_v2_metrics": offline_metrics,
                }
            )
        finally:
            if bundle is not None:
                eff_unloader(bundle)
                bundle = None

    pairwise = _compute_pairwise_deltas(results)
    any_ok = any(r["ok"] for r in results)
    return {
        "ok": any_ok,
        "compare_id": compare_id,
        "created_at_iso": created_at_iso,
        "source": source,
        "task": task,
        "seed": seed,
        "sequential_16gb_mode": True,
        "mock_mode": mock_mode,
        "observation": {
            "source": source,
            "task": task,
            "state_deg": state_deg,
            "top_jpg_b64": top_b64,
            "wrist_jpg_b64": wrist_b64,
            "sample_idx": sample_idx,
            "episode_index": episode_index,
            "progress": progress,
            "gt_chunk": [[round(float(v), 4) for v in row] for row in gt_chunk_np.tolist()] if gt_chunk_np is not None else None,
        },
        "results": results,
        "pairwise_deltas": pairwise,
        "error": None if any_ok else "All requested policies failed to load or run.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-json", type=Path, default=None, help="Path to JSON request file (reads stdin if omitted)")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional file path to also save JSON output")
    parser.add_argument("--list-dev-samples", action="store_true", help="List locally cached V2 dev samples and exit")
    parser.add_argument("--dev-dir", type=Path, default=None, help="Override local V2 dev dataset directory")
    parser.add_argument("--sample-idx", type=int, default=None, help="Standalone shortcut: run on V2 dev sample index")
    parser.add_argument("--policy-ids", nargs="*", default=None, help="Standalone shortcut: manifest policy IDs to compare")
    parser.add_argument("--task", default="", help="Standalone shortcut: override canonical English task prompt")
    parser.add_argument("--device", default="cuda", help="Inference device (cuda | cpu)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-language-probe", action="store_true")
    parser.add_argument("--mock", action="store_true", help="Run pure-CPU synthetic mock comparison")
    args = parser.parse_args(argv)

    if args.list_dev_samples:
        with contextlib.redirect_stdout(sys.stderr):
            samples = list_v2_dev_samples(dev_dir=args.dev_dir)
        sys.stdout.write(
            json.dumps(
                {
                    "ok": True,
                    "available": len(samples) > 0,
                    "dataset_repo": "yanshi-robotics/so101-snack-sorting-v2-dev",
                    "samples": samples,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        sys.stdout.flush()
        return 0

    if args.request_json is not None:
        req = json.loads(args.request_json.read_text(encoding="utf-8"))
    elif args.sample_idx is not None or args.policy_ids is not None or args.mock:
        req = {
            "source": "v2_dev_sample" if args.sample_idx is not None else "inline",
            "sample_idx": args.sample_idx if args.sample_idx is not None else 0,
            "policy_ids": args.policy_ids,
            "task": args.task or DEFAULT_CANONICAL_PROMPTS["left_guoren"],
            "device": args.device,
            "seed": args.seed,
            "include_language_probe": not args.no_language_probe,
            "mock_mode": args.mock,
            "dev_dir": str(args.dev_dir) if args.dev_dir else None,
        }
    else:
        raw_stdin = sys.stdin.read().strip()
        if not raw_stdin:
            parser.error("Provide --request-json, --mock/--sample-idx, --list-dev-samples, or JSON on stdin")
        req = json.loads(raw_stdin)

    if args.dev_dir is not None and not req.get("dev_dir"):
        req["dev_dir"] = str(args.dev_dir)

    with contextlib.redirect_stdout(sys.stderr):
        out = run_sequential_comparison(req)

    encoded = json.dumps(out, ensure_ascii=False)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    sys.stdout.write(encoded + "\n")
    sys.stdout.flush()
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
