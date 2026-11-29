"""Offline CUDA/CPU policy warm-load & latency dry benchmark (touches ZERO serial ports or cameras)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .rest_pose import DEFAULT_REST_POSE_DEG, JOINT_NAMES
from .policy_loader import load_warm_policy


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--base-vlm", type=Path, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-action-steps", type=int, default=30)
    args = p.parse_args()

    bundle = load_warm_policy(
        args.checkpoint,
        base_vlm_dir=args.base_vlm,
        device=args.device,
        n_action_steps=args.n_action_steps,
    )
    import torch

    state = torch.tensor([DEFAULT_REST_POSE_DEG[k] for k in JOINT_NAMES], dtype=torch.float32)
    dummy_img = torch.zeros((3, 480, 640), dtype=torch.float32)
    batch = bundle.preprocessor(
        {
            "observation.state": state,
            "observation.images.top": dummy_img,
            "observation.images.wrist": dummy_img,
            "task": "Put the yellow twist snack into the right box.",
        }
    )
    t0 = time.monotonic()
    with torch.inference_mode():
        act = bundle.postprocessor(bundle.policy.select_action(batch))
    infer_ms = round((time.monotonic() - t0) * 1000.0, 1)
    print(
        json.dumps(
            {
                "ok": True,
                "policy_family": bundle.policy_family,
                "device": bundle.device,
                "load_time_s": bundle.load_time_s,
                "vram_used_gb": bundle.vram_used_gb,
                "first_chunk_infer_ms": infer_ms,
                "action_shape": list(act.shape),
                "hardware_touched": False,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
