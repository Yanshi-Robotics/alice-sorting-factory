"""Unified warm-load policy loader supporting SmolVLA, pi0.5, and GR00T N1.7 in LeRobot 0.6.1."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class LoadedPolicyBundle:
    policy_family: str
    device: str
    policy: Any
    preprocessor: Any
    postprocessor: Any
    n_action_steps: int
    chunk_size: int
    vram_used_gb: float
    load_time_s: float


def _patch_local_smolvlm_config(checkpoint_dir: Path, base_vlm_dir: Path | None) -> dict[str, Any]:
    """Read config.json and resolve offline local SmolVLM2 backbone when available."""
    raw = json.loads((checkpoint_dir / "config.json").read_text(encoding="utf-8"))
    if base_vlm_dir is not None and base_vlm_dir.is_dir():
        if raw.get("type") == "smolvla":
            raw["vlm_model_name"] = str(base_vlm_dir.resolve())
    return raw


def load_warm_policy(
    checkpoint_dir: Path,
    *,
    base_vlm_dir: Path | None = None,
    device: str = "cuda",
    n_action_steps: int | None = None,
) -> LoadedPolicyBundle:
    """Load any saved LeRobot 0.6.1 VLA checkpoint (smolvla / pi05 / groot) once onto GPU/CPU."""
    t0 = time.monotonic()
    ckpt = checkpoint_dir.resolve()
    if not (ckpt / "config.json").is_file() or not (ckpt / "model.safetensors").is_file():
        raise FileNotFoundError(f"Invalid VLA checkpoint directory (missing config.json or model.safetensors): {ckpt}")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import torch
    from lerobot.policies.factory import make_pre_post_processors

    raw_cfg = _patch_local_smolvlm_config(ckpt, base_vlm_dir)
    kind = str(raw_cfg.get("type") or "").strip().lower()
    eff_device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"

    if kind == "smolvla":
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig as PolicyCfg
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as PolicyCls
    elif kind == "pi05":
        from lerobot.policies.pi05.configuration_pi05 import PI05Config as PolicyCfg
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy as PolicyCls
    elif kind == "groot":
        from lerobot.policies.groot.configuration_groot import GrootConfig as PolicyCfg
        from lerobot.policies.groot.modeling_groot import GrootPolicy as PolicyCls
    else:
        raise ValueError(f"Unsupported LeRobot VLA policy type in config.json: {kind!r}")

    cfg = PolicyCfg.from_pretrained(str(ckpt))
    cfg.device = eff_device
    if kind == "smolvla" and base_vlm_dir is not None and base_vlm_dir.is_dir():
        cfg.vlm_model_name = str(base_vlm_dir.resolve())
    if n_action_steps is not None:
        cfg.n_action_steps = max(1, min(int(cfg.chunk_size), int(n_action_steps)))

    policy = PolicyCls.from_pretrained(str(ckpt), config=cfg)
    policy.to(eff_device)
    policy.eval()

    pre_overrides: dict[str, Any] = {"device_processor": {"device": eff_device}}
    if kind == "smolvla" and base_vlm_dir is not None and base_vlm_dir.is_dir():
        pre_overrides["tokenizer_processor"] = {"tokenizer_name": str(base_vlm_dir.resolve())}

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=str(ckpt),
        preprocessor_overrides=pre_overrides,
    )

    vram_gb = 0.0
    if eff_device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
        vram_gb = round(torch.cuda.memory_allocated() / (1024.0 ** 3), 2)

    return LoadedPolicyBundle(
        policy_family=kind,
        device=eff_device,
        policy=policy,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        n_action_steps=int(cfg.n_action_steps),
        chunk_size=int(cfg.chunk_size),
        vram_used_gb=vram_gb,
        load_time_s=round(time.monotonic() - t0, 2),
    )
