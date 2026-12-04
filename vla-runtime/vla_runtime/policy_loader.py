"""Unified warm-load policy loader supporting SmolVLA, pi0.5, and GR00T N1.7 in LeRobot 0.6.1.

Family-aware 16 GB RTX 5070 Ti inference safety guarantees:
- `smolvla`: FP32 action expert (`fp32_expert`, ~2.5 GB VRAM) + offline local `smolvlm2-500m` override.
- `pi05`: selective BF16 ONLY via `policy.model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")`
  when on CUDA (NEVER blanket `policy.to(torch.bfloat16)`), ~8.0 GB VRAM + optional local tokenizer override.
- `groot`: forces `use_flash_attention=False`, `model_params_fp32=False`, `use_bf16=True` (~8.5 GB VRAM;
  prevents 12.6 GB FP32 OOM on 16 GB GPUs) + offline `cosmos-reason2-2b-processor` & `groot-n17-3b-config` fallbacks.
"""
from __future__ import annotations

import contextlib
import gc
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np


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
    camera_remap: dict[str, str] = field(default_factory=dict)
    inference_precision: str = "fp32_expert"
    checkpoint_dir: str = ""


def _extract_input_features(policy_cfg: Any) -> dict[str, Any]:
    if isinstance(policy_cfg, dict):
        feats = policy_cfg.get("input_features")
        return dict(feats) if isinstance(feats, dict) else {}
    feats = getattr(policy_cfg, "input_features", None)
    return dict(feats) if isinstance(feats, dict) else {}


def resolve_camera_remap(
    policy_cfg: Any,
    preproc_cfg: dict[str, Any] | None = None,
    explicit_rename_map: dict[str, str] | None = None,
) -> dict[str, str]:
    """Determine observation key remapping from native `top`/`wrist` to checkpoint keys.

    Matches `eval_dev_and_probe.py`: if the checkpoint preprocessor already includes a
    `rename_observations_processor` mapping `observation.images.{top,wrist}`, returns `{}`
    so keys are never double-remapped.
    """
    if explicit_rename_map:
        return dict(explicit_rename_map)

    if isinstance(preproc_cfg, dict):
        for step in preproc_cfg.get("steps", []):
            if not isinstance(step, dict):
                continue
            if step.get("registry_name") == "rename_observations_processor":
                rmap = (step.get("config") or {}).get("rename_map") or {}
                if "observation.images.top" in rmap or "observation.images.wrist" in rmap:
                    return {}

    input_features = _extract_input_features(policy_cfg)
    if "observation.images.top" in input_features and "observation.images.wrist" in input_features:
        return {}
    if "observation.images.camera1" in input_features and "observation.images.camera2" in input_features:
        return {
            "observation.images.top": "observation.images.camera1",
            "observation.images.wrist": "observation.images.camera2",
        }
    return {}


def _is_tokenizer_dir(path: Path | None) -> bool:
    if path is None or not path.is_dir():
        return False
    return any(
        (path / fname).is_file()
        for fname in ("tokenizer_config.json", "tokenizer.json", "tokenizer.model")
    )


def _is_cosmos_processor_dir(path: Path | None) -> bool:
    if path is None or not path.is_dir():
        return False
    return any(
        (path / fname).is_file()
        for fname in ("preprocessor_config.json", "tokenizer_config.json", "processor_config.json", "config.json")
    )


def _has_groot_base_weights(path: Path | None) -> bool:
    if path is None or not path.is_dir():
        return False
    return (path / "model.safetensors").is_file() or any(path.glob("model-*-of-*.safetensors"))


@contextlib.contextmanager
def _groot_config_only_init(groot_cfg_dir: Path):
    """Build GR00TN17 architecture from config.json only when loading a full fine-tuned safetensors checkpoint.

    LeRobot's `GrootPolicy.from_pretrained(ckpt)` instantiates `GrootPolicy(cfg)` ->
    `GR00TN17.from_pretrained(cfg.base_model_path)` BEFORE immediately overwriting all 1,030 tensors
    from `ckpt/model.safetensors`. When `groot-n17-3b-config/` holds config JSONs without the 6 GB
    base weight shards (100% offline deployment), instantiating `GR00TN17(n17_cfg, load_backbone_weights=False)`
    avoids both the missing base shard FileNotFoundError and wasted base-weight I/O.
    """
    from lerobot.policies.groot.groot_n1_7 import GR00TN17, GR00TN17Config

    orig_from_pretrained = GR00TN17.from_pretrained

    @classmethod  # type: ignore[misc]
    def _from_config_only(cls, pretrained_model_name_or_path: str, **kwargs: Any):
        tune_visual = kwargs.pop("tune_visual", True)
        tune_llm = kwargs.pop("tune_llm", False)
        tune_projector = kwargs.pop("tune_projector", True)
        tune_diffusion_model = kwargs.pop("tune_diffusion_model", True)
        tune_vlln = kwargs.pop("tune_vlln", True)
        transformers_loading_kwargs = kwargs.pop("transformers_loading_kwargs", None) or {
            "trust_remote_code": True
        }
        kwargs.pop("load_backbone_weights", None)

        n17_cfg = GR00TN17Config.from_pretrained(str(groot_cfg_dir))
        for key in (
            "tune_top_llm_layers",
            "use_flash_attention",
            "num_inference_timesteps",
            "rtc_ramp_rate",
        ):
            if key in kwargs and kwargs[key] is not None and hasattr(n17_cfg, key):
                setattr(n17_cfg, key, kwargs[key])
        n17_cfg.tune_visual = bool(tune_visual)
        n17_cfg.tune_llm = bool(tune_llm)
        n17_cfg.tune_projector = bool(tune_projector)
        n17_cfg.tune_diffusion_model = bool(tune_diffusion_model)
        n17_cfg.tune_vlln = bool(tune_vlln)

        model = cls(
            n17_cfg,
            transformers_loading_kwargs=transformers_loading_kwargs,
            load_backbone_weights=False,
        )
        model.backbone.set_trainable_parameters(
            tune_visual=tune_visual,
            tune_llm=tune_llm,
            tune_top_llm_layers=model.config.tune_top_llm_layers,
        )
        model.action_head.set_trainable_parameters(
            tune_projector=tune_projector,
            tune_diffusion_model=tune_diffusion_model,
            tune_vlln=tune_vlln,
        )
        return model

    GR00TN17.from_pretrained = _from_config_only  # type: ignore[assignment]
    try:
        yield
    finally:
        GR00TN17.from_pretrained = orig_from_pretrained  # type: ignore[assignment]


def _candidate_base_roots(checkpoint_dir: Path, base_vlm_dir: Path | None) -> list[Path]:
    roots: list[Path] = []
    if base_vlm_dir is not None:
        roots.append(base_vlm_dir.parent)
        roots.append(base_vlm_dir)
    # Standard repo layout: policies/<family>/<ckpt_name> -> policies/base/
    if len(checkpoint_dir.parents) >= 2:
        roots.append(checkpoint_dir.parents[1] / "base")
    repo_base = Path(__file__).resolve().parents[2] / "policies" / "base"
    roots.append(repo_base)
    out: list[Path] = []
    seen: set[str] = set()
    for r in roots:
        key = str(r)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def _discover_local_base_subdir(
    checkpoint_dir: Path,
    base_vlm_dir: Path | None,
    subdir_name: str,
    *,
    explicit_dir: Path | None = None,
) -> Path | None:
    if explicit_dir is not None and explicit_dir.is_dir():
        return explicit_dir.resolve()
    if base_vlm_dir is not None and base_vlm_dir.is_dir() and base_vlm_dir.name == subdir_name:
        return base_vlm_dir.resolve()
    for root in _candidate_base_roots(checkpoint_dir, base_vlm_dir):
        cand = root / subdir_name
        if cand.is_dir():
            return cand.resolve()
    return None


def _patch_local_smolvlm_config(checkpoint_dir: Path, base_vlm_dir: Path | None) -> dict[str, Any]:
    """Read config.json and resolve offline local SmolVLM2 backbone when available."""
    raw = json.loads((checkpoint_dir / "config.json").read_text(encoding="utf-8"))
    if raw.get("type") == "smolvla":
        smol_dir = _discover_local_base_subdir(checkpoint_dir, base_vlm_dir, "smolvlm2-500m")
        if smol_dir is None and base_vlm_dir is not None and base_vlm_dir.is_dir() and (base_vlm_dir / "config.json").is_file():
            smol_dir = base_vlm_dir.resolve()
        if smol_dir is not None:
            raw["vlm_model_name"] = str(smol_dir)
    return raw


def _get_policy_classes(kind: str) -> tuple[Any, Any]:
    if kind == "smolvla":
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig as PolicyCfg
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as PolicyCls
        return PolicyCfg, PolicyCls
    if kind == "pi05":
        from lerobot.policies.pi05.configuration_pi05 import PI05Config as PolicyCfg
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy as PolicyCls
        return PolicyCfg, PolicyCls
    if kind == "groot":
        from lerobot.policies.groot.configuration_groot import GrootConfig as PolicyCfg
        from lerobot.policies.groot.modeling_groot import GrootPolicy as PolicyCls
        return PolicyCfg, PolicyCls
    raise ValueError(f"Unsupported LeRobot VLA policy type in config.json: {kind!r}")


def load_warm_policy(
    checkpoint_dir: Path,
    *,
    base_vlm_dir: Path | None = None,
    paligemma_tokenizer_dir: Path | None = None,
    cosmos_processor_dir: Path | None = None,
    groot_base_config_dir: Path | None = None,
    device: str = "cuda",
    n_action_steps: int | None = None,
    explicit_rename_map: dict[str, str] | None = None,
) -> LoadedPolicyBundle:
    """Load any saved LeRobot 0.6.1 VLA checkpoint (smolvla / pi05 / groot) safely onto GPU/CPU."""
    t0 = time.monotonic()
    ckpt = checkpoint_dir.resolve()
    if not (ckpt / "config.json").is_file() or not (ckpt / "model.safetensors").is_file():
        raise FileNotFoundError(
            f"Invalid VLA checkpoint directory (missing config.json or model.safetensors): {ckpt}"
        )

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import torch
    from lerobot.policies.factory import make_pre_post_processors

    raw_cfg = _patch_local_smolvlm_config(ckpt, base_vlm_dir)
    pre_path = ckpt / "policy_preprocessor.json"
    pre_json: dict[str, Any] | None = (
        json.loads(pre_path.read_text(encoding="utf-8")) if pre_path.is_file() else None
    )
    kind = str(raw_cfg.get("type") or "").strip().lower()
    eff_device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"

    PolicyCfg, PolicyCls = _get_policy_classes(kind)
    cfg = PolicyCfg.from_pretrained(str(ckpt))
    cfg.device = eff_device

    pre_overrides: dict[str, Any] = {"device_processor": {"device": eff_device}}
    inference_precision = "fp32_expert"
    groot_cfg_dir: Path | None = None

    if kind == "smolvla":
        smol_dir = _discover_local_base_subdir(ckpt, base_vlm_dir, "smolvlm2-500m")
        if smol_dir is None and base_vlm_dir is not None and base_vlm_dir.is_dir():
            smol_dir = base_vlm_dir.resolve()
        if smol_dir is not None:
            cfg.vlm_model_name = str(smol_dir)
            pre_overrides["tokenizer_processor"] = {"tokenizer_name": str(smol_dir)}
        inference_precision = "fp32_expert"
    elif kind == "pi05":
        tok_dir: Path | None = None
        if _is_tokenizer_dir(paligemma_tokenizer_dir):
            tok_dir = paligemma_tokenizer_dir.resolve()  # type: ignore[union-attr]
        else:
            cand = _discover_local_base_subdir(ckpt, base_vlm_dir, "paligemma-3b-pt-224")
            if _is_tokenizer_dir(cand):
                tok_dir = cand
            elif (
                base_vlm_dir is not None
                and "paligemma" in base_vlm_dir.name.lower()
                and _is_tokenizer_dir(base_vlm_dir)
            ):
                tok_dir = base_vlm_dir.resolve()
        if tok_dir is not None:
            pre_overrides["tokenizer_processor"] = {"tokenizer_name": str(tok_dir)}
        inference_precision = "selective_bf16" if eff_device == "cuda" else "fp32_cpu"
    elif kind == "groot":
        # CRITICAL 16 GB RTX 5070 Ti OOM guard: disable FlashAttn, keep weights BF16 (NOT 12.6 GB FP32!)
        cfg.use_flash_attention = False
        cfg.model_params_fp32 = False
        cfg.use_bf16 = True

        groot_cfg_dir = _discover_local_base_subdir(
            ckpt,
            base_vlm_dir,
            "groot-n17-3b-config",
            explicit_dir=groot_base_config_dir,
        )
        if groot_cfg_dir is not None and (
            groot_base_config_dir is not None or os.environ.get("HF_HUB_OFFLINE", "1") == "1"
        ):
            cfg.base_model_path = str(groot_cfg_dir)

        cosmos_dir = _discover_local_base_subdir(
            ckpt,
            base_vlm_dir,
            "cosmos-reason2-2b-processor",
            explicit_dir=cosmos_processor_dir,
        )
        if cosmos_dir is None and base_vlm_dir is not None and "cosmos" in base_vlm_dir.name.lower() and _is_cosmos_processor_dir(base_vlm_dir):
            cosmos_dir = base_vlm_dir.resolve()
        if _is_cosmos_processor_dir(cosmos_dir):
            pre_overrides["groot_n1_7_vlm_encode_v1"] = {"model_name": str(cosmos_dir)}
        inference_precision = "bf16_sdpa"

    if n_action_steps is not None:
        cfg.n_action_steps = max(1, min(int(cfg.chunk_size), int(n_action_steps)))

    # CRITICAL 16 GB desktop GPU OOM guard: fine-tuned pi05 (13.0 GiB) & groot (11.7 GiB)
    # checkpoints store FP32 safetensors. Passing `cfg.device="cuda"` directly into
    # `from_pretrained()` loads all FP32 tensors straight onto CUDA before BF16 conversion,
    # spiking past 11+ GiB and causing OOM when desktop/WebGL2 shares the 16 GB GPU.
    # Stage load on CPU, apply family-safe BF16 conversion in RAM, then move once to CUDA.
    stage_on_cpu = eff_device == "cuda" and kind in ("pi05", "groot")
    if stage_on_cpu:
        cfg.device = "cpu"

    use_groot_config_only = (
        kind == "groot"
        and (ckpt / "model.safetensors").is_file()
        and groot_cfg_dir is not None
        and (groot_cfg_dir / "config.json").is_file()
        and not _has_groot_base_weights(groot_cfg_dir)
    )
    init_ctx = (
        _groot_config_only_init(groot_cfg_dir)
        if use_groot_config_only and groot_cfg_dir is not None
        else contextlib.nullcontext()
    )
    with init_ctx:
        policy = PolicyCls.from_pretrained(str(ckpt), config=cfg)

    if stage_on_cpu:
        cfg.device = eff_device

    # Selective BF16 ONLY for pi0.5 on CUDA — NEVER blanket `policy.to(torch.bfloat16)`!
    if kind == "pi05" and eff_device == "cuda":
        pwe = getattr(getattr(policy, "model", None), "paligemma_with_expert", None)
        if pwe is not None and hasattr(pwe, "to_bfloat16_for_selected_params"):
            pwe.to_bfloat16_for_selected_params("bfloat16")
    elif kind == "groot" and eff_device == "cuda":
        # Match GR00T-N1.7-3B's native BF16 inference precision (~6.0 GiB VRAM instead of 11.7 GiB FP32)
        groot_core = getattr(policy, "_groot_model", None)
        if groot_core is not None:
            groot_core.to(dtype=torch.bfloat16)

    policy.to(eff_device)
    policy.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=str(ckpt),
        preprocessor_overrides=pre_overrides,
    )
    camera_remap = resolve_camera_remap(raw_cfg, pre_json, explicit_rename_map)

    vram_gb = 0.0
    if eff_device == "cuda" and torch.cuda.is_available():
        with contextlib.suppress(Exception):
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
        camera_remap=camera_remap,
        inference_precision=inference_precision,
        checkpoint_dir=str(ckpt),
    )


def unload_policy(bundle: LoadedPolicyBundle | None) -> None:
    """Explicitly release model & processor references and reclaim GPU VRAM between sequential loads."""
    if bundle is not None:
        with contextlib.suppress(Exception):
            bundle.policy = None
            bundle.preprocessor = None
            bundle.postprocessor = None
    gc.collect()
    with contextlib.suppress(Exception):
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()


def _image_to_chw_float_tensor(img: Any) -> Any:
    import torch

    if isinstance(img, torch.Tensor):
        t = img.detach()
        if t.ndim == 3 and t.shape[-1] == 3 and t.shape[0] != 3:
            t = t.permute(2, 0, 1)
        return (t.float() / 255.0) if t.dtype == torch.uint8 else t.float()

    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[-1] == 3:
        t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)
    elif arr.ndim == 3 and arr.shape[0] == 3:
        t = torch.from_numpy(np.ascontiguousarray(arr))
    else:
        raise ValueError(f"Expected 3-D RGB image (H,W,3) or (3,H,W), got shape {arr.shape}")
    return (t.float() / 255.0) if t.dtype == torch.uint8 else t.float()


def build_policy_observation(
    state_deg: Sequence[float] | np.ndarray,
    top_rgb: Any,
    wrist_rgb: Any,
    task: str,
    camera_remap: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a model-facing single-frame observation dict respecting checkpoint camera key remapping."""
    import torch

    remap = camera_remap or {}
    top_key = remap.get("observation.images.top", "observation.images.top")
    wrist_key = remap.get("observation.images.wrist", "observation.images.wrist")
    state_arr = np.asarray(state_deg, dtype=np.float32).reshape(-1)
    return {
        "observation.state": torch.from_numpy(state_arr),
        top_key: _image_to_chw_float_tensor(top_rgb),
        wrist_key: _image_to_chw_float_tensor(wrist_rgb),
        "task": str(task),
    }


def postprocess_action_chunk(postprocessor: Any, chunk: Any) -> np.ndarray:
    """Unnormalize an entire predicted action chunk cleanly for SmolVLA, pi0.5, and GR00T N1.7."""
    import torch

    reset_fn = getattr(postprocessor, "reset", None)
    if callable(reset_fn):
        reset_fn()

    try:
        out = postprocessor(chunk)
        if isinstance(out, dict):
            out = out["action"]
        arr = out.detach().cpu().float().numpy() if isinstance(out, torch.Tensor) else np.asarray(out, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim == 2 and arr.shape[0] >= 1:
            return arr[:50].astype(np.float32)
    except Exception:
        pass

    c2 = chunk[0] if getattr(chunk, "ndim", 0) == 3 else chunk
    steps_out: list[np.ndarray] = []
    horizon = min(int(c2.shape[0]), 50)
    for t in range(horizon):
        act = postprocessor(c2[t : t + 1])
        if isinstance(act, dict):
            act = act["action"]
        vec = act.detach().cpu().float().numpy().reshape(-1) if isinstance(act, torch.Tensor) else np.asarray(act, dtype=np.float32).reshape(-1)
        steps_out.append(vec)
    return np.stack(steps_out, axis=0).astype(np.float32)


def predict_full_chunk(
    bundle: LoadedPolicyBundle,
    state_deg: Sequence[float] | np.ndarray,
    top_rgb: Any,
    wrist_rgb: Any,
    task: str,
    seed: int = 42,
) -> dict[str, Any]:
    """Run one deterministic full-chunk prediction on a loaded policy bundle.

    Uses `torch.autocast("cuda", dtype=torch.bfloat16)` for `pi05` and `groot` on CUDA.
    Returns `{"chunk": np.ndarray (H, 6), "t0": list[6], "infer_ms": float, "chunk_horizon": int}`.
    """
    import torch

    t0_mono = time.perf_counter()
    if hasattr(bundle.policy, "reset"):
        bundle.policy.reset()
    for proc_obj in (bundle.preprocessor, bundle.postprocessor):
        reset_fn = getattr(proc_obj, "reset", None)
        if callable(reset_fn):
            reset_fn()

    obs = build_policy_observation(
        state_deg,
        top_rgb,
        wrist_rgb,
        task,
        camera_remap=bundle.camera_remap,
    )
    batch = bundle.preprocessor(obs)

    torch.manual_seed(int(seed))
    if bundle.device == "cuda" and torch.cuda.is_available():
        with contextlib.suppress(Exception):
            torch.cuda.manual_seed_all(int(seed))

    use_bf16_autocast = bundle.device == "cuda" and bundle.policy_family in ("pi05", "groot")
    autocast_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if use_bf16_autocast
        else contextlib.nullcontext()
    )
    with torch.inference_mode(), autocast_ctx:
        if hasattr(bundle.policy, "predict_action_chunk"):
            raw_chunk = bundle.policy.predict_action_chunk(batch)
        else:
            raw_chunk = bundle.policy.select_action(batch)

    chunk = postprocess_action_chunk(bundle.postprocessor, raw_chunk)
    if bundle.device == "cuda" and torch.cuda.is_available():
        with contextlib.suppress(Exception):
            torch.cuda.synchronize()
    infer_ms = round((time.perf_counter() - t0_mono) * 1000.0, 2)
    return {
        "chunk": chunk,
        "t0": [round(float(v), 4) for v in chunk[0].tolist()],
        "infer_ms": infer_ms,
        "chunk_horizon": int(chunk.shape[0]),
    }
