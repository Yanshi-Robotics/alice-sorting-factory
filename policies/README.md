# Policies Directory (`alice-sorting-factory`)

All VLA policy weights live strictly isolated by model family inside this repository so runtime loading never depends on fragile external cross-repo paths:

- `base/` — Offline local VLM/tokenizer/processor caches (`smolvlm2-500m/`, optional `paligemma-3b-pt-224/`, `cosmos-reason2-2b-processor/`, optional `groot-n17-3b-config/`)
- `smolvla/` — SmolVLA V2 fine-tuned sorting checkpoints (`2026-11-30-smolvla-sort-en3-96ep-v2/`)
- `pi05/` — π₀.₅ V2 Full-FT (2.83B) sorting checkpoints (`2026-11-30-pi05-sort-en3-96ep-v2/`)
- `groot/` — GR00T N1.7 V2 (3B) sorting checkpoints (`2026-11-30-groot-sort-en3-96ep-v2/`)

## V2 Three-Model Manifest Summary (`MANIFEST.json`)

Evaluated offline on the shared 24-episode V2 dev split (`yanshi-robotics/so101-snack-sorting-v2-dev@v2.0.0`, 192 frames; physical robot rollout status: `[PENDING PHYSICAL ROLLOUT]`):

| Policy ID | Release Repo & Tag | Precision / VRAM | Chunk / Steps | H15 Arm5 MAE | t0 Overall MAE | DN Max | Language Pan Spread | Offline Gates |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `smolvla-sort-en3-96ep-v2` | `yanshi-robotics/so101-smolvla-snack-sorting-v2` (`v2.0.0-best-step-017500`) | `fp32_expert` / ~2.5 GB | `50` / `30` | `4.067°` | `2.592°` | `0.980×` | `17.002°` | **ALL PASS** |
| `pi05-sort-en3-96ep-v2` | `yanshi-robotics/so101-pi05-snack-sorting-v2` (`v2.0.0-best-step-027000`) | `selective_bf16` / ~8.0 GB | `50` / `30` | `3.705°` | `2.309°` | `0.797×` | `2.156°` | DN PASS · Lang FAIL |
| `groot-sort-en3-96ep-v2` | `yanshi-robotics/so101-groot-snack-sorting-v2` (`v2.0.0-best-step-012500`) | `bf16_sdpa` / ~8.5 GB | `40` / `30` | `5.561°` | `4.379°` | `1.530×` (`j4`) | `11.926°` | Lang PASS · DN FAIL |

## Pulling & Verifying Weights

Binary weight files (`.safetensors`, `.bin`, `.pt`) are `.gitignore`d to keep the Git repository lightweight and GitHub-compliant. Use `MANIFEST.json` + `scripts/pull_policy.py` to download from Hugging Face Hub or import from a local directory with SHA-256 verification:

```bash
# Default (SmolVLA V2)
make pull-policy

# Pull π₀.₅ V2 or GR00T N1.7 V2 specifically
python3 scripts/pull_policy.py --policy-id pi05-sort-en3-96ep-v2
python3 scripts/pull_policy.py --policy-id groot-sort-en3-96ep-v2

# Verify SHA-256 of already-present weights without downloading
python3 scripts/pull_policy.py --policy-id smolvla-sort-en3-96ep-v2 --verify-only
```

## 16 GB GPU Inference Safety & Offline Base Dependencies

- **SmolVLA (`smolvla`)**: FP32 action expert (`~2.5 GB` VRAM); expects local `policies/base/smolvlm2-500m/`.
- **π₀.₅ (`pi05`)**: Selective BF16 via `to_bfloat16_for_selected_params("bfloat16")` (`~8.0 GB` VRAM, never blanket `.to(bfloat16)`); uses cached `google/paligemma-3b-pt-224` tokenizer (HF cache or `policies/base/paligemma-3b-pt-224/`).
- **GR00T N1.7 (`groot`)**: Forces `use_flash_attention=False`, `model_params_fp32=False`, `use_bf16=True` (`~8.5 GB` VRAM, preventing 12.6 GB FP32 OOM); uses `policies/base/cosmos-reason2-2b-processor/` (or HF cache) and optional `policies/base/groot-n17-3b-config/` fallback when `HF_HUB_OFFLINE=1`.
