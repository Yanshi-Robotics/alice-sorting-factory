# Policies Directory (`alice-sorting-factory`)

All VLA policy weights live strictly isolated by model family inside this repository so runtime loading never depends on fragile external cross-repo paths:

- `base/` — Offline local VLM/tokenizer backbones (e.g. `smolvlm2-500m/`)
- `smolvla/` — SmolVLA fine-tuned sorting checkpoints
- `pi05/` — Reserved slot for π₀.₅ checkpoints
- `groot/` — Reserved slot for GR00T N1.7 checkpoints

Binary weight files (`.safetensors`, `.bin`, `.pt`) are `.gitignore`d to keep the Git repository lightweight and GitHub-compliant. Use `MANIFEST.json` + `scripts/pull_policy.py` (or `make pull-policy`) to download from Hugging Face Hub or import from a local directory with SHA-256 verification.
