#!/usr/bin/env python3
"""Pull or import & SHA-256 verify VLA policy packages declared in policies/MANIFEST.json."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICIES_DIR = REPO_ROOT / "policies"
MANIFEST_PATH = POLICIES_DIR / "MANIFEST.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_policy(entry: dict) -> tuple[bool, str]:
    target = POLICIES_DIR / entry["local_subdir"]
    weights_file = target / entry.get("weights_file", "model.safetensors")
    if not weights_file.is_file():
        return False, f"missing weights file: {weights_file.relative_to(REPO_ROOT)}"
    expected = (entry.get("weights_sha256") or "").strip().lower()
    if expected:
        actual = sha256_file(weights_file).lower()
        if actual != expected:
            return False, f"SHA-256 mismatch: expected {expected[:16]}..., got {actual[:16]}..."
    return True, f"verified OK ({weights_file.stat().st_size / (1024 * 1024):.1f} MiB)"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-id", default="", help="Policy ID from policies/MANIFEST.json (default: default_policy_id)")
    parser.add_argument("--from-local", type=Path, default=None, help="Copy weights from a local checkpoint directory instead of HF Hub")
    parser.add_argument("--verify-only", action="store_true", help="Only verify already-present local weights")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    policy_id = args.policy_id.strip() or manifest["default_policy_id"]
    entry = next((p for p in manifest["policies"] if p["id"] == policy_id), None)
    if entry is None:
        print(f"[pull-policy] Unknown policy id: {policy_id}", file=sys.stderr)
        return 2

    target = POLICIES_DIR / entry["local_subdir"]
    if args.verify_only:
        ok, msg = verify_policy(entry)
        print(f"[pull-policy] {policy_id}: {msg}")
        return 0 if ok else 1

    if args.from_local is not None:
        src = args.from_local.expanduser().resolve()
        if not src.is_dir():
            print(f"[pull-policy] Local source directory not found: {src}", file=sys.stderr)
            return 2
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".cache", ".git"))
        ok, msg = verify_policy(entry)
        print(f"[pull-policy] Imported {policy_id}: {msg}")
        return 0 if ok else 1

    ok, msg = verify_policy(entry)
    if ok:
        print(f"[pull-policy] {policy_id} already present locally: {msg}")
        return 0

    hf_repo = (entry.get("hf_repo_id") or entry.get("hf_repo") or "").strip()
    if not hf_repo:
        print(f"[pull-policy] Policy '{policy_id}' is a reserved slot with no HF repo configured yet.", file=sys.stderr)
        return 1

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[pull-policy] Install huggingface_hub (or run inside vla-runtime/.venv) to pull from HF Hub.", file=sys.stderr)
        return 1

    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=hf_repo,
        revision=((entry.get("revision") or entry.get("hf_revision")) or None),
        local_dir=str(target),
        ignore_patterns=["checkpoints/*", "*.pt", "optimizer_state.safetensors", ".cache/*"],
    )
    ok, msg = verify_policy(entry)
    print(f"[pull-policy] Downloaded {policy_id}: {msg}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
