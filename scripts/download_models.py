#!/usr/bin/env python3
"""Reproducible offline CPU speech model downloader for Alice-Snack-Bar.

Downloads and verifies the 0-VRAM `sherpa-onnx` CPU models into `backend/models/`:
  1. `vad`: Silero VAD v5 (`silero_vad_v5.onnx`)
  2. `asr`: SenseVoice Small INT8 multilingual (`sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09/`)
  3. `tts`: Kokoro v1.1-zh multilingual 24 kHz (`kokoro-multi-lang-v1_1/`)

Usage:
  python3 scripts/download_models.py --check
  python3 scripts/download_models.py
  python3 scripts/download_models.py --only vad tts --force
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = REPO_ROOT / "backend" / "models"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    url: str
    archive_format: str | None  # None for raw file, "tar.bz2" for tarball
    target_rel: str
    required_files: dict[str, str]  # relative to models_dir -> expected SHA-256
    required_dirs: tuple[str, ...] = field(default_factory=tuple)


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="vad",
        label="Silero VAD v5 (16 kHz CPU)",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad_v5.onnx",
        archive_format=None,
        target_rel="silero_vad_v5.onnx",
        required_files={
            "silero_vad_v5.onnx": "6b99cbfd39246b6706f98ec13c7c50c6b299181f2474fa05cbc8046acc274396",
        },
    ),
    ModelSpec(
        key="asr",
        label="SenseVoice INT8 Multilingual ASR (ZH/EN/JA/KO/YUE)",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09.tar.bz2",
        archive_format="tar.bz2",
        target_rel="sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09",
        required_files={
            "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09/model.int8.onnx": "12ca1a2ae7ecf3e0019ef2822307ee0b5cadc9196569e379b4c4026f8205276d",
            "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09/tokens.txt": "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
        },
    ),
    ModelSpec(
        key="tts",
        label="Kokoro v1.1-zh 24 kHz Neural TTS (103 speakers / 55 Mandarin female)",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_1.tar.bz2",
        archive_format="tar.bz2",
        target_rel="kokoro-multi-lang-v1_1",
        required_files={
            "kokoro-multi-lang-v1_1/model.onnx": "99db0bc8fd0c5033d249fe922db16768b71b4a6b26cfd93d206fbf66c76efb5f",
            "kokoro-multi-lang-v1_1/voices.bin": "e64a5a581d8c2a350d848f51c3121657cd83aa07ed6109172177345874a7244c",
            "kokoro-multi-lang-v1_1/tokens.txt": "931ab2df2400cd65d580a22402024c2347ced8ae9ea300e545144b1aacc48e14",
            "kokoro-multi-lang-v1_1/lexicon-us-en.txt": "7daaab53a181be9885b853a8582bf1838186317e5dadacbcef9c426d6fa0da14",
            "kokoro-multi-lang-v1_1/lexicon-zh.txt": "fea060803db3e59193987f1a3436f56917bda09f3b3595b6588e46ae60cebf93",
            "kokoro-multi-lang-v1_1/phone-zh.fst": "1ac2b6fa56b1442320c4de7db08353bab8963a2b57f365eebcdd3a2d3562f8d7",
            "kokoro-multi-lang-v1_1/date-zh.fst": "eb8aa079ae3cb81d8f4404992f39d61a0cb990947512b5b8d1e54d1f6980e718",
            "kokoro-multi-lang-v1_1/number-zh.fst": "743f402181fcfebf76cc2f0546b71fa26476e626fbe4e460fb7b4c3a7a8bd5bd",
        },
        required_dirs=(
            "kokoro-multi-lang-v1_1/espeak-ng-data",
            "kokoro-multi-lang-v1_1/dict",
        ),
    ),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_spec(spec: ModelSpec, models_dir: Path, *, check_sha: bool = True) -> tuple[bool, list[str]]:
    issues: list[str] = []
    for rel, expected_sha in spec.required_files.items():
        p = models_dir / rel
        if not p.is_file():
            issues.append(f"missing {rel}")
            continue
        if p.stat().st_size == 0:
            issues.append(f"empty {rel}")
            continue
        if check_sha and expected_sha:
            actual_sha = sha256_file(p)
            if actual_sha != expected_sha:
                issues.append(
                    f"sha256 mismatch on {rel} (expected {expected_sha[:12]}..., got {actual_sha[:12]}...)"
                )
    for rel_dir in spec.required_dirs:
        d = models_dir / rel_dir
        if not d.is_dir() or not any(d.iterdir()):
            issues.append(f"missing or empty dir {rel_dir}")
    return len(issues) == 0, issues


def _download_with_progress(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "alice-snack-bar-model-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last_pct = -1
        with dest.open("wb") as out:
            while True:
                chunk = resp.read(1 << 18)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total > 0:
                    pct = int(done * 100 / total)
                    if pct >= last_pct + 10 or pct == 100:
                        print(
                            f"    ... {pct:3d}% ({done / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MiB)",
                            flush=True,
                        )
                        last_pct = pct


def _safe_extract_tar_bz2(archive_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive_path, mode="r:bz2") as tf:
        members = tf.getmembers()
        for member in members:
            member_path = Path(member.name)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Blocked unsafe tar path traversal entry: {member.name}")
            if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                raise ValueError(f"Blocked unsafe tar special/link entry: {member.name}")
            target = (dest_resolved / member_path).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Blocked unsafe tar path traversal entry: {member.name}")
        if sys.version_info >= (3, 12):
            tf.extractall(path=dest_resolved, members=members, filter="data")
        else:
            tf.extractall(path=dest_resolved, members=members)


def install_spec(spec: ModelSpec, models_dir: Path, *, force: bool = False, check_sha: bool = True) -> bool:
    if not force:
        ok, _ = verify_spec(spec, models_dir, check_sha=check_sha)
        if ok:
            print(f"[SKIP] {spec.key:3s} — {spec.label} (already present & verified)")
            return True

    models_dir.mkdir(parents=True, exist_ok=True)
    print(f"[GET ] {spec.key:3s} — {spec.label}")
    print(f"       {spec.url}", flush=True)

    with tempfile.TemporaryDirectory(prefix=f"alice-dl-{spec.key}-") as tmp:
        tmp_path = Path(tmp)
        dl_file = tmp_path / Path(spec.url).name
        _download_with_progress(spec.url, dl_file)

        # Stage and verify in isolated temp directory before replacing any existing installation
        stage_dir = tmp_path / "stage"
        stage_dir.mkdir(parents=True, exist_ok=True)

        if spec.archive_format is None:
            staged_file = stage_dir / spec.target_rel
            staged_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dl_file), str(staged_file))
            ok, issues = verify_spec(spec, stage_dir, check_sha=check_sha)
            if not ok:
                print(f"[FAIL] {spec.key:3s} — verification failed before install: {'; '.join(issues)}")
                return False
            dest = models_dir / spec.target_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(staged_file), str(dest))
        elif spec.archive_format == "tar.bz2":
            print(f"    extracting -> {stage_dir} (staging)", flush=True)
            _safe_extract_tar_bz2(dl_file, stage_dir)
            ok, issues = verify_spec(spec, stage_dir, check_sha=check_sha)
            if not ok:
                print(f"[FAIL] {spec.key:3s} — verification failed in staging: {'; '.join(issues)}")
                return False
            staged_target = stage_dir / spec.target_rel
            dest_target = models_dir / spec.target_rel
            backup_target = models_dir / f".{spec.target_rel}.bak"
            if backup_target.exists():
                shutil.rmtree(backup_target)
            if dest_target.exists():
                dest_target.rename(backup_target)
            try:
                shutil.move(str(staged_target), str(dest_target))
            except Exception:
                if backup_target.exists() and not dest_target.exists():
                    backup_target.rename(dest_target)
                raise
            if backup_target.exists():
                shutil.rmtree(backup_target)
        else:
            raise ValueError(f"Unsupported archive format: {spec.archive_format}")

    ok, issues = verify_spec(spec, models_dir, check_sha=check_sha)
    if not ok:
        print(f"[FAIL] {spec.key:3s} — verification failed after install: {'; '.join(issues)}")
        return False
    print(f"[OK  ] {spec.key:3s} — verified successfully")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download & verify Alice-Snack-Bar offline CPU speech models.")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Destination directory (default: backend/models)",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=[s.key for s in MODEL_SPECS],
        default=[s.key for s in MODEL_SPECS],
        help="Subset of model groups to check or download",
    )
    parser.add_argument("--check", action="store_true", help="Dry-run verification only (do not download)")
    parser.add_argument("--force", action="store_true", help="Force re-download even if files verify")
    parser.add_argument("--no-sha", action="store_true", help="Check existence/non-empty only (skip SHA-256)")
    args = parser.parse_args(argv)

    models_dir = args.models_dir.resolve()
    selected = [s for s in MODEL_SPECS if s.key in args.only]
    check_sha = not args.no_sha

    if args.check:
        all_ok = True
        print(f"Checking offline CPU speech models in: {models_dir}")
        for spec in selected:
            ok, issues = verify_spec(spec, models_dir, check_sha=check_sha)
            if ok:
                mode = "SHA-256 verified" if check_sha else "present"
                print(f"  [OK  ] {spec.key:3s} — {spec.label} ({mode})")
            else:
                all_ok = False
                print(f"  [MISS] {spec.key:3s} — {spec.label}: {'; '.join(issues)}")
        return 0 if all_ok else 1

    all_ok = True
    for spec in selected:
        if not install_spec(spec, models_dir, force=args.force, check_sha=check_sha):
            all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
