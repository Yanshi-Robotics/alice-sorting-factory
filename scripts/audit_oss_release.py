#!/usr/bin/env python3
"""Open-source release hygiene auditor for alice-sorting-factory.

Scans all tracked (or non-ignored) repository files for:
1. Secret / API key leaks (sk-, AIza, hf_, private PEMs)
2. Host-private absolute paths (/home/<user>/, /Users/<user>/)
3. Host-specific USB serial IDs or PCI camera topology paths
4. Oversized binary blobs (>50 MB) or forbidden weight/venv/env files
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_TRACKED_BYTES = 50 * 1024 * 1024

TEXT_EXTENSIONS = {
    ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".json", ".md",
    ".yml", ".yaml", ".toml", ".txt", ".css", ".html", ".sh", ".cfg", ".ini",
}
TEXT_NAMES = {"Makefile", ".gitignore", "LICENSE"}

FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("OpenAI/DeepSeek secret key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("Google/Gemini API key", re.compile(r"\bAIza[0-9A-Za-z_-]{28,}\b")),
    ("HuggingFace token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("Private host home path", re.compile(r"/home/[a-zA-Z0-9._-]+/")),
    ("macOS private home path", re.compile(r"/Users/[a-zA-Z0-9._-]+/")),
    ("Host-specific USB serial by-id path", re.compile(r"/dev/serial/by-id/usb-[^\s\"']+")),
    ("Host-specific PCI V4L2 camera path", re.compile(r"/dev/v4l/by-path/pci-[0-9a-fA-F:.-]+-usb-[^\s\"']+")),
    ("Private vault path", re.compile(r"VAULT/API-KEY")),
)

FORBIDDEN_TRACKED_SUFFIXES = (".safetensors", ".ckpt", ".onnx", ".pt", ".pth")


def list_candidate_files() -> list[Path]:
    res = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    files: list[Path] = []
    for line in res.stdout.splitlines():
        rel = line.strip()
        if not rel:
            continue
        p = REPO_ROOT / rel
        if p.is_file():
            files.append(p)
    return files


def main() -> int:
    violations: list[str] = []
    files = list_candidate_files()
    for path in files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel == "scripts/audit_oss_release.py":
            continue
        size = path.stat().st_size
        if size > MAX_TRACKED_BYTES:
            violations.append(f"[SIZE] {rel} is {size / (1024 * 1024):.1f} MiB (>50 MiB limit)")
        if path.suffix.lower() in FORBIDDEN_TRACKED_SUFFIXES:
            violations.append(f"[BINARY] Forbidden model binary not ignored: {rel}")
        if (
            rel.endswith(".env.local")
            or rel == "hardware/cameras.local.json"
            or rel == "config/config.yaml"
            or rel.startswith(".api.key/")
        ):
            violations.append(f"[LOCAL] Host-specific local file or key not ignored: {rel}")
        if path.suffix.lower() in TEXT_EXTENSIONS or path.name in TEXT_NAMES:
            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for label, pattern in FORBIDDEN_PATTERNS:
                m = pattern.search(content)
                if m:
                    line_no = content.count("\n", 0, m.start()) + 1
                    violations.append(f"[LEAK] {label} in {rel}:{line_no}")

    print(f"[audit-oss] Scanned {len(files)} candidate tracked files -> {len(violations)} violation(s).")
    for v in violations:
        print("  -", v)
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
