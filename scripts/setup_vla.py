#!/usr/bin/env python3
"""Create and verify the repo-local isolated vla-runtime/.venv (LeRobot 0.6.1 + PyTorch)."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
VLA_DIR = REPO_ROOT / "vla-runtime"
VENV_DIR = VLA_DIR / ".venv"
VENV_PY = VENV_DIR / "bin" / "python"
REQ_FILE = VLA_DIR / "requirements-vla.txt"


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("[setup-vla] $", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd or REPO_ROOT), check=True)


def main() -> int:
    uv = shutil.which("uv")
    if not VENV_PY.exists():
        if uv:
            run([uv, "venv", "--python", sys.executable, str(VENV_DIR)])
        else:
            run([sys.executable, "-m", "venv", str(VENV_DIR)])

    if uv:
        run([uv, "pip", "install", "--python", str(VENV_PY), "-r", str(REQ_FILE)])
        run([uv, "pip", "install", "--python", str(VENV_PY), "--no-build-isolation", "--no-deps", "-e", str(VLA_DIR)])
    else:
        run([str(VENV_PY), "-m", "pip", "install", "--upgrade", "pip"])
        run([str(VENV_PY), "-m", "pip", "install", "-r", str(REQ_FILE)])
        run([str(VENV_PY), "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", str(VLA_DIR)])

    run(
        [
            str(VENV_PY),
            "-c",
            "import lerobot, torch, transformers, peft, vla_runtime; "
            "print({'lerobot': lerobot.__version__, 'torch': torch.__version__, 'transformers': transformers.__version__, 'cuda': torch.cuda.is_available()})",
        ]
    )
    print("[setup-vla] Isolated vla-runtime/.venv ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
