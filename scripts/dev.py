#!/usr/bin/env python3
"""Unified development launcher for alice-sorting-factory: FastAPI (:8179) + Vite HMR (:8178)."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    backend_port = os.environ.get("BACKEND_PORT", "8179")
    frontend_port = os.environ.get("FRONTEND_PORT", "8178")
    backend_py = REPO_ROOT / "backend" / ".venv" / "bin" / "uvicorn"

    procs: list[subprocess.Popen[bytes]] = []
    try:
        procs.append(
            subprocess.Popen(
                [
                    str(backend_py),
                    "app.main:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    backend_port,
                    "--reload",
                    "--timeout-graceful-shutdown",
                    "2",
                ],
                cwd=str(REPO_ROOT / "backend"),
            )
        )
        env = dict(os.environ)
        env["VITE_BACKEND_PORT"] = backend_port
        procs.append(
            subprocess.Popen(
                ["npx", "vite", "--host", "127.0.0.1", "--port", frontend_port, "--strictPort"],
                cwd=str(REPO_ROOT / "frontend"),
                env=env,
            )
        )
        while all(p.poll() is None for p in procs):
            signal.pause()
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
