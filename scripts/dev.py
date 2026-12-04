#!/usr/bin/env python3
"""Unified development launcher for alice-sorting-factory: FastAPI (:8179) + Vite HMR (:8178).

Supports `--mode 3d-factory` (default: 3D Cyber Gate & Workshop) and `--mode naive` (zero-3D Naive Mode).
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
VALID_MODES = ("3d-factory", "naive")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FastAPI reload + Vite HMR for alice-sorting-factory.")
    parser.add_argument(
        "mode_pos",
        nargs="?",
        choices=VALID_MODES,
        default=None,
        help="Optional positional UI mode ('3d-factory' or 'naive').",
    )
    parser.add_argument(
        "--mode",
        choices=VALID_MODES,
        default=None,
        help="Default UI mode ('3d-factory' or 'naive', default: '3d-factory').",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--backend-port", default=os.environ.get("BACKEND_PORT", "8179"))
    parser.add_argument("--frontend-port", default=os.environ.get("FRONTEND_PORT", "8178"))
    args = parser.parse_args(argv)
    if args.mode_pos is not None and args.mode is not None and args.mode_pos != args.mode:
        parser.error(f"Conflicting mode arguments: positional '{args.mode_pos}' vs --mode '{args.mode}'.")
    resolved = args.mode or args.mode_pos or os.environ.get("ALICE_UI_MODE", "3d-factory").strip().lower() or "3d-factory"
    if resolved not in VALID_MODES:
        parser.error(f"Invalid mode '{resolved}'. Expected '3d-factory' or 'naive'.")
    args.mode = resolved
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mode = "naive" if str(args.mode).strip().lower() == "naive" else "3d-factory"
    backend_port = str(args.backend_port)
    frontend_port = str(args.frontend_port)
    backend_py = REPO_ROOT / "backend" / ".venv" / "bin" / "uvicorn"

    stop_requested = False

    def _handle_stop(_sig: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _handle_stop)

    procs: list[subprocess.Popen[bytes]] = []
    try:
        backend_env = dict(os.environ)
        backend_env["ALICE_UI_MODE"] = mode
        procs.append(
            subprocess.Popen(
                [
                    str(backend_py),
                    "app.main:app",
                    "--host",
                    args.host,
                    "--port",
                    backend_port,
                    "--reload",
                    "--timeout-graceful-shutdown",
                    "2",
                ],
                cwd=str(REPO_ROOT / "backend"),
                env=backend_env,
            )
        )
        frontend_env = dict(os.environ)
        frontend_env["VITE_BACKEND_PORT"] = backend_port
        frontend_env["VITE_DEFAULT_UI_MODE"] = mode
        procs.append(
            subprocess.Popen(
                ["npx", "vite", "--host", args.host, "--port", frontend_port, "--strictPort"],
                cwd=str(REPO_ROOT / "frontend"),
                env=frontend_env,
            )
        )
        while not stop_requested and all(p.poll() is None for p in procs):
            time.sleep(0.2)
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
