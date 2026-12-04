#!/usr/bin/env python3
"""Dual-mode launcher for alice-sorting-factory v1.4.1.

Supports two explicit launch modes backed by the exact same FastAPI + SO-101 VLA gateway:
  1. 3D Factory Mode (`3d-factory`, default): Full 3D Cyber Gate Entrance + Sorting Workshop + Wasteland Alice + 3-Screen Bay
  2. Naive Mode      (`naive`)              : Pure 2D Engineering Harness Console (zero 3D / zero WebGL / zero Three.js load)

Examples:
  python3 scripts/launch.py                       # Default: 3D Factory Mode (3d-factory)
  python3 scripts/launch.py 3d-factory            # Positional 3D Factory Mode
  python3 scripts/launch.py naive                 # Positional Naive Mode
  python3 scripts/launch.py --mode 3d-factory
  python3 scripts/launch.py --mode naive
  python3 scripts/launch.py --mode 3d-factory --dev
  python3 scripts/launch.py --mode naive --dev
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import webbrowser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
FRONTEND_DIR = REPO_ROOT / "frontend"
VALID_MODES = ("3d-factory", "naive")


def _normalize_mode(raw: str | None) -> str:
    val = (raw or "3d-factory").strip().lower()
    if val not in VALID_MODES:
        raise SystemExit(
            f"[launch] Invalid mode '{raw}'. Expected '3d-factory' or 'naive' (default: '3d-factory')."
        )
    return val


def _ensure_frontend_dist(force_build: bool) -> None:
    index_html = FRONTEND_DIR / "dist" / "index.html"
    if not force_build and index_html.is_file():
        return
    print("[launch] Building frontend bundle (frontend/dist)...", flush=True)
    res = subprocess.run(["npm", "run", "build"], cwd=str(FRONTEND_DIR), check=False)
    if res.returncode != 0:
        raise SystemExit(res.returncode)


def _print_banner(mode: str, url: str, dev: bool, backend_port: int | None = None) -> None:
    mode_label = (
        "3D Factory Mode (Cyber Gate + Sorting Workshop + Wasteland Alice)"
        if mode == "3d-factory"
        else "Naive Mode (Zero-3D / Zero-WebGL Engineering Console)"
    )
    alt_mode = "naive" if mode == "3d-factory" else "3d-factory"
    print("=" * 76, flush=True)
    print(f"  Alice Sorting Factory v1.4.1 — {mode_label}", flush=True)
    print(f"  Mode         : {mode} ({'Vite HMR + FastAPI' if dev else 'Unified single-process'})", flush=True)
    print(f"  URL          : {url}", flush=True)
    if dev and backend_port is not None:
        print(f"  Backend API  : http://127.0.0.1:{backend_port}", flush=True)
    print(f"  Quick Switch : {url}?mode={alt_mode}", flush=True)
    print("=" * 76, flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch alice-sorting-factory in 3D Factory Mode (default) or Naive Mode."
    )
    parser.add_argument(
        "mode_pos",
        nargs="?",
        choices=VALID_MODES,
        default=None,
        help="Optional positional launch mode: '3d-factory' (default) or 'naive'.",
    )
    parser.add_argument(
        "--mode",
        choices=VALID_MODES,
        default=None,
        help="UI launch mode: '3d-factory' (3D Cyber Gate & Workshop, default) or 'naive' (zero-3D Naive Mode).",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Run FastAPI (--reload) + Vite HMR dev servers instead of single-process production server.",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Force rebuilding frontend/dist before launching production mode.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8178")), help="Primary port (default: 8178).")
    parser.add_argument(
        "--backend-port",
        type=int,
        default=int(os.environ.get("BACKEND_PORT", "8179")),
        help="Backend reload port used with --dev (default: 8179).",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        dest="open_browser",
        help="Open the application URL in the system default browser.",
    )
    args = parser.parse_args(argv)
    if args.mode_pos is not None and args.mode is not None and args.mode_pos != args.mode:
        parser.error(f"Conflicting mode arguments: positional '{args.mode_pos}' vs --mode '{args.mode}'.")
    resolved = args.mode or args.mode_pos or os.environ.get("ALICE_UI_MODE", "3d-factory").strip().lower() or "3d-factory"
    args.mode = _normalize_mode(resolved)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mode = _normalize_mode(args.mode)
    url = f"http://{args.host}:{args.port}/"

    if args.dev:
        _print_banner(mode, url, dev=True, backend_port=args.backend_port)
        env = dict(os.environ)
        env["ALICE_UI_MODE"] = mode
        env["VITE_DEFAULT_UI_MODE"] = mode
        env["BACKEND_PORT"] = str(args.backend_port)
        env["FRONTEND_PORT"] = str(args.port)
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "dev.py"),
            "--mode",
            mode,
            "--host",
            args.host,
            "--backend-port",
            str(args.backend_port),
            "--frontend-port",
            str(args.port),
        ]
        if args.open_browser:
            webbrowser.open(url)
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env)
        try:
            return proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            try:
                return proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                return 130

    _ensure_frontend_dist(force_build=args.build)
    uvicorn_bin = BACKEND_DIR / ".venv" / "bin" / "uvicorn"
    if not uvicorn_bin.is_file():
        raise SystemExit(
            f"[launch] Missing backend venv uvicorn at {uvicorn_bin}. Run `make setup` first."
        )

    _print_banner(mode, url, dev=False)
    env = dict(os.environ)
    env["ALICE_UI_MODE"] = mode

    cmd = [
        str(uvicorn_bin),
        "app.main:app",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--timeout-graceful-shutdown",
        "2",
    ]
    proc = subprocess.Popen(cmd, cwd=str(BACKEND_DIR), env=env)

    def _forward_sig(signum: int, _frame: object) -> None:
        if proc.poll() is None:
            proc.send_signal(signum)

    signal.signal(signal.SIGTERM, _forward_sig)
    if args.open_browser:
        webbrowser.open(url)

    try:
        return proc.wait()
    except KeyboardInterrupt:
        if proc.poll() is None:
            proc.terminate()
        try:
            return proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            return 130


if __name__ == "__main__":
    raise SystemExit(main())
