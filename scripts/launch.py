#!/usr/bin/env python3
"""Dual-mode launcher for alice-sorting-factory v1.4.0.

Supports two explicit launch modes backed by the exact same FastAPI + SO-101 VLA gateway:
  1. 3D GUI mode  (`--mode gui`)   : Full 3D Cyber Gate Entrance + Sorting Workshop + Wasteland Alice + 3-Screen Bay
  2. Debug mode   (`--mode debug`) : Pure 2D Engineering Harness Console (zero 3D / zero WebGL / zero Three.js load)

Examples:
  python3 scripts/launch.py --mode gui
  python3 scripts/launch.py --mode debug
  python3 scripts/launch.py --mode gui --dev
  python3 scripts/launch.py --mode debug --dev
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


def _normalize_mode(raw: str | None) -> str:
    val = (raw or "gui").strip().lower()
    if val not in ("gui", "debug"):
        raise SystemExit(f"[launch] Invalid --mode '{raw}'. Expected 'gui' or 'debug'.")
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
        "3D GUI (Cyber Gate + Sorting Workshop + Wasteland Alice)"
        if mode == "gui"
        else "Debug Engineering Console (Zero-3D / Zero-WebGL)"
    )
    alt_mode = "debug" if mode == "gui" else "gui"
    print("=" * 76, flush=True)
    print(f"  Alice Sorting Factory v1.4.0 — {mode_label}", flush=True)
    print(f"  Mode         : {mode} ({'Vite HMR + FastAPI' if dev else 'Unified single-process'})", flush=True)
    print(f"  URL          : {url}", flush=True)
    if dev and backend_port is not None:
        print(f"  Backend API  : http://127.0.0.1:{backend_port}", flush=True)
    print(f"  Quick Switch : {url}?mode={alt_mode}", flush=True)
    print("=" * 76, flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch alice-sorting-factory in 3D GUI mode or zero-3D Debug mode."
    )
    parser.add_argument(
        "--mode",
        choices=("gui", "debug"),
        default=os.environ.get("ALICE_UI_MODE", "gui").strip().lower() or "gui",
        help="UI launch mode: 'gui' (3D Cyber Gate & Workshop) or 'debug' (zero-3D Engineering Console).",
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
    return parser.parse_args(argv)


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
