#!/usr/bin/env python3
"""Download 6 photo-scanned CC0 1.0 Public Domain 2K PBR texture packs from Poly Haven
into `assets/textures/<slug>/` for AAA Gate S1 industrial & cyberpunk material fidelity.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TEX_ROOT = REPO_ROOT / "assets" / "textures"
UA = {"User-Agent": "YanshiRobotics-AliceSortingFactory/1.2 (CC0 Asset Fetcher)"}

PACKS = [
    "metal_plate_02",
    "corrugated_iron_02",
    "factory_wall",
    "concrete_floor_worn_001",
    "asphalt_05",
    "container_side",
]

MAPS = ("Diffuse", "Rough", "nor_gl", "Metal")


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 10_000:
        print(f"  [skip] {dst.relative_to(REPO_ROOT)} already present")
        return
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = resp.read()
    dst.write_bytes(data)
    print(f"  [ok]   {dst.relative_to(REPO_ROOT)} ({len(data) / 1024:.1f} KiB)")


def main() -> int:
    for slug in PACKS:
        print(f"[polyhaven] Fetching 2K CC0 maps for {slug}...")
        meta = fetch_json(f"https://api.polyhaven.com/files/{slug}")
        for map_key in MAPS:
            block = meta.get(map_key)
            if not isinstance(block, dict):
                continue
            res_block = block.get("2k") or block.get("1k")
            if not isinstance(res_block, dict):
                continue
            fmt_block = res_block.get("jpg") or res_block.get("png")
            if not isinstance(fmt_block, dict) or "url" not in fmt_block:
                continue
            ext = ".jpg" if "jpg" in res_block else ".png"
            dst = TEX_ROOT / slug / f"{slug}_{map_key}{ext}"
            download(fmt_block["url"], dst)
    print("[polyhaven] All 6 CC0 2K industrial PBR packs ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
