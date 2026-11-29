"""Single-source-of-truth SKU & concept registry decoupling System-2 dialogue, VLM cues, and System-1 English VLA tasks."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts import BinId, SkuSlotId, SKU_IDS

DEFAULT_STATION_PROFILE_PATH = (
    Path(__file__).resolve().parents[2] / "hardware" / "profiles" / "so101-sort-en3.json"
)


@dataclass(frozen=True)
class SkuConceptEntry:
    sku_id: SkuSlotId
    slot_code: str
    target_bin: BinId
    bin_label_zh: str
    bin_label_en: str
    display_name_zh: str
    display_name_en: str
    short_name_zh: str
    color_hex: str
    vlm_visual_cue: str
    vla_canonical_instruction: str
    aliases: tuple[str, ...]


DEFAULT_SKU_REGISTRY: dict[SkuSlotId, SkuConceptEntry] = {
    "guoren": SkuConceptEntry(
        sku_id="guoren",
        slot_code="BIN-01",
        target_bin="left",
        bin_label_zh="1 号左仓",
        bin_label_en="Bin-01 (Left)",
        display_name_zh="1 号左仓 · 夏威夷果仁酥",
        display_name_en="Bin-01 Macadamia Crisp",
        short_name_zh="夏威夷果仁酥",
        color_hex="#9c6644",
        vlm_visual_cue=(
            "guoren (夏威夷果仁酥 / Bin-01): unopened BROWN macadamia snack pouch "
            "resting on the green sorting mat (destined for the LEFT white sorting bin)"
        ),
        vla_canonical_instruction="Put the brown macadamia snack into the left box.",
        aliases=(
            "夏威夷果仁酥", "夏威夷果仁", "夏威夷果", "果仁酥", "果仁",
            "棕色包", "褐色包", "1号仓", "一号仓", "左仓", "左盒",
            "macadamia", "brown snack", "guoren", "bin-01", "bin 1",
        ),
    ),
    "nangua": SkuConceptEntry(
        sku_id="nangua",
        slot_code="BIN-02",
        target_bin="middle",
        bin_label_zh="2 号中仓",
        bin_label_en="Bin-02 (Middle)",
        display_name_zh="2 号中仓 · 南瓜仁酥",
        display_name_en="Bin-02 Pumpkin Seed Crisp",
        short_name_zh="南瓜仁酥",
        color_hex="#4d9b6a",
        vlm_visual_cue=(
            "nangua (南瓜仁酥 / Bin-02): unopened GREEN-AND-WHITE pumpkin seed crisp pouch "
            "resting on the green sorting mat (destined for the MIDDLE white sorting bin)"
        ),
        vla_canonical_instruction="Put the pumpkin seed crisp into the middle box.",
        aliases=(
            "南瓜仁酥", "南瓜仁", "南瓜酥", "南瓜籽酥",
            "绿白包", "绿色包", "2号仓", "二号仓", "中仓", "中盒",
            "pumpkin", "pumpkin seed", "nangua", "bin-02", "bin 2",
        ),
    ),
    "mahua": SkuConceptEntry(
        sku_id="mahua",
        slot_code="BIN-03",
        target_bin="right",
        bin_label_zh="3 号右仓",
        bin_label_en="Bin-03 (Right)",
        display_name_zh="3 号右仓 · 小麻花",
        display_name_en="Bin-03 Yellow Twist Snack",
        short_name_zh="小麻花",
        color_hex="#e0a938",
        vlm_visual_cue=(
            "mahua (小麻花 / Bin-03): unopened YELLOW twisted snack pouch "
            "resting on the green sorting mat (destined for the RIGHT white sorting bin)"
        ),
        vla_canonical_instruction="Put the yellow twist snack into the right box.",
        aliases=(
            "小麻花", "麻花", "黄色包", "黄包",
            "3号仓", "三号仓", "右仓", "右盒",
            "twist", "yellow twist", "mahua", "bin-03", "bin 3",
        ),
    ),
}

CANONICAL_SORT_INSTRUCTIONS: dict[SkuSlotId, str] = {
    sku_id: entry.vla_canonical_instruction for sku_id, entry in DEFAULT_SKU_REGISTRY.items()
}

INSTRUCTION_TO_SKU: dict[str, SkuSlotId] = {
    entry.vla_canonical_instruction: sku_id for sku_id, entry in DEFAULT_SKU_REGISTRY.items()
}


def load_profile_canonical_tasks(profile_path: Path | None = None) -> dict[SkuSlotId, str]:
    """Load canonical English VLA task strings from the shared SSOT profile JSON and verify parity."""
    target = profile_path or DEFAULT_STATION_PROFILE_PATH
    if not target.is_file():
        return dict(CANONICAL_SORT_INSTRUCTIONS)
    raw = json.loads(target.read_text(encoding="utf-8"))
    tasks_raw = raw.get("canonical_tasks")
    if not isinstance(tasks_raw, dict) or not tasks_raw:
        return dict(CANONICAL_SORT_INSTRUCTIONS)
    loaded: dict[SkuSlotId, str] = {}
    for sku_id in SKU_IDS:
        entry = tasks_raw.get(sku_id)
        if isinstance(entry, dict) and isinstance(entry.get("instruction"), str):
            inst = entry["instruction"].strip()
            expected_bin = DEFAULT_SKU_REGISTRY[sku_id].target_bin
            if entry.get("bin") and entry["bin"] != expected_bin:
                raise ValueError(f"SSOT profile bin mismatch for {sku_id}: {entry.get('bin')!r} != {expected_bin!r}")
            if inst != CANONICAL_SORT_INSTRUCTIONS[sku_id]:
                raise ValueError(
                    f"SSOT profile instruction mismatch for {sku_id}: {inst!r} != {CANONICAL_SORT_INSTRUCTIONS[sku_id]!r}"
                )
            loaded[sku_id] = inst
    return loaded if len(loaded) == len(SKU_IDS) else dict(CANONICAL_SORT_INSTRUCTIONS)


load_profile_canonical_tasks()

_ZH_NUM_MAP: dict[str, int] = {
    "一": 1, "两": 2, "二": 2, "俩": 2, "三": 3, "四": 4, "五": 5,
    "1": 1, "2": 2, "3": 3, "4": 4, "5": 5,
}

_ESTOP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(^|\s)(急停|紧急停止|锁死|e-?stop)(\s|$|！|!)", re.IGNORECASE),
)

_RESET_ESTOP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(解除急停|复位急停|恢复急停|reset\s+e-?stop|clear\s+e-?stop)", re.IGNORECASE),
)


def is_reset_estop_intent(text: str) -> bool:
    clean = text.strip()
    return bool(clean and any(p.search(clean) for p in _RESET_ESTOP_PATTERNS))


def is_estop_intent(text: str) -> bool:
    clean = text.strip()
    if not clean or is_reset_estop_intent(clean):
        return False
    return any(p.search(clean) for p in _ESTOP_PATTERNS)


def assert_canonical_sort_instruction(instruction: str) -> SkuSlotId:
    clean = instruction.strip()
    if clean not in INSTRUCTION_TO_SKU:
        allowed = " | ".join(CANONICAL_SORT_INSTRUCTIONS.values())
        raise ValueError(f"Non-canonical VLA instruction rejected: {instruction!r}. Allowed: {allowed}")
    return INSTRUCTION_TO_SKU[clean]


def resolve_sku_from_alias(raw: str) -> SkuSlotId | None:
    clean = raw.strip().lower()
    if clean in DEFAULT_SKU_REGISTRY:
        return clean  # type: ignore[return-value]
    for sku_id, entry in DEFAULT_SKU_REGISTRY.items():
        for alias in entry.aliases:
            if alias.lower() == clean or alias.lower() in clean:
                return sku_id
    return None


def parse_sort_requests_from_text(text: str) -> list[dict[str, Any]]:
    """Extract ordered {sku_id, quantity} items from short SKU sort requests."""
    clean = text.strip()
    if not clean:
        return []
    lowered = clean.lower()
    found: list[tuple[int, SkuSlotId, int]] = []
    for sku_id in SKU_IDS:
        entry = DEFAULT_SKU_REGISTRY[sku_id]
        best_pos = -1
        matched_alias = ""
        for alias in sorted(entry.aliases, key=len, reverse=True):
            idx = lowered.find(alias.lower())
            if idx != -1:
                best_pos = idx
                matched_alias = alias
                break
        if best_pos == -1:
            continue
        prefix = clean[max(0, best_pos - 6) : best_pos]
        qty = 1
        m = re.search(r"([一两二俩三四五1-5])\s*[包个件袋份]?\s*$", prefix)
        if m:
            qty = _ZH_NUM_MAP.get(m.group(1), 1)
        else:
            suffix = clean[best_pos + len(matched_alias) : best_pos + len(matched_alias) + 6]
            m2 = re.search(r"^\s*[xX×*]?\s*([1-5])", suffix)
            if m2:
                qty = int(m2.group(1))
        found.append((best_pos, sku_id, max(1, min(5, qty))))

    found.sort(key=lambda item: item[0])
    return [{"sku_id": sku_id, "quantity": qty} for _, sku_id, qty in found]


def compile_vlm_station_prompt(
    *,
    mode: str = "inspect",
    expected_sku: SkuSlotId | None = None,
    has_wrist_view: bool = True,
) -> str:
    """Compile the dual-robot-camera (TOP + WRIST, never MAIN) VLM station inspection prompt."""
    cues = "\n".join(f"- {DEFAULT_SKU_REGISTRY[sid].vlm_visual_cue}" for sid in SKU_IDS)
    view_intro = (
        "You receive ONLY the two robot camera views (never any third-person camera):\n"
        "- Image 1 (`TOP`): overhead camera looking straight down at the green cutting mat and the three white sorting bins (LEFT, MIDDLE, RIGHT).\n"
        "- Image 2 (`WRIST`): upright close-up camera mounted on the white 3D-printed SO-101 robot wrist/gripper.\n"
        if has_wrist_view
        else "You receive ONLY the robot overhead camera view (`TOP`) looking straight down at the green cutting mat and the three white sorting bins (LEFT, MIDDLE, RIGHT).\n"
    )
    base = (
        "You are the robot-vision station inspector for Alice Sorting Factory (SO-101 green gridded cutting mat + "
        "three white slatted sorting bins: LEFT bin, MIDDLE bin, RIGHT bin).\n"
        f"{view_intro}"
        "Count ONLY unopened target snack packages currently resting DIRECTLY ON THE GREEN GRIDDED MAT "
        "(NOT already inside the three white sorting bins):\n"
        f"{cues}\n"
        "Count packages already resting inside each white sorting bin separately under `bin_left`, `bin_middle`, `bin_right`. "
        "Never double-count packages inside the bins as on-mat stock.\n"
        "BIN COUNTING & BOUNDARY PRECISION RULES:\n"
        "- Look carefully at each white slatted bin from the TOP view: count distinct physical pouches only once — "
        "do NOT split one glossy/crinkled pouch, shadow, or bin-divider reflection into two items.\n"
        "- A pouch resting inside or overhanging the interior wall of a white bin belongs to that bin count (`bin_left`/`bin_middle`/`bin_right`), NOT the green mat.\n"
        "- Prioritize 100% accuracy on the green gridded mat (`guoren`, `nangua`, `mahua`): if the green mat is empty, all three on-mat counts MUST be 0.\n"
        "CRITICAL ROBOT & ENVIRONMENT SELF-EXCLUSION RULES (NEVER list these in `unknown_objects`):\n"
        "- The white 3D-printed SO-101 robotic arm, two-finger gripper jaws, black STS3215 servos, black wrist-camera module/bracket, "
        "and black/white servo wires visible near the edge of the green mat or inside the WRIST frame are PART OF THE ROBOT ITSELF — "
        "NEVER mistake the robot arm, gripper, or dark servo/camera mount for a smartwatch, watch, tool, or foreign object!\n"
        "- Ignore everything outside the green gridded mat (tabletop surface, white bins themselves, clamps, tripod mounts, background room).\n"
        "- List an item in `unknown_objects` ONLY when a genuine, unmistakable non-snack foreign object (e.g., phone, pen, keys, cup) "
        "is clearly placed flat inside the green gridded mat workspace; otherwise return `unknown_objects: []`.\n"
        "Return ONLY strict JSON matching the schema."
    )
    if mode == "verify" and expected_sku is not None:
        entry = DEFAULT_SKU_REGISTRY[expected_sku]
        return (
            base
            + f"\nVERIFICATION FOCUS: Confirm whether one `{entry.sku_id}` ({entry.short_name_zh}) "
            f"has left the green mat and entered the {entry.target_bin.upper()} bin."
        )
    return base
