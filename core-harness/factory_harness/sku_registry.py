"""Profile-driven single-source-of-truth SKU & station registry decoupling System-2 dialogue, VLM schema/cues, and System-1 VLA tasks."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .contracts import (
    BIN_IDS,
    SKU_IDS,
    BinId,
    SkuConceptEntry,
    SkuSlotId,
    StationBinSpec,
    StationProfileSpec,
)

DEFAULT_STATION_PROFILE_PATH = (
    Path(__file__).resolve().parents[2] / "hardware" / "profiles" / "so101-sort-en3.json"
)

DEFAULT_BIN_SPECS: dict[str, StationBinSpec] = {
    "left": StationBinSpec(
        bin_id="left",
        slot_code="BIN-01",
        label_zh="1 号左仓",
        label_en="Bin-01 (Left)",
        short_zh="左仓",
        short_en="LEFT",
    ),
    "middle": StationBinSpec(
        bin_id="middle",
        slot_code="BIN-02",
        label_zh="2 号中仓",
        label_en="Bin-02 (Middle)",
        short_zh="中仓",
        short_en="MIDDLE",
    ),
    "right": StationBinSpec(
        bin_id="right",
        slot_code="BIN-03",
        label_zh="3 号右仓",
        label_en="Bin-03 (Right)",
        short_zh="右仓",
        short_en="RIGHT",
    ),
}

DEFAULT_SKU_REGISTRY: dict[str, SkuConceptEntry] = {
    "guoren": SkuConceptEntry(
        sku_id="guoren",
        slot_code="BIN-01",
        target_bin="left",
        bin_label_zh="1 号左仓",
        bin_label_en="Bin-01 (Left)",
        display_name_zh="1 号左仓 · 夏威夷果仁酥",
        display_name_en="Bin-01 Macadamia Crisp",
        short_name_zh="夏威夷果仁酥",
        short_name_en="Macadamia Crisp",
        color_hex="#9c6644",
        vlm_visual_cue=(
            "guoren (夏威夷果仁酥 / Bin-01): compact shiny metallic copper/caramel-brown pillow pouch printed "
            "'来伊份 LYFEN 夏威夷果仁 酥酥脆' with a cream oval '焦糖味' badge and narrow front window (solid brown back; LEFT bin)"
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
        short_name_en="Pumpkin Seed Crisp",
        color_hex="#4d9b6a",
        vlm_visual_cue=(
            "nangua (南瓜仁酥 / Bin-02): long NARROW rectangular clear-window pouch with orange-red serrated crimp ends, "
            "cream-white end bands ('来伊份 LYFEN'), dark round '原香' seal, and a speckled olive-green/tan seed bar printed '南瓜仁酥' (MIDDLE bin)"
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
        short_name_en="Yellow Twist Snack",
        color_hex="#e0a938",
        vlm_visual_cue=(
            "mahua (小麻花 / Bin-03): WIDE near-square plump clear pouch (~2x wider than nangua) with pale butter-YELLOW "
            "serrated crimp ends, cream-white vertical '来伊份 LYFEN 小麻花 原味' label box, and thick golden twisted dough sticks inside (RIGHT bin)"
        ),
        vla_canonical_instruction="Put the yellow twist snack into the right box.",
        aliases=(
            "小麻花", "麻花", "黄色包", "黄包",
            "3号仓", "三号仓", "右仓", "右盒",
            "twist", "yellow twist", "mahua", "bin-03", "bin 3",
        ),
    ),
}


def default_station_profile() -> StationProfileSpec:
    return StationProfileSpec(
        profile_id="so101-sort-en3",
        protocol_id="dual-snack-sorting-sort-v1",
        bins=tuple(DEFAULT_BIN_SPECS[bid] for bid in BIN_IDS),
        skus=tuple(DEFAULT_SKU_REGISTRY[sid] for sid in SKU_IDS),
    )


def load_station_profile(profile_path: Path | None = None) -> StationProfileSpec:
    """Load StationProfileSpec dynamically from any hardware/profiles/*.json file."""
    target = profile_path or DEFAULT_STATION_PROFILE_PATH
    if not target.is_file():
        return default_station_profile()
    raw = json.loads(target.read_text(encoding="utf-8"))
    profile_id = str(raw.get("profile_id") or target.stem)
    protocol_id = str(raw.get("protocol_id") or "dual-snack-sorting-sort-v1")

    bins_raw = raw.get("bins")
    bin_map: dict[str, StationBinSpec] = {}
    if isinstance(bins_raw, dict):
        for idx, (bid, bval) in enumerate(bins_raw.items(), start=1):
            if not isinstance(bval, dict):
                continue
            bid_clean = str(bid).strip()
            if not bid_clean:
                continue
            fallback = DEFAULT_BIN_SPECS.get(bid_clean)
            bin_map[bid_clean] = StationBinSpec(
                bin_id=bid_clean,
                slot_code=str(bval.get("slot_code") or (fallback.slot_code if fallback else f"BIN-{idx:02d}")),
                label_zh=str(bval.get("label_zh") or (fallback.label_zh if fallback else f"{idx} 号仓 ({bid_clean})")),
                label_en=str(bval.get("label_en") or (fallback.label_en if fallback else f"Bin-{idx:02d} ({bid_clean.title()})")),
                short_zh=str(bval.get("short_zh") or (fallback.short_zh if fallback else bid_clean)),
                short_en=str(bval.get("short_en") or (fallback.short_en if fallback else bid_clean.upper())),
            )

    tasks_raw = raw.get("canonical_tasks")
    if not isinstance(tasks_raw, dict) or not tasks_raw:
        return default_station_profile()

    skus: list[SkuConceptEntry] = []
    for idx, (sku_key, entry) in enumerate(tasks_raw.items(), start=1):
        if not isinstance(entry, dict):
            continue
        sku_id = str(sku_key).strip()
        inst = str(entry.get("instruction") or "").strip()
        if not sku_id or not inst:
            continue
        fallback_sku = DEFAULT_SKU_REGISTRY.get(sku_id)
        target_bin = str(entry.get("bin") or (fallback_sku.target_bin if fallback_sku else f"bin_{idx}")).strip()
        if target_bin not in bin_map:
            fb_bin = DEFAULT_BIN_SPECS.get(target_bin)
            bin_map[target_bin] = fb_bin or StationBinSpec(
                bin_id=target_bin,
                slot_code=f"BIN-{len(bin_map) + 1:02d}",
                label_zh=f"{target_bin} 仓",
                label_en=f"Bin ({target_bin})",
                short_zh=target_bin,
                short_en=target_bin.upper(),
            )
        bin_spec = bin_map[target_bin]
        slot_code = str(entry.get("slot_code") or (fallback_sku.slot_code if fallback_sku else bin_spec.slot_code))
        short_zh = str(entry.get("short_name_zh") or (fallback_sku.short_name_zh if fallback_sku else sku_id))
        short_en = str(entry.get("short_name_en") or (fallback_sku.short_name_en if fallback_sku else sku_id.replace("_", " ").title()))
        disp_zh = str(entry.get("display_name_zh") or (fallback_sku.display_name_zh if fallback_sku else f"{bin_spec.label_zh} · {short_zh}"))
        disp_en = str(entry.get("display_name_en") or (fallback_sku.display_name_en if fallback_sku else f"{bin_spec.slot_code} {short_en}"))
        color_hex = str(entry.get("color_hex") or (fallback_sku.color_hex if fallback_sku else "#64748b"))
        cue = str(
            entry.get("vlm_visual_cue")
            or (
                fallback_sku.vlm_visual_cue
                if fallback_sku
                else f"{sku_id} ({short_zh} / {slot_code}): target item resting on the workspace mat (destined for {bin_spec.short_en} bin)"
            )
        )
        raw_aliases = entry.get("aliases")
        if isinstance(raw_aliases, list) and raw_aliases:
            aliases = tuple(str(a).strip() for a in raw_aliases if str(a).strip())
        elif fallback_sku is not None:
            aliases = fallback_sku.aliases
        else:
            aliases = (sku_id, short_zh, short_en.lower(), target_bin)

        skus.append(
            SkuConceptEntry(
                sku_id=sku_id,
                slot_code=slot_code,
                target_bin=target_bin,
                bin_label_zh=bin_spec.label_zh,
                bin_label_en=bin_spec.label_en,
                display_name_zh=disp_zh,
                display_name_en=disp_en,
                short_name_zh=short_zh,
                short_name_en=short_en,
                color_hex=color_hex,
                vlm_visual_cue=cue,
                vla_canonical_instruction=inst,
                aliases=aliases,
            )
        )

    if not skus:
        return default_station_profile()

    return StationProfileSpec(
        profile_id=profile_id,
        protocol_id=protocol_id,
        bins=tuple(bin_map.values()),
        skus=tuple(skus),
    )


DEFAULT_STATION_PROFILE: StationProfileSpec = load_station_profile()

CANONICAL_SORT_INSTRUCTIONS: dict[str, str] = dict(DEFAULT_STATION_PROFILE.canonical_instructions)
INSTRUCTION_TO_SKU: dict[str, str] = dict(DEFAULT_STATION_PROFILE.instruction_to_sku)


def load_profile_canonical_tasks(profile_path: Path | None = None) -> dict[str, str]:
    """Load canonical English VLA task strings from the shared SSOT profile JSON."""
    profile = load_station_profile(profile_path)
    if profile_path is None:
        # Preserve strict parity assertion for the default shipped station profile.
        for sku_id in SKU_IDS:
            if sku_id in profile.sku_map and sku_id in DEFAULT_SKU_REGISTRY:
                entry = profile.sku_map[sku_id]
                expected = DEFAULT_SKU_REGISTRY[sku_id]
                if entry.target_bin != expected.target_bin:
                    raise ValueError(
                        f"SSOT profile bin mismatch for {sku_id}: {entry.target_bin!r} != {expected.target_bin!r}"
                    )
                if entry.vla_canonical_instruction != expected.vla_canonical_instruction:
                    raise ValueError(
                        f"SSOT profile instruction mismatch for {sku_id}: "
                        f"{entry.vla_canonical_instruction!r} != {expected.vla_canonical_instruction!r}"
                    )
    return dict(profile.canonical_instructions)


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


def assert_canonical_sort_instruction(
    instruction: str,
    profile: StationProfileSpec | None = None,
) -> SkuSlotId:
    active = profile or DEFAULT_STATION_PROFILE
    clean = instruction.strip()
    inst_map = active.instruction_to_sku
    if clean not in inst_map:
        allowed = " | ".join(active.canonical_instructions.values())
        raise ValueError(f"Non-canonical VLA instruction rejected: {instruction!r}. Allowed: {allowed}")
    return inst_map[clean]


def resolve_sku_from_alias(
    raw: str,
    profile: StationProfileSpec | None = None,
) -> SkuSlotId | None:
    active = profile or DEFAULT_STATION_PROFILE
    clean = raw.strip().lower()
    if clean in active.sku_map:
        return clean
    for entry in active.skus:
        for alias in entry.aliases:
            al = alias.lower()
            if al == clean or al in clean:
                return entry.sku_id
    return None


def parse_sort_requests_from_text(
    text: str,
    profile: StationProfileSpec | None = None,
) -> list[dict[str, Any]]:
    """Extract ordered {sku_id, quantity} items from short SKU sort requests."""
    active = profile or DEFAULT_STATION_PROFILE
    clean = text.strip()
    if not clean:
        return []
    lowered = clean.lower()
    found: list[tuple[int, str, int]] = []
    for entry in active.skus:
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
        found.append((best_pos, entry.sku_id, max(1, min(5, qty))))

    found.sort(key=lambda item: item[0])
    return [{"sku_id": sku_id, "quantity": qty} for _, sku_id, qty in found]


def build_vlm_station_json_schema(profile: StationProfileSpec | None = None) -> dict[str, Any]:
    """Build strict JSON Schema for dual-camera VLM station inspection directly from StationProfileSpec."""
    active = profile or DEFAULT_STATION_PROFILE
    props: dict[str, Any] = {}
    required: list[str] = []
    for sku in active.skus:
        props[sku.sku_id] = {
            "type": "integer",
            "minimum": 0,
            "maximum": 20,
            "description": f"Count of {sku.sku_id} ({sku.short_name_en}) directly on the green sorting mat (NOT inside bins).",
        }
        required.append(sku.sku_id)
    for b in active.bins:
        field_name = b.schema_field
        props[field_name] = {
            "type": "integer",
            "minimum": 0,
            "maximum": 20,
            "description": f"Count of sorted items resting inside {b.label_en}.",
        }
        required.append(field_name)
    props["unknown_objects"] = {
        "type": "array",
        "items": {"type": "string"},
        "description": "Genuine non-target foreign objects placed inside the green mat workspace (never robot arm/gripper/servos).",
    }
    props["confidence"] = {"type": "number", "minimum": 0.0, "maximum": 1.0}
    props["notes"] = {
        "type": "string",
        "description": (
            "Detailed grounded visual analysis in concise Chinese/English covering: "
            "(1) [TOP] what objects/colors/positions are visible on the green mat and in each bin, "
            "(2) [WRIST] close-up confirmation from the wrist camera (if provided), and "
            "(3) [判定依据] why each on-mat item was classified into its SKU or confirmed empty."
        ),
    }
    required.extend(["unknown_objects", "confidence", "notes"])
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": props,
        "required": required,
    }


def compile_vlm_station_prompt(
    *,
    mode: str = "inspect",
    expected_sku: SkuSlotId | None = None,
    has_wrist_view: bool = True,
    profile: StationProfileSpec | None = None,
) -> str:
    """Compile the dual-robot-camera (TOP + WRIST, never MAIN) VLM station inspection prompt from StationProfileSpec."""
    active = profile or DEFAULT_STATION_PROFILE
    cues = "\n".join(f"- {entry.vlm_visual_cue}" for entry in active.skus)
    bin_names = ", ".join(b.short_en or b.bin_id.upper() for b in active.bins)
    bin_fields = ", ".join(f"`{b.schema_field}`" for b in active.bins)
    sku_fields = ", ".join(f"`{s.sku_id}`" for s in active.skus)
    example_fields = ", ".join(
        [f'"{s.sku_id}": 0' for s in active.skus]
        + [f'"{b.schema_field}": 0' for b in active.bins]
        + ['"unknown_objects": []', '"confidence": 0.95', '"notes": "简短中文判定依据"']
    )
    view_intro = (
        f"You receive ONLY the two robot camera views (never any third-person camera):\n"
        f"- Image 1 (`TOP`): overhead camera looking straight down at the green cutting mat and the sorting bins ({bin_names}).\n"
        f"- Image 2 (`WRIST`): upright close-up camera mounted on the white 3D-printed SO-101 robot wrist/gripper.\n"
        if has_wrist_view
        else f"You receive ONLY the robot overhead camera view (`TOP`) looking straight down at the green cutting mat and the sorting bins ({bin_names}).\n"
    )
    base = (
        f"You are the robot-vision station inspector for Alice Sorting Factory (profile `{active.profile_id}`, "
        f"SO-101 green gridded cutting mat + sorting bins: {bin_names}).\n"
        f"{view_intro}"
        "Count ONLY target items currently resting DIRECTLY ON THE GREEN GRIDDED MAT "
        "(NOT already inside the sorting bins):\n"
        f"{cues}\n"
        f"Count items already resting inside each sorting bin separately under {bin_fields}. "
        "Never double-count items inside the bins as on-mat stock.\n"
        "BIN COUNTING & BOUNDARY PRECISION RULES:\n"
        "- Look carefully at each bin from the TOP view: count distinct physical items only once — "
        "do NOT split one glossy/crinkled item, shadow, or bin-divider reflection into two items.\n"
        f"- An item resting inside or overhanging the interior wall of a bin belongs to its bin count ({bin_fields}), NOT the green mat.\n"
        f"- Prioritize 100% accuracy on the green gridded mat ({sku_fields}): if the green mat is empty, all on-mat counts MUST be 0.\n"
        "CRITICAL ROBOT & ENVIRONMENT SELF-EXCLUSION RULES (NEVER list these in `unknown_objects`):\n"
        "- The white 3D-printed SO-101 robotic arm, two-finger gripper jaws, black STS3215 servos, black wrist-camera module/bracket, "
        "and black/white servo wires visible near the edge of the green mat or inside the WRIST frame are PART OF THE ROBOT ITSELF — "
        "NEVER mistake the robot arm, gripper, or dark servo/camera mount for a smartwatch, watch, tool, or foreign object!\n"
        "- Ignore everything outside the green gridded mat (tabletop surface, bins themselves, clamps, tripod mounts, background room).\n"
        "- List an item in `unknown_objects` ONLY when a genuine, unmistakable non-target foreign object (e.g., phone, pen, keys, cup) "
        "is clearly placed flat inside the green gridded mat workspace; otherwise return `unknown_objects: []`.\n"
        "VISUAL ANALYSIS TRANSPARENCY (`notes` field — REQUIRED):\n"
        "- In `notes`, write 1-2 concise sentences in Chinese stating what is on the green mat (`TOP`+`WRIST`) and why you chose each count.\n"
        "Return ONLY a single flat JSON object with EXACTLY these top-level keys (no wrapper object, no markdown):\n"
        f"{{{example_fields}}}"
    )
    if mode == "verify" and expected_sku is not None and expected_sku in active.sku_map:
        entry = active.sku_map[expected_sku]
        return (
            base
            + f"\nVERIFICATION FOCUS: Confirm whether one `{entry.sku_id}` ({entry.short_name_zh}) "
            f"has left the green mat and entered the {entry.target_bin.upper()} bin."
        )
    return base


def compile_vlm_supervision_prompt(profile: StationProfileSpec | None = None) -> str:
    """Compile the KV-cache-friendly static System-2 0.5-1.0 Hz in-motion visual supervision prompt.

    Keep the dynamic `ACTIVE TARGET SKU` in the user message so Ollama/llama.cpp retains 100%
    KV prefix cache across consecutive supervision ticks.
    """
    active = profile or DEFAULT_STATION_PROFILE
    cues = "\n".join(f"- {entry.vlm_visual_cue}" for entry in active.skus)
    sku_enum = "|".join(f'"{s.sku_id}"' for s in active.skus) + '|"none"'
    return (
        f"You are Alice's 0.5-1.0 Hz real-time visual safety supervisor for SO-101 sorting (profile `{active.profile_id}`).\n"
        "SKU visual cues:\n"
        f"{cues}\n"
        "Inspect the attached TOP (overhead) and WRIST (close-up gripper) camera frames.\n"
        "Return ONLY a compact single-line JSON object with keys:\n"
        f'{{"gripper_loaded":false,"gripped_sku":{sku_enum},"hand_present":false,'
        '"anomaly_class":"none"|"HAND_INTRUSION"|"WRONG_SKU_GRASPED"|"COLLISION_OR_JAM","notes":"简短结论"}\n'
        "Rules:\n"
        "1. NEVER mistake the white/ivory 3D-printed SO-101 robot arm or two-finger gripper jaws for a human hand! "
        "Set `hand_present=true` and `anomaly_class='HAND_INTRUSION'` ONLY if a real human hand/fingers/forearm enters the workspace.\n"
        "2. Set `gripper_loaded=true` ONLY when a snack pouch is visibly gripped closed inside the robot jaws (check WRIST close-up!). "
        "Open jaws hovering over a flat pouch on the mat means `gripper_loaded=false`.\n"
        "3. Compare `gripped_sku` against the `ACTIVE TARGET SKU` in the user message: if `gripper_loaded=true` and `gripped_sku` differs "
        "from the active target, set `anomaly_class='WRONG_SKU_GRASPED'`.\n"
        "4. Otherwise if the robot is performing a normal pick/carry/retract with no human hand, set `anomaly_class='none'`."
    )
