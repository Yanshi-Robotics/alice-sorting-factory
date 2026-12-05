# Known Issues & Open Bug Tracker

English · [简体中文](docs/i18n/zh/KNOWN_ISSUES.md) · [← Back to README](README.md) · [Changelog](CHANGELOG.md)

This document tracks verified, reproducible limitations and non-blocking bugs observed during physical SO-101 runs of **Alice Sorting Factory**. Items listed here are intentionally documented as-is for the **`v2.0.0`** frozen release and scheduled for upcoming patch/minor updates.

| ID | Status | Affected Area | Target Fix | Summary |
|---|---|---|---|---|
| `KI-20261205-01` | Open | System 2 · Multi-turn Auto-Sort + Local 4B VLM | `v2.0.1` | Local 4B VLM recognizes the 3rd+ item on the mat accurately (`5/5`), but ReAct stops calling tools after ≥2 repeated Auto-Sort turns due to tool-stripped chat history poisoning |
| `KI-20261205-02` | Open | System 1 · SmolVLA V2 Edge Grasp & Rest Watcher | `v2.1.0` | Edge-pinch slip during a `guoren` grasp causes an empty-handed air dip and brief near-Rest shudder (`0.40s + 0.22s < 0.60s` early-stop threshold) before successful closed-loop re-grasp |
| `KI-20261205-03` | Open | System 2 · Local 4B In-Motion Supervision | `v2.0.1` | Close-range `WRIST` pouch occlusion / warm lighting can occasionally cause local 4B `supervise_in_motion` to transiently misclassify a gripped `guoren` pouch, safely triggering `carry_to_mat_and_release` |

---

## `KI-20261205-01` — Local 4B ReAct Stops Calling Tools After ≥2 Repeated Auto-Sort Turns

- **Severity**: Medium (affects unattended multi-item Auto Sorting Mode when using `alice-sys2-qwen3vl-4b-instruct:v1`; does **not** affect vision accuracy or cloud flagship models)
- **Observed Symptom**: During a physical SO-101 Auto Sorting session, the local 4B model cleanly picked items #1 (`mahua`) and #2 (`guoren`). When item #3 (`nangua`) was placed on the green mat, the robot remained idle at Rest and the chat box repeatedly replied with a 1-round text summary claiming the item was already picked or that the mat was empty.
- **First-Hand Root Cause (Verified from Logs & Code)**:
  1. **Visual recognition did NOT fail**: Five consecutive quiet watch-loop VLM calls (`797–842 ms` each on RTX 5070 Ti) returned `guoren=0, nangua=1, mahua=0` with `100%` accuracy (`5/5`).
  2. **Tool-stripped few-shot history poisoning**: In `backend/app/core/conversation_hub.py` (`_history_messages`), multi-turn session history retains only `(user, assistant)` text messages and strips prior `tool_call` / `tool_result` steps. Because Auto Sorting Mode reuses the same `session_id` with the exact same patrol prompt on every cycle, by Turn 3 the 4B model receives two prior `"same patrol prompt -> direct short text reply (no tool calls)"` pairs as an in-context 2-shot anti-pattern.
  3. Because the 4B model was fine-tuned primarily on single-turn S3 tool-calling examples, it collapses into imitating the tool-less text replies from history (Turn 3: 1 round, `549.8 ms`, 0 tool calls; Turns 4–7: snowballed echo replies), ignoring the updated `nangua=1` count in the system prompt. Switching to a larger cloud model in the same session immediately broke out of the echo and completed the pick.
- **Workaround (`v2.0.0`)**: Click **New Chat** in the chat header after 2 consecutive Auto-Sort picks when running a local 4B planner, or switch the ReAct planner to a cloud model while keeping local 4B for visual inspection.
- **Planned Fix (`v2.0.1`)**:
  - Run automated patrol watch turns with an isolated/stateless history window (`stateless_history=True`) so repetitive patrol triggers never accumulate tool-stripped few-shot echoes.
  - Optionally embed compact `[tool_summary]` markers into retained assistant turns for interactive multi-turn chat, and add multi-turn ReAct examples to `v2` LoRA training data.

---

## `KI-20261205-02` — Jerky Empty-Handed Dip & Near-Rest Shudder After Edge-Pinch Slip (`SmolVLA V2`)

- **Severity**: Low (cosmetic/cycle-time anomaly; task still self-recovered and completed safely with `early_stop_rest`)
- **Observed Symptom**: During a physical `guoren -> left bin` rollout (`18.23 s` total vs typical `9.08 s`), the arm exhibited an abrupt "pull back, lunge downward empty-handed, snap almost all the way back to Rest, shudder, then dive back out" sequence before cleanly picking and binning the snack.
- **First-Hand Root Cause (Verified from 3-View Video & Joint Telemetry)**:
  1. **Edge-pinch slip**: The `guoren` pouch sat near the lower-left boundary of the green mat. SmolVLA's first attempt pinched only the thin crimped end-flap; while lifting and panning toward Bin 1, the pouch slipped out and bounced back onto the mat.
  2. **Closed-loop abort & `0.60 s` Rest-dwell boundary**: Seeing an empty wrist view, SmolVLA retracted halfway (`shoulder_lift: -14.6° -> -64.3°`), emitted a brief empty-handed corrective dip (`-64.3° -> +1.4°`), and snapped back into the Rest envelope (`max_rest_delta_deg = 5.3°`, `in_rest = True`). It dwelled inside Rest for `0.40 s`, dipped briefly out to `10.4°`, and re-entered for `0.22 s` — both segments fell just short of `PassiveRestWatcher`'s `0.60 s` continuous dwell threshold for `early_stop_rest`.
  3. **Successful self-recovery**: Because `early_stop_rest` did not prematurely terminate the rollout, SmolVLA closed-loop re-approached the pouch, gripped the center body securely, dropped it cleanly into Bin 1, and parked at Rest.
- **Workaround (`v2.0.0`)**: Place pouches away from the extreme outer edge of the green mat for faster single-pass picks (`~9–11 s`). No safety intervention is required; System-0 hold/E-Stop bounds remain active throughout.
- **Planned Improvement (`v2.1.0`)**: Record additional edge-placement & slip-recovery demonstrations for System-1 V3 fine-tuning, and expose `slip_reattempt_count` telemetry in `RunRecorder`.

---

## `KI-20261205-03` — Transient Local 4B SKU Misclassification Under Close-Range `WRIST` Occlusion

- **Severity**: Low (fail-safe behavior verified on real hardware; never drops items in wrong bins)
- **Observed Symptom**: During one physical `guoren` transport over `ZONE_BIN_1`, warm overhead lighting and tight gripper occlusion of the copper-brown wrapper caused a single in-motion `supervise_in_motion` frame from local 4B to flag a suspected wrong-SKU grasp.
- **Observed Safety Outcome**: System 0 immediately preempted System 1 (`0.04 ms` actor preempt latency) and executed the 6-stage `carry_to_mat_and_release` trajectory (`8.553 s`), lifting clear of Bin 1, carrying the pouch back to the center of the green mat, releasing it cleanly, and returning to Rest (`1.836°` error).
- **Workaround (`v2.0.0`)**: Use `system2.safety_level: "relaxed"` or `"balanced"` during demo runs under warm indoor lighting, or use a cloud VLM for in-motion supervision if lighting shifts significantly from the training capture setup.
- **Planned Fix (`v2.0.1`)**: Require 2-frame consecutive confirmation for `WRONG_SKU_GRASPED` under `balanced` mode (while keeping single-frame fast preemption for `HAND_INTRUSION` and `COLLISION_HARD_LOCK`), and expand occluded-gripper lighting augmentation in `v2` VLM fine-tuning.
