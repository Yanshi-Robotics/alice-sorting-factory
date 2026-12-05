"""Overhead VLM station inspector for alice-sorting-factory (OpenAI Vision, Gemini Vision, DeepSeek Vision, Ollama Native).

Profile-driven dynamic JSON schema & prompt (SSOT: hardware/profiles/*.json) + exact VLM input JPEG archival
to `RunRecorder` (`vlm/frames/insp-XXXX-{top,wrist}.jpg`).
Zero Silent Fallback: missing top camera frames, upstream errors, or invalid JSON ALWAYS raise VlmInspectError.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import logging
import time
import uuid

_LOGGER = logging.getLogger(__name__)
from datetime import datetime, timezone
from typing import Any

import httpx
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from factory_harness import (
    DEFAULT_STATION_PROFILE,
    SkuSlotId,
    StationInventorySnapshot,
    StationProfileSpec,
    build_vlm_station_json_schema,
    compile_vlm_station_prompt,
    compile_vlm_supervision_prompt,
)

from app.infra.secrets import load_key_in_memory, record_working_proxy, resolve_proxy_candidates
from app.infra.settings import (
    AppRuntimeSettings,
    SettingsStore,
    VlmBackendKind,
    effective_ollama_num_ctx,
    effective_ollama_num_gpu,
)
from app.providers.llm.openai_compat import normalize_openai_reasoning_effort
from .camera_hub import CameraHub

VLM_STATION_JSON_SCHEMA: dict[str, Any] = build_vlm_station_json_schema(DEFAULT_STATION_PROFILE)


class VlmStationRawOutput(BaseModel):
    model_config = ConfigDict(extra="allow")

    guoren: int = Field(default=0, ge=0, le=20)
    nangua: int = Field(default=0, ge=0, le=20)
    mahua: int = Field(default=0, ge=0, le=20)
    bin_left: int = Field(default=0, ge=0, le=20)
    bin_middle: int = Field(default=0, ge=0, le=20)
    bin_right: int = Field(default=0, ge=0, le=20)
    unknown_objects: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    notes: str = ""
    raw_counts: dict[str, int] = Field(default_factory=dict)
    raw_bin_counts: dict[str, int] = Field(default_factory=dict)


class VlmInspectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_b64: str | None = None
    backend_override: VlmBackendKind | None = None
    update_live_inventory: bool = True


class VlmInspectError(RuntimeError):
    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def _downscale_jpeg_bytes(raw_jpeg: bytes, max_dim: int) -> bytes:
    try:
        img = Image.open(io.BytesIO(raw_jpeg)).convert("RGB")
    except Exception as exc:
        raise VlmInspectError(f"Invalid overhead image bytes: {exc}", status_code=400) from exc
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _downscale_jpeg_b64(raw_jpeg: bytes, max_dim: int) -> str:
    return base64.b64encode(_downscale_jpeg_bytes(raw_jpeg, max_dim)).decode("ascii")


def _extract_json_object(raw_text: str) -> str:
    """Strip markdown code fences and isolate the outermost JSON object from VLM text output."""
    cleaned = str(raw_text or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:-1] if lines and lines[-1].strip() == "```" else lines[1:]).strip()
    if cleaned.startswith("{") and cleaned.endswith("}"):
        return cleaned
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def parse_vlm_station_json(
    raw_text: str,
    *,
    profile: StationProfileSpec | None = None,
) -> VlmStationRawOutput:
    active = profile or DEFAULT_STATION_PROFILE
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:]).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise VlmInspectError(f"VLM returned non-JSON output: {exc}") from exc
    if not isinstance(data, dict):
        raise VlmInspectError("VLM JSON must be an object")

    # Validate required fields for the active profile strictly
    mat_counts: dict[str, int] = {}
    for sku in active.skus:
        if sku.sku_id not in data:
            raise VlmInspectError(f"VLM JSON missing required SKU field '{sku.sku_id}'")
        val = data[sku.sku_id]
        if isinstance(val, bool) or not isinstance(val, int) or not (0 <= val <= 20):
            raise VlmInspectError(f"VLM JSON invalid count for '{sku.sku_id}': {val!r}")
        mat_counts[sku.sku_id] = val

    bin_counts: dict[str, int] = {}
    for b in active.bins:
        bf = b.schema_field
        if bf not in data:
            raise VlmInspectError(f"VLM JSON missing required bin field '{bf}'")
        val = data[bf]
        if isinstance(val, bool) or not isinstance(val, int) or not (0 <= val <= 20):
            raise VlmInspectError(f"VLM JSON invalid count for '{bf}': {val!r}")
        bin_counts[b.bin_id] = val

    allowed_keys = {
        *(s.sku_id for s in active.skus),
        *(b.schema_field for b in active.bins),
        "unknown_objects",
        "confidence",
        "notes",
    }
    extra_keys = set(data.keys()) - allowed_keys
    if extra_keys:
        _LOGGER.warning("VLM JSON returned unexpected extra fields (stripped): %s", sorted(extra_keys))

    try:
        parsed = VlmStationRawOutput.model_validate(
            {
                "guoren": mat_counts.get("guoren", 0),
                "nangua": mat_counts.get("nangua", 0),
                "mahua": mat_counts.get("mahua", 0),
                "bin_left": bin_counts.get("left", 0),
                "bin_middle": bin_counts.get("middle", 0),
                "bin_right": bin_counts.get("right", 0),
                "unknown_objects": data.get("unknown_objects", []),
                "confidence": data["confidence"],
                "notes": data.get("notes", ""),
                "raw_counts": mat_counts,
                "raw_bin_counts": bin_counts,
            }
        )
    except (KeyError, ValidationError) as exc:
        raise VlmInspectError(f"VLM JSON failed schema validation: {exc}") from exc
    return parsed


# Hard camera scope whitelist for AI vision: ONLY robot onboard cameras (TOP + WRIST).
# Third-person MAIN camera is strictly human-observer-only and NEVER passed to VLM/LLM.
ALLOWED_AI_CAMERA_ROLES: tuple[str, ...] = ("top", "wrist")
EXCLUDED_HUMAN_ONLY_CAMERA_ROLES: tuple[str, ...] = ("main",)


class VlmInventoryService:
    """Dual robot-camera (TOP + WRIST, never MAIN) -> VLM -> StationInventorySnapshot."""

    def __init__(
        self,
        settings_store: SettingsStore,
        camera_hub: CameraHub,
        client_factory: Any = httpx.AsyncClient,
        debug_tracer: Any | None = None,
        run_recorder: Any | None = None,
        station_profile: StationProfileSpec | None = None,
        system2_router: Any | None = None,
        is_vla_loaded: Any | None = None,
    ) -> None:
        self._settings_store = settings_store
        self._camera_hub = camera_hub
        self._client_factory = client_factory
        self._debug_tracer = debug_tracer
        self._run_recorder = run_recorder
        self._profile = station_profile or DEFAULT_STATION_PROFILE
        self._system2_router = system2_router
        self._is_vla_loaded = is_vla_loaded
        self._last_latency_ms: float | None = None
        self._last_model: str = ""
        self._last_provider: str = ""
        self._last_observed_mono: float | None = None
        self._inspection_count: int = 0

    def set_system2_router(self, router: Any | None) -> None:
        self._system2_router = router

    def set_vla_loaded_checker(self, checker: Any | None) -> None:
        self._is_vla_loaded = checker

    def _resolve_routed_vlm_target(
        self,
        settings: AppRuntimeSettings,
        *,
        backend_override: str | None = None,
        model_override: str | None = None,
    ) -> tuple[str, str | None, str | None, dict[str, Any] | None]:
        """Resolve `(backend, model_override, base_url_override, route_info)` honoring System2ProviderRouter failover."""
        if backend_override:
            return backend_override.strip().lower(), model_override, None, None
        configured_backend = str(settings.vlm.backend or "openai").strip().lower()
        if self._system2_router is None:
            return configured_backend, model_override, None, None
        profile = str(getattr(settings.system2, "profile", "local_first_hybrid") or "local_first_hybrid")
        # Engage router failover when using Ollama (VRAM/breaker protection) or explicit remote_lan_vlm / cloud_api_edge
        if configured_backend == "ollama" or profile in ("remote_lan_vlm", "cloud_api_edge"):
            vla_loaded_now = bool(self._is_vla_loaded()) if callable(self._is_vla_loaded) else False
            decision = self._system2_router.resolve_route(
                "fast_supervisor",
                settings,
                require_vision=True,
                vla_already_loaded=vla_loaded_now,
            )
            if decision.degraded or profile == "remote_lan_vlm":
                if decision.degraded:
                    _LOGGER.warning(
                        "[VlmInventoryService] System-2 VLM failover %s -> %s:%s (%s)",
                        configured_backend,
                        decision.provider,
                        decision.model,
                        decision.degradation_reason,
                    )
                return (
                    decision.provider,
                    model_override or decision.model,
                    decision.base_url,
                    decision.to_dict(),
                )
            if configured_backend == "ollama":
                return (
                    "ollama",
                    model_override or settings.ollama.vlm_model,
                    decision.base_url or settings.ollama.base_url,
                    decision.to_dict(),
                )
        return configured_backend, model_override, None, None

    def get_runtime_stats(self) -> dict[str, Any]:
        age_s = (
            round(max(0.0, time.monotonic() - self._last_observed_mono), 2)
            if self._last_observed_mono is not None
            else None
        )
        instant_hz = (
            round(1000.0 / self._last_latency_ms, 3)
            if self._last_latency_ms and self._last_latency_ms > 0
            else 0.0
        )
        return {
            "provider": self._last_provider,
            "model": self._last_model,
            "last_latency_ms": self._last_latency_ms,
            "instant_hz": instant_hz,
            "last_observed_age_s": age_s,
            "inspection_count": self._inspection_count,
        }

    def set_run_recorder(self, recorder: Any | None) -> None:
        self._run_recorder = recorder

    def set_station_profile(self, profile: StationProfileSpec) -> None:
        self._profile = profile

    async def inspect(
        self,
        *,
        image_b64: str | None = None,
        wrist_image_b64: str | None = None,
        backend_override: str | None = None,
        mode: str = "inspect",
        expected_sku: SkuSlotId | None = None,
        session_id: str | None = None,
        turn_id: str | None = None,
        task_id: str | None = None,
        call_id: str | None = None,
    ) -> tuple[StationInventorySnapshot, dict[str, Any]]:
        settings = self._settings_store.get()
        t0 = time.monotonic()
        max_dim = max(384, min(int(settings.vlm.max_image_dim), 1280))
        inspection_id = f"insp-{uuid.uuid4().hex[:8]}"

        images: list[tuple[str, str]] = []
        raw_sent_frames: dict[str, bytes] = {}
        if image_b64 is not None:
            raw_b64 = image_b64.split(",", 1)[1] if image_b64.startswith("data:") else image_b64
            try:
                raw_bytes = base64.b64decode(raw_b64, validate=True)
            except Exception as exc:
                raise VlmInspectError(f"Invalid base64 image payload: {exc}", status_code=400) from exc
            top_sent = _downscale_jpeg_bytes(raw_bytes, max_dim)
            raw_sent_frames["top"] = top_sent
            images.append(("top", base64.b64encode(top_sent).decode("ascii")))
            if wrist_image_b64 is not None:
                w_raw = wrist_image_b64.split(",", 1)[1] if wrist_image_b64.startswith("data:") else wrist_image_b64
                try:
                    w_bytes = base64.b64decode(w_raw, validate=True)
                    wrist_sent = _downscale_jpeg_bytes(w_bytes, max_dim)
                    raw_sent_frames["wrist"] = wrist_sent
                    images.append(("wrist", base64.b64encode(wrist_sent).decode("ascii")))
                except Exception:
                    pass
        else:
            # Capture ONLY the two robot cameras (TOP + WRIST); strictly NEVER capture third-person MAIN.
            top_bytes, wrist_bytes = await asyncio.gather(
                asyncio.to_thread(self._camera_hub.capture_jpeg, "top"),
                asyncio.to_thread(self._camera_hub.capture_jpeg, "wrist"),
            )
            if top_bytes is None:
                raise VlmInspectError(
                    "机器人俯视相机（top）离线或处于纯仿真模式，无法执行真实视觉盘点（绝不伪造库存）。",
                    status_code=503,
                )
            top_sent = _downscale_jpeg_bytes(top_bytes, max_dim)
            raw_sent_frames["top"] = top_sent
            images.append(("top", base64.b64encode(top_sent).decode("ascii")))
            if wrist_bytes is not None:
                wrist_sent = _downscale_jpeg_bytes(wrist_bytes, max_dim)
                raw_sent_frames["wrist"] = wrist_sent
                images.append(("wrist", base64.b64encode(wrist_sent).decode("ascii")))

        camera_views = [role for role, _ in images]
        has_wrist = "wrist" in camera_views
        system_prompt = compile_vlm_station_prompt(
            mode=mode,
            expected_sku=expected_sku,
            has_wrist_view=has_wrist,
            profile=self._profile,
        )
        json_schema = build_vlm_station_json_schema(self._profile)
        prompt_fp = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:16]
        backend, routed_model, routed_base_url, route_info = self._resolve_routed_vlm_target(
            settings, backend_override=backend_override
        )
        eff_settings = settings
        if routed_model or routed_base_url:
            eff_settings = settings.model_copy(deep=True)
            if backend == "ollama":
                if routed_model:
                    eff_settings.ollama.vlm_model = routed_model
                if routed_base_url:
                    eff_settings.ollama.base_url = routed_base_url
            elif backend == "openai" and routed_model:
                eff_settings.vlm.openai_model = routed_model
            elif backend == "deepseek" and routed_model:
                eff_settings.vlm.deepseek_model = routed_model
            elif backend == "gemini" and routed_model:
                eff_settings.vlm.gemini_model = routed_model

        try:
            if backend == "openai":
                parsed, meta = await self._call_openai(images, eff_settings, system_prompt, json_schema)
            elif backend == "deepseek":
                parsed, meta = await self._call_deepseek(images, eff_settings, system_prompt)
            elif backend == "gemini":
                parsed, meta = await self._call_gemini(images, eff_settings, system_prompt)
            elif backend == "ollama":
                parsed, meta = await self._call_ollama(images, eff_settings, system_prompt, json_schema)
            else:
                raise VlmInspectError(f"Unsupported VLM backend: {backend}", status_code=400)
            if route_info is not None:
                meta["route_decision"] = route_info
            if self._system2_router is not None:
                self._system2_router.record_success(
                    backend,
                    str(meta.get("model") or routed_model or ""),
                    round((time.monotonic() - t0) * 1000.0, 1),
                )
        except VlmInspectError as exc:
            if self._system2_router is not None:
                self._system2_router.record_failure(backend, str(routed_model or ""), str(exc))
            err_ms = round((time.monotonic() - t0) * 1000.0, 1)
            if self._run_recorder is not None:
                self._run_recorder.record_vlm_inspection(
                    inspection_id=inspection_id,
                    turn_id=turn_id,
                    task_id=task_id,
                    call_id=call_id,
                    frames=raw_sent_frames,
                    provider=backend,
                    model="",
                    prompt_fingerprint=prompt_fp,
                    camera_views=camera_views,
                    latency_ms=err_ms,
                    ok=False,
                    error=str(exc),
                )
            if self._debug_tracer is not None:
                self._debug_tracer.record(
                    kind="vlm_inspect",
                    title=f"VLM 双摄识物失败 · {backend}",
                    direction=f"Robot Cams ({'+'.join(v.upper() for v in camera_views)}) → {backend} → Error",
                    status="error",
                    summary=str(exc)[:140],
                    latency_ms=err_ms,
                    provider=backend,
                    session_id=session_id,
                    turn_id=turn_id,
                    payload={
                        "inspection_id": inspection_id,
                        "error": str(exc),
                        "status_code": exc.status_code,
                        "mode": mode,
                        "camera_views": camera_views,
                        "excluded_views": list(EXCLUDED_HUMAN_ONLY_CAMERA_ROLES),
                    },
                )
            raise

        meta["inspection_id"] = inspection_id
        meta["latency_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
        meta["mode"] = mode
        meta["camera_views"] = camera_views
        meta["excluded_views"] = list(EXCLUDED_HUMAN_ONLY_CAMERA_ROLES)
        meta["prompt_fingerprint"] = prompt_fp

        self._last_latency_ms = float(meta["latency_ms"])
        self._last_model = str(meta.get("model") or "")
        self._last_provider = str(meta.get("provider") or backend)
        self._last_observed_mono = time.monotonic()
        self._inspection_count += 1

        extra_mat = {k: v for k, v in parsed.raw_counts.items() if k not in ("guoren", "nangua", "mahua")}
        extra_bin = {k: v for k, v in parsed.raw_bin_counts.items() if k not in ("left", "middle", "right")}
        inv = StationInventorySnapshot(
            guoren=parsed.guoren,
            nangua=parsed.nangua,
            mahua=parsed.mahua,
            bin_left=parsed.bin_left,
            bin_middle=parsed.bin_middle,
            bin_right=parsed.bin_right,
            unknown_objects=tuple(x.strip() for x in parsed.unknown_objects if x.strip()),
            source="vlm",
            verification_state="verified",
            confidence=parsed.confidence,
            notes=parsed.notes,
            observed_at_iso=datetime.now(timezone.utc).isoformat(),
            scan_id=inspection_id,
            stale_reason="",
            extra_mat_counts=extra_mat,
            extra_bin_counts=extra_bin,
        )
        if self._run_recorder is not None:
            saved_paths = self._run_recorder.record_vlm_inspection(
                inspection_id=inspection_id,
                turn_id=turn_id,
                task_id=task_id,
                call_id=call_id,
                frames=raw_sent_frames,
                provider=str(meta.get("provider") or backend),
                model=str(meta.get("model") or ""),
                prompt_fingerprint=prompt_fp,
                camera_views=camera_views,
                latency_ms=meta["latency_ms"],
                ok=True,
                inventory=inv.to_dict(),
                raw_response=str(meta.get("raw_response_text") or ""),
                meta=meta,
            )
            if saved_paths:
                meta["saved_frames"] = saved_paths
                cur_rid = getattr(self._run_recorder, "current_run_id", None)
                if cur_rid:
                    meta["run_id"] = cur_rid
                    meta["frame_urls"] = {
                        view: f"/api/runs/{cur_rid}/files/{rel}"
                        for view, rel in saved_paths.items()
                    }
        if self._debug_tracer is not None:
            vlm_reasoning = str(meta.get("reasoning_content") or parsed.notes or "")
            views_label = "+".join(v.upper() for v in camera_views)
            mat_summary = " ".join(f"{sku.sku_id}:{inv.count_on_mat(sku.sku_id)}" for sku in self._profile.skus)
            bin_summary = "/".join(str(inv.count_in_bin(b.bin_id)) for b in self._profile.bins)
            self._debug_tracer.record(
                kind="vlm_inspect",
                title=f"VLM 机器人视角识物 ({views_label}) · {meta.get('model', backend)}",
                direction=f"Robot Cams ({views_label} · 不含 MAIN) → {meta.get('provider', backend)} → StationInventory",
                status="ok",
                summary=f"[{views_label}] {mat_summary} | 仓:{bin_summary} | 异物:{len(inv.unknown_objects)}",
                latency_ms=meta["latency_ms"],
                provider=str(meta.get("provider") or backend),
                model=str(meta.get("model") or ""),
                reasoning=vlm_reasoning,
                session_id=session_id,
                turn_id=turn_id,
                payload={
                    "inspection_id": inspection_id,
                    "run_id": meta.get("run_id"),
                    "frame_urls": meta.get("frame_urls") or {},
                    "camera_views": camera_views,
                    "excluded_views": list(EXCLUDED_HUMAN_ONLY_CAMERA_ROLES),
                    "inventory": inv.to_dict(),
                    "meta": meta,
                    "expected_sku": expected_sku,
                },
            )
        return inv, meta

    @staticmethod
    def _build_multimodal_user_content(
        images: list[tuple[str, str]],
        *,
        detail: str | None = None,
        top_detail: str | None = None,
        wrist_detail: str | None = None,
    ) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "Inspect ONLY the robot camera view(s) below (third-person MAIN camera is intentionally NOT provided). "
                    "Count on-mat target items, bin items, and true foreign objects on the green mat—NEVER count the white SO-101 robot arm, gripper, black servos, or off-mat objects as unknown_objects."
                ),
            }
        ]
        for role, b64 in images:
            label = (
                "Image 1 — Robot TOP overhead view (green sorting mat + sorting bins):"
                if role == "top"
                else "Image 2 — Robot WRIST upright close-up view (mounted on gripper; ignore robot jaws/servos):"
            )
            content.append({"type": "text", "text": label})
            img_obj: dict[str, Any] = {"url": f"data:image/jpeg;base64,{b64}"}
            role_detail = (top_detail if role == "top" else wrist_detail) or detail
            if role_detail:
                img_obj["detail"] = role_detail
            content.append({"type": "image_url", "image_url": img_obj})
        return content

    async def _call_openai(
        self,
        images: list[tuple[str, str]],
        settings: AppRuntimeSettings,
        system_prompt: str,
        json_schema: dict[str, Any],
    ) -> tuple[VlmStationRawOutput, dict[str, Any]]:
        try:
            api_key = load_key_in_memory("openai")
        except Exception as exc:
            raise VlmInspectError(str(exc), status_code=503) from exc

        is_reasoning = settings.vlm.openai_model.strip().lower().startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))
        top_detail = str(getattr(settings.vlm, "detail", "high") or "high")
        payload: dict[str, Any] = {
            "model": settings.vlm.openai_model,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "sorting_station_observation",
                    "strict": True,
                    "schema": json_schema,
                },
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": self._build_multimodal_user_content(
                        images,
                        top_detail=top_detail,
                        wrist_detail="auto",
                    ),
                },
            ],
        }
        desired_effort = str(getattr(settings.vlm, "reasoning_effort", "") or settings.openai_reasoning_effort or "low")
        vlm_effort = normalize_openai_reasoning_effort(settings.vlm.openai_model, desired_effort) if is_reasoning else "default"
        if is_reasoning:
            payload["reasoning_effort"] = vlm_effort
        else:
            payload["temperature"] = 0.0
        last_err: Exception | None = None
        for proxy in resolve_proxy_candidates(settings.proxy_mode, settings.socks5_proxy_url, provider="openai"):
            try:
                async with self._client_factory(proxy=proxy, timeout=settings.vlm.timeout_s) as client:
                    resp = await client.post(
                        "https://api.openai.com/v1/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}"},
                        json=payload,
                    )
                record_working_proxy("openai", proxy)
                if resp.status_code != 200:
                    raise VlmInspectError(f"OpenAI Vision HTTP {resp.status_code}: {resp.text[:250]}")
                body = resp.json()
                raw_txt = str(body["choices"][0]["message"]["content"] or "")
                return parse_vlm_station_json(raw_txt, profile=self._profile), {
                    "provider": "openai_vision",
                    "model": settings.vlm.openai_model,
                    "reasoning_effort": vlm_effort,
                    "top_detail": top_detail,
                    "proxy": proxy or "direct",
                    "raw_response_text": raw_txt,
                }
            except VlmInspectError:
                raise
            except Exception as exc:
                last_err = exc
        raise VlmInspectError(f"OpenAI Vision unreachable: {last_err}", status_code=503)

    async def _call_deepseek(
        self, images: list[tuple[str, str]], settings: AppRuntimeSettings, system_prompt: str
    ) -> tuple[VlmStationRawOutput, dict[str, Any]]:
        try:
            api_key = load_key_in_memory("deepseek")
        except Exception as exc:
            raise VlmInspectError(str(exc), status_code=503) from exc

        ds_model = str(settings.vlm.deepseek_model or "deepseek-flash").strip()
        payload: dict[str, Any] = {
            "model": ds_model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": self._build_multimodal_user_content(images),
                },
            ],
        }
        if "flash" in ds_model.lower():
            payload["thinking"] = {"type": "disabled"}
        last_err: Exception | None = None
        for proxy in resolve_proxy_candidates(settings.proxy_mode, settings.socks5_proxy_url, provider="deepseek"):
            try:
                async with self._client_factory(proxy=proxy, timeout=settings.vlm.timeout_s) as client:
                    resp = await client.post(
                        "https://api.deepseek.com/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}"},
                        json=payload,
                    )
                record_working_proxy("deepseek", proxy)
                if resp.status_code != 200:
                    raise VlmInspectError(f"DeepSeek Vision HTTP {resp.status_code}: {resp.text[:250]}")
                body = resp.json()
                msg_obj = body["choices"][0]["message"]
                raw_txt = str(msg_obj["content"] or "")
                return parse_vlm_station_json(raw_txt, profile=self._profile), {
                    "provider": "deepseek_vision",
                    "model": ds_model,
                    "proxy": proxy or "direct",
                    "reasoning_content": str(msg_obj.get("reasoning_content") or ""),
                    "raw_response_text": raw_txt,
                }
            except VlmInspectError:
                raise
            except Exception as exc:
                last_err = exc
        raise VlmInspectError(f"DeepSeek Vision unreachable: {last_err}", status_code=503)

    async def _call_gemini(
        self, images: list[tuple[str, str]], settings: AppRuntimeSettings, system_prompt: str
    ) -> tuple[VlmStationRawOutput, dict[str, Any]]:
        try:
            api_key = load_key_in_memory("gemini")
        except Exception as exc:
            raise VlmInspectError(str(exc), status_code=503) from exc

        payload = {
            "model": settings.vlm.gemini_model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": self._build_multimodal_user_content(images),
                },
            ],
        }
        last_err: Exception | None = None
        for proxy in resolve_proxy_candidates(settings.proxy_mode, settings.socks5_proxy_url, provider="gemini"):
            try:
                async with self._client_factory(proxy=proxy, timeout=settings.vlm.timeout_s) as client:
                    resp = await client.post(
                        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}"},
                        json=payload,
                    )
                record_working_proxy("gemini", proxy)
                if resp.status_code != 200:
                    raise VlmInspectError(f"Gemini Vision HTTP {resp.status_code}: {resp.text[:250]}")
                body = resp.json()
                raw_txt = str(body["choices"][0]["message"]["content"] or "")
                return parse_vlm_station_json(raw_txt, profile=self._profile), {
                    "provider": "gemini_vision",
                    "model": settings.vlm.gemini_model,
                    "proxy": proxy or "direct",
                    "raw_response_text": raw_txt,
                }
            except VlmInspectError:
                raise
            except Exception as exc:
                last_err = exc
        raise VlmInspectError(f"Gemini Vision unreachable: {last_err}", status_code=503)

    async def _call_ollama(
        self,
        images: list[tuple[str, str]],
        settings: AppRuntimeSettings,
        system_prompt: str,
        json_schema: dict[str, Any],
    ) -> tuple[VlmStationRawOutput, dict[str, Any]]:
        eff_num_gpu, clamped = effective_ollama_num_gpu(settings)
        eff_num_ctx, _, _ = effective_ollama_num_ctx(settings, model=settings.ollama.vlm_model)
        ol_options: dict[str, Any] = {
            "num_ctx": eff_num_ctx,
            "num_predict": 384,
            "repeat_penalty": 1.05,
            "temperature": 0.0,
        }
        if eff_num_gpu >= 0:
            ol_options["num_gpu"] = eff_num_gpu
        payload: dict[str, Any] = {
            "model": settings.ollama.vlm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": "Inspect ONLY the attached robot camera view(s) (TOP + optional WRIST) and return strict JSON.",
                    "images": [b64 for _, b64 in images],
                },
            ],
            "stream": False,
            "format": "json",
            "keep_alive": settings.ollama.keep_alive,
            "options": ol_options,
        }
        if "instruct" not in settings.ollama.vlm_model.lower():
            payload["think"] = not settings.ollama.disable_thinking
        url = f"{settings.ollama.base_url.rstrip('/')}/api/chat"
        try:
            try:
                cm = self._client_factory(timeout=settings.vlm.timeout_s, trust_env=False)
            except TypeError:
                cm = self._client_factory(timeout=settings.vlm.timeout_s)
            async with cm as client:
                resp = await client.post(url, json=payload)
        except Exception as exc:
            raise VlmInspectError(
                f"Ollama VLM unreachable at {url}: {type(exc).__name__}: {exc}", status_code=503
            ) from exc
        if resp.status_code != 200:
            raise VlmInspectError(f"Ollama VLM HTTP {resp.status_code}: {resp.text[:250]}")
        body = resp.json()
        content = str((body.get("message") or {}).get("content", ""))
        return parse_vlm_station_json(content, profile=self._profile), {
            "provider": "ollama_native",
            "model": settings.ollama.vlm_model,
            "num_gpu": eff_num_gpu,
            "num_gpu_clamped": clamped,
            "raw_response_text": content,
        }

    async def supervise_in_motion(
        self,
        *,
        requested_sku: str,
        settings: AppRuntimeSettings,
        backend_override: str | None = None,
        model_override: str | None = None,
        max_image_dim: int = 448,
        turn_id: str | None = None,
        task_id: str | None = None,
        call_id: str | None = None,
    ) -> dict[str, Any]:
        """Run one KV-cache-friendly 0.5-1.0 Hz in-motion visual safety supervision tick (TOP + WRIST)."""
        t0 = time.monotonic()
        top_bytes, wrist_bytes = await asyncio.gather(
            asyncio.to_thread(self._camera_hub.capture_jpeg, "top"),
            asyncio.to_thread(self._camera_hub.capture_jpeg, "wrist"),
        )
        if top_bytes is None:
            return {"ok": False, "error": "top_camera_offline"}
        top_sent = _downscale_jpeg_bytes(top_bytes, max_image_dim)
        raw_sent_frames: dict[str, bytes] = {"top": top_sent}
        images: list[tuple[str, str]] = [("top", base64.b64encode(top_sent).decode("ascii"))]
        if wrist_bytes is not None:
            wrist_sent = _downscale_jpeg_bytes(wrist_bytes, max_image_dim)
            raw_sent_frames["wrist"] = wrist_sent
            images.append(("wrist", base64.b64encode(wrist_sent).decode("ascii")))

        sys_prompt = compile_vlm_supervision_prompt(profile=self._profile)
        prompt_fp = hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest()[:16]
        user_text = f"ACTIVE TARGET SKU: `{requested_sku}`. Inspect TOP + WRIST and return strict compact JSON."
        backend, routed_model, routed_base_url, route_info = self._resolve_routed_vlm_target(
            settings, backend_override=backend_override, model_override=model_override
        )
        model = (
            routed_model
            or (
                settings.ollama.vlm_model
                if backend == "ollama"
                else settings.vlm.openai_model
                if backend == "openai"
                else settings.vlm.deepseek_model
                if backend == "deepseek"
                else settings.vlm.gemini_model
            )
        )
        raw_txt = ""
        try:
            if backend == "ollama":
                eff_num_gpu, _ = effective_ollama_num_gpu(settings)
                eff_num_ctx, _, _ = effective_ollama_num_ctx(
                    settings,
                    model=model,
                    is_remote_lan=bool(routed_base_url and routed_base_url != settings.ollama.base_url),
                )
                ol_opts: dict[str, Any] = {
                    "num_ctx": eff_num_ctx,
                    "num_predict": 160,
                    "repeat_penalty": 1.05,
                    "temperature": 0.0,
                }
                if eff_num_gpu >= 0:
                    ol_opts["num_gpu"] = eff_num_gpu
                payload: dict[str, Any] = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_text, "images": [b64 for _, b64 in images]},
                    ],
                    "stream": False,
                    "format": "json",
                    "keep_alive": settings.ollama.keep_alive,
                    "options": ol_opts,
                }
                if "instruct" not in model.lower():
                    payload["think"] = not settings.ollama.disable_thinking
                ol_base = (routed_base_url or settings.ollama.base_url).rstrip("/")
                url = f"{ol_base}/api/chat"
                sup_timeout = min(30.0, max(15.0, float(settings.vlm.timeout_s)))
                try:
                    cm = self._client_factory(timeout=sup_timeout, trust_env=False)
                except TypeError:
                    cm = self._client_factory(timeout=sup_timeout)
                async with cm as client:
                    resp = await client.post(url, json=payload)
                if resp.status_code != 200:
                    err_s = f"ollama_http_{resp.status_code}: {resp.text[:180]}"
                    if self._system2_router is not None:
                        self._system2_router.record_failure(backend, model, err_s)
                    return {"ok": False, "error": err_s, "latency_ms": round((time.monotonic() - t0) * 1000.0, 1)}
                raw_txt = str(((resp.json().get("message") or {}).get("content")) or "")
            else:
                api_key = load_key_in_memory(backend)
                url = (
                    "https://api.deepseek.com/chat/completions"
                    if backend == "deepseek"
                    else "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
                    if backend == "gemini"
                    else "https://api.openai.com/v1/chat/completions"
                )
                u_parts: list[dict[str, Any]] = [{"type": "text", "text": user_text}] + [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"}}
                    for _, b64 in images
                ]
                payload = {
                    "model": model,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": u_parts}],
                }
                if backend == "openai" and model.lower().startswith(("gpt-5", "gpt-6", "o1", "o3", "o4")):
                    eff = normalize_openai_reasoning_effort(model, "none" if model.lower().startswith("gpt-5") else "low")
                    payload["reasoning_effort"] = eff
                    if eff == "none":
                        payload["temperature"] = 0.0
                else:
                    payload["temperature"] = 0.0
                if backend == "deepseek" and "flash" in model.lower():
                    payload["thinking"] = {"type": "disabled"}
                last_http_err = ""
                for proxy in resolve_proxy_candidates(settings.proxy_mode, settings.socks5_proxy_url, provider=backend):
                    try:
                        async with self._client_factory(proxy=proxy, timeout=min(25.0, float(settings.vlm.timeout_s))) as client:
                            resp = await client.post(url, headers={"Authorization": f"Bearer {api_key}"}, json=payload)
                        record_working_proxy(backend, proxy)
                        if resp.status_code == 200:
                            raw_txt = str(((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                            last_http_err = ""
                        else:
                            last_http_err = f"{backend}_http_{resp.status_code}: {resp.text[:180]}"
                        break
                    except Exception as exc:
                        last_http_err = f"{type(exc).__name__}: {exc}"
                        continue
                if last_http_err or not raw_txt:
                    err_s = last_http_err or f"{backend}_empty_response"
                    if self._system2_router is not None:
                        self._system2_router.record_failure(backend, model, err_s)
                    return {"ok": False, "error": err_s, "latency_ms": round((time.monotonic() - t0) * 1000.0, 1)}
            parsed = json.loads(_extract_json_object(raw_txt))
        except Exception as exc:
            err_s = f"{type(exc).__name__}: {exc}"
            if self._system2_router is not None:
                self._system2_router.record_failure(backend, model, err_s)
            return {"ok": False, "error": err_s, "latency_ms": round((time.monotonic() - t0) * 1000.0, 1)}

        ms = round((time.monotonic() - t0) * 1000.0, 1)
        if self._system2_router is not None:
            self._system2_router.record_success(backend, model, ms)
        hand = bool(parsed.get("hand_present", False))
        raw_anom = str(parsed.get("anomaly_class") or "none").strip()
        anom = "none" if (not raw_anom or raw_anom.lower() == "none") else raw_anom.upper()
        if hand and anom == "none":
            anom = "HAND_INTRUSION"

        frame_urls: dict[str, str] = {}
        tick_insp_id = f"supv-{uuid.uuid4().hex[:8]}"
        if self._run_recorder is not None:
            try:
                saved_paths = self._run_recorder.record_vlm_inspection(
                    inspection_id=tick_insp_id,
                    turn_id=turn_id,
                    task_id=task_id,
                    call_id=call_id,
                    frames=raw_sent_frames,
                    provider=backend,
                    model=model,
                    prompt_fingerprint=prompt_fp,
                    camera_views=[role for role, _ in images],
                    latency_ms=ms,
                    ok=True,
                    raw_response=raw_txt,
                    meta={
                        "mode": "supervise_in_motion",
                        "requested_sku": requested_sku,
                        "anomaly_class": anom,
                        "gripper_loaded": bool(parsed.get("gripper_loaded", False)),
                        "gripped_sku": str(parsed.get("gripped_sku") or "none"),
                        "hand_present": hand,
                        "notes": str(parsed.get("notes") or ""),
                    },
                )
                cur_rid = getattr(self._run_recorder, "current_run_id", None)
                if saved_paths and cur_rid:
                    frame_urls = {view: f"/api/runs/{cur_rid}/files/{rel}" for view, rel in saved_paths.items()}
            except Exception:
                pass

        return {
            "ok": True,
            "inspection_id": tick_insp_id,
            "provider": backend,
            "model": model,
            "latency_ms": ms,
            "gripper_loaded": bool(parsed.get("gripper_loaded", False)),
            "gripped_sku": str(parsed.get("gripped_sku") or "none"),
            "hand_present": hand,
            "anomaly_class": anom,
            "notes": str(parsed.get("notes") or ""),
            "frame_urls": frame_urls,
            "route_decision": route_info,
        }
