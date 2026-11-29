"""Overhead VLM station inspector for alice-sorting-factory (OpenAI Vision, Gemini Vision, Ollama Native).

Zero Silent Fallback: missing top camera frames, upstream errors, or invalid JSON ALWAYS raise VlmInspectError.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from datetime import datetime, timezone
from typing import Any

import httpx
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from factory_harness import SkuSlotId, StationInventorySnapshot, compile_vlm_station_prompt

from app.infra.secrets import load_key_in_memory, record_working_proxy, resolve_proxy_candidates
from app.infra.settings import AppRuntimeSettings, SettingsStore, VlmBackendKind, effective_ollama_num_gpu
from app.providers.llm.openai_compat import normalize_openai_reasoning_effort
from .camera_hub import CameraHub

VLM_STATION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "guoren": {"type": "integer", "minimum": 0, "maximum": 20},
        "nangua": {"type": "integer", "minimum": 0, "maximum": 20},
        "mahua": {"type": "integer", "minimum": 0, "maximum": 20},
        "bin_left": {"type": "integer", "minimum": 0, "maximum": 20},
        "bin_middle": {"type": "integer", "minimum": 0, "maximum": 20},
        "bin_right": {"type": "integer", "minimum": 0, "maximum": 20},
        "unknown_objects": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "notes": {"type": "string"},
    },
    "required": [
        "guoren",
        "nangua",
        "mahua",
        "bin_left",
        "bin_middle",
        "bin_right",
        "unknown_objects",
        "confidence",
        "notes",
    ],
    "additionalProperties": False,
}


class VlmStationRawOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    guoren: int = Field(ge=0, le=20)
    nangua: int = Field(ge=0, le=20)
    mahua: int = Field(ge=0, le=20)
    bin_left: int = Field(ge=0, le=20)
    bin_middle: int = Field(ge=0, le=20)
    bin_right: int = Field(ge=0, le=20)
    unknown_objects: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    notes: str = ""


class VlmInspectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_b64: str | None = None
    backend_override: VlmBackendKind | None = None
    update_live_inventory: bool = True


class VlmInspectError(RuntimeError):
    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def _downscale_jpeg_b64(raw_jpeg: bytes, max_dim: int) -> str:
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
    return base64.b64encode(buf.getvalue()).decode("ascii")


def parse_vlm_station_json(raw_text: str) -> VlmStationRawOutput:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:]).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise VlmInspectError(f"VLM returned non-JSON output: {exc}") from exc
    try:
        return VlmStationRawOutput.model_validate(data)
    except ValidationError as exc:
        raise VlmInspectError(f"VLM JSON failed schema validation: {exc}") from exc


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
    ) -> None:
        self._settings_store = settings_store
        self._camera_hub = camera_hub
        self._client_factory = client_factory
        self._debug_tracer = debug_tracer

    async def inspect(
        self,
        *,
        image_b64: str | None = None,
        wrist_image_b64: str | None = None,
        backend_override: str | None = None,
        mode: str = "inspect",
        expected_sku: SkuSlotId | None = None,
    ) -> tuple[StationInventorySnapshot, dict[str, Any]]:
        settings = self._settings_store.get()
        t0 = time.monotonic()
        max_dim = max(384, min(int(settings.vlm.max_image_dim), 1280))

        images: list[tuple[str, str]] = []
        if image_b64 is not None:
            raw_b64 = image_b64.split(",", 1)[1] if image_b64.startswith("data:") else image_b64
            try:
                raw_bytes = base64.b64decode(raw_b64, validate=True)
            except Exception as exc:
                raise VlmInspectError(f"Invalid base64 image payload: {exc}", status_code=400) from exc
            images.append(("top", _downscale_jpeg_b64(raw_bytes, max_dim)))
            if wrist_image_b64 is not None:
                w_raw = wrist_image_b64.split(",", 1)[1] if wrist_image_b64.startswith("data:") else wrist_image_b64
                try:
                    w_bytes = base64.b64decode(w_raw, validate=True)
                    images.append(("wrist", _downscale_jpeg_b64(w_bytes, max_dim)))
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
            images.append(("top", _downscale_jpeg_b64(top_bytes, max_dim)))
            if wrist_bytes is not None:
                images.append(("wrist", _downscale_jpeg_b64(wrist_bytes, max_dim)))

        camera_views = [role for role, _ in images]
        has_wrist = "wrist" in camera_views
        system_prompt = compile_vlm_station_prompt(
            mode=mode,
            expected_sku=expected_sku,
            has_wrist_view=has_wrist,
        )
        backend = backend_override or settings.vlm.backend

        try:
            if backend == "openai":
                parsed, meta = await self._call_openai(images, settings, system_prompt)
            elif backend == "deepseek":
                parsed, meta = await self._call_deepseek(images, settings, system_prompt)
            elif backend == "gemini":
                parsed, meta = await self._call_gemini(images, settings, system_prompt)
            elif backend == "ollama":
                parsed, meta = await self._call_ollama(images, settings, system_prompt)
            else:
                raise VlmInspectError(f"Unsupported VLM backend: {backend}", status_code=400)
        except VlmInspectError as exc:
            if self._debug_tracer is not None:
                self._debug_tracer.record(
                    kind="vlm_inspect",
                    title=f"VLM 双摄识物失败 · {backend}",
                    direction=f"Robot Cams ({'+'.join(v.upper() for v in camera_views)}) → {backend} → Error",
                    status="error",
                    summary=str(exc)[:140],
                    latency_ms=round((time.monotonic() - t0) * 1000.0, 1),
                    provider=backend,
                    payload={
                        "error": str(exc),
                        "status_code": exc.status_code,
                        "mode": mode,
                        "camera_views": camera_views,
                        "excluded_views": list(EXCLUDED_HUMAN_ONLY_CAMERA_ROLES),
                    },
                )
            raise

        meta["latency_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
        meta["mode"] = mode
        meta["camera_views"] = camera_views
        meta["excluded_views"] = list(EXCLUDED_HUMAN_ONLY_CAMERA_ROLES)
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
        )
        if self._debug_tracer is not None:
            vlm_reasoning = str(meta.get("reasoning_content") or parsed.notes or "")
            views_label = "+".join(v.upper() for v in camera_views)
            self._debug_tracer.record(
                kind="vlm_inspect",
                title=f"VLM 机器人视角识物 ({views_label}) · {meta.get('model', backend)}",
                direction=f"Robot Cams ({views_label} · 不含 MAIN) → {meta.get('provider', backend)} → StationInventory",
                status="ok",
                summary=f"[{views_label}] 果{inv.guoren} 南{inv.nangua} 麻{inv.mahua} | 仓:{inv.bin_left}/{inv.bin_middle}/{inv.bin_right} | 异物:{len(inv.unknown_objects)}",
                latency_ms=meta["latency_ms"],
                provider=str(meta.get("provider") or backend),
                model=str(meta.get("model") or ""),
                reasoning=vlm_reasoning,
                payload={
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
                    "Count on-mat snack packages, bin packages, and true foreign objects on the green mat—NEVER count the white SO-101 robot arm, gripper, black servos, or off-mat objects as unknown_objects."
                ),
            }
        ]
        for role, b64 in images:
            label = (
                "Image 1 — Robot TOP overhead view (green sorting mat + 3 white bins):"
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
        self, images: list[tuple[str, str]], settings: AppRuntimeSettings, system_prompt: str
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
                    "schema": VLM_STATION_JSON_SCHEMA,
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
                return parse_vlm_station_json(body["choices"][0]["message"]["content"]), {
                    "provider": "openai_vision",
                    "model": settings.vlm.openai_model,
                    "reasoning_effort": vlm_effort,
                    "top_detail": top_detail,
                    "proxy": proxy or "direct",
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

        payload = {
            "model": settings.vlm.deepseek_model,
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
        for proxy in resolve_proxy_candidates(settings.proxy_mode, settings.socks5_proxy_url):
            try:
                async with self._client_factory(proxy=proxy, timeout=settings.vlm.timeout_s) as client:
                    resp = await client.post(
                        "https://api.deepseek.com/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}"},
                        json=payload,
                    )
                if resp.status_code != 200:
                    raise VlmInspectError(f"DeepSeek Vision HTTP {resp.status_code}: {resp.text[:250]}")
                body = resp.json()
                msg_obj = body["choices"][0]["message"]
                return parse_vlm_station_json(msg_obj["content"]), {
                    "provider": "deepseek_vision",
                    "model": settings.vlm.deepseek_model,
                    "proxy": proxy or "direct",
                    "reasoning_content": str(msg_obj.get("reasoning_content") or ""),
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
        for proxy in resolve_proxy_candidates(settings.proxy_mode, settings.socks5_proxy_url):
            try:
                async with self._client_factory(proxy=proxy, timeout=settings.vlm.timeout_s) as client:
                    resp = await client.post(
                        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}"},
                        json=payload,
                    )
                if resp.status_code != 200:
                    raise VlmInspectError(f"Gemini Vision HTTP {resp.status_code}: {resp.text[:250]}")
                body = resp.json()
                return parse_vlm_station_json(body["choices"][0]["message"]["content"]), {
                    "provider": "gemini_vision",
                    "model": settings.vlm.gemini_model,
                    "proxy": proxy or "direct",
                }
            except VlmInspectError:
                raise
            except Exception as exc:
                last_err = exc
        raise VlmInspectError(f"Gemini Vision unreachable: {last_err}", status_code=503)

    async def _call_ollama(
        self, images: list[tuple[str, str]], settings: AppRuntimeSettings, system_prompt: str
    ) -> tuple[VlmStationRawOutput, dict[str, Any]]:
        eff_num_gpu, clamped = effective_ollama_num_gpu(settings)
        payload = {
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
            "think": not settings.ollama.disable_thinking,
            "format": VLM_STATION_JSON_SCHEMA,
            "keep_alive": settings.ollama.keep_alive,
            "options": {"num_gpu": eff_num_gpu, "num_ctx": settings.ollama.num_ctx, "temperature": 0.0},
        }
        url = f"{settings.ollama.base_url.rstrip('/')}/api/chat"
        try:
            async with self._client_factory(timeout=settings.vlm.timeout_s) as client:
                resp = await client.post(url, json=payload)
        except Exception as exc:
            raise VlmInspectError(f"Ollama VLM unreachable at {url}: {exc}", status_code=503) from exc
        if resp.status_code != 200:
            raise VlmInspectError(f"Ollama VLM HTTP {resp.status_code}: {resp.text[:250]}")
        body = resp.json()
        content = (body.get("message") or {}).get("content", "")
        return parse_vlm_station_json(content), {
            "provider": "ollama_native",
            "model": settings.ollama.vlm_model,
            "num_gpu": eff_num_gpu,
            "num_gpu_clamped": clamped,
        }
