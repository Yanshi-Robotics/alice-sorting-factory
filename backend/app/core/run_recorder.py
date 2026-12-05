"""Per-run correlated Flight Recorder (`RunRecorder`) for alice-sorting-factory.

Design guarantees:
- Strict directory separation under gitignored `temp/runs/<YYYY-MM-DD>/run-<YYYYMMDD>-<HHMMSS>-<6hex>/`:
  - ALWAYS-ON COMPLETE LOGS (never disabled, never pruned by video rolling cap):
    `manifest.json`, `timeline.jsonl`, `report.md`, `react/turns.jsonl`, `vlm/inspections.jsonl`,
    `vlm/frames/insp-XXXX-{top,wrist}.jpg`, `robot/{rollouts,retracts,joints_telemetry}.jsonl`,
    `voice/{transcripts.jsonl,audio_tracks.jsonl,user_mic.*,alice_out.*}`, `video/subtitles.srt`.
  - SETTINGS-TOGGLEABLE VIDEO RECORDING (`recording.video_enabled`, `recording.render_composite`,
    `recording.video_fps`) + VIDEO-ONLY ROLLING RETENTION (`recording.video_max_runs`,
    `recording.video_max_total_gb`):
    `video/{top,wrist,main,composite_sync}.mp4`, `video/frame_index.jsonl`.
- Zero V4L2 EBUSY: reads frames only through `CameraHub.capture_jpeg()` (shared `/dev/shm` & shared stream).
- Zero GPU VRAM overhead: encodes MP4 via CPU `ffmpeg libx264 -preset ultrafast` (fallback `cv2.VideoWriter`).
- Zero secret/private-path leaks: all logged payloads pass through `sanitize_for_debug_trace`.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.debug_tracer import sanitize_for_debug_trace
from app.infra.settings import REPO_ROOT, SettingsStore

DEFAULT_RUNS_DIR = REPO_ROOT / "temp" / "runs"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _format_srt_ts(ms: int) -> str:
    clamped = max(0, int(ms))
    hours = clamped // 3_600_000
    rem = clamped % 3_600_000
    mins = rem // 60_000
    rem %= 60_000
    secs = rem // 1000
    millis = rem % 1000
    return f"{hours:02d}:{mins:02d}:{secs:02d},{millis:03d}"


class _CameraPipeWriter:
    """Writes MJPEG frames into a single MP4 via CPU ffmpeg libx264 (0 MB VRAM), fallback cv2.VideoWriter."""

    def __init__(self, output_path: Path, fps: int = 10) -> None:
        self.output_path = output_path
        self.fps = max(2, min(30, int(fps)))
        self.frame_count = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._cv_writer: Any | None = None
        self._mode: str = "uninitialized"
        self._ffmpeg_bin = shutil.which("ffmpeg")

    def write_jpeg(self, jpeg_bytes: bytes) -> bool:
        if not jpeg_bytes:
            return False
        if self._mode == "uninitialized":
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            if self._ffmpeg_bin:
                try:
                    self._proc = subprocess.Popen(
                        [
                            self._ffmpeg_bin,
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-y",
                            "-f",
                            "mjpeg",
                            "-framerate",
                            str(self.fps),
                            "-i",
                            "pipe:0",
                            "-c:v",
                            "libx264",
                            "-preset",
                            "ultrafast",
                            "-crf",
                            "24",
                            "-pix_fmt",
                            "yuv420p",
                            "-movflags",
                            "+faststart",
                            str(self.output_path),
                        ],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    self._mode = "ffmpeg"
                except Exception:
                    self._proc = None
            if self._mode == "uninitialized":
                self._mode = "cv2"

        if self._mode == "ffmpeg" and self._proc is not None and self._proc.stdin is not None:
            try:
                self._proc.stdin.write(jpeg_bytes)
                self._proc.stdin.flush()
                self.frame_count += 1
                return True
            except Exception:
                return False

        # Fallback: OpenCV VideoWriter
        try:
            import cv2
            import numpy as np

            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                return False
            if self._cv_writer is None:
                h, w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                self._cv_writer = cv2.VideoWriter(str(self.output_path), fourcc, float(self.fps), (w, h))
            self._cv_writer.write(frame)
            self.frame_count += 1
            return True
        except Exception:
            return False

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
                self._proc.wait(timeout=4.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if self._cv_writer is not None:
            try:
                self._cv_writer.release()
            except Exception:
                pass
            self._cv_writer = None


@dataclass
class _ActiveRun:
    run_id: str
    run_dir: Path
    trigger: str
    started_at_iso: str
    t0_monotonic: float
    video_enabled: bool
    render_composite: bool
    video_fps: int
    seq: int = 0
    counters: dict[str, int] = field(
        default_factory=lambda: {
            "timeline_events": 0,
            "react_turns": 0,
            "vlm_inspections": 0,
            "rollouts": 0,
            "retracts": 0,
            "voice_events": 0,
            "audio_tracks": 0,
            "hallucination_guards": 0,
            "video_frames": 0,
        }
    )
    video_active: bool = False
    video_stop_event: threading.Event = field(default_factory=threading.Event)
    video_thread: threading.Thread | None = None
    camera_writers: dict[str, _CameraPipeWriter] = field(default_factory=dict)
    manifest_extra: dict[str, Any] = field(default_factory=dict)


class RunRecorder:
    """Thread-safe per-run flight recorder with always-on complete logs and manual-toggle rolling video."""

    def __init__(
        self,
        settings_store: SettingsStore,
        *,
        camera_hub: Any | None = None,
        runs_root: Path | None = None,
        event_bus: Any | None = None,
    ) -> None:
        self._settings_store = settings_store
        self._camera_hub = camera_hub
        self._runs_root = runs_root or DEFAULT_RUNS_DIR
        self._event_bus = event_bus
        self._lock = threading.RLock()
        self._active: _ActiveRun | None = None
        self._recent_run_dirs: dict[str, tuple[Path, float]] = {}
        self._bg_threads: list[threading.Thread] = []
        self._runs_root.mkdir(parents=True, exist_ok=True)

    @property
    def runs_root(self) -> Path:
        return self._runs_root

    @property
    def current_run_id(self) -> str | None:
        with self._lock:
            return self._active.run_id if self._active is not None else None

    @property
    def is_video_recording(self) -> bool:
        with self._lock:
            return bool(self._active is not None and self._active.video_active)

    def _rel_ms(self, run: _ActiveRun) -> int:
        return max(0, int(round((time.monotonic() - run.t0_monotonic) * 1000.0)))

    def _append_jsonl(self, path: Path, record: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        clean = sanitize_for_debug_trace(record)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(clean, ensure_ascii=False, default=str) + "\n")

    def _write_manifest(self, run: _ActiveRun, *, status: str = "active", ended_at_iso: str | None = None) -> dict[str, Any]:
        settings = self._settings_store.get()
        from app.core.station_agent_bridge import resolve_vlm_orchestrator_for_settings

        vlm_prov, vlm_model, vlm_eff = resolve_vlm_orchestrator_for_settings(settings)
        video_files = sorted(
            f"video/{p.name}"
            for p in (run.run_dir / "video").glob("*.mp4")
            if p.is_file() and p.stat().st_size > 0
        ) if (run.run_dir / "video").is_dir() else []
        vlm_frames = sorted(
            f"vlm/frames/{p.name}"
            for p in (run.run_dir / "vlm" / "frames").glob("*.jpg")
            if p.is_file()
        ) if (run.run_dir / "vlm" / "frames").is_dir() else []
        audio_files = sorted(
            f"voice/{p.name}"
            for p in (run.run_dir / "voice").iterdir()
            if p.is_file() and p.suffix.lower() in (".wav", ".webm", ".ogg", ".mp3", ".m4a")
        ) if (run.run_dir / "voice").is_dir() else []

        manifest: dict[str, Any] = {
            "schema_version": "1.0.0",
            "run_id": run.run_id,
            "trigger": run.trigger,
            "status": status,
            "started_at_iso": run.started_at_iso,
            "ended_at_iso": ended_at_iso,
            "duration_s": round(max(0.0, time.monotonic() - run.t0_monotonic), 2),
            "orchestrator_vlm": {
                "provider": vlm_prov,
                "model": vlm_model,
                "reasoning_effort": vlm_eff,
            },
            "voice_tier": settings.voice_tier,
            "realtime_model": settings.realtime_model if settings.voice_tier == "cloud_realtime" else settings.gemini_live_model,
            "policy_id": settings.robot.policy_id,
            "policy_family": settings.robot.policy_family,
            "recording": {
                "logs_always_complete": True,
                "video_enabled": run.video_enabled,
                "video_active": run.video_active,
                "render_composite": run.render_composite,
                "video_fps": run.video_fps,
            },
            "counters": dict(run.counters),
            "files": {
                "timeline": "timeline.jsonl",
                "react_turns": "react/turns.jsonl",
                "vlm_inspections": "vlm/inspections.jsonl",
                "vlm_frames": vlm_frames,
                "robot_rollouts": "robot/rollouts.jsonl",
                "robot_retracts": "robot/retracts.jsonl",
                "robot_joints": "robot/joints_telemetry.jsonl",
                "voice_transcripts": "voice/transcripts.jsonl",
                "audio_files": audio_files,
                "video_files": video_files,
                "subtitles": "video/subtitles.srt" if (run.run_dir / "video" / "subtitles.srt").is_file() else None,
                "report": "report.md" if (run.run_dir / "report.md").is_file() else None,
            },
            **run.manifest_extra,
        }
        clean_manifest = sanitize_for_debug_trace(manifest)
        tmp_path = run.run_dir / ".manifest.json.tmp"
        tmp_path.write_text(json.dumps(clean_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_path, run.run_dir / "manifest.json")
        return clean_manifest

    def start_run(
        self,
        *,
        trigger: str = "hardware_connect",
        start_video: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._active is not None:
                # If already running a lazy debug session and hardware just connected, cleanly roll over
                if self._active.trigger == "debug_session" and trigger == "hardware_connect":
                    self.stop_run(reason="promoted_to_hardware_run", wait_composite=False)
                else:
                    return self.get_current_status()

            settings = self._settings_store.get()
            rec_cfg = settings.recording
            now = datetime.now()
            day_str = now.strftime("%Y-%m-%d")
            ms_str = f"{now.microsecond // 1000:03d}"
            run_id = f"run-{now.strftime('%Y%m%d-%H%M%S')}-{ms_str}-{uuid.uuid4().hex[:6]}"
            run_dir = self._runs_root / day_str / run_id
            for sub in ("react", "vlm/frames", "robot", "voice", "video", "world"):
                (run_dir / sub).mkdir(parents=True, exist_ok=True)

            want_video = bool(rec_cfg.video_enabled) if start_video is None else bool(start_video)
            run = _ActiveRun(
                run_id=run_id,
                run_dir=run_dir,
                trigger=trigger,
                started_at_iso=_utc_now_iso(),
                t0_monotonic=time.monotonic(),
                video_enabled=want_video,
                render_composite=bool(rec_cfg.render_composite),
                video_fps=int(rec_cfg.video_fps),
            )
            self._active = run
            self._recent_run_dirs[run.run_id] = (run.run_dir, run.t0_monotonic)
            self._append_timeline_unlocked(
                run,
                category="run",
                event_type="run_started",
                summary=f"Run started ({trigger}, video={'ON' if want_video else 'OFF'})",
                payload={
                    "trigger": trigger,
                    "video_enabled": want_video,
                    "video_fps": run.video_fps,
                    "render_composite": run.render_composite,
                },
            )
            if want_video and self._camera_hub is not None and trigger != "debug_session":
                self._start_video_capture_unlocked(run)
            self._write_manifest(run, status="active")
            self.enforce_video_retention()
            return self.get_current_status()

    def ensure_active_run(self, trigger: str = "debug_session") -> _ActiveRun:
        with self._lock:
            if self._active is None:
                self.start_run(trigger=trigger, start_video=False)
            assert self._active is not None
            return self._active

    def set_video_recording(self, enabled: bool) -> dict[str, Any]:
        """Manually turn video recording ON/OFF for the currently active run (logs always remain ON)."""
        with self._lock:
            run = self._active
            if run is None:
                return {
                    "ok": True,
                    "active_run": False,
                    "video_active": False,
                    "message": "当前没有进行中的 Run；设置已生效，下次连接时按此录像开关执行。",
                }
            run.video_enabled = bool(enabled)
            if enabled:
                if not run.video_active and self._camera_hub is not None:
                    self._start_video_capture_unlocked(run)
                self._append_timeline_unlocked(
                    run,
                    category="video",
                    event_type="video_recording_enabled",
                    summary="Operator manually enabled camera video recording",
                    payload={"video_fps": run.video_fps},
                )
            else:
                if run.video_active:
                    self._stop_video_capture_unlocked(run)
                self._append_timeline_unlocked(
                    run,
                    category="video",
                    event_type="video_recording_disabled",
                    summary="Operator manually stopped camera video recording (structured logs remain ON)",
                    payload={},
                )
            self._write_manifest(run, status="active")
            return self.get_current_status()

    def _start_video_capture_unlocked(self, run: _ActiveRun) -> None:
        if run.video_active or self._camera_hub is None:
            return
        run.video_stop_event.clear()
        run.video_active = True
        fps = max(2, min(30, run.video_fps))
        interval = 1.0 / float(fps)
        roles = ("top", "wrist", "main")
        for role in roles:
            if role not in run.camera_writers:
                run.camera_writers[role] = _CameraPipeWriter(run.run_dir / "video" / f"{role}.mp4", fps=fps)

        def _capture_loop() -> None:
            idx_path = run.run_dir / "video" / "frame_index.jsonl"
            while not run.video_stop_event.is_set():
                loop_t0 = time.monotonic()
                for role in roles:
                    if run.video_stop_event.is_set():
                        break
                    try:
                        jpg = self._camera_hub.capture_jpeg(role)
                    except Exception:
                        jpg = None
                    if not jpg:
                        continue
                    writer = run.camera_writers.get(role)
                    if writer is not None and writer.write_jpeg(jpg):
                        t_rel = self._rel_ms(run)
                        with self._lock:
                            run.counters["video_frames"] += 1
                        self._append_jsonl(
                            idx_path,
                            {"camera": role, "frame_idx": writer.frame_count, "t_rel_ms": t_rel},
                        )
                sleep_s = interval - (time.monotonic() - loop_t0)
                if sleep_s > 0.005:
                    run.video_stop_event.wait(sleep_s)

        t = threading.Thread(target=_capture_loop, name=f"run-video-{run.run_id}", daemon=True)
        run.video_thread = t
        t.start()

    def _stop_video_capture_unlocked(self, run: _ActiveRun) -> None:
        run.video_stop_event.set()
        vt = run.video_thread
        run.video_thread = None
        run.video_active = False
        # Release lock while joining capture thread to avoid deadlock
        if vt is not None and vt.is_alive():
            self._lock.release()
            try:
                vt.join(timeout=2.5)
            finally:
                self._lock.acquire()
        for writer in list(run.camera_writers.values()):
            writer.close()
        run.camera_writers.clear()

    def stop_run(self, *, reason: str = "operator_disconnect", wait_composite: bool = False) -> dict[str, Any] | None:
        with self._lock:
            run = self._active
            if run is None:
                return None
            self._stop_video_capture_unlocked(run)
            self._append_timeline_unlocked(
                run,
                category="run",
                event_type="run_stopped",
                summary=f"Run stopped ({reason})",
                payload={"reason": reason},
            )
            self._active = None
            ended_iso = _utc_now_iso()
            self._generate_subtitles_srt(run)
            self._generate_report_md(run, ended_iso)
            manifest = self._write_manifest(run, status="completed", ended_at_iso=ended_iso)

        # Render composite review video asynchronously (0 MB GPU VRAM) if enabled and camera MP4s exist
        if run.video_enabled and run.render_composite:
            if wait_composite:
                self._render_composite_video(run)
                with self._lock:
                    manifest = self._write_manifest(run, status="completed", ended_at_iso=ended_iso)
                self.enforce_video_retention()
            else:
                def _bg_finalize() -> None:
                    try:
                        self._render_composite_video(run)
                        with self._lock:
                            self._write_manifest(run, status="completed", ended_at_iso=ended_iso)
                        self.enforce_video_retention()
                    except Exception:
                        pass

                bg = threading.Thread(target=_bg_finalize, name=f"run-composite-{run.run_id}", daemon=True)
                self._bg_threads.append(bg)
                bg.start()
        else:
            self.enforce_video_retention()

        return manifest

    def _append_timeline_unlocked(
        self,
        run: _ActiveRun,
        *,
        category: str,
        event_type: str,
        summary: str = "",
        turn_id: str | None = None,
        task_id: str | None = None,
        call_id: str | None = None,
        inspection_id: str | None = None,
        pick_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        run.seq += 1
        run.counters["timeline_events"] += 1
        entry = {
            "run_id": run.run_id,
            "seq": run.seq,
            "timestamp_iso": _utc_now_iso(),
            "t_rel_ms": self._rel_ms(run),
            "category": category,
            "event_type": event_type,
            "turn_id": turn_id,
            "task_id": task_id,
            "call_id": call_id,
            "inspection_id": inspection_id,
            "pick_id": pick_id,
            "summary": summary[:280],
            "payload": payload or {},
        }
        self._append_jsonl(run.run_dir / "timeline.jsonl", entry)
        return entry

    def record_event(
        self,
        *,
        category: str,
        event_type: str,
        summary: str = "",
        turn_id: str | None = None,
        task_id: str | None = None,
        call_id: str | None = None,
        inspection_id: str | None = None,
        pick_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            run = self.ensure_active_run()
            if event_type == "hallucination_guard":
                run.counters["hallucination_guards"] += 1
            entry = self._append_timeline_unlocked(
                run,
                category=category,
                event_type=event_type,
                summary=summary,
                turn_id=turn_id,
                task_id=task_id,
                call_id=call_id,
                inspection_id=inspection_id,
                pick_id=pick_id,
                payload=payload,
            )
            self._write_manifest(run, status="active")
            return entry

    def record_react_turn(
        self,
        *,
        session_id: str,
        turn_id: str,
        task_id: str | None = None,
        source: str,
        user_text: str,
        reply_text: str,
        reasoning: str,
        action: str,
        react_rounds: int,
        prompt_fingerprint: str,
        harness_steps: list[dict[str, Any]],
        tool_events: list[dict[str, Any]],
        llm_meta: dict[str, Any],
        run_id: str | None = None,
    ) -> None:
        with self._lock:
            pinned_only = False
            if self._active is not None and (run_id is None or self._active.run_id == run_id):
                run = self._active
                self._recent_run_dirs[run.run_id] = (run.run_dir, run.t0_monotonic)
            elif run_id and run_id in self._recent_run_dirs:
                p_dir, p_t0 = self._recent_run_dirs[run_id]
                if p_dir.is_dir():
                    pinned_only = True
                    t_rel = int(max(0.0, (time.monotonic() - p_t0) * 1000.0))
                    record = {
                        "run_id": run_id,
                        "timestamp_iso": _utc_now_iso(),
                        "t_rel_ms": t_rel,
                        "session_id": session_id,
                        "turn_id": turn_id,
                        "task_id": task_id,
                        "source": source,
                        "prompt_fingerprint": prompt_fingerprint,
                        "user_text": user_text,
                        "reply_text": reply_text,
                        "reasoning": reasoning,
                        "action": action,
                        "react_rounds": react_rounds,
                        "harness_steps": harness_steps,
                        "tool_events": tool_events,
                        "llm_meta": llm_meta,
                    }
                    self._append_jsonl(p_dir / "react" / "turns.jsonl", record)
                    return
                run = self.ensure_active_run()
            else:
                run = self.ensure_active_run()
                self._recent_run_dirs[run.run_id] = (run.run_dir, run.t0_monotonic)
            if len(self._recent_run_dirs) > 12:
                oldest = next(iter(self._recent_run_dirs))
                if self._active is None or oldest != self._active.run_id:
                    self._recent_run_dirs.pop(oldest, None)
            _ = pinned_only
            run.counters["react_turns"] += 1
            t_rel = self._rel_ms(run)
            record = {
                "run_id": run.run_id,
                "timestamp_iso": _utc_now_iso(),
                "t_rel_ms": t_rel,
                "session_id": session_id,
                "turn_id": turn_id,
                "task_id": task_id,
                "source": source,
                "prompt_fingerprint": prompt_fingerprint,
                "user_text": user_text,
                "reply_text": reply_text,
                "reasoning": reasoning,
                "action": action,
                "react_rounds": react_rounds,
                "harness_steps": harness_steps,
                "tool_events": tool_events,
                "llm_meta": llm_meta,
            }
            self._append_jsonl(run.run_dir / "react" / "turns.jsonl", record)
            self._append_timeline_unlocked(
                run,
                category="react",
                event_type="vlm_react_turn",
                turn_id=turn_id,
                task_id=task_id,
                summary=f"VLM ReAct ({react_rounds}R, {llm_meta.get('model', '')}): {reply_text[:120]}",
                payload={
                    "user_text": user_text,
                    "reply_text": reply_text,
                    "action": action,
                    "react_rounds": react_rounds,
                    "model": llm_meta.get("model"),
                    "latency_ms": llm_meta.get("total_latency_ms"),
                },
            )
            self._write_manifest(run, status="active")

    def record_vlm_inspection(
        self,
        *,
        inspection_id: str,
        turn_id: str | None = None,
        task_id: str | None = None,
        call_id: str | None = None,
        frames: dict[str, bytes] | None = None,
        provider: str,
        model: str,
        prompt_fingerprint: str,
        camera_views: list[str],
        latency_ms: float,
        ok: bool,
        inventory: dict[str, Any] | None = None,
        raw_response: str = "",
        error: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, str]:
        with self._lock:
            run = self.ensure_active_run()
            run.counters["vlm_inspections"] += 1
            t_rel = self._rel_ms(run)
            saved_frames: dict[str, str] = {}
            frames_dir = run.run_dir / "vlm" / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            for role, raw_bytes in (frames or {}).items():
                if not raw_bytes:
                    continue
                fname = f"{inspection_id}-{role}.jpg"
                (frames_dir / fname).write_bytes(raw_bytes)
                saved_frames[role] = f"vlm/frames/{fname}"

            rec = {
                "run_id": run.run_id,
                "timestamp_iso": _utc_now_iso(),
                "t_rel_ms": t_rel,
                "inspection_id": inspection_id,
                "turn_id": turn_id,
                "task_id": task_id,
                "call_id": call_id,
                "provider": provider,
                "model": model,
                "prompt_fingerprint": prompt_fingerprint,
                "camera_views": camera_views,
                "latency_ms": latency_ms,
                "ok": ok,
                "frames": saved_frames,
                "inventory": inventory,
                "raw_response": raw_response,
                "error": error,
                "meta": meta or {},
            }
            self._append_jsonl(run.run_dir / "vlm" / "inspections.jsonl", rec)
            mat_txt = ""
            if isinstance(inventory, dict):
                mat_counts = inventory.get("on_mat_counts") or {}
                if isinstance(mat_counts, dict) and mat_counts:
                    mat_txt = " ".join(f"{k}={v}" for k, v in mat_counts.items())
            self._append_timeline_unlocked(
                run,
                category="vlm",
                event_type="vlm_inspect" if ok else "vlm_inspect_error",
                turn_id=turn_id,
                task_id=task_id,
                call_id=call_id,
                inspection_id=inspection_id,
                summary=f"VLM ({model or provider}) [{mat_txt or ('OK' if ok else error or 'error')}]",
                payload={
                    "frames": saved_frames,
                    "inventory": inventory,
                    "latency_ms": latency_ms,
                    "error": error,
                },
            )
            self._write_manifest(run, status="active")
            return saved_frames

    def record_robot_rollout(self, entry: dict[str, Any]) -> None:
        with self._lock:
            run = self.ensure_active_run()
            run.counters["rollouts"] += 1
            rec = {
                "run_id": run.run_id,
                "timestamp_iso": _utc_now_iso(),
                "t_rel_ms": self._rel_ms(run),
                **entry,
            }
            self._append_jsonl(run.run_dir / "robot" / "rollouts.jsonl", rec)
            self._append_timeline_unlocked(
                run,
                category="robot",
                event_type="vla_rollout",
                pick_id=str(entry.get("pick_id") or "") or None,
                summary=f"VLA {entry.get('sku_id')} -> {entry.get('status')} [{entry.get('stop_reason')}] ({entry.get('duration_s')}s)",
                payload=entry,
            )
            self._write_manifest(run, status="active")

    def record_robot_retract(self, entry: dict[str, Any]) -> None:
        with self._lock:
            run = self.ensure_active_run()
            run.counters["retracts"] += 1
            rec = {
                "run_id": run.run_id,
                "timestamp_iso": _utc_now_iso(),
                "t_rel_ms": self._rel_ms(run),
                **entry,
            }
            self._append_jsonl(run.run_dir / "robot" / "retracts.jsonl", rec)
            self._append_timeline_unlocked(
                run,
                category="robot",
                event_type="arm_retract",
                summary=f"Return-to-Rest -> ok={entry.get('ok')} err={entry.get('max_rest_error_deg')}°",
                payload=entry,
            )
            self._write_manifest(run, status="active")

    def record_robot_telemetry(self, *, worker_state: str, joints_deg: dict[str, float], max_rest_delta_deg: float, in_rest: bool) -> None:
        with self._lock:
            run = self._active
            if run is None:
                return
            rec = {
                "run_id": run.run_id,
                "t_rel_ms": self._rel_ms(run),
                "worker_state": worker_state,
                "in_rest": in_rest,
                "max_rest_delta_deg": round(float(max_rest_delta_deg), 2),
                "joints_deg": {k: round(float(v), 2) for k, v in joints_deg.items()},
            }
            self._append_jsonl(run.run_dir / "robot" / "joints_telemetry.jsonl", rec)

    def record_world_event(self, event: dict[str, Any]) -> None:
        with self._lock:
            run = self._active
            if run is None:
                return
            wdir = run.run_dir / "world"
            wdir.mkdir(parents=True, exist_ok=True)
            rec = {
                "run_id": run.run_id,
                "t_rel_ms": self._rel_ms(run),
                **event,
            }
            self._append_jsonl(wdir / "events.jsonl", rec)
            if event.get("severity") in ("warning", "critical") or event.get("event_type") in (
                "HUMAN_INTRUSION_DETECTED",
                "COLLISION_OR_JAM_DETECTED",
                "MAT_CHANGED_SETTLED",
                "VLM_VERIFIED_DELTA",
            ):
                self._append_timeline_unlocked(
                    run,
                    category="world",
                    event_type=str(event.get("event_type") or "world_event"),
                    summary=str(event.get("detail") or "")[:160],
                    payload=event,
                )

    def record_voice_event(
        self,
        *,
        event_type: str,
        provider: str,
        role: str,
        text: str = "",
        turn_id: str | None = None,
        task_id: str | None = None,
        call_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            run = self.ensure_active_run()
            run.counters["voice_events"] += 1
            rec = {
                "run_id": run.run_id,
                "timestamp_iso": _utc_now_iso(),
                "t_rel_ms": self._rel_ms(run),
                "event_type": event_type,
                "provider": provider,
                "role": role,
                "text": text,
                "turn_id": turn_id,
                "task_id": task_id,
                "call_id": call_id,
                "payload": payload or {},
            }
            self._append_jsonl(run.run_dir / "voice" / "transcripts.jsonl", rec)
            self._append_timeline_unlocked(
                run,
                category="voice",
                event_type=event_type,
                turn_id=turn_id,
                task_id=task_id,
                call_id=call_id,
                summary=f"[{role}/{provider}] {text[:140]}" if text else f"[{role}/{provider}] {event_type}",
                payload={"provider": provider, "role": role, "text": text, **(payload or {})},
            )
            self._write_manifest(run, status="active")
            return rec

    def save_audio_track(
        self,
        *,
        run_id: str | None,
        track: str,
        audio_bytes: bytes,
        mime_type: str = "audio/webm",
        start_rel_ms: int | None = None,
    ) -> dict[str, Any]:
        clean_track = "user_mic" if "user" in track or "mic" in track else "alice_out"
        ext = "wav" if "wav" in mime_type else ("ogg" if "ogg" in mime_type else "webm")
        with self._lock:
            run_dir = self._resolve_run_dir(run_id) if run_id else None
            if run_dir is None:
                active = self.ensure_active_run()
                run_dir = active.run_dir
                target_run_id = active.run_id
                eff_rel_ms = start_rel_ms if start_rel_ms is not None else self._rel_ms(active)
            else:
                target_run_id = run_dir.name
                eff_rel_ms = start_rel_ms if start_rel_ms is not None else 0

            voice_dir = run_dir / "voice"
            voice_dir.mkdir(parents=True, exist_ok=True)
            idx = len(list(voice_dir.glob(f"{clean_track}*.{ext}"))) + 1
            fname = f"{clean_track}.{ext}" if idx == 1 else f"{clean_track}_{idx:02d}.{ext}"
            out_path = voice_dir / fname
            out_path.write_bytes(audio_bytes)
            meta = {
                "run_id": target_run_id,
                "timestamp_iso": _utc_now_iso(),
                "track": clean_track,
                "filename": f"voice/{fname}",
                "mime_type": mime_type,
                "bytes": len(audio_bytes),
                "start_rel_ms": eff_rel_ms,
            }
            self._append_jsonl(voice_dir / "audio_tracks.jsonl", meta)
            if self._active is not None and self._active.run_id == target_run_id:
                self._active.counters["audio_tracks"] += 1
                self._append_timeline_unlocked(
                    self._active,
                    category="voice",
                    event_type="audio_track_saved",
                    summary=f"Saved audio track {clean_track} ({len(audio_bytes)} bytes)",
                    payload=meta,
                )
                self._write_manifest(self._active, status="active")
            return {"ok": True, **meta}

    def _generate_subtitles_srt(self, run: _ActiveRun) -> None:
        tl_path = run.run_dir / "timeline.jsonl"
        if not tl_path.is_file():
            return
        lines_out: list[str] = []
        cue_idx = 0
        for raw_line in tl_path.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            try:
                ev = json.loads(raw_line)
            except Exception:
                continue
            cat = str(ev.get("category") or "")
            etype = str(ev.get("event_type") or "")
            summary = str(ev.get("summary") or "").strip()
            if not summary or etype in ("run_started", "run_stopped"):
                continue
            if cat not in ("voice", "react", "vlm", "robot", "guard", "tool"):
                continue
            t_ms = int(ev.get("t_rel_ms") or 0)
            cue_idx += 1
            lines_out.append(
                f"{cue_idx}\n{_format_srt_ts(t_ms)} --> {_format_srt_ts(t_ms + 3200)}\n[{cat.upper()}] {summary}\n"
            )
        srt_path = run.run_dir / "video" / "subtitles.srt"
        srt_path.parent.mkdir(parents=True, exist_ok=True)
        srt_path.write_text("\n".join(lines_out), encoding="utf-8")

    def _generate_report_md(self, run: _ActiveRun, ended_iso: str) -> None:
        tl_path = run.run_dir / "timeline.jsonl"
        rows: list[str] = []
        if tl_path.is_file():
            for raw_line in tl_path.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                try:
                    ev = json.loads(raw_line)
                except Exception:
                    continue
                t_s = f"{(int(ev.get('t_rel_ms') or 0) / 1000.0):.2f}s"
                summary = str(ev.get("summary") or "").replace("|", "\\|").replace("\n", " ")
                ids = " ".join(
                    f"{k}={ev[k]}"
                    for k in ("turn_id", "task_id", "call_id", "inspection_id", "pick_id")
                    if ev.get(k)
                )
                rows.append(
                    f"| `{ev.get('seq')}` | `{t_s}` | `{ev.get('category')}/{ev.get('event_type')}` | `{ids or '-'}` | {summary} |"
                )
        md = [
            f"# Run Report — `{run.run_id}`",
            "",
            f"- **Trigger**: `{run.trigger}`",
            f"- **Started**: `{run.started_at_iso}` · **Ended**: `{ended_iso}`",
            f"- **Counters**: {json.dumps(run.counters, ensure_ascii=False)}",
            "",
            "## Unified Timeline",
            "",
            "| Seq | `t_rel` | Category / Event | Correlated IDs | Summary |",
            "|---:|---:|---|---|---|",
            *rows,
            "",
        ]
        (run.run_dir / "report.md").write_text("\n".join(md), encoding="utf-8")

    def _render_composite_video(self, run: _ActiveRun) -> Path | None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            return None
        vdir = run.run_dir / "video"
        top_p = vdir / "top.mp4"
        wrist_p = vdir / "wrist.mp4"
        main_p = vdir / "main.mp4"
        available = [p for p in (main_p, top_p, wrist_p) if p.is_file() and p.stat().st_size > 256]
        if not available:
            return None
        out_p = vdir / "composite_sync.mp4"
        try:
            if main_p.is_file() and top_p.is_file() and wrist_p.is_file() and all(
                p.stat().st_size > 256 for p in (main_p, top_p, wrist_p)
            ):
                # Left stack: TOP (480x360) over WRIST (480x360); Right: MAIN (960x720) -> 1440x720
                cmd = [
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(top_p),
                    "-i", str(wrist_p),
                    "-i", str(main_p),
                    "-filter_complex",
                    "[0:v]scale=480:360:force_original_aspect_ratio=decrease,pad=480:360:(ow-iw)/2:(oh-ih)/2[vtop];"
                    "[1:v]scale=480:360:force_original_aspect_ratio=decrease,pad=480:360:(ow-iw)/2:(oh-ih)/2[vwrist];"
                    "[vtop][vwrist]vstack=inputs=2[vleft];"
                    "[2:v]scale=960:720:force_original_aspect_ratio=decrease,pad=960:720:(ow-iw)/2:(oh-ih)/2[vmain];"
                    "[vleft][vmain]hstack=inputs=2[vout]",
                    "-map", "[vout]",
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(out_p),
                ]
            elif len(available) == 2:
                cmd = [
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(available[0]),
                    "-i", str(available[1]),
                    "-filter_complex",
                    "[0:v]scale=640:480:force_original_aspect_ratio=decrease,pad=640:480:(ow-iw)/2:(oh-ih)/2[v0];"
                    "[1:v]scale=640:480:force_original_aspect_ratio=decrease,pad=640:480:(ow-iw)/2:(oh-ih)/2[v1];"
                    "[v0][v1]hstack=inputs=2[vout]",
                    "-map", "[vout]",
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(out_p),
                ]
            else:
                shutil.copyfile(available[0], out_p)
                return out_p

            r = subprocess.run(cmd, capture_output=True, timeout=60, check=False)
            if r.returncode == 0 and out_p.is_file() and out_p.stat().st_size > 256:
                return out_p
        except Exception:
            pass
        return None

    def _iter_run_dirs(self) -> list[Path]:
        if not self._runs_root.is_dir():
            return []
        found: list[tuple[str, str, Path]] = []
        for day_dir in sorted(self._runs_root.iterdir()):
            if not day_dir.is_dir():
                continue
            for rdir in day_dir.iterdir():
                mpath = rdir / "manifest.json"
                if rdir.is_dir() and mpath.is_file():
                    started_key = ""
                    try:
                        mdata = json.loads(mpath.read_text(encoding="utf-8"))
                        started_key = str(mdata.get("started_at_iso") or "")
                    except Exception:
                        started_key = ""
                    found.append((started_key, rdir.name, rdir))
        found.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in found]

    def _resolve_run_dir(self, run_id: str | None) -> Path | None:
        if not run_id:
            return None
        safe_id = Path(run_id).name
        if safe_id != run_id or ".." in run_id:
            return None
        for rdir in self._iter_run_dirs():
            if rdir.name == safe_id:
                return rdir
        return None

    def enforce_video_retention(self) -> dict[str, Any]:
        """Rolling retention cap for VIDEO MP4s ONLY — NEVER deletes structured JSONL logs, VLM frames, or reports."""
        settings = self._settings_store.get()
        max_runs = int(settings.recording.video_max_runs)
        max_bytes = int(float(settings.recording.video_max_total_gb) * (1024**3))
        active_id = self.current_run_id

        video_entries: list[tuple[Path, list[Path], int]] = []
        for rdir in self._iter_run_dirs():
            if rdir.name == active_id:
                continue
            vdir = rdir / "video"
            if not vdir.is_dir():
                continue
            mp4s = sorted(p for p in vdir.glob("*.mp4") if p.is_file())
            if not mp4s:
                continue
            size_b = sum(p.stat().st_size for p in mp4s)
            video_entries.append((rdir, mp4s, size_b))

        total_bytes = sum(item[2] for item in video_entries)
        pruned_runs: list[str] = []
        pruned_bytes = 0
        while video_entries and (len(video_entries) > max_runs or total_bytes > max_bytes):
            oldest_dir, mp4s, size_b = video_entries.pop(0)
            for p in mp4s:
                try:
                    p.unlink()
                except OSError:
                    pass
            total_bytes -= size_b
            pruned_bytes += size_b
            pruned_runs.append(oldest_dir.name)
            mpath = oldest_dir / "manifest.json"
            if mpath.is_file():
                try:
                    mdata = json.loads(mpath.read_text(encoding="utf-8"))
                    mdata["video_pruned_at"] = _utc_now_iso()
                    mdata["video_pruned_reason"] = "rolling_cap"
                    if isinstance(mdata.get("files"), dict):
                        mdata["files"]["video_files"] = []
                    mpath.write_text(json.dumps(mdata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                except Exception:
                    pass

        return {
            "pruned_runs": pruned_runs,
            "pruned_bytes": pruned_bytes,
            "remaining_video_runs": len(video_entries),
            "remaining_video_bytes": total_bytes,
        }

    def get_storage_summary(self) -> dict[str, Any]:
        settings = self._settings_store.get()
        total_runs = 0
        runs_with_video = 0
        video_bytes = 0
        logs_bytes = 0
        for rdir in self._iter_run_dirs():
            total_runs += 1
            has_vid = False
            for f in rdir.rglob("*"):
                if not f.is_file():
                    continue
                sz = f.stat().st_size
                if f.parent.name == "video" and f.suffix.lower() == ".mp4":
                    video_bytes += sz
                    has_vid = True
                else:
                    logs_bytes += sz
            if has_vid:
                runs_with_video += 1
        return {
            "total_runs": total_runs,
            "runs_with_video": runs_with_video,
            "video_total_bytes": video_bytes,
            "video_total_mb": round(video_bytes / (1024 * 1024), 2),
            "video_total_gb": round(video_bytes / (1024**3), 3),
            "logs_total_bytes": logs_bytes,
            "logs_total_mb": round(logs_bytes / (1024 * 1024), 2),
            "video_max_runs": int(settings.recording.video_max_runs),
            "video_max_total_gb": float(settings.recording.video_max_total_gb),
            "video_enabled_setting": bool(settings.recording.video_enabled),
            "render_composite_setting": bool(settings.recording.render_composite),
            "video_fps_setting": int(settings.recording.video_fps),
        }

    def get_current_status(self) -> dict[str, Any]:
        with self._lock:
            run = self._active
            if run is None:
                return {
                    "ok": True,
                    "active": False,
                    "run_id": None,
                    "video_active": False,
                    "storage": self.get_storage_summary(),
                }
            return {
                "ok": True,
                "active": True,
                "run_id": run.run_id,
                "trigger": run.trigger,
                "started_at_iso": run.started_at_iso,
                "duration_s": round(max(0.0, time.monotonic() - run.t0_monotonic), 2),
                "video_enabled": run.video_enabled,
                "video_active": run.video_active,
                "counters": dict(run.counters),
                "storage": self.get_storage_summary(),
            }

    def list_runs(self, limit: int = 50) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for rdir in reversed(self._iter_run_dirs()):
            mpath = rdir / "manifest.json"
            try:
                m = json.loads(mpath.read_text(encoding="utf-8"))
                items.append(m)
            except Exception:
                continue
            if len(items) >= max(1, min(200, int(limit))):
                break
        return {
            "ok": True,
            "current_run_id": self.current_run_id,
            "video_active": self.is_video_recording,
            "storage": self.get_storage_summary(),
            "runs": items,
        }

    def get_run_detail(self, run_id: str) -> dict[str, Any] | None:
        rdir = self._resolve_run_dir(run_id)
        if rdir is None:
            return None
        manifest = json.loads((rdir / "manifest.json").read_text(encoding="utf-8"))

        def _read_jsonl(rel: str, limit: int = 500) -> list[dict[str, Any]]:
            p = rdir / rel
            if not p.is_file():
                return []
            out: list[dict[str, Any]] = []
            for ln in p.read_text(encoding="utf-8").splitlines()[-limit:]:
                if not ln.strip():
                    continue
                try:
                    out.append(json.loads(ln))
                except Exception:
                    continue
            return out

        return {
            "ok": True,
            "manifest": manifest,
            "timeline": _read_jsonl("timeline.jsonl", limit=1000),
            "react_turns": _read_jsonl("react/turns.jsonl", limit=200),
            "vlm_inspections": _read_jsonl("vlm/inspections.jsonl", limit=200),
            "robot_rollouts": _read_jsonl("robot/rollouts.jsonl", limit=200),
            "voice_transcripts": _read_jsonl("voice/transcripts.jsonl", limit=500),
            "audio_tracks": _read_jsonl("voice/audio_tracks.jsonl", limit=50),
        }

    def resolve_run_file(self, run_id: str, rel_path: str) -> Path | None:
        rdir = self._resolve_run_dir(run_id)
        if rdir is None:
            return None
        candidate = (rdir / rel_path).resolve()
        try:
            candidate.relative_to(rdir.resolve())
        except ValueError:
            return None
        return candidate if candidate.is_file() else None

    def get_archive_counts(self) -> dict[str, Any]:
        """Fast counter snapshot for the UI Context & Memory panel (0 disk scan when run is active)."""
        with self._lock:
            run = self._active
            if run is not None:
                c = dict(run.counters)
                return {
                    "run_id": run.run_id,
                    "active": True,
                    "turns": int(c.get("react_turns", 0)),
                    "rollouts": int(c.get("robot_rollouts", 0)),
                    "inspections": int(c.get("vlm_inspections", 0)),
                    "events": int(c.get("timeline_events", 0)),
                }
        run_dirs = self._iter_run_dirs()
        if not run_dirs:
            return {"run_id": None, "active": False, "turns": 0, "rollouts": 0, "inspections": 0, "events": 0}
        latest_dir = run_dirs[-1]
        try:
            manifest = json.loads((latest_dir / "manifest.json").read_text(encoding="utf-8"))
            c = manifest.get("counters") or {}
            return {
                "run_id": manifest.get("run_id") or latest_dir.name,
                "active": False,
                "turns": int(c.get("react_turns", 0)),
                "rollouts": int(c.get("robot_rollouts", 0)),
                "inspections": int(c.get("vlm_inspections", 0)),
                "events": int(c.get("timeline_events", 0)),
            }
        except Exception:
            return {"run_id": latest_dir.name, "active": False, "turns": 0, "rollouts": 0, "inspections": 0, "events": 0}

    def query_recent_logs(
        self,
        *,
        scope: str = "recent_turns",
        limit: int = 5,
        keyword: str = "",
        max_chars: int = 1800,
    ) -> dict[str, Any]:
        """Bounded, <5 ms on-demand log reader for the `query_run_logs` System-2 tool."""
        eff_limit = max(1, min(10, int(limit or 5)))
        kw = (keyword or "").strip().lower()
        rel_map = {
            "recent_turns": "react/turns.jsonl",
            "rollouts": "robot/rollouts.jsonl",
            "inspections": "vlm/inspections.jsonl",
            "events": "timeline.jsonl",
        }
        eff_scope = scope if scope in rel_map else "recent_turns"
        rel_path = rel_map[eff_scope]

        with self._lock:
            active_dir = self._active.run_dir if self._active is not None else None
            active_run_id = self._active.run_id if self._active is not None else None

        candidate_dirs: list[Path] = []
        if active_dir is not None and active_dir.is_dir():
            candidate_dirs.append(active_dir)
        for rdir in reversed(self._iter_run_dirs()[-3:]):
            if rdir not in candidate_dirs:
                candidate_dirs.append(rdir)

        entries: list[dict[str, Any]] = []
        scanned_run_ids: list[str] = []
        for rdir in candidate_dirs:
            fpath = rdir / rel_path
            if not fpath.is_file():
                continue
            scanned_run_ids.append(rdir.name)
            try:
                raw_lines = fpath.read_text(encoding="utf-8").splitlines()[-60:]
            except Exception:
                continue
            for ln in reversed(raw_lines):
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                if kw and kw not in json.dumps(rec, ensure_ascii=False).lower():
                    continue
                compact_rec = self._compact_log_entry(eff_scope, rec, run_id=rdir.name)
                entries.append(compact_rec)
                if len(entries) >= eff_limit:
                    break
            if len(entries) >= eff_limit:
                break

        entries.reverse()
        # Enforce strict total JSON size bound so log queries never bloat context
        bounded: list[dict[str, Any]] = []
        used_chars = 0
        for item in reversed(entries):
            item_s = json.dumps(item, ensure_ascii=False)
            if used_chars + len(item_s) > max_chars and bounded:
                break
            bounded.append(item)
            used_chars += len(item_s)
        bounded.reverse()
        return {
            "ok": True,
            "scope": eff_scope,
            "active_run_id": active_run_id,
            "scanned_runs": scanned_run_ids,
            "count": len(bounded),
            "entries": bounded,
        }

    @staticmethod
    def _compact_log_entry(scope: str, rec: dict[str, Any], *, run_id: str) -> dict[str, Any]:
        ts = str(rec.get("timestamp_iso") or "")[:19]
        if scope == "recent_turns":
            tools_used = [
                f"{te.get('name')}({'ok' if (te.get('result') or {}).get('ok', True) else 'fail'})"
                for te in (rec.get("tool_events") or [])[:4]
                if isinstance(te, dict)
            ]
            return {
                "run_id": run_id,
                "ts": ts,
                "user": str(sanitize_for_debug_trace(rec.get("user_text") or ""))[:100],
                "reply": str(sanitize_for_debug_trace(rec.get("reply_text") or ""))[:140],
                "action": rec.get("action") or "none",
                "tools": tools_used,
            }
        if scope == "rollouts":
            return {
                "run_id": run_id,
                "ts": ts,
                "sku_id": rec.get("sku_id"),
                "target_bin": rec.get("target_bin"),
                "ok": rec.get("ok"),
                "stop_reason": rec.get("stop_reason") or rec.get("reason"),
                "duration_s": rec.get("duration_s"),
                "policy_id": rec.get("policy_id"),
            }
        if scope == "inspections":
            inv = rec.get("inventory") if isinstance(rec.get("inventory"), dict) else {}
            return {
                "run_id": run_id,
                "ts": ts,
                "mat": {
                    "guoren": inv.get("guoren", 0),
                    "nangua": inv.get("nangua", 0),
                    "mahua": inv.get("mahua", 0),
                },
                "bins": {
                    "left": inv.get("bin_left", 0),
                    "middle": inv.get("bin_middle", 0),
                    "right": inv.get("bin_right", 0),
                },
                "unknown": list(inv.get("unknown_objects") or []),
                "notes": str(sanitize_for_debug_trace(inv.get("notes") or ""))[:100],
            }
        return {
            "run_id": run_id,
            "ts": ts,
            "category": rec.get("category"),
            "event_type": rec.get("event_type"),
            "summary": str(sanitize_for_debug_trace(rec.get("summary") or ""))[:140],
        }
