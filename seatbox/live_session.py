"""Full-duplex streaming omni-modal Live WebSocket adapter (Gemini Live & OpenAI Realtime).

Connects Seatbox's sensory plane (adaptive 1-4 FPS privacy-masked Wayland video frames +
16 kHz PCM16 PipeWire audio stream) to bidirectional Live/Realtime WebSocket models and
dispatches concurrent, interruptible motor chunks via `LiveMotorController` with <50 ms
mid-action barge-in, pinned visual episodic memory (`VisualMemoryBank`), and fail-fast
auth/quota handling.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import sqlite3
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlsplit

from .fast_actor import ActorRunResult, FastActor
from .live_runtime import LiveMotorController, _ensure_client_ready
from .safety_guard import ActionSafetyGuard
from .timing import monotonic_ms, monotonic_s
from .visual_memory import VisualMemoryBank, normalize_key as normalize_key

from ._live_session_connection import run_live_connection
from ._live_session_dispatch import execute_live_tool, handle_live_cancellation
from .live_protocols import (
    DEFAULT_GEMINI_LIVE_URL as DEFAULT_GEMINI_LIVE_URL,
    DEFAULT_GEMINI_MODEL as DEFAULT_GEMINI_MODEL,
    DEFAULT_OPENAI_MODEL as DEFAULT_OPENAI_MODEL,
    _AUTONOMOUS_CONTROLLER_KINDS as _AUTONOMOUS_CONTROLLER_KINDS,
    _CONTROLLER_GOAL_TERMS as _CONTROLLER_GOAL_TERMS,
    _FINITE_SOLVER_KINDS as _FINITE_SOLVER_KINDS,
    _GENERAL_REALTIME_TOOL_NAMES as _GENERAL_REALTIME_TOOL_NAMES,
    _REACTIVE_STEP_KINDS as _REACTIVE_STEP_KINDS,
    _SENSITIVE_HEADER_KEYS,
    ConnectSpec,
    GeminiLiveAdapter,
    LiveProtocolAdapter,
    OpenAIRealtimeAdapter,
    _FatalErrorEvent as _FatalErrorEvent,
    _GoAwayEvent as _GoAwayEvent,
    _SetupCompleteEvent as _SetupCompleteEvent,
    _ToolCallCancelEvent as _ToolCallCancelEvent,
    _ToolCallEvent,
    _TransientErrorEvent as _TransientErrorEvent,
    _build_adapter,
    _classify_error_text as _classify_error_text,
    _classify_ws_close,
    _close_ws_bounded,
    _controller_goal_mismatch as _controller_goal_mismatch,
    _extract_http_status,
    _motor_feedback,
    _scrub_obj,
    _translate_realtime_tool_call as _translate_realtime_tool_call,
    _validated_live_steps as _validated_live_steps,
    _ws_connect_params,
    live_tool_declarations,
    scrub_secrets,
)
from .live_classifiers import (
    _GeminiLiveCueClassifier,
    _OpenAICompatCueClassifier,
    _compute_motion_delta,
    _crop_jpeg_to_region,
    _downsample_for_motion,
    _encode_rgb_to_jpeg,
    _is_gemini_api_host,
    _iter_safety_strings,
    _looks_like_schedule_grid as _looks_like_schedule_grid,
    _resize_jpeg_if_needed,
    normalize_openai_chat_url as normalize_openai_chat_url,
)

_log = logging.getLogger(__name__)

_WS_CONNECT_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    TimeoutError,
    RuntimeError,
    ValueError,
    TypeError,
    ImportError,
)
try:
    from websockets.exceptions import WebSocketException as _WebSocketException
except ImportError:
    pass
else:
    _WS_CONNECT_ERRORS = (_WebSocketException, *_WS_CONNECT_ERRORS)

_HTTP_CLOSE_ERRORS: tuple[type[Exception], ...] = ()
try:
    import httpx as _httpx
except ImportError:
    pass
else:
    _HTTP_CLOSE_ERRORS = (_httpx.HTTPError,)

_CLOSE_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    TimeoutError,
    RuntimeError,
    ValueError,
    TypeError,
)
_CLASSIFIER_CLOSE_ERRORS: tuple[type[Exception], ...] = (
    *_WS_CONNECT_ERRORS,
    *_HTTP_CLOSE_ERRORS,
)
_CLIENT_START_ERRORS: tuple[type[Exception], ...] = (
    *_CLOSE_ERRORS,
    AttributeError,
    subprocess.SubprocessError,
)
_SPLASH_OCR_ERRORS: tuple[type[Exception], ...] = (
    *_CLOSE_ERRORS,
    ImportError,
    SyntaxError,
    IndexError,
    subprocess.SubprocessError,
)
_STORE_ERRORS: tuple[type[Exception], ...] = (
    sqlite3.Error,
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
)


try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore[assignment]

__all__ = [
    "ConnectSpec",
    "GeminiLiveAdapter",
    "LIVE_SYSTEM_PROMPT",
    "LiveOmniConfig",
    "LiveOmniSession",
    "LiveProtocolAdapter",
    "LiveSessionResult",
    "OpenAIRealtimeAdapter",
    "live_tool_declarations",
    "resolve_live_system_prompt",
    "scrub_secrets",
]



LIVE_SYSTEM_PROMPT = """You are Seatbox, a real-time Linux desktop automation agent receiving live screen video and live audio.

Tools:
- `act(steps, replace=true)`: execute a multi-step local action chunk asynchronously while video and audio keep streaming. `replace=true` interrupts any running action and releases held inputs in <50 ms. Coordinates use 0..1000 normalized `@xy:X,Y` or unique visible text labels.
  Step kinds:
  - `{"kind": "click", "target": "Label" | "@xy:500,740"}` (prefer unique visible text labels so OCR targets accurately; retry with `@xy:X,Y` if a label is ambiguous or missing) / `click_many` (`targets: [...]`)
  - `{"kind": "fill_many", "fields": [["Label", "value"]]}` / `fill_cells` (`fields: [["B2", "value"], ["@xy:X,Y", "value"]]`) / `select_option` (`target`, `text`)
  - `{"kind": "drag", "target": "@xy:X1,Y1", "drag_to": "@xy:X2,Y2"}` / `drag_many` (`drags: [[src, dst]]`) / `draw_path` (`points: [[x,y], ...]`) / `draw_paths`
  - `{"kind": "hotkey", "keys": "ctrl+s"}` / `{"kind": "type_text", "text": "..."}` / `{"kind": "scroll", "scroll_dy": -3}` / `{"kind": "hold_key", "keys": "space", "hold_ms": 500}`
- High-frequency real-time tools (all run non-blocking at 60 FPS in the background while video/audio stream; each accepts optional `start_target` to click a button right before starting and `timeout_ms`):
  - `track_object`: follow a moving target or identical object through motion (auto-latch when `target` is omitted/`"auto"`), optionally with `follow_cursor=true` and `click_after=true`.
  - `hold_and_track`: press and hold the pointer over a moving region (`target` or `voice_targets` + optional `release_on` phrase).
  - `servo_target`: continuously steer the pointer toward a moving visual target.
  - `watch_trigger`: monitor a normalized `watch_box` `[x1,y1,x2,y2]` and press `keys` or click `target` when it changes or matches `trigger_color`.
  - `audio_trigger`: listen to live audio for a short reference motif/melody and press `keys` on matching repeats (`transpose=true` matches pitch-shifted repeats).
  - `rhythm_lanes`: watch vertical lanes approaching a horizontal key row and tap `keys` (optional `black_keys`) as items reach the target line.
  - `speech_loop`: press `keys` repeatedly at `interval_ms` until hearing a stop command addressed to `addressee`, then press `stop_keys`.
  - `select_by_speech`: listen for spoken references and pick the matching item from a visible grid or sequence.
- `stop_current_action(reason)`: stop the active background action and release all held buttons/keys.
- `memory_set(key, value)` / `memory_delete(key)`: persist or remove key facts across view changes.
- `memory_pin_crop(key, box, note)` / `memory_recall(keys)`: pin a 0..1000 `[x1, y1, x2, y2]` visual crop and recall pinned crops when needed.
- `done(summary)`: call only after visually confirming the requested task is completely finished.

Rules:
- Read the live screen and audio carefully before acting; act immediately on new spoken instructions.
- Prefer the dedicated 60-FPS real-time tools above over slow manual frame-by-frame clicking/key-pressing whenever a task requires continuous tracking, rapid visual/audio timing, or spoken-command loops. Do not interrupt an active real-time tool with manual inputs while it is running.
- Batch consecutive predictable UI actions into one `act(steps=...)` call instead of single-step round trips.
- In spreadsheets and tables, match rows by their existing label column (never position alone) and avoid overwriting headers or label columns.
- Do not spam `wait_settle`; live video and audio stream continuously.
- Verify resulting screen state before calling `done(summary)`.
- Never click unrelated window chrome (close, quit, mute, settings) unless explicitly asked.
"""


def resolve_live_system_prompt(config: LiveOmniConfig, *, goal: str = "") -> str:
    """Select the system prompt for a live session.

    Defaults to the clean, general-purpose `LIVE_SYSTEM_PROMPT`. Benchmark-specific
    controller hints are only loaded when explicitly requested via
    `config.prompt_profile == "realtime-bench"` or `SEATBOX_PROMPT_PROFILE=arena`.
    """
    if config.resolved_profile == "desktop":
        from .prompt_registry import build_desktop_system_prompt

        sys_prompt, _ = build_desktop_system_prompt(goal=goal, profile="desktop")
        return sys_prompt
    env_profile = os.environ.get("SEATBOX_PROMPT_PROFILE", "").strip().lower()
    if config.prompt_profile == "realtime-bench" or env_profile in ("arena", "realtime-bench"):
        from .prompt_profiles_arena import ARENA_SYSTEM_PROMPT

        return ARENA_SYSTEM_PROMPT
    return LIVE_SYSTEM_PROMPT


def _import_websockets() -> Any:
    try:
        import websockets  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "websockets>=14 is required for LiveOmniSession; install the optional extra "
            "`seatbox[live]` (e.g. `pip install 'seatbox[live]'`)."
        ) from exc
    return websockets


@dataclass
class LiveOmniConfig:
    """Configuration for full-duplex Gemini Live or OpenAI Realtime WebSocket sessions."""

    protocol: Literal["gemini_live", "openai_realtime"] = "gemini_live"
    url: str = ""
    model: str = ""
    api_key: str = field(default="", repr=False)
    fps_static: float = 1.0
    fps_active: float = 4.0
    motion_threshold: float = 0.02
    jpeg_quality: int = 70
    max_width: int = 1024
    audio_sample_rate: int = 16000
    max_duration_s: float = 240.0
    setup_timeout_s: float = 15.0
    max_reconnects: int = 2
    reconnect_backoff_s: float = 0.5
    response_modalities: tuple[str, ...] | None = None
    profile: Literal["desktop", "realtime"] | None = None
    prompt_profile: Literal["auto", "desktop", "realtime-bench"] = "auto"
    capabilities: tuple[str, ...] = ("screen", "audio", "input")
    extra_headers: dict[str, str] = field(default_factory=dict, repr=False)

    @property
    def is_arena_profile(self) -> bool:
        if self.resolved_profile == "desktop":
            return False
        env_profile = os.environ.get("SEATBOX_PROMPT_PROFILE", "").strip().lower()
        return self.prompt_profile == "realtime-bench" or env_profile in ("arena", "realtime-bench")

    @property
    def resolved_profile(self) -> Literal["desktop", "realtime"]:
        if self.profile in ("desktop", "realtime"):
            return self.profile
        if self.prompt_profile == "desktop":
            return "desktop"
        return "realtime"

    def _secret_values(self) -> tuple[str, ...]:
        vals: list[str] = []
        if self.api_key:
            vals.append(self.api_key)
        for k, v in (self.extra_headers or {}).items():
            kl = str(k).lower()
            if v and any(tok in kl for tok in _SENSITIVE_HEADER_KEYS):
                vals.append(str(v))
        return tuple(vals)

    def __repr__(self) -> str:
        safe_url = scrub_secrets(self.url, secrets=self._secret_values())
        return (
            f"LiveOmniConfig(protocol={self.protocol!r}, url={safe_url!r}, model={self.model!r}, "
            f"fps_static={self.fps_static!r}, fps_active={self.fps_active!r}, "
            f"motion_threshold={self.motion_threshold!r}, jpeg_quality={self.jpeg_quality!r}, "
            f"max_width={self.max_width!r}, audio_sample_rate={self.audio_sample_rate!r}, "
            f"max_duration_s={self.max_duration_s!r}, setup_timeout_s={self.setup_timeout_s!r}, "
            f"max_reconnects={self.max_reconnects!r}, reconnect_backoff_s={self.reconnect_backoff_s!r}, "
            f"response_modalities={self.response_modalities!r})"
        )


@dataclass
class LiveSessionResult:
    """Outcome summary and telemetry for a LiveOmniSession run."""

    ok: bool
    done: bool
    summary: str
    protocol: str
    model: str
    elapsed_s: float
    frames_sent: int
    audio_chunks_sent: int
    tool_calls: int
    barge_ins: int
    reconnects: int
    stop_reason: str
    error: str | None
    memory: dict[str, str]
    visual_memory_keys: list[str]
    telemetry: dict[str, Any] = field(default_factory=dict)



class LiveOmniSession:
    """Full-duplex streaming omni-modal desktop session over WebSocket + LiveMotorController."""

    def __init__(
        self,
        actor: FastActor,
        config: LiveOmniConfig | None = None,
        *,
        audio_transcriber: Any = None,
        motor: LiveMotorController | None = None,
        visual_memory: VisualMemoryBank | None = None,
        safety_guard: ActionSafetyGuard | None = None,
        region: tuple[int, int, int, int] | None = None,
        trace_fn: Callable[[dict[str, Any]], Any] | None = None,
        session_store: Any | None = None,
        session_id: str = "",
        app_memory: Any | None = None,
        ephemeral: bool = False,
    ) -> None:
        self.actor = actor
        self.config = config or LiveOmniConfig()
        self.audio_transcriber = audio_transcriber
        self._owns_motor: bool = motor is None
        self._latest_motor_receipt: tuple[str, str] | None = None
        self.motor = motor if motor is not None else LiveMotorController(actor, on_complete=self._motor_finished)
        self.visual_memory = visual_memory if visual_memory is not None else VisualMemoryBank()
        actor_safety = getattr(actor, "safety", None)
        self.safety_guard: ActionSafetyGuard = (
            safety_guard if safety_guard is not None else (actor_safety or ActionSafetyGuard())
        )
        self.region = region
        self.trace_fn = trace_fn
        import os as _env_os

        self.ephemeral: bool = bool(ephemeral) or _env_os.environ.get("SEATBOX_EPHEMERAL", "").strip() in ("1", "true", "yes")
        self.session_store = None if self.ephemeral else session_store
        self.session_id: str = str(session_id or "").strip()
        self.app_memory = None if self.ephemeral else app_memory
        self.adapter: LiveProtocolAdapter = _build_adapter(self.config.protocol)

        self._secrets: tuple[str, ...] = self.config._secret_values()
        self._abort_event = asyncio.Event()
        self._memory: dict[str, str] = {}
        self._latest_masked_jpeg: bytes = b""
        self._frames_sent = 0
        self._audio_chunks_sent = 0
        self._audio_chunks_dropped = 0
        self._tool_calls = 0
        self._barge_ins = 0
        self._reconnects = 0
        self._recall_sheets_sent = 0
        self._done = False
        self._summary = ""
        self._call_to_job: dict[str, str] = {}
        self._cancelled_call_ids: set[str] = set()
        self._active_reactive_job: tuple[str, str] | None = None
        self._active_solver_job: tuple[str, str, float] | None = None
        self._last_tool_call_s: float = 0.0
        self._last_idle_nudge_s: float = 0.0
        self._idle_nudges_sent: int = 0
        self._manual_repeat_streak: int = 0
        self._speech_loop_attempted: bool = False
        self._last_solve_grid_s: float = 0.0
        self._last_grid_hint_s: float = 0.0
        self._active_ws: Any = None
        self._cue_classifier: _GeminiLiveCueClassifier | _OpenAICompatCueClassifier | None = None
        import os as _os

        local_clf_url = str(_os.environ.get("SEATBOX_LOCAL_CLASSIFIER_URL") or "").strip()
        eff_clf_url = str(self.config.url or (DEFAULT_GEMINI_LIVE_URL if self.config.protocol == "gemini_live" else ""))
        if getattr(self.actor, "classifier_fn", None) is None:
            if local_clf_url:
                self._cue_classifier = _OpenAICompatCueClassifier(
                    local_clf_url,
                    model=str(_os.environ.get("SEATBOX_LOCAL_CLASSIFIER_MODEL") or "local"),
                    api_key=str(_os.environ.get("SEATBOX_LOCAL_CLASSIFIER_KEY") or ""),
                )
                self.actor.classifier_fn = self._cue_classifier.classify
            elif (
                self.config.protocol == "gemini_live"
                and self.config.api_key
                and _is_gemini_api_host(eff_clf_url)
            ):
                self._cue_classifier = _GeminiLiveCueClassifier(
                    eff_clf_url, self.config.model, self.config.api_key
                )
                self.actor.classifier_fn = self._cue_classifier.classify
        self._ws_send_lock = asyncio.Lock()
        self._closed: bool = False

    async def _splash_start_visible(self, jpeg: bytes) -> bool:
        """Return True when a lower-half 'Start' splash button is still on screen."""
        try:
            # Downscaled live-stream JPEGs (e.g. 1024x640 q70) can drop white-on-blue
            # splash buttons in FastOCR; capture a crisp full-res frame on this rare check.
            probe_jpeg = jpeg
            client = getattr(getattr(self, "actor", None), "client", None)
            if client is not None:
                eff_region = (
                    self.actor._resolve_effective_region(self.region)
                    if hasattr(self.actor, "_resolve_effective_region")
                    else self.region
                )
                if eff_region is None and callable(getattr(client, "capture", None)):
                    try:
                        next_fid = self.actor._next_frame_id() if hasattr(self.actor, "_next_frame_id") else 1
                        frame = await client.capture(next_fid, 1, scale=1.0, quality=92, overlay_cursor=False)
                        raw = bytes(getattr(frame, "jpeg_bytes", b"") or b"")
                        if raw:
                            probe_jpeg = self.actor._apply_privacy_mask(raw, eff_region)
                    except _SPLASH_OCR_ERRORS as exc:
                        _log.debug("ignored fallback error in LiveOmniSession._splash_start_visible: %s", exc)
            from .fast_ocr import get_fast_ocr as _get_ocr

            ocr_inst = getattr(self.actor, "_fast_ocr", None) or _get_ocr()
            if ocr_inst is None or not getattr(ocr_inst, "available", False):
                return False
            hit = ocr_inst.locate_targets(probe_jpeg, ["Start"])[0]
            return bool(hit is not None and hit.status == "found" and hit.point is not None and hit.point[1] >= 550)
        except _SPLASH_OCR_ERRORS as exc:
            _log.debug("ignored fallback error in LiveOmniSession._splash_start_visible: %s", exc)
            return False

    def abort(self) -> None:
        """Request immediate session termination and motor cleanup."""
        self._abort_event.set()

    async def close(self) -> None:
        """Close resources owned by this session (closes internally created motor controller)."""
        self._closed = True
        if self._owns_motor:
            try:
                await self.motor.close("session_close")
            except _CLOSE_ERRORS as exc:
                _log.debug("motor.close failed in LiveOmniSession.close: %s", exc)

    def _motor_finished(self, job_id: str, result: ActorRunResult | None) -> None:
        self._latest_motor_receipt = (
            job_id,
            _motor_feedback(result, include_arena=self.config.is_arena_profile),
        )
        self._trace(
            "motor_finished", job_id=job_id, ok=bool(result and result.ok),
            elapsed_ms=result.total_ms if result else None,
            clicks=result.clicks_executed if result else 0,
            status=result.status if result else "error",
            steps=[{"kind": step.kind, "status": step.status, "elapsed_ms": step.elapsed_ms}
                   for step in result.steps] if result else [],
        )

    def _trace(self, event: str, **values: Any) -> None:
        if self.trace_fn is None:
            return
        payload = {"event": event, "at_ms": round(monotonic_ms(), 2), **values}
        safe_payload = _scrub_obj(payload, self._secrets)
        try:
            self.trace_fn(safe_payload)
        except Exception as exc:
            _log.warning("LiveOmniSession trace_fn raised: %s", scrub_secrets(str(exc), secrets=self._secrets))

    def _scrub(self, text: str) -> str:
        return scrub_secrets(text, secrets=self._secrets)

    async def _send_json(self, ws: Any, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        async with self._ws_send_lock:
            await ws.send(raw)

    async def _capture_masked_frame(
        self,
        *,
        prev_small: Any | None = None,
        allow_skip: bool = False,
        motion_threshold: float = 0.0,
        last_send_s: float = 0.0,
        static_iv: float = 0.0,
        now_s: float = 0.0,
    ) -> tuple[bytes, Any | None]:
        """Capture latest screen frame, skipping JPEG encode/masking on static raw RGB polls."""
        eff_region = (
            self.actor._resolve_effective_region(self.region)
            if hasattr(self.actor, "_resolve_effective_region")
            else self.region
        )
        overlay = getattr(self.actor, "overlay", None)
        ctx = overlay.self_masked() if overlay is not None else contextlib.nullcontext()
        client = self.actor.client
        await _ensure_client_ready(client)
        raw_rgb: Any | None = None
        raw_jpeg = b""
        mask_region: tuple[int, int, int, int] | None = eff_region

        async with ctx:
            if eff_region is None and callable(getattr(client, "capture_raw", None)):
                disp_w = int(getattr(client, "width", 0) or self.actor.display_size[0] or 1920)
                scale = min(1.0, float(self.config.max_width) / float(disp_w)) if self.config.max_width > 0 else 1.0
                frame = await client.capture_raw(scale=scale)
                raw_rgb = getattr(frame, "rgb", None)
                if raw_rgb is not None:
                    if allow_skip and prev_small is not None and (now_s - last_send_s) < static_iv * 0.95:
                        pre_small = _downsample_for_motion(raw_rgb, b"")
                        if _compute_motion_delta(prev_small, pre_small) <= motion_threshold:
                            return b"", pre_small
                    raw_jpeg = _encode_rgb_to_jpeg(
                        raw_rgb,
                        max_width=self.config.max_width,
                        quality=self.config.jpeg_quality,
                    )
            if not raw_jpeg:
                next_fid = self.actor._next_frame_id() if hasattr(self.actor, "_next_frame_id") else 1
                if eff_region is not None and callable(getattr(client, "capture_region", None)):
                    rx, ry, rw, rh = eff_region
                    frame = await client.capture_region(
                        next_fid, 1, rx, ry, rw, rh, quality=self.config.jpeg_quality
                    )
                    raw_jpeg = bytes(getattr(frame, "jpeg_bytes", b"") or b"")
                else:
                    disp_w = int(getattr(client, "width", 0) or self.actor.display_size[0] or 1920)
                    disp_h = int(getattr(client, "height", 0) or self.actor.display_size[1] or 1080)
                    scale = (
                        min(1.0, float(self.config.max_width) / float(disp_w))
                        if self.config.max_width > 0
                        else 1.0
                    )
                    frame = await client.capture(
                        next_fid, 1, scale=scale, quality=self.config.jpeg_quality, overlay_cursor=False
                    )
                    raw_jpeg = bytes(getattr(frame, "jpeg_bytes", b"") or b"")
                    if eff_region is not None:
                        cropped = _crop_jpeg_to_region(
                            raw_jpeg,
                            eff_region,
                            src_size=(disp_w, disp_h),
                            quality=self.config.jpeg_quality,
                        )
                        if cropped is not None:
                            raw_jpeg = cropped
                        else:
                            mask_region = None
                raw_jpeg = _resize_jpeg_if_needed(
                    raw_jpeg,
                    max_width=self.config.max_width,
                    quality=self.config.jpeg_quality,
                )

        masked_jpeg = self.actor._apply_privacy_mask(raw_jpeg, mask_region)
        self._latest_masked_jpeg = masked_jpeg
        # If privacy masking altered the frame, derive motion thumbnail from the masked JPEG
        motion_src_rgb = raw_rgb if (raw_rgb is not None and masked_jpeg == raw_jpeg) else None
        small_rgb = _downsample_for_motion(motion_src_rgb, masked_jpeg)
        return masked_jpeg, small_rgb

    async def _check_safety(self, steps: list[Any]) -> dict[str, Any] | None:
        guard = self.safety_guard
        if guard is None:
            return None
        active_app = ""
        app_id_fn = getattr(self.actor, "_active_app_id", None)
        if callable(app_id_fn):
            try:
                active_app = str(app_id_fn() or "")
            except Exception as exc:
                _log.debug("active_app lookup failed in _check_safety: %s", exc)
        for step in steps:
            for lbl in _iter_safety_strings(step):
                verdict = guard.inspect(
                    target_label=lbl,
                    action_type=step.kind,
                    active_app=active_app,
                    context={"session_id": id(self), "action_type": step.kind},
                )
                if not verdict.safe:
                    allowed, final_v = await guard.gate(
                        verdict,
                        overlay=getattr(self.actor, "overlay", None),
                        abort_event=self._abort_event,
                    )
                    if not allowed:
                        return {
                            "ok": False,
                            "error": "blocked_safety",
                            "review_prompt": final_v.to_review_prompt(include_token=False),
                        }
        return None

    async def _execute_tool(
        self,
        ws: Any,
        ev: _ToolCallEvent,
        session_stop: asyncio.Event,
        conn_stop: asyncio.Event,
    ) -> None:
        await execute_live_tool(self, ws, ev, session_stop, conn_stop)

    async def _handle_cancellation(
        self,
        call_ids: tuple[str, ...],
        inflight_tasks: dict[str, asyncio.Task[Any]],
    ) -> None:
        await handle_live_cancellation(self, call_ids, inflight_tasks)

    async def _run_connection(
        self,
        ws: Any,
        *,
        goal: str,
        system_instruction: str,
        audio_queue: asyncio.Queue[tuple[bytes, float]],
        session_stop: asyncio.Event,
        deadline_s: float,
        duration_limit: float,
    ) -> tuple[str, str | None, int | None, bool]:
        return await run_live_connection(
            self,
            ws,
            goal=goal,
            system_instruction=system_instruction,
            audio_queue=audio_queue,
            session_stop=session_stop,
            deadline_s=deadline_s,
            duration_limit=duration_limit,
        )

    def _handle_ws_eof(self, ws: Any, *, default_reason: str) -> tuple[str, str | None, int | None, bool]:
        raw_code = getattr(ws, "close_code", None)
        code = int(raw_code) if isinstance(raw_code, int) else 1006
        reason = str(getattr(ws, "close_reason", None) or "")
        is_fatal, stop_reason = _classify_ws_close(code, reason)
        err_detail = f"WebSocket closed ({code}): {reason}".strip() if reason else f"{default_reason} ({code})"
        return (stop_reason, self._scrub(err_detail), code, not is_fatal)

    def _handle_close_exception(self, exc: BaseException) -> tuple[str, str | None, int | None, bool]:
        rcvd = getattr(exc, "rcvd", None)
        if rcvd is not None:
            code = int(getattr(rcvd, "code", 1006))
            reason = str(getattr(rcvd, "reason", "") or "")
        else:
            code = 1006
            reason = str(exc)
        is_fatal, stop_reason = _classify_ws_close(code, reason)
        err_msg = self._scrub(f"WebSocket closed ({code}): {reason}".strip())
        return (stop_reason, err_msg, code, not is_fatal)

    async def run(
        self,
        goal: str,
        *,
        system_instruction: str | None = None,
        max_duration_s: float | None = None,
    ) -> LiveSessionResult:
        """Run a full-duplex Live omni-modal session until `done`, abort, timeout, or terminal error."""
        # Lazy import websockets only when connecting
        ws_mod = _import_websockets()

        t_start = monotonic_s()
        duration_limit = float(self.config.max_duration_s if max_duration_s is None else max_duration_s)
        deadline_s = t_start + max(0.0, duration_limit)
        if system_instruction is not None:
            sys_prompt = system_instruction
        else:
            sys_prompt = resolve_live_system_prompt(self.config, goal=goal)
        self._secrets = self.config._secret_values()
        spec = self.adapter.build_connect_spec(self.config)

        # Reset per-run state
        self._abort_event.clear()
        self._latest_masked_jpeg = b""
        self._frames_sent = 0
        self._audio_chunks_sent = 0
        self._audio_chunks_dropped = 0
        self._tool_calls = 0
        self._barge_ins = 0
        self._reconnects = 0
        self._recall_sheets_sent = 0
        self._done = False
        self._summary = ""
        self._latest_motor_receipt = None
        self._call_to_job.clear()
        self._cancelled_call_ids.clear()
        self._active_reactive_job = None
        self._active_solver_job = None
        self._last_tool_call_s = 0.0
        self._last_idle_nudge_s = 0.0
        self._idle_nudges_sent = 0
        self._manual_repeat_streak = 0
        self._speech_loop_attempted = False
        self._last_solve_grid_s = 0.0
        self._last_grid_hint_s = 0.0

        prev_goal = getattr(self.actor, "_active_goal", "")
        self.actor._active_goal = goal

        loop = asyncio.get_running_loop()
        audio_queue: asyncio.Queue[tuple[bytes, float]] = asyncio.Queue(maxsize=64)
        pcm_cb: Callable[[bytes, float], None] | None = None

        if self.audio_transcriber is not None and callable(getattr(self.audio_transcriber, "subscribe_pcm", None)):

            def _enqueue(chunk: bytes, mono_s: float) -> None:
                if audio_queue.full():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        audio_queue.get_nowait()
                    self._audio_chunks_dropped += 1
                with contextlib.suppress(asyncio.QueueFull):
                    audio_queue.put_nowait((chunk, mono_s))

            def _on_pcm(chunk: bytes, mono_s: float) -> None:
                if not chunk or loop.is_closed():
                    return
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(_enqueue, chunk, mono_s)

            pcm_cb = _on_pcm
            self.audio_transcriber.subscribe_pcm(pcm_cb)

        session_stop = asyncio.Event()
        stop_reason = "unknown"
        error_msg: str | None = None
        attempt = 0

        parsed_host = (urlsplit(spec.url).hostname or "").lower()
        is_loopback = parsed_host in ("127.0.0.1", "localhost", "::1")
        connect_params = _ws_connect_params(ws_mod.connect)

        try:
            while not self._abort_event.is_set() and not self._done:
                remaining_s = deadline_s - monotonic_s()
                if remaining_s <= 0.0:
                    stop_reason = "timeout"
                    error_msg = f"Session exceeded max_duration_s={duration_limit}"
                    break

                attempt += 1
                self._trace(
                    "live_connect",
                    protocol=self.config.protocol,
                    model=spec.model,
                    url=spec.sanitized_url,
                    attempt=attempt,
                )

                # Clear stale buffered PCM before each fresh connection
                while not audio_queue.empty():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        audio_queue.get_nowait()

                connect_kwargs: dict[str, Any] = {
                    "additional_headers": spec.headers or None,
                    "open_timeout": min(self.config.setup_timeout_s, remaining_s),
                    "max_size": 8 * 1024 * 1024,
                }
                if "close_timeout" in connect_params:
                    connect_kwargs["close_timeout"] = 1.0
                if is_loopback and "proxy" in connect_params:
                    connect_kwargs["proxy"] = None

                ws = None

                async def _do_connect(_kwargs: dict[str, Any] = connect_kwargs) -> Any:
                    return await ws_mod.connect(spec.url, **_kwargs)

                connect_task = asyncio.create_task(
                    _do_connect(),
                    name="seatbox-live-connect",
                )
                abort_waiter = asyncio.create_task(
                    self._abort_event.wait(),
                    name="seatbox-live-connect-abort",
                )
                try:
                    done_c, _ = await asyncio.wait(
                        {connect_task, abort_waiter},
                        timeout=remaining_s,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if connect_task in done_c:
                        ws = connect_task.result()
                    else:
                        connect_task.cancel()
                        with contextlib.suppress(BaseException):
                            late_ws = await connect_task
                            if late_ws is not None:
                                await _close_ws_bounded(late_ws, timeout=0.5)
                        if self._abort_event.is_set():
                            stop_reason = "aborted"
                            error_msg = None
                        else:
                            stop_reason = "timeout"
                            error_msg = f"Session exceeded max_duration_s={duration_limit}"
                        break
                except asyncio.CancelledError:
                    if not connect_task.done():
                        connect_task.cancel()
                    with contextlib.suppress(BaseException):
                        late_ws = await connect_task
                        if late_ws is not None:
                            await _close_ws_bounded(late_ws, timeout=0.5)
                    raise
                except _WS_CONNECT_ERRORS as exc:
                    http_status = _extract_http_status(exc)
                    if http_status in (401, 403):
                        stop_reason = "auth_error"
                        error_msg = self._scrub(f"Handshake rejected with HTTP {http_status}")
                        self._trace(
                            "live_disconnect",
                            code=http_status,
                            reason=error_msg,
                            reconnects=self._reconnects,
                            will_reconnect=False,
                        )
                        break
                    if http_status == 429:
                        stop_reason = "quota_exhausted"
                        error_msg = self._scrub("Handshake rejected with HTTP 429 (quota/rate limit)")
                        self._trace(
                            "live_disconnect",
                            code=429,
                            reason=error_msg,
                            reconnects=self._reconnects,
                            will_reconnect=False,
                        )
                        break
                    if http_status is not None and 400 <= http_status < 500:
                        stop_reason = f"http_{http_status}"
                        error_msg = self._scrub(f"Handshake rejected with HTTP {http_status}")
                        self._trace(
                            "live_disconnect",
                            code=http_status,
                            reason=error_msg,
                            reconnects=self._reconnects,
                            will_reconnect=False,
                        )
                        break

                    # Transient connect/network error (5xx, OSError, timeout)
                    error_msg = self._scrub(f"{type(exc).__name__}: {exc}")
                    can_retry = (
                        self._reconnects < self.config.max_reconnects
                        and not self._abort_event.is_set()
                        and monotonic_s() < deadline_s
                    )
                    self._trace(
                        "live_disconnect",
                        code=http_status or 1006,
                        reason=error_msg,
                        reconnects=self._reconnects,
                        will_reconnect=can_retry,
                    )
                    if not can_retry:
                        stop_reason = "connection_error"
                        break
                    self._reconnects += 1
                    backoff = min(
                        self.config.reconnect_backoff_s * (2 ** (self._reconnects - 1)),
                        max(0.0, deadline_s - monotonic_s()),
                    )
                    if backoff > 0:
                        with contextlib.suppress(TimeoutError):
                            await asyncio.wait_for(self._abort_event.wait(), timeout=backoff)
                    continue
                finally:
                    if not abort_waiter.done():
                        abort_waiter.cancel()
                    await asyncio.gather(abort_waiter, return_exceptions=True)

                self._active_ws = ws
                outcome = "error"
                conn_err: str | None = None
                close_code: int | None = None
                should_retry = False
                try:
                    outcome, conn_err, close_code, should_retry = await self._run_connection(
                        ws,
                        goal=goal,
                        system_instruction=sys_prompt,
                        audio_queue=audio_queue,
                        session_stop=session_stop,
                        deadline_s=deadline_s,
                        duration_limit=duration_limit,
                    )
                finally:
                    self._active_ws = None
                    # Always interrupt & release active motor holds BEFORE waiting on WS close
                    if outcome != "done":
                        try:
                            await self.motor.interrupt(f"live_{outcome}")
                        except _CLOSE_ERRORS as exc:
                            _log.debug("motor.interrupt failed in LiveOmniSession.run: %s", exc)
                    await _close_ws_bounded(ws, timeout=1.0)

                if outcome == "done":
                    stop_reason = "done"
                    error_msg = None
                    break

                can_retry = (
                    should_retry
                    and self._reconnects < self.config.max_reconnects
                    and not self._abort_event.is_set()
                    and monotonic_s() < deadline_s
                )
                self._trace(
                    "live_disconnect",
                    code=close_code,
                    reason=conn_err or outcome,
                    reconnects=self._reconnects,
                    will_reconnect=can_retry,
                )

                if not can_retry:
                    stop_reason = outcome
                    error_msg = conn_err
                    break

                self._reconnects += 1
                backoff = min(
                    self.config.reconnect_backoff_s * (2 ** (self._reconnects - 1)),
                    max(0.0, deadline_s - monotonic_s()),
                )
                if backoff > 0:
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(self._abort_event.wait(), timeout=backoff)

        finally:
            if pcm_cb is not None and self.audio_transcriber is not None:
                unsub = getattr(self.audio_transcriber, "unsubscribe_pcm", None)
                if callable(unsub):
                    try:
                        unsub(pcm_cb)
                    except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError) as exc:
                        _log.debug("unsubscribe_pcm failed in LiveOmniSession.run: %s", exc)
            try:
                await self.motor.interrupt("session_finally")
            except _CLOSE_ERRORS as exc:
                _log.debug("motor.interrupt failed in LiveOmniSession.run finally: %s", exc)
            if not self._closed and not self.motor.active_state().get("closed"):
                try:
                    await _ensure_client_ready(getattr(self.actor, "client", None))
                except _CLIENT_START_ERRORS as exc:
                    _log.debug("_ensure_client_ready failed in LiveOmniSession.run finally: %s", exc)
            if self._active_ws is not None:
                await _close_ws_bounded(self._active_ws, timeout=1.0)
                self._active_ws = None
            if self._cue_classifier is not None:
                try:
                    await self._cue_classifier.close()
                except _CLASSIFIER_CLOSE_ERRORS as exc:
                    _log.debug("cue_classifier.close failed in LiveOmniSession.run finally: %s", exc)
            self.actor._active_goal = prev_goal

        elapsed_s = round(max(0.0, monotonic_s() - t_start), 4)
        ok = self._done and stop_reason == "done"
        if self.session_store is not None and self.session_id:
            try:
                self.session_store.append_turn(
                    self.session_id,
                    role="assistant",
                    provider=self.config.protocol,
                    model=spec.model,
                    goal=str(goal)[:200],
                    text=self._summary or (error_msg if error_msg else stop_reason),
                    receipt_status="ok" if ok else stop_reason,
                    verified=bool(ok),
                )
            except _STORE_ERRORS as exc:
                _log.debug("session_store.append_turn failed in LiveOmniSession.run: %s", exc)
        self._trace(
            "live_done",
            ok=ok,
            done=self._done,
            stop_reason=stop_reason,
            elapsed_s=elapsed_s,
            frames_sent=self._frames_sent,
            audio_chunks_sent=self._audio_chunks_sent,
            tool_calls=self._tool_calls,
            barge_ins=self._barge_ins,
            reconnects=self._reconnects,
        )
        return LiveSessionResult(
            ok=ok,
            done=self._done,
            summary=self._summary,
            protocol=self.config.protocol,
            model=spec.model,
            elapsed_s=elapsed_s,
            frames_sent=self._frames_sent,
            audio_chunks_sent=self._audio_chunks_sent,
            tool_calls=self._tool_calls,
            barge_ins=self._barge_ins,
            reconnects=self._reconnects,
            stop_reason=stop_reason,
            error=self._scrub(error_msg) if error_msg else None,
            memory=dict(self._memory),
            visual_memory_keys=self.visual_memory.keys(),
            telemetry={
                "profile": self.config.resolved_profile,
                "transport": self.config.protocol,
                "capabilities": list(self.config.capabilities),
                "audio_chunks_dropped": self._audio_chunks_dropped,
                "recall_sheets_sent": self._recall_sheets_sent,
                "motor_state": self.motor.active_state(),
                "sanitized_url": spec.sanitized_url,
            },
        )
