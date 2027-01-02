"""Wire protocol adapters (Gemini Live & OpenAI Realtime) and event schemas for LiveOmniSession."""
from __future__ import annotations

import array
import asyncio
import base64
import contextlib
import inspect
import io
import json
import logging
import re
import sys
from abc import ABC, abstractmethod
from collections import deque
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl, quote, urlsplit

from .timing import monotonic_s

if TYPE_CHECKING:
    from .live_session import LiveOmniConfig

from ._live_protocols_guards import (
    _AUTONOMOUS_CONTROLLER_KINDS as _AUTONOMOUS_CONTROLLER_KINDS,
    _CONTROLLER_GOAL_TERMS as _CONTROLLER_GOAL_TERMS,
    _CONTROLLER_PICKER_HINT as _CONTROLLER_PICKER_HINT,
    _FINITE_SOLVER_KINDS as _FINITE_SOLVER_KINDS,
    _GEMINI_AUDIO_LIVE_RE as _GEMINI_AUDIO_LIVE_RE,
    _REACTIVE_STEP_KINDS as _REACTIVE_STEP_KINDS,
    _SUPPORTED_STEPS as _SUPPORTED_STEPS,
    _controller_goal_mismatch as _controller_goal_mismatch,
    _gemini_requires_audio_modality as _gemini_requires_audio_modality,
    _motor_feedback as _motor_feedback,
    _validated_live_steps as _validated_live_steps,
)
from ._live_protocols_schemas import (
    _GENERAL_REALTIME_TOOL_NAMES as _GENERAL_REALTIME_TOOL_NAMES,
    ConnectSpec as ConnectSpec,
    _FatalErrorEvent as _FatalErrorEvent,
    _GoAwayEvent as _GoAwayEvent,
    _InboundEvent as _InboundEvent,
    _ResponseStateEvent as _ResponseStateEvent,
    _ServerTextEvent as _ServerTextEvent,
    _SetupCompleteEvent as _SetupCompleteEvent,
    _ToolCallCancelEvent as _ToolCallCancelEvent,
    _ToolCallEvent as _ToolCallEvent,
    _TransientErrorEvent as _TransientErrorEvent,
    _general_realtime_tool_declarations as _general_realtime_tool_declarations,
    _translate_realtime_tool_call as _translate_realtime_tool_call,
    live_tool_declarations as live_tool_declarations,
)
try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]


def _is_gemini_api_host(url: str) -> bool:
    """Return True iff *url* targets the exact `generativelanguage.googleapis.com` host."""
    try:
        host = (urlsplit(str(url or "").strip()).hostname or "").lower()
    except ValueError:
        return False
    return host == "generativelanguage.googleapis.com"

_log = logging.getLogger(__name__)

DEFAULT_GEMINI_LIVE_URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash-native-audio-preview-09-2025"
DEFAULT_OPENAI_REALTIME_URL = "wss://api.openai.com/v1/realtime"
DEFAULT_OPENAI_MODEL = "gpt-realtime"


_QUERY_SECRET_RE = re.compile(
    r"([?&](?:api_?key|key|token|access_token)=)[^&#\s]+",
    re.IGNORECASE,
)
_BEARER_SECRET_RE = re.compile(r"(Bearer\s+)\S+", re.IGNORECASE)
_SENSITIVE_HEADER_KEYS = (
    "authorization",
    "api-key",
    "apikey",
    "x-goog-api-key",
    "x-api-key",
    "cookie",
    "token",
    "secret",
)

_AUTH_KEYWORDS = (
    "unauthorized",
    "forbidden",
    "invalid api key",
    "invalid_api_key",
    "api key not valid",
    "bad api key",
    "authentication",
    "permission denied",
    "permission_denied",
)
_QUOTA_KEYWORDS = (
    "quota",
    "insufficient_quota",
    "billing_hard_limit_reached",
    "billing",
    "rate limit",
    "rate_limit",
    "rate_limit_exceeded",
    "resource_exhausted",
    "exhausted",
    "too many requests",
)
_TRANSIENT_CLOSE_CODES = frozenset({1001, 1006, 1011, 1012, 1013, 1014})


def scrub_secrets(text: str, *, secrets: tuple[str, ...] = ()) -> str:
    """Scrub API keys, bearer tokens, and `?key=` query parameters from logs, traces, and errors."""
    out = str(text or "")
    if not out:
        return out
    out = _QUERY_SECRET_RE.sub(r"\1REDACTED", out)
    out = _BEARER_SECRET_RE.sub(r"\1REDACTED", out)
    for sec in secrets:
        if not sec:
            continue
        out = out.replace(sec, "***")
        quoted = quote(sec, safe="")
        if quoted and quoted != sec:
            out = out.replace(quoted, "***")
    return out


def _scrub_obj(obj: Any, secrets: tuple[str, ...]) -> Any:
    if isinstance(obj, str):
        return scrub_secrets(obj, secrets=secrets)
    if isinstance(obj, dict):
        return {k: _scrub_obj(v, secrets) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub_obj(v, secrets) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_scrub_obj(v, secrets) for v in obj)
    return obj


def _classify_error_text(code: str, message: str) -> str | None:
    combined = f"{code} {message}".lower()
    if any(tok in combined for tok in _AUTH_KEYWORDS):
        return "auth_error"
    if any(tok in combined for tok in _QUOTA_KEYWORDS):
        return "quota_exhausted"
    return None


def _classify_ws_close(code: int, reason: str) -> tuple[bool, str]:
    """Return (is_fatal, stop_reason) for a WebSocket close code and reason."""
    if code in (4001, 4003):
        return True, "auth_error"
    if code == 4029:
        return True, "quota_exhausted"
    classified = _classify_error_text("", reason)
    if classified is not None:
        return True, classified
    if code == 1008:
        return True, "quota_exhausted"
    if code in _TRANSIENT_CLOSE_CODES:
        return False, "disconnected"
    if code == 1000:
        return True, "disconnected"
    return True, f"ws_close_{code}"


def _extract_http_status(exc: BaseException) -> int | None:
    resp = getattr(exc, "response", None)
    if resp is not None:
        sc = getattr(resp, "status_code", None)
        if isinstance(sc, int):
            return sc
    sc2 = getattr(exc, "status_code", None)
    return sc2 if isinstance(sc2, int) else None


def _parse_json_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        txt = raw.strip()
        if not txt:
            return {}
        try:
            parsed = json.loads(txt)
            return parsed if isinstance(parsed, dict) else {"_raw_arguments": txt}
        except json.JSONDecodeError:
            return {"_raw_arguments": txt}
    return {}


def _resample_pcm16_mono(pcm16_bytes: bytes, src_rate: int, dst_rate: int = 24000) -> bytes:
    """Resample mono little-endian int16 PCM from `src_rate` to `dst_rate` via linear interpolation."""
    if not pcm16_bytes or src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate:
        return pcm16_bytes
    n_bytes = len(pcm16_bytes) - (len(pcm16_bytes) % 2)
    if n_bytes <= 0:
        return b""
    pcm_view = pcm16_bytes[:n_bytes]
    in_n = n_bytes // 2
    out_n = max(1, int(round(in_n * (float(dst_rate) / float(src_rate)))))
    if np is not None:
        samples = np.frombuffer(pcm_view, dtype="<i2").astype(np.float32)
        if in_n == 1:
            out: np.ndarray = np.full(out_n, samples[0], dtype=np.float32)
        else:
            x_old = np.arange(in_n, dtype=np.float32)
            x_new = np.arange(out_n, dtype=np.float32) * (float(in_n) / float(out_n))
            out = np.interp(x_new, x_old, samples)
        return np.clip(np.rint(out), -32768.0, 32767.0).astype("<i2").tobytes()

    samples_arr = array.array("h")
    samples_arr.frombytes(pcm_view)
    if sys.byteorder != "little":
        samples_arr.byteswap()
    if in_n == 1:
        out_vals = [samples_arr[0]] * out_n
    else:
        ratio = float(in_n) / float(out_n)
        out_vals = []
        for i in range(out_n):
            pos = i * ratio
            lo = min(in_n - 1, int(pos))
            hi = min(in_n - 1, lo + 1)
            frac = pos - lo
            val = samples_arr[lo] * (1.0 - frac) + samples_arr[hi] * frac
            out_vals.append(max(-32768, min(32767, int(round(val)))))
    out_arr = array.array("h", out_vals)
    if sys.byteorder != "little":
        out_arr.byteswap()
    return out_arr.tobytes()


def _ws_connect_params(connect_fn: Any) -> set[str]:
    try:
        return set(inspect.signature(connect_fn).parameters.keys())
    except (ValueError, TypeError):
        return set()


async def _close_ws_bounded(ws: Any, *, timeout: float = 1.0) -> None:
    if ws is None:
        return
    with contextlib.suppress(TimeoutError, Exception):
        await asyncio.wait_for(ws.close(), timeout=timeout)


class LiveProtocolAdapter(ABC):
    """Protocol adapter interface for bidirectional Live/Realtime WebSocket backends."""

    protocol_name: str
    requires_setup_ack: bool = False

    @abstractmethod
    def build_connect_spec(self, config: LiveOmniConfig) -> ConnectSpec:
        """Build handshake URL, auth headers, and scrubbed URL."""

    @abstractmethod
    def build_setup_messages(
        self,
        goal: str,
        system_instruction: str,
        config: LiveOmniConfig,
    ) -> list[dict[str, Any]]:
        """Build initial handshake/configuration JSON message(s) sent immediately on connect."""

    def build_post_setup_messages(self, goal: str) -> list[dict[str, Any]]:
        """Optional message(s) sent once setup completes (e.g. initial user goal turn)."""
        _ = goal
        return []

    def reset_connection_state(self) -> None:
        """Reset per-connection protocol state before starting a fresh WebSocket lifecycle."""
        return None

    def on_inbound_event(self, ev: _InboundEvent) -> None:
        """Observe parsed inbound events for stateful adapters (e.g. response lifecycle tracking)."""
        _ = ev
        return None

    def build_video_messages(
        self,
        jpeg_bytes: bytes,
        *,
        is_first: bool = False,
        significant_delta: bool = False,
        now_s: float = 0.0,
        motor_running: bool = False,
        motor_note: str | None = None,
    ) -> list[dict[str, Any]]:
        """Build outbound message(s) for a video frame (including context pruning or response triggers)."""
        _ = (is_first, significant_delta, now_s, motor_running, motor_note)
        return [self.encode_video_frame(jpeg_bytes)]

    def build_recall_messages(
        self,
        jpeg_bytes: bytes,
        description: str,
        *,
        trigger_response: bool = False,
        now_s: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Build outbound message(s) for injecting a VisualMemoryBank contact sheet."""
        return [self.encode_recall_sheet(jpeg_bytes, description)]

    @abstractmethod
    def encode_video_frame(self, jpeg_bytes: bytes) -> dict[str, Any]:
        """Encode a privacy-masked JPEG video frame for the protocol."""

    @abstractmethod
    def encode_audio_chunk(self, pcm16_bytes: bytes, sample_rate: int) -> dict[str, Any]:
        """Encode a 16-bit mono PCM audio chunk for the protocol."""

    @abstractmethod
    def encode_recall_sheet(self, jpeg_bytes: bytes, description: str) -> dict[str, Any]:
        """Encode a labeled VisualMemoryBank contact sheet JPEG into the live stream."""

    @abstractmethod
    def encode_tool_response(
        self,
        call_id: str,
        name: str,
        response: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Encode a tool execution receipt back to the Live model."""

    @abstractmethod
    def parse_inbound(self, msg: dict[str, Any]) -> list[_InboundEvent]:
        """Parse an inbound JSON payload from the server into normalized events."""




class GeminiLiveAdapter(LiveProtocolAdapter):
    """Google Gemini Live (BidiGenerateContent) WebSocket adapter."""

    protocol_name = "gemini_live"
    requires_setup_ack = True

    def __init__(
        self,
        *,
        visual_nudge_min_interval_s: float = 0.8,
        idle_heartbeat_s: float = 3.2,
        response_timeout_s: float = 3.0,
    ) -> None:
        self.visual_nudge_min_interval_s = max(0.0, float(visual_nudge_min_interval_s))
        self.idle_heartbeat_s = max(0.5, float(idle_heartbeat_s))
        self.response_timeout_s = max(1.0, float(response_timeout_s))
        self.response_in_flight: bool = False
        self._response_started_s: float = 0.0
        self._last_activity_s: float = 0.0
        self._last_nudge_s: float = 0.0
        self._last_tool_call_s: float = 0.0
        self._last_cc_nudge_s: float = 0.0

    def reset_connection_state(self) -> None:
        self.response_in_flight = False
        self._response_started_s = 0.0
        self._last_activity_s = 0.0
        self._last_nudge_s = 0.0
        self._last_tool_call_s = 0.0
        self._last_cc_nudge_s = 0.0

    def on_inbound_event(self, ev: _InboundEvent) -> None:
        now = monotonic_s()
        if isinstance(ev, _ResponseStateEvent):
            self.response_in_flight = ev.in_flight
            if ev.in_flight:
                self._response_started_s = now
            else:
                self._response_started_s = 0.0
            self._last_activity_s = now
        elif isinstance(ev, _ToolCallEvent):
            self._last_activity_s = now
            self._last_tool_call_s = now
        elif isinstance(ev, _ServerTextEvent):
            self._last_activity_s = now

    def build_connect_spec(self, config: LiveOmniConfig) -> ConnectSpec:
        model = (config.model or DEFAULT_GEMINI_MODEL).strip()
        raw_url = (config.url or "").strip()
        is_default_host = (not raw_url) or _is_gemini_api_host(raw_url)
        url = raw_url or DEFAULT_GEMINI_LIVE_URL
        headers = dict(config.extra_headers or {})
        if config.api_key:
            if is_default_host:
                existing_params = {k.lower() for k, _ in parse_qsl(urlsplit(url).query, keep_blank_values=True)}
                if "key" not in existing_params:
                    sep = "&" if "?" in url else "?"
                    url = f"{url}{sep}key={quote(config.api_key, safe='')}"
            elif not any(k.lower() == "x-goog-api-key" for k in headers):
                headers["x-goog-api-key"] = config.api_key
        sanitized = scrub_secrets(url, secrets=config._secret_values())
        return ConnectSpec(url=url, headers=headers, sanitized_url=sanitized, model=model)

    def build_setup_messages(
        self,
        goal: str,
        system_instruction: str,
        config: LiveOmniConfig,
    ) -> list[dict[str, Any]]:
        model = (config.model or DEFAULT_GEMINI_MODEL).strip()
        api_model = model if model.startswith("models/") else f"models/{model}"
        if config.response_modalities:
            modalities = list(config.response_modalities)
        elif _gemini_requires_audio_modality(model):
            modalities = ["AUDIO"]
        else:
            modalities = ["TEXT"]
        decls: list[dict[str, Any]] = []
        for decl in live_tool_declarations(
            profile=config.resolved_profile,
            include_arena=config.is_arena_profile,
        ):
            d = dict(decl)
            if d.get("name") == "act" or d.get("name") in _GENERAL_REALTIME_TOOL_NAMES:
                d["behavior"] = "NON_BLOCKING"
            decls.append(d)
        setup_payload: dict[str, Any] = {
            "model": api_model,
            "generationConfig": {
                "responseModalities": modalities,
            },
            "systemInstruction": {
                "parts": [{"text": system_instruction}],
            },
            "tools": [
                {
                    "functionDeclarations": decls,
                }
            ],
        }
        if any(str(m).upper() == "AUDIO" for m in modalities):
            setup_payload["outputAudioTranscription"] = {}
        return [{"setup": setup_payload}]

    def build_post_setup_messages(self, goal: str) -> list[dict[str, Any]]:
        if not goal.strip():
            return []
        now = monotonic_s()
        self.response_in_flight = True
        self._response_started_s = now
        self._last_activity_s = now
        return [
            {
                "clientContent": {
                    "turns": [{"role": "user", "parts": [{"text": f"Goal: {goal}"}]}],
                    "turnComplete": True,
                }
            }
        ]

    def build_video_messages(
        self,
        jpeg_bytes: bytes,
        *,
        is_first: bool = False,
        significant_delta: bool = False,
        now_s: float = 0.0,
        motor_running: bool = False,
        motor_note: str | None = None,
    ) -> list[dict[str, Any]]:
        msgs: list[dict[str, Any]] = [self.encode_video_frame(jpeg_bytes)]
        ts = now_s if now_s > 0.0 else monotonic_s()
        if (
            self.response_in_flight
            and self._response_started_s > 0.0
            and (ts - self._response_started_s) >= self.response_timeout_s
        ):
            self.response_in_flight = False
            self._response_started_s = 0.0
        if is_first or motor_running or self.response_in_flight:
            return msgs

        nudge_text: str | None = None
        if motor_note:
            nudge_text = f"{motor_note} Inspect the latest frame and take the next action if needed."
        elif significant_delta and (
            self._last_nudge_s <= 0.0 or (ts - self._last_nudge_s) >= self.visual_nudge_min_interval_s
        ):
            nudge_text = "Screen updated. Inspect the latest frame and take the next action if needed."
        elif self._last_activity_s > 0.0 and (ts - self._last_activity_s) >= self.idle_heartbeat_s:
            nudge_text = "Check the current screen and audio, and take the next action if needed."

        if nudge_text:
            is_urgent_retry = bool(
                motor_note
                and any(
                    k in motor_note
                    for k in (
                        "not found",
                        "Blocked",
                        "timed out",
                        "did not complete",
                        "failed",
                        "Confirm their effect",
                    )
                )
            )
            is_idle_hb = bool(
                nudge_text.startswith("Check the current screen and audio")
            )
            # Continuous animations (countdown bars) keep firing significant_delta, which previously
            # prevented idle_heartbeat_s from ever escalating to clientContent. Wake stalled sessions
            # directly whenever no real tool call has arrived for >=3.2s (rate-limited >=2.8s).
            is_stalled_cc = (
                self._last_tool_call_s > 0.0
                and (ts - self._last_tool_call_s) >= 3.2
                and (self._last_cc_nudge_s <= 0.0 or (ts - self._last_cc_nudge_s) >= 2.8)
            )
            if is_urgent_retry or is_idle_hb or is_stalled_cc:
                self._last_cc_nudge_s = ts
                msgs.append(
                    {
                        "clientContent": {
                            "turns": [{"role": "user", "parts": [{"text": nudge_text}]}],
                            "turnComplete": True,
                        }
                    }
                )
            else:
                msgs.append({"realtimeInput": {"text": nudge_text}})
            self.response_in_flight = True
            self._response_started_s = ts
            self._last_nudge_s = ts
            self._last_activity_s = ts
        return msgs

    def encode_video_frame(self, jpeg_bytes: bytes) -> dict[str, Any]:
        out_bytes = jpeg_bytes
        if jpeg_bytes:
            try:
                from PIL import Image as _PILImage

                with _PILImage.open(io.BytesIO(jpeg_bytes)) as _im:
                    _w, _h = _im.size
                if _w >= 400 and _h >= 300:
                    from .chunk_planner import draw_coordinate_grid

                    out_bytes = draw_coordinate_grid(jpeg_bytes)
            except Exception as exc:
                _log.debug("coordinate grid overlay skipped: %s", exc)
                out_bytes = jpeg_bytes
        return {
            "realtimeInput": {
                "video": {
                    "mimeType": "image/jpeg",
                    "data": base64.b64encode(out_bytes).decode("ascii"),
                }
            }
        }

    def encode_audio_chunk(self, pcm16_bytes: bytes, sample_rate: int) -> dict[str, Any]:
        return {
            "realtimeInput": {
                "audio": {
                    "mimeType": f"audio/pcm;rate={int(sample_rate)}",
                    "data": base64.b64encode(pcm16_bytes).decode("ascii"),
                }
            }
        }

    def encode_recall_sheet(self, jpeg_bytes: bytes, description: str) -> dict[str, Any]:
        label = "[Pinned Visual Memory Recall]"
        if description:
            label = f"{label}\n{description}"
        return {
            "clientContent": {
                "turns": [
                    {
                        "role": "user",
                        "parts": [
                            {"text": label},
                            {
                                "inlineData": {
                                    "mimeType": "image/jpeg",
                                    "data": base64.b64encode(jpeg_bytes).decode("ascii"),
                                }
                            },
                        ],
                    }
                ],
                "turnComplete": False,
            }
        }

    def encode_tool_response(
        self,
        call_id: str,
        name: str,
        response: dict[str, Any],
    ) -> list[dict[str, Any]]:
        now = monotonic_s()
        is_silent = bool(name == "act" and response.get("ok") and response.get("silent"))
        clean_resp = {k: v for k, v in response.items() if k != "silent"}
        fn_resp: dict[str, Any] = {
            "id": call_id,
            "name": name,
            "response": clean_resp,
        }
        if is_silent:
            fn_resp["scheduling"] = "SILENT"
            self.response_in_flight = False
            self._response_started_s = 0.0
        else:
            self.response_in_flight = True
            self._response_started_s = now
        self._last_activity_s = now
        return [
            {
                "toolResponse": {
                    "functionResponses": [fn_resp]
                }
            }
        ]

    def parse_inbound(self, msg: dict[str, Any]) -> list[_InboundEvent]:
        events: list[_InboundEvent] = []
        if "setupComplete" in msg:
            events.append(_SetupCompleteEvent())
        if "toolCall" in msg and isinstance(msg["toolCall"], dict):
            has_calls = False
            for fc in msg["toolCall"].get("functionCalls") or []:
                if not isinstance(fc, dict):
                    continue
                cid = str(fc.get("id") or "")
                name = str(fc.get("name") or "")
                args = _parse_json_args(fc.get("args"))
                if name:
                    events.append(_ToolCallEvent(call_id=cid, name=name, args=args))
                    has_calls = True
            if has_calls:
                events.append(_ResponseStateEvent(in_flight=True))
        if "toolCallCancellation" in msg and isinstance(msg["toolCallCancellation"], dict):
            raw_ids = msg["toolCallCancellation"].get("ids") or []
            ids = tuple(str(i) for i in raw_ids if i is not None and str(i))
            if ids:
                events.append(_ToolCallCancelEvent(call_ids=ids))
        if "goAway" in msg:
            ga = msg["goAway"] if isinstance(msg["goAway"], dict) else {}
            events.append(_GoAwayEvent(time_left=str(ga.get("timeLeft") or "")))
        if "serverContent" in msg and isinstance(msg["serverContent"], dict):
            sc = msg["serverContent"]
            turn = sc.get("modelTurn")
            turn_done = bool(sc.get("turnComplete") or sc.get("interrupted") or sc.get("generationComplete"))
            if isinstance(turn, dict):
                if not turn_done:
                    events.append(_ResponseStateEvent(in_flight=True))
                texts = [
                    str(p.get("text") or "")
                    for p in (turn.get("parts") or [])
                    if isinstance(p, dict) and p.get("text")
                ]
                if texts:
                    events.append(_ServerTextEvent(text=" ".join(texts).strip()))
            out_tx = sc.get("outputTranscription")
            if isinstance(out_tx, dict) and out_tx.get("text"):
                events.append(_ServerTextEvent(text=str(out_tx["text"]).strip()))
            if turn_done:
                events.append(_ResponseStateEvent(in_flight=False))
        if "error" in msg and isinstance(msg["error"], dict):
            err = msg["error"]
            code = str(err.get("status") or err.get("code") or "")
            message = str(err.get("message") or "")
            fatal = _classify_error_text(code, message)
            if fatal is not None:
                events.append(_FatalErrorEvent(stop_reason=fatal, message=message or code, code=code))
            else:
                events.append(_TransientErrorEvent(message=message or code, code=code))
        return events


class OpenAIRealtimeAdapter(LiveProtocolAdapter):
    """OpenAI Realtime WebSocket API adapter."""

    protocol_name = "openai_realtime"
    requires_setup_ack = False

    def __init__(
        self,
        *,
        max_retained_frames: int = 4,
        max_retained_recall_sheets: int = 1,
        response_create_min_interval_s: float = 0.5,
        response_timeout_s: float = 10.0,
    ) -> None:
        self.max_retained_frames = max(1, int(max_retained_frames))
        self.max_retained_recall_sheets = max(1, int(max_retained_recall_sheets))
        self.response_create_min_interval_s = max(0.0, float(response_create_min_interval_s))
        self.response_timeout_s = max(1.0, float(response_timeout_s))
        self.response_in_flight: bool = False
        self._response_started_s: float = 0.0
        self._last_response_create_s: float = 0.0
        self._item_seq: int = 0
        self._frame_item_ids: deque[str] = deque()
        self._recall_item_ids: deque[str] = deque()

    def reset_connection_state(self) -> None:
        self.response_in_flight = False
        self._response_started_s = 0.0
        self._last_response_create_s = 0.0
        self._frame_item_ids.clear()
        self._recall_item_ids.clear()

    def on_inbound_event(self, ev: _InboundEvent) -> None:
        if isinstance(ev, _ResponseStateEvent):
            self.response_in_flight = ev.in_flight
            self._response_started_s = monotonic_s() if ev.in_flight else 0.0

    def _clear_stale_response(self, now_s: float) -> bool:
        if (
            self.response_in_flight
            and self._response_started_s > 0.0
            and (now_s - self._response_started_s) >= self.response_timeout_s
        ):
            self.response_in_flight = False
            self._response_started_s = 0.0
            return True
        return False

    def _next_item_id(self, prefix: str) -> str:
        self._item_seq += 1
        return f"{prefix}_{self._item_seq}"

    def _can_emit_response_create(self, *, force: bool, now_s: float) -> bool:
        self._clear_stale_response(now_s)
        if self.response_in_flight:
            return False
        if force or self._last_response_create_s <= 0.0:
            return True
        return (now_s - self._last_response_create_s) >= self.response_create_min_interval_s

    def build_connect_spec(self, config: LiveOmniConfig) -> ConnectSpec:
        model = (config.model or DEFAULT_OPENAI_MODEL).strip()
        raw_url = (config.url or "").strip()
        if raw_url:
            url = raw_url
        else:
            url = f"{DEFAULT_OPENAI_REALTIME_URL}?model={quote(model, safe='')}"
        headers = dict(config.extra_headers or {})
        if not any(k.lower() == "openai-beta" for k in headers):
            headers["OpenAI-Beta"] = "realtime=v1"
        if config.api_key and not any(k.lower() == "authorization" for k in headers):
            headers["Authorization"] = f"Bearer {config.api_key}"
        sanitized = scrub_secrets(url, secrets=config._secret_values())
        return ConnectSpec(url=url, headers=headers, sanitized_url=sanitized, model=model)

    def build_setup_messages(
        self,
        goal: str,
        system_instruction: str,
        config: LiveOmniConfig,
    ) -> list[dict[str, Any]]:
        tools = [
            {
                "type": "function",
                "name": decl["name"],
                "description": decl["description"],
                "parameters": decl["parameters"],
            }
            for decl in live_tool_declarations(
                profile=config.resolved_profile,
                include_arena=config.is_arena_profile,
            )
        ]
        msgs: list[dict[str, Any]] = [
            {
                "type": "session.update",
                "session": {
                    "modalities": ["text"],
                    "instructions": system_instruction,
                    "input_audio_format": "pcm16",
                    "tools": tools,
                    "tool_choice": "auto",
                },
            }
        ]
        if goal.strip():
            msgs.append(
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": f"Goal: {goal}"}],
                    },
                }
            )
        return msgs

    def encode_video_frame(self, jpeg_bytes: bytes) -> dict[str, Any]:
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        item_id = self._next_item_id("img_f")
        return {
            "type": "conversation.item.create",
            "item": {
                "id": item_id,
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{b64}",
                    }
                ],
            },
        }

    def build_video_messages(
        self,
        jpeg_bytes: bytes,
        *,
        is_first: bool = False,
        significant_delta: bool = False,
        now_s: float = 0.0,
        motor_running: bool = False,
        motor_note: str | None = None,
    ) -> list[dict[str, Any]]:
        msgs: list[dict[str, Any]] = []
        while len(self._frame_item_ids) >= self.max_retained_frames:
            old_id = self._frame_item_ids.popleft()
            msgs.append({"type": "conversation.item.delete", "item_id": old_id})
        create_msg = self.encode_video_frame(jpeg_bytes)
        self._frame_item_ids.append(str(create_msg["item"]["id"]))
        msgs.append(create_msg)
        ts = now_s if now_s > 0.0 else monotonic_s()
        self._clear_stale_response(ts)
        trigger = is_first or (not motor_running and (significant_delta or bool(motor_note)))
        if trigger and self._can_emit_response_create(force=is_first, now_s=ts):
            msgs.append({"type": "response.create"})
            self.response_in_flight = True
            self._response_started_s = ts
            self._last_response_create_s = ts
        return msgs

    def encode_audio_chunk(self, pcm16_bytes: bytes, sample_rate: int) -> dict[str, Any]:
        resampled = _resample_pcm16_mono(pcm16_bytes, int(sample_rate), 24000)
        return {
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(resampled).decode("ascii"),
        }

    def encode_recall_sheet(self, jpeg_bytes: bytes, description: str) -> dict[str, Any]:
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        item_id = self._next_item_id("img_r")
        label = "[Pinned Visual Memory Recall]"
        if description:
            label = f"{label}\n{description}"
        return {
            "type": "conversation.item.create",
            "item": {
                "id": item_id,
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": label},
                    {"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"},
                ],
            },
        }

    def build_recall_messages(
        self,
        jpeg_bytes: bytes,
        description: str,
        *,
        trigger_response: bool = False,
        now_s: float = 0.0,
    ) -> list[dict[str, Any]]:
        msgs: list[dict[str, Any]] = []
        while len(self._recall_item_ids) >= self.max_retained_recall_sheets:
            old_id = self._recall_item_ids.popleft()
            msgs.append({"type": "conversation.item.delete", "item_id": old_id})
        create_msg = self.encode_recall_sheet(jpeg_bytes, description)
        self._recall_item_ids.append(str(create_msg["item"]["id"]))
        msgs.append(create_msg)
        ts = now_s if now_s > 0.0 else monotonic_s()
        if trigger_response and self._can_emit_response_create(force=False, now_s=ts):
            msgs.append({"type": "response.create"})
            self.response_in_flight = True
            self._response_started_s = ts
            self._last_response_create_s = ts
        return msgs

    def encode_tool_response(
        self,
        call_id: str,
        name: str,
        response: dict[str, Any],
    ) -> list[dict[str, Any]]:
        now = monotonic_s()
        self.response_in_flight = True
        self._response_started_s = now
        self._last_response_create_s = now
        return [
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": json.dumps(response, ensure_ascii=False),
                },
            },
            {"type": "response.create"},
        ]

    def parse_inbound(self, msg: dict[str, Any]) -> list[_InboundEvent]:
        mtype = str(msg.get("type") or "")
        if mtype in ("session.created", "session.updated"):
            return [_SetupCompleteEvent()]
        if mtype == "response.created":
            return [_ResponseStateEvent(in_flight=True)]
        if mtype in ("response.done", "response.cancelled", "response.failed"):
            return [_ResponseStateEvent(in_flight=False)]
        if mtype == "response.function_call_arguments.done":
            cid = str(msg.get("call_id") or "")
            name = str(msg.get("name") or "")
            args = _parse_json_args(msg.get("arguments"))
            if name:
                return [_ToolCallEvent(call_id=cid, name=name, args=args)]
            return []
        if mtype == "error":
            raw_err = msg.get("error")
            err: dict[str, Any] = raw_err if isinstance(raw_err, dict) else {}
            code = str(err.get("code") or err.get("type") or "")
            message = str(err.get("message") or "")
            fatal = _classify_error_text(code, message)
            if fatal is not None:
                return [_FatalErrorEvent(stop_reason=fatal, message=message or code, code=code)]
            return [_TransientErrorEvent(message=message or code, code=code)]
        if mtype in ("response.text.delta", "response.text.done"):
            txt = str(msg.get("delta") or msg.get("text") or "").strip()
            if txt:
                return [_ServerTextEvent(text=txt)]
        return []


def _build_adapter(protocol: str) -> LiveProtocolAdapter:
    if protocol == "gemini_live":
        return GeminiLiveAdapter()
    if protocol == "openai_realtime":
        return OpenAIRealtimeAdapter()
    raise ValueError(f"Unsupported live protocol: {protocol!r}")


