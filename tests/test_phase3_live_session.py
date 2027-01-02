"""TDD tests for Phase 3 Task 7: Full-Duplex Streaming Omni-Modal Live WebSocket Adapter."""
from __future__ import annotations

import asyncio
import base64
import builtins
import functools
import hashlib
import http
import io
import json
import struct
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from seatbox.fast_actor import ActorStep, FastActor
from seatbox.live_runtime import LiveMotorController
from seatbox.live_session import (
    GeminiLiveAdapter,
    LiveOmniConfig,
    LiveOmniSession,
    LiveSessionResult,
    OpenAIRealtimeAdapter,
)
from seatbox.native_client import RawFrame
from seatbox.overlay import OverlayClient
from seatbox.visual_memory import VisualMemoryBank


def _make_rgb(width: int = 240, height: int = 160, cx: int = 120, cy: int = 80) -> np.ndarray:
    im = Image.new("RGB", (width, height), (20, 24, 38))
    dr = ImageDraw.Draw(im)
    dr.rectangle((cx - 14, cy - 12, cx + 14, cy + 12), fill=(240, 82, 36))
    dr.line((cx - 6, cy, cx + 6, cy), fill=(255, 255, 255), width=3)
    return np.asarray(im, dtype=np.uint8)


def _encode_jpeg(rgb: np.ndarray, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class _InstrumentedSeat:
    """Mock Wayland seat recording exact chronological input events and held-input balances."""

    width = 240
    height = 160
    hypr = None

    def __init__(self, *, frame_delay_s: float = 0.004, with_release_all: bool = True) -> None:
        self._rgb = _make_rgb(self.width, self.height)
        self._jpeg = _encode_jpeg(self._rgb)
        self._frame_delay_s = frame_delay_s
        self.events: list[tuple[float, str, Any]] = []
        self.held_buttons: dict[str, int] = {}
        self.held_keys: dict[int, int] = {}
        self.held_mods: int = 0
        self.max_button_depth: int = 0
        self.max_key_depth: int = 0
        self.had_negative_balance: bool = False
        self.first_button_down = asyncio.Event()
        self.release_all_calls: int = 0
        if with_release_all:
            self.release_all = self._release_all_impl  # type: ignore[method-assign]

    async def capture_raw(self, scale: float = 1.0) -> RawFrame:
        await asyncio.sleep(self._frame_delay_s)
        return RawFrame(rgb=self._rgb, mono_ms=time.monotonic() * 1000.0, width=self.width, height=self.height)

    async def capture(self, *args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(self._frame_delay_s)
        return SimpleNamespace(jpeg_bytes=self._jpeg, frame_hash="h1")

    async def capture_region(self, *args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(self._frame_delay_s)
        return SimpleNamespace(jpeg_bytes=self._jpeg, frame_hash="h1")

    async def move_abs(self, x: int, y: int) -> None:
        self.events.append((time.monotonic(), "move_abs", (int(x), int(y))))

    async def button(self, name: str, down: bool) -> None:
        self.events.append((time.monotonic(), "button", (name, bool(down))))
        cur = self.held_buttons.get(name, 0)
        if down:
            cur += 1
            self.held_buttons[name] = cur
            self.max_button_depth = max(self.max_button_depth, cur)
            self.first_button_down.set()
        else:
            cur -= 1
            if cur < 0:
                self.had_negative_balance = True
            self.held_buttons[name] = cur

    async def key(self, code: int, down: bool) -> None:
        self.events.append((time.monotonic(), "key", (int(code), bool(down))))
        cur = self.held_keys.get(code, 0)
        if down:
            cur += 1
            self.held_keys[code] = cur
            self.max_key_depth = max(self.max_key_depth, cur)
        else:
            cur -= 1
            if cur < 0:
                self.had_negative_balance = True
            self.held_keys[code] = cur

    async def modifiers(self, mask: int) -> None:
        self.events.append((time.monotonic(), "modifiers", int(mask)))
        self.held_mods = int(mask)

    async def _release_all_impl(self) -> dict[str, Any]:
        self.release_all_calls += 1
        self.events.append((time.monotonic(), "release_all", None))
        for b in list(self.held_buttons):
            if self.held_buttons[b] > 0:
                self.held_buttons[b] = 0
        for k in list(self.held_keys):
            if self.held_keys[k] > 0:
                self.held_keys[k] = 0
        self.held_mods = 0
        return {"ok": True}

    def total_held_buttons(self) -> int:
        return sum(self.held_buttons.values())

    def total_held_keys(self) -> int:
        return sum(self.held_keys.values())


class _FakeAudioTranscriber:
    """Thread-safe fake matching SeatAudioTranscriber.subscribe_pcm / unsubscribe_pcm."""

    def __init__(self) -> None:
        self.subscribers: list[Any] = []
        self.unsubscribe_calls: int = 0

    def subscribe_pcm(self, cb: Any, *, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self.subscribers.append(cb)

    def unsubscribe_pcm(self, cb: Any) -> None:
        self.unsubscribe_calls += 1
        if cb in self.subscribers:
            self.subscribers.remove(cb)

    def push_pcm(self, pcm16: bytes, mono_s: float | None = None) -> None:
        ts = time.monotonic() if mono_s is None else mono_s
        for cb in list(self.subscribers):
            cb(pcm16, ts)


def _server_url(server: Any) -> str:
    sock = server.sockets[0]
    host, port = sock.getsockname()[:2]
    return f"ws://{host}:{port}"


@pytest.mark.asyncio
async def test_gemini_live_loopback_streams_video_and_pcm_and_executes_barge_in_tool_calls():
    """Real loopback Gemini Live WS server: setup, JPEG+PCM streaming, <50ms mid-action barge-in, toolResponse, done."""
    websockets = pytest.importorskip("websockets")
    seat = _InstrumentedSeat(frame_delay_s=0.004)
    actor = FastActor(seat)
    audio = _FakeAudioTranscriber()
    traces: list[dict[str, Any]] = []
    pcm_payload = (b"\x01\x02" * 320)  # exact 640-byte 20ms PCM16 chunk

    server_state: dict[str, Any] = {
        "setup_msg": None,
        "video_jpegs": [],
        "audio_chunks": [],
        "tool_responses": {},
    }

    async def _handler(ws: Any) -> None:
        raw_setup = await asyncio.wait_for(ws.recv(), timeout=2.0)
        setup_msg = json.loads(raw_setup)
        server_state["setup_msg"] = setup_msg
        await ws.send(json.dumps({"setupComplete": {}}))

        # Pump audio chunks once subscribed, while collecting realtimeInput frames + PCM
        got_video = asyncio.Event()
        got_audio = asyncio.Event()
        resp_events: dict[str, asyncio.Event] = {}

        async def _reader() -> None:
            async for raw in ws:
                msg = json.loads(raw)
                if "realtimeInput" in msg:
                    ri = msg["realtimeInput"]
                    assert "mediaChunks" not in ri, "Deprecated mediaChunks must not be emitted"
                    if "video" in ri:
                        vid = ri["video"]
                        mime = str(vid.get("mimeType") or "")
                        assert mime.startswith("image/jpeg")
                        server_state["video_jpegs"].append(base64.b64decode(vid["data"]))
                        got_video.set()
                    if "audio" in ri:
                        aud = ri["audio"]
                        mime = str(aud.get("mimeType") or "")
                        assert mime.startswith("audio/pcm")
                        server_state["audio_chunks"].append((mime, base64.b64decode(aud["data"])))
                        got_audio.set()
                elif "toolResponse" in msg:
                    for fr in msg["toolResponse"].get("functionResponses", []):
                        cid = str(fr.get("id") or "")
                        server_state["tool_responses"][cid] = fr
                        ev = resp_events.get(cid)
                        if ev is not None:
                            ev.set()

        reader_task = asyncio.create_task(_reader())
        try:
            # Push PCM chunks from sync callback into live session
            for _ in range(3):
                audio.push_pcm(pcm_payload)
                await asyncio.sleep(0.01)

            await asyncio.wait_for(got_video.wait(), timeout=2.0)
            await asyncio.wait_for(got_audio.wait(), timeout=2.0)

            # 1) Send long hold_and_track tool call
            resp_events["call-hold-1"] = asyncio.Event()
            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": "call-hold-1",
                                    "name": "act",
                                    "args": {
                                        "steps": [
                                            {
                                                "kind": "hold_and_track",
                                                "target": "@xy:500,500",
                                                "track_timeout_ms": 5000,
                                            }
                                        ],
                                        "replace": True,
                                    },
                                }
                            ]
                        }
                    }
                )
            )
            await asyncio.wait_for(resp_events["call-hold-1"].wait(), timeout=2.0)

            # Wait until mouse left button is actually held, then wait 40 ms
            await asyncio.wait_for(seat.first_button_down.wait(), timeout=1.0)
            await asyncio.sleep(0.04)
            assert seat.total_held_buttons() == 1

            # 2) Send mid-action barge-in click tool call (900, 200 -> pixel 216, 32)
            resp_events["call-click-2"] = asyncio.Event()
            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": "call-click-2",
                                    "name": "act",
                                    "args": {
                                        "steps": [{"kind": "click", "target": "@xy:900,200"}],
                                        "replace": True,
                                    },
                                }
                            ]
                        }
                    }
                )
            )
            await asyncio.wait_for(resp_events["call-click-2"].wait(), timeout=2.0)
            # Let replacement click complete
            await asyncio.sleep(0.05)

            # 3) Finish cleanly with done()
            resp_events["call-done-3"] = asyncio.Event()
            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": "call-done-3",
                                    "name": "done",
                                    "args": {"summary": "barge-in click completed"},
                                }
                            ]
                        }
                    }
                )
            )
            await asyncio.wait_for(resp_events["call-done-3"].wait(), timeout=2.0)
            await asyncio.sleep(0.02)
        finally:
            reader_task.cancel()
            await asyncio.gather(reader_task, return_exceptions=True)

    async with websockets.serve(_handler, "127.0.0.1", 0) as server:
        cfg = LiveOmniConfig(
            protocol="gemini_live",
            url=_server_url(server),
            model="gemini-2.5-flash-live-test",
            fps_static=2.0,
            fps_active=4.0,
            max_duration_s=10.0,
        )
        session = LiveOmniSession(actor, cfg, audio_transcriber=audio, trace_fn=traces.append)
        result = await session.run("Track target then click upper right")

    assert isinstance(result, LiveSessionResult)
    assert result.ok is True
    assert result.done is True
    assert result.stop_reason == "done"
    assert result.summary == "barge-in click completed"
    assert result.protocol == "gemini_live"
    assert result.frames_sent >= 1
    assert result.audio_chunks_sent >= 1
    assert result.tool_calls == 3
    assert result.barge_ins >= 1
    assert result.reconnects == 0
    assert result.error is None

    # Verify setup message, model-aware responseModalities & complete tool declarations
    setup = server_state["setup_msg"]["setup"]
    assert setup["generationConfig"]["responseModalities"] == ["TEXT"]
    assert "outputAudioTranscription" not in setup
    decls = {d["name"]: d for d in setup["tools"][0]["functionDeclarations"]}
    assert {
        "act",
        "stop_current_action",
        "memory_set",
        "memory_delete",
        "memory_pin_crop",
        "memory_recall",
        "done",
    }.issubset(decls.keys())
    step_props = set(decls["act"]["parameters"]["properties"]["steps"]["items"]["properties"].keys())
    assert {
        "fields",
        "drags",
        "cues",
        "color",
        "trigger_color",
        "threshold",
        "baseline_mode",
        "sample_notes",
        "transpose",
        "reset_on_pause_ms",
        "on_beat",
        "addressee",
        "stop_keys",
        "interval_ms",
        "drag_duration_ms",
        "start_xy",
        "button",
        "click_count",
        "reacquire_label",
        "lead_ms",
        "watch_box",
        "trigger_keys",
        "track_timeout_ms",
        "path",
    }.issubset(step_props)

    # Verify valid JPEG + exact PCM16 streamed
    with Image.open(io.BytesIO(server_state["video_jpegs"][0])) as im:
        assert im.size[0] > 0 and im.size[1] > 0
    assert any(mime == "audio/pcm;rate=16000" and raw == pcm_payload for mime, raw in server_state["audio_chunks"])

    # Verify <50ms barge-in receipt and strict chronological release-before-click-move ordering
    barge_resp = server_state["tool_responses"]["call-click-2"]["response"]
    assert barge_resp["ok"] is True
    assert barge_resp["barge_in"] is True
    assert barge_resp["latency_ms"] < 50.0, f"Barge-in latency {barge_resp['latency_ms']}ms >= 50ms"

    btn_events = [(i, ev) for i, ev in enumerate(seat.events) if ev[1] == "button"]
    assert [ev[2] for _, ev in btn_events] == [
        ("left", True),
        ("left", False),
        ("left", True),
        ("left", False),
    ]
    hold_release_idx = btn_events[1][0]
    click_press_idx = btn_events[2][0]
    click_moves = [
        i
        for i, ev in enumerate(seat.events)
        if ev[1] == "move_abs" and abs(ev[2][0] - 216) <= 2 and abs(ev[2][1] - 32) <= 2
    ]
    assert click_moves
    assert hold_release_idx < click_moves[0] < click_press_idx
    assert seat.total_held_buttons() == 0
    assert seat.total_held_keys() == 0
    assert not seat.had_negative_balance
    assert audio.unsubscribe_calls >= 1 and len(audio.subscribers) == 0

    # Verify arena_proof-compatible telemetry events
    event_names = {e["event"] for e in traces}
    assert {"live_connect", "plan", "live_tool_call", "live_barge_in", "live_done"}.issubset(event_names)
    plan_events = [e for e in traces if e["event"] == "plan" and e.get("ok")]
    assert plan_events and all(isinstance(e["latency_ms"], (int, float)) for e in plan_events)


@pytest.mark.asyncio
async def test_openai_realtime_loopback_protocol_and_clean_disconnect_release():
    """OpenAI Realtime WS loopback: session.update, audio/image streaming, tool call, abrupt disconnect releases holds."""
    websockets = pytest.importorskip("websockets")
    seat = _InstrumentedSeat(frame_delay_s=0.004, with_release_all=True)
    actor = FastActor(seat)
    audio = _FakeAudioTranscriber()
    traces: list[dict[str, Any]] = []
    secret_key = "sk-test-openai-realtime-secret-987654"
    pcm_payload = b"\x05\x00" * 320

    server_state: dict[str, Any] = {
        "headers": {},
        "session_update": None,
        "audio_events": 0,
        "audio_decoded_lens": [],
        "image_events": 0,
        "image_item_ids": [],
        "tool_outputs": [],
        "response_creates": 0,
    }

    async def _handler(ws: Any) -> None:
        req_headers = getattr(getattr(ws, "request", None), "headers", {})
        server_state["headers"] = {k.lower(): v for k, v in dict(req_headers).items()}

        got_setup = asyncio.Event()
        got_audio = asyncio.Event()
        got_image = asyncio.Event()
        got_initial_response_create = asyncio.Event()
        got_tool_output = asyncio.Event()

        async def _reader() -> None:
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "session.update":
                    server_state["session_update"] = msg
                    got_setup.set()
                elif mtype == "input_audio_buffer.append":
                    decoded = base64.b64decode(msg["audio"])
                    server_state["audio_decoded_lens"].append(len(decoded))
                    server_state["audio_events"] += 1
                    got_audio.set()
                elif mtype == "conversation.item.create":
                    item = msg.get("item", {})
                    if item.get("type") == "function_call_output":
                        server_state["tool_outputs"].append(item)
                        got_tool_output.set()
                    elif item.get("type") == "message":
                        for part in item.get("content", []):
                            if part.get("type") == "input_image" and str(part.get("image_url", "")).startswith(
                                "data:image/jpeg;base64,"
                            ):
                                server_state["image_events"] += 1
                                server_state["image_item_ids"].append(item.get("id"))
                                got_image.set()
                elif mtype == "response.create":
                    server_state["response_creates"] += 1
                    got_initial_response_create.set()

        reader_task = asyncio.create_task(_reader())
        try:
            await asyncio.wait_for(got_setup.wait(), timeout=2.0)
            for _ in range(3):
                audio.push_pcm(pcm_payload)
                await asyncio.sleep(0.01)

            await asyncio.wait_for(got_audio.wait(), timeout=2.0)
            await asyncio.wait_for(got_image.wait(), timeout=2.0)
            await asyncio.wait_for(got_initial_response_create.wait(), timeout=2.0)

            # Dispatch hold_and_track via OpenAI Realtime function_call_arguments.done
            await ws.send(
                json.dumps(
                    {
                        "type": "response.function_call_arguments.done",
                        "call_id": "fc_hold_1",
                        "name": "act",
                        "arguments": json.dumps(
                            {
                                "steps": [
                                    {
                                        "kind": "hold_and_track",
                                        "target": "@xy:500,500",
                                        "track_timeout_ms": 5000,
                                    }
                                ],
                                "replace": True,
                            }
                        ),
                    }
                )
            )
            await asyncio.wait_for(got_tool_output.wait(), timeout=2.0)
            await asyncio.wait_for(seat.first_button_down.wait(), timeout=1.0)
            await asyncio.sleep(0.025)
            assert seat.total_held_buttons() == 1

            # Abruptly drop WS mid-hold
            await ws.close(code=1011, reason="unexpected upstream drop")
        finally:
            reader_task.cancel()
            await asyncio.gather(reader_task, return_exceptions=True)

    async with websockets.serve(_handler, "127.0.0.1", 0) as server:
        cfg = LiveOmniConfig(
            protocol="openai_realtime",
            url=_server_url(server),
            model="gpt-realtime-test",
            api_key=secret_key,
            max_reconnects=0,
            max_duration_s=10.0,
        )
        assert secret_key not in repr(cfg)
        session = LiveOmniSession(actor, cfg, audio_transcriber=audio, trace_fn=traces.append)
        result = await session.run("Hold target cleanly")

    assert result.ok is False
    assert result.done is False
    assert result.protocol == "openai_realtime"
    assert result.frames_sent >= 1
    assert result.audio_chunks_sent >= 1
    assert result.tool_calls == 1
    assert server_state["headers"].get("authorization") == f"Bearer {secret_key}"
    assert server_state["headers"].get("openai-beta") == "realtime=v1"
    assert server_state["session_update"]["session"]["input_audio_format"] == "pcm16"
    assert server_state["tool_outputs"][0]["call_id"] == "fc_hold_1"
    assert server_state["response_creates"] >= 2
    assert all(isinstance(iid, str) and iid for iid in server_state["image_item_ids"])
    # 16 kHz -> 24 kHz resampling produces exact 1.5x byte length (640 -> 960 bytes)
    assert server_state["audio_decoded_lens"]
    assert all(blen == int(len(pcm_payload) * 1.5) for blen in server_state["audio_decoded_lens"])

    # Verify button("left", False) AND release_all() ran cleanly with zero stuck inputs
    btn_events = [ev[2] for ev in seat.events if ev[1] == "button"]
    assert ("left", True) in btn_events
    assert ("left", False) in btn_events
    assert seat.release_all_calls >= 1
    assert seat.total_held_buttons() == 0
    assert seat.total_held_keys() == 0
    assert not seat.had_negative_balance
    assert audio.unsubscribe_calls >= 1 and len(audio.subscribers) == 0

    # Verify API key never leaked into traces or result.error
    dumped = json.dumps(traces) + str(result.error or "")
    assert secret_key not in dumped


@pytest.mark.asyncio
async def test_live_session_fails_fast_on_auth_or_quota_close_code():
    """WS close 1008 quota, HTTP 401/429 handshake rejections, and OpenAI quota error abort immediately with 0 retries."""
    websockets = pytest.importorskip("websockets")
    seat = _InstrumentedSeat(frame_delay_s=0.002)

    # Case 1: Immediate WS close code 1008 ("quota exceeded")
    connect_attempts_1008 = 0

    async def _close_1008(ws: Any) -> None:
        nonlocal connect_attempts_1008
        connect_attempts_1008 += 1
        await ws.close(code=1008, reason="quota exceeded for project")

    async with websockets.serve(_close_1008, "127.0.0.1", 0) as srv1:
        cfg1 = LiveOmniConfig(
            protocol="gemini_live",
            url=_server_url(srv1),
            max_reconnects=3,
            reconnect_backoff_s=1.0,
            max_duration_s=10.0,
        )
        res1 = await LiveOmniSession(FastActor(seat), cfg1).run("Test 1008 fail-fast")

    assert res1.ok is False
    assert res1.reconnects == 0
    assert connect_attempts_1008 == 1
    assert res1.elapsed_s < 1.0
    assert res1.stop_reason == "quota_exhausted"

    # Case 2: HTTP 401 Unauthorized handshake rejection
    attempts_401 = 0

    def _reject_401(connection: Any, request: Any) -> Any:
        nonlocal attempts_401
        attempts_401 += 1
        return connection.respond(http.HTTPStatus.UNAUTHORIZED, "Invalid API key")

    async with websockets.serve(_close_1008, "127.0.0.1", 0, process_request=_reject_401) as srv2:
        cfg2 = LiveOmniConfig(
            protocol="openai_realtime",
            url=_server_url(srv2),
            api_key="sk-bad-key-should-not-leak",
            max_reconnects=3,
            reconnect_backoff_s=1.0,
            max_duration_s=10.0,
        )
        res2 = await LiveOmniSession(FastActor(seat), cfg2).run("Test 401 fail-fast")

    assert res2.ok is False
    assert res2.reconnects == 0
    assert attempts_401 == 1
    assert res2.elapsed_s < 1.0
    assert res2.stop_reason == "auth_error"
    assert "sk-bad-key-should-not-leak" not in str(res2.error or "")

    # Case 3: HTTP 429 Too Many Requests handshake rejection
    attempts_429 = 0

    def _reject_429(connection: Any, request: Any) -> Any:
        nonlocal attempts_429
        attempts_429 += 1
        return connection.respond(http.HTTPStatus.TOO_MANY_REQUESTS, "Rate limit exceeded")

    async with websockets.serve(_close_1008, "127.0.0.1", 0, process_request=_reject_429) as srv3:
        cfg3 = LiveOmniConfig(
            protocol="gemini_live",
            url=_server_url(srv3),
            max_reconnects=3,
            reconnect_backoff_s=1.0,
            max_duration_s=10.0,
        )
        res3 = await LiveOmniSession(FastActor(seat), cfg3).run("Test 429 fail-fast")

    assert res3.ok is False
    assert res3.reconnects == 0
    assert attempts_429 == 1
    assert res3.elapsed_s < 1.0
    assert res3.stop_reason == "quota_exhausted"

    # Case 4: OpenAI Realtime protocol-level fatal quota error event
    attempts_oa_err = 0

    async def _openai_quota_err(ws: Any) -> None:
        nonlocal attempts_oa_err
        attempts_oa_err += 1
        await asyncio.wait_for(ws.recv(), timeout=2.0)  # session.update
        await ws.send(
            json.dumps(
                {
                    "type": "error",
                    "error": {
                        "type": "insufficient_quota",
                        "code": "insufficient_quota",
                        "message": "You exceeded your current quota.",
                    },
                }
            )
        )
        await asyncio.sleep(0.5)

    async with websockets.serve(_openai_quota_err, "127.0.0.1", 0) as srv4:
        cfg4 = LiveOmniConfig(
            protocol="openai_realtime",
            url=_server_url(srv4),
            max_reconnects=3,
            reconnect_backoff_s=1.0,
            max_duration_s=10.0,
        )
        res4 = await LiveOmniSession(FastActor(seat), cfg4).run("Test OpenAI fatal error")

    assert res4.ok is False
    assert res4.reconnects == 0
    assert attempts_oa_err == 1
    assert res4.elapsed_s < 1.0
    assert res4.stop_reason == "quota_exhausted"


@pytest.mark.asyncio
async def test_live_session_memory_pin_crop_and_recall_and_privacy_mask():
    """memory_pin_crop + memory_recall injects recall sheet over WS, privacy mask runs on all frames, secrets scrubbed."""
    websockets = pytest.importorskip("websockets")
    seat = _InstrumentedSeat(frame_delay_s=0.002)
    actor = FastActor(seat)
    traces: list[dict[str, Any]] = []
    secret_key = "AIzaSySuperSecretLiveKey99999"

    mask_calls = 0

    def _paint_privacy_mask(jpeg_bytes: bytes, region: Any) -> bytes:
        nonlocal mask_calls
        mask_calls += 1
        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            rgb = im.convert("RGB")
        dr = ImageDraw.Draw(rgb)
        dr.rectangle((0, 0, 80, 60), fill=(255, 0, 255))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=92)
        return buf.getvalue()

    actor._apply_privacy_mask = _paint_privacy_mask  # type: ignore[method-assign]

    server_state: dict[str, Any] = {
        "video_jpegs": [],
        "recall_jpegs": [],
        "recall_texts": [],
        "tool_responses": {},
    }

    async def _handler(ws: Any) -> None:
        await asyncio.wait_for(ws.recv(), timeout=2.0)  # setup
        await ws.send(json.dumps({"setupComplete": {}}))

        got_video = asyncio.Event()
        got_recall_sheet = asyncio.Event()
        resp_events: dict[str, asyncio.Event] = {}

        async def _reader() -> None:
            async for raw in ws:
                msg = json.loads(raw)
                if "realtimeInput" in msg:
                    ri = msg["realtimeInput"]
                    assert "mediaChunks" not in ri
                    vid = ri.get("video")
                    if isinstance(vid, dict) and str(vid.get("mimeType", "")).startswith("image/jpeg"):
                        server_state["video_jpegs"].append(base64.b64decode(vid["data"]))
                        got_video.set()
                elif "clientContent" in msg:
                    for turn in msg["clientContent"].get("turns", []):
                        for part in turn.get("parts", []):
                            if "inlineData" in part and str(part["inlineData"].get("mimeType", "")).startswith(
                                "image/jpeg"
                            ):
                                server_state["recall_jpegs"].append(base64.b64decode(part["inlineData"]["data"]))
                                got_recall_sheet.set()
                            elif "text" in part and "Pinned Visual Memory" in str(part["text"]):
                                server_state["recall_texts"].append(str(part["text"]))
                elif "toolResponse" in msg:
                    for fr in msg["toolResponse"].get("functionResponses", []):
                        cid = str(fr.get("id") or "")
                        server_state["tool_responses"][cid] = fr["response"]
                        if cid in resp_events:
                            resp_events[cid].set()

        reader_task = asyncio.create_task(_reader())
        try:
            await asyncio.wait_for(got_video.wait(), timeout=2.0)

            async def _call(cid: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
                resp_events[cid] = asyncio.Event()
                await ws.send(
                    json.dumps({"toolCall": {"functionCalls": [{"id": cid, "name": name, "args": args}]}})
                )
                await asyncio.wait_for(resp_events[cid].wait(), timeout=2.0)
                return server_state["tool_responses"][cid]

            r_set = await _call("c1", "memory_set", {"key": "rule1", "value": "prefer magenta"})
            assert r_set["ok"] is True

            r_pin = await _call(
                "c2",
                "memory_pin_crop",
                {"key": "masked_corner", "box": [0, 0, 300, 300], "note": "redacted corner"},
            )
            assert r_pin["ok"] is True

            r_rec = await _call("c3", "memory_recall", {"keys": ["masked_corner"]})
            assert r_rec["ok"] is True and r_rec["injected"] is True
            assert r_rec["recalled_keys"] == ["masked_corner"]
            await asyncio.wait_for(got_recall_sheet.wait(), timeout=2.0)

            # Pin and delete a temporary key (both text and visual)
            await _call("c4", "memory_set", {"key": "temp_k", "value": "ephemeral"})
            await _call("c5", "memory_pin_crop", {"key": "temp_k", "box": [100, 100, 300, 300], "note": "tmp"})
            r_del = await _call("c6", "memory_delete", {"key": "temp_k"})
            assert r_del["ok"] is True and r_del["deleted_text"] is True and r_del["deleted_visual"] is True

            await _call("c7", "done", {"summary": "memory and privacy verified"})
        finally:
            reader_task.cancel()
            await asyncio.gather(reader_task, return_exceptions=True)

    async with websockets.serve(_handler, "127.0.0.1", 0) as server:
        # Include ?key=... in URL too to assert URL secret scrubbing in traces
        url_with_key = f"{_server_url(server)}/?key={secret_key}"
        cfg = LiveOmniConfig(
            protocol="gemini_live",
            url=url_with_key,
            api_key=secret_key,
            max_duration_s=10.0,
        )
        assert secret_key not in repr(cfg)
        bank = VisualMemoryBank(max_items=8)
        session = LiveOmniSession(actor, cfg, visual_memory=bank, trace_fn=traces.append)
        result = await session.run("Verify privacy masking and visual memory recall")

    assert result.ok is True and result.done is True
    assert result.memory == {"rule1": "prefer magenta"}
    assert result.visual_memory_keys == ["masked_corner"]
    assert mask_calls >= 1

    # Verify outbound video frame has privacy mask applied (magenta pixel at (10, 10))
    with Image.open(io.BytesIO(server_state["video_jpegs"][0])) as vid_im:
        r, g, b = vid_im.convert("RGB").getpixel((10, 10))
        assert r > 200 and g < 60 and b > 200, f"Outbound frame was not privacy-masked: {(r, g, b)}"

    # Verify recall sheet JPEG was transmitted over WS and contains the privacy-masked crop (magenta region)
    assert len(server_state["recall_jpegs"]) == 1
    assert any("masked_corner" in txt for txt in server_state["recall_texts"])
    with Image.open(io.BytesIO(server_state["recall_jpegs"][0])) as sheet_im:
        arr = np.asarray(sheet_im.convert("RGB"))
        magenta_pixels = int(np.sum((arr[:, :, 0] > 190) & (arr[:, :, 1] < 70) & (arr[:, :, 2] > 190)))
        assert magenta_pixels > 500, f"Recall sheet crop did not come from privacy-masked frame ({magenta_pixels} px)"

    # Verify API key never leaked into any trace event or error field
    all_trace_text = json.dumps(traces) + str(result.error or "")
    assert secret_key not in all_trace_text


@pytest.mark.asyncio
async def test_gemini_live_tool_call_cancellation_interrupts_motor():
    """Gemini Live toolCallCancellation mid-hold_and_track immediately interrupts motor and releases left button."""
    websockets = pytest.importorskip("websockets")
    seat = _InstrumentedSeat(frame_delay_s=0.004, with_release_all=True)
    actor = FastActor(seat)
    traces: list[dict[str, Any]] = []

    async def _handler(ws: Any) -> None:
        await asyncio.wait_for(ws.recv(), timeout=2.0)  # setup
        await ws.send(json.dumps({"setupComplete": {}}))

        resp_done = asyncio.Event()

        async def _reader() -> None:
            async for raw in ws:
                msg = json.loads(raw)
                if "toolResponse" in msg:
                    for fr in msg["toolResponse"].get("functionResponses", []):
                        if fr.get("id") == "call-done-after-cancel":
                            resp_done.set()

        reader_task = asyncio.create_task(_reader())
        try:
            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": "call-hold-cancel",
                                    "name": "act",
                                    "args": {
                                        "steps": [
                                            {
                                                "kind": "hold_and_track",
                                                "target": "@xy:500,500",
                                                "track_timeout_ms": 5000,
                                            }
                                        ],
                                        "replace": True,
                                    },
                                }
                            ]
                        }
                    }
                )
            )
            await asyncio.wait_for(seat.first_button_down.wait(), timeout=1.0)
            await asyncio.sleep(0.025)
            assert seat.total_held_buttons() == 1

            # Send Gemini Live toolCallCancellation for the running motor job
            await ws.send(json.dumps({"toolCallCancellation": {"ids": ["call-hold-cancel"]}}))

            # Verify motor releases left button promptly (<150ms)
            deadline = time.monotonic() + 0.25
            while seat.total_held_buttons() > 0 and time.monotonic() < deadline:
                await asyncio.sleep(0.005)
            assert seat.total_held_buttons() == 0, "toolCallCancellation did not release held mouse button"

            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": "call-done-after-cancel",
                                    "name": "done",
                                    "args": {"summary": "cancelled cleanly"},
                                }
                            ]
                        }
                    }
                )
            )
            await asyncio.wait_for(resp_done.wait(), timeout=2.0)
        finally:
            reader_task.cancel()
            await asyncio.gather(reader_task, return_exceptions=True)

    async with websockets.serve(_handler, "127.0.0.1", 0) as server:
        cfg = LiveOmniConfig(protocol="gemini_live", url=_server_url(server), max_duration_s=10.0)
        session = LiveOmniSession(actor, cfg, trace_fn=traces.append)
        result = await session.run("Cancel running hold via toolCallCancellation")

    assert result.ok is True and result.done is True
    assert result.barge_ins >= 1
    assert seat.total_held_buttons() == 0
    assert seat.total_held_keys() == 0
    assert not seat.had_negative_balance
    assert any(e["event"] == "live_barge_in" for e in traces)


@pytest.mark.asyncio
async def test_live_session_go_away_reconnects_and_releases_hold():
    """Gemini Live goAway releases active hold, reconnects within max_reconnects, and finishes cleanly."""
    websockets = pytest.importorskip("websockets")
    seat = _InstrumentedSeat(frame_delay_s=0.004, with_release_all=True)
    actor = FastActor(seat)
    conn_count = 0

    async def _handler(ws: Any) -> None:
        nonlocal conn_count
        conn_count += 1
        cur_conn = conn_count
        await asyncio.wait_for(ws.recv(), timeout=2.0)  # setup
        await ws.send(json.dumps({"setupComplete": {}}))

        if cur_conn == 1:
            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": "call-hold-goaway",
                                    "name": "act",
                                    "args": {
                                        "steps": [
                                            {
                                                "kind": "hold_and_track",
                                                "target": "@xy:500,500",
                                                "track_timeout_ms": 5000,
                                            }
                                        ],
                                        "replace": True,
                                    },
                                }
                            ]
                        }
                    }
                )
            )
            await asyncio.wait_for(seat.first_button_down.wait(), timeout=1.0)
            await ws.send(json.dumps({"goAway": {"timeLeft": "0s"}}))
            await ws.close(code=1012, reason="service restart")
        else:
            # Verify hold was already released before reconnect completed
            assert seat.total_held_buttons() == 0
            resp_done = asyncio.Event()

            async def _reader() -> None:
                async for raw in ws:
                    msg = json.loads(raw)
                    if "toolResponse" in msg:
                        for fr in msg["toolResponse"].get("functionResponses", []):
                            if fr.get("id") == "call-done-reconn":
                                resp_done.set()

            rt = asyncio.create_task(_reader())
            try:
                await ws.send(
                    json.dumps(
                        {
                            "toolCall": {
                                "functionCalls": [
                                    {
                                        "id": "call-done-reconn",
                                        "name": "done",
                                        "args": {"summary": "recovered after goAway"},
                                    }
                                ]
                            }
                        }
                    )
                )
                await asyncio.wait_for(resp_done.wait(), timeout=2.0)
            finally:
                rt.cancel()
                await asyncio.gather(rt, return_exceptions=True)

    async with websockets.serve(_handler, "127.0.0.1", 0) as server:
        cfg = LiveOmniConfig(
            protocol="gemini_live",
            url=_server_url(server),
            max_reconnects=2,
            reconnect_backoff_s=0.05,
            max_duration_s=10.0,
        )
        result = await LiveOmniSession(actor, cfg).run("Reconnect across goAway")

    assert result.ok is True and result.done is True
    assert result.reconnects == 1
    assert result.summary == "recovered after goAway"
    assert seat.total_held_buttons() == 0
    assert not seat.had_negative_balance


@pytest.mark.asyncio
async def test_lazy_websockets_import_raises_helpful_error(monkeypatch: pytest.MonkeyPatch):
    """Connecting without websockets installed raises a clear ImportError referencing seatbox[live]."""
    seat = _InstrumentedSeat(frame_delay_s=0.002)
    orig_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "websockets" or name.startswith("websockets."):
            raise ImportError("No module named 'websockets'")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    cfg = LiveOmniConfig(protocol="gemini_live", url="ws://127.0.0.1:9")
    session = LiveOmniSession(FastActor(seat), cfg)
    with pytest.raises(ImportError, match=r"seatbox\[live\]"):
        await session.run("Should fail with helpful ImportError")


def test_adapters_build_default_endpoints_and_scrub_keys():
    """Adapters construct default endpoints cleanly, respect model-aware modalities, resample 16->24kHz, and scrub keys."""
    g_cfg = LiveOmniConfig(protocol="gemini_live", api_key="SECRET_GEMINI_KEY")
    g_adapter = GeminiLiveAdapter()
    g_spec = g_adapter.build_connect_spec(g_cfg)
    assert "generativelanguage.googleapis.com" in g_spec.url
    assert "SECRET_GEMINI_KEY" in g_spec.url
    assert "SECRET_GEMINI_KEY" not in g_spec.sanitized_url

    # Query param parsing: ?monkey=1 does not trick key= detection; ?key=preset is preserved
    g_monkey = g_adapter.build_connect_spec(
        LiveOmniConfig(
            protocol="gemini_live",
            url="wss://generativelanguage.googleapis.com/ws/test?monkey=1",
            api_key="SECRET_GEMINI_KEY",
        )
    )
    assert "&key=SECRET_GEMINI_KEY" in g_monkey.url
    g_preset = g_adapter.build_connect_spec(
        LiveOmniConfig(
            protocol="gemini_live",
            url="wss://generativelanguage.googleapis.com/ws/test?key=ALREADY",
            api_key="SECRET_GEMINI_KEY",
        )
    )
    assert "SECRET_GEMINI_KEY" not in g_preset.url

    # Model-aware responseModalities default & override
    setup_native = g_adapter.build_setup_messages("g", "sys", g_cfg)[0]["setup"]
    assert setup_native["generationConfig"]["responseModalities"] == ["AUDIO"]
    assert setup_native["outputAudioTranscription"] == {}

    setup_text_model = g_adapter.build_setup_messages(
        "g", "sys", LiveOmniConfig(protocol="gemini_live", model="gemini-2.0-flash-live-001")
    )[0]["setup"]
    assert setup_text_model["generationConfig"]["responseModalities"] == ["TEXT"]
    assert "outputAudioTranscription" not in setup_text_model

    for live_audio_model in (
        "gemini-4-live",
        "gemini-3.8-live",
        "gemini-3.1-flash-live-preview",
    ):
        setup_live = g_adapter.build_setup_messages(
            "g", "sys", LiveOmniConfig(protocol="gemini_live", model=live_audio_model)
        )[0]["setup"]
        assert setup_live["generationConfig"]["responseModalities"] == ["AUDIO"], live_audio_model
        assert setup_live["outputAudioTranscription"] == {}, live_audio_model

    setup_robotics = g_adapter.build_setup_messages(
        "g", "sys", LiveOmniConfig(protocol="gemini_live", model="gemini-robotics-er-2-streaming-preview")
    )[0]["setup"]
    assert setup_robotics["generationConfig"]["responseModalities"] == ["TEXT"]
    assert "outputAudioTranscription" not in setup_robotics

    setup_override = g_adapter.build_setup_messages(
        "g",
        "sys",
        LiveOmniConfig(
            protocol="gemini_live",
            model="gemini-2.5-flash-native-audio-preview-09-2025",
            response_modalities=("TEXT",),
        ),
    )[0]["setup"]
    assert setup_override["generationConfig"]["responseModalities"] == ["TEXT"]
    assert "outputAudioTranscription" not in setup_override

    # Secret header scrubbing includes 'secret'
    cfg_sec = LiveOmniConfig(extra_headers={"X-Client-Secret": "super-secret-hdr-123"})
    assert "super-secret-hdr-123" in cfg_sec._secret_values()

    # OpenAI adapter endpoints and 16 kHz -> 24 kHz linear PCM resampling
    o_cfg = LiveOmniConfig(protocol="openai_realtime", api_key="SECRET_OPENAI_KEY")
    o_adapter = OpenAIRealtimeAdapter()
    o_spec = o_adapter.build_connect_spec(o_cfg)
    assert "api.openai.com/v1/realtime" in o_spec.url
    assert o_spec.headers.get("Authorization") == "Bearer SECRET_OPENAI_KEY"
    assert o_spec.headers.get("OpenAI-Beta") == "realtime=v1"
    assert "SECRET_OPENAI_KEY" not in o_spec.sanitized_url

    ramp_16k = struct.pack("<320h", *[i * 10 for i in range(320)])
    enc_24k = o_adapter.encode_audio_chunk(ramp_16k, 16000)
    raw_24k = base64.b64decode(enc_24k["audio"])
    assert len(raw_24k) == 960  # exact 1.5x bytes (480 samples)
    samples_24k = np.frombuffer(raw_24k, dtype="<i2")
    assert samples_24k[0] == 0 and samples_24k[-1] >= 3180
    # 24 kHz passthrough unchanged
    enc_pass = o_adapter.encode_audio_chunk(raw_24k, 24000)
    assert base64.b64decode(enc_pass["audio"]) == raw_24k
    assert LiveMotorController is not None


@pytest.mark.asyncio
async def test_stop_current_action_tool_and_normal_close_quota_reason():
    """stop_current_action interrupts hold cleanly with receipt; WS 1000 with quota reason fails fast."""
    websockets = pytest.importorskip("websockets")
    seat = _InstrumentedSeat(frame_delay_s=0.004, with_release_all=True)
    actor = FastActor(seat)
    stop_receipt: dict[str, Any] = {}

    async def _handler(ws: Any) -> None:
        await asyncio.wait_for(ws.recv(), timeout=2.0)  # setup
        await ws.send(json.dumps({"setupComplete": {}}))
        resp_events: dict[str, asyncio.Event] = {}

        async def _reader() -> None:
            async for raw in ws:
                msg = json.loads(raw)
                if "toolResponse" in msg:
                    for fr in msg["toolResponse"].get("functionResponses", []):
                        cid = str(fr.get("id") or "")
                        stop_receipt[cid] = fr["response"]
                        if cid in resp_events:
                            resp_events[cid].set()

        rt = asyncio.create_task(_reader())
        try:
            resp_events["h1"] = asyncio.Event()
            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": "h1",
                                    "name": "act",
                                    "args": {
                                        "steps": [
                                            {
                                                "kind": "hold_and_track",
                                                "target": "@xy:500,500",
                                                "track_timeout_ms": 5000,
                                            }
                                        ],
                                        "replace": True,
                                    },
                                }
                            ]
                        }
                    }
                )
            )
            await asyncio.wait_for(resp_events["h1"].wait(), timeout=2.0)
            await asyncio.wait_for(seat.first_button_down.wait(), timeout=1.0)
            assert seat.total_held_buttons() == 1

            resp_events["s1"] = asyncio.Event()
            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {"id": "s1", "name": "stop_current_action", "args": {"reason": "user_said_stop"}}
                            ]
                        }
                    }
                )
            )
            await asyncio.wait_for(resp_events["s1"].wait(), timeout=2.0)
            assert seat.total_held_buttons() == 0

            # Close with 1000 carrying quota reason (ConnectionClosedOK path)
            await ws.close(code=1000, reason="quota exhausted on session")
        finally:
            rt.cancel()
            await asyncio.gather(rt, return_exceptions=True)

    async with websockets.serve(_handler, "127.0.0.1", 0) as server:
        cfg = LiveOmniConfig(
            protocol="gemini_live",
            url=_server_url(server),
            max_reconnects=3,
            reconnect_backoff_s=1.0,
            max_duration_s=10.0,
        )
        res = await LiveOmniSession(actor, cfg).run("Stop action then quota close")

    assert stop_receipt["s1"]["interrupted"] is True
    assert stop_receipt["s1"]["released"] is True
    assert stop_receipt["s1"]["latency_ms"] < 50.0
    assert res.ok is False
    assert res.stop_reason == "quota_exhausted"
    assert res.reconnects == 0
    assert res.elapsed_s < 1.0
    assert seat.total_held_buttons() == 0



@pytest.mark.asyncio
async def test_openai_realtime_response_create_cadence_and_bounded_image_context():
    """OpenAI Realtime emits response.create after first frame & idle deltas, and bounds retained image items."""
    websockets = pytest.importorskip("websockets")
    seat = _InstrumentedSeat(frame_delay_s=0.002)
    actor = FastActor(seat)

    def _set_seat_frame(color: tuple[int, int, int]) -> None:
        im = Image.new("RGB", (seat.width, seat.height), color)
        seat._rgb = np.asarray(im, dtype=np.uint8)
        seat._jpeg = _encode_jpeg(seat._rgb)

    _set_seat_frame((20, 20, 20))

    active_frame_ids: set[str] = set()
    active_recall_ids: set[str] = set()
    deleted_ids: list[str] = []
    max_concurrent_frames = 0
    max_concurrent_recalls = 0
    response_creates = 0
    frame_events: list[asyncio.Event] = [asyncio.Event() for _ in range(7)]
    frame_idx = 0
    resp_create_events: list[asyncio.Event] = [asyncio.Event() for _ in range(6)]
    rc_idx = 0
    tool_outputs: dict[str, dict[str, Any]] = {}
    tool_ev: dict[str, asyncio.Event] = {}

    async def _handler(ws: Any) -> None:
        nonlocal max_concurrent_frames, max_concurrent_recalls, response_creates, frame_idx, rc_idx

        async def _reader() -> None:
            nonlocal max_concurrent_frames, max_concurrent_recalls, response_creates, frame_idx, rc_idx
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "conversation.item.create":
                    item = msg.get("item", {})
                    iid = str(item.get("id") or "")
                    if item.get("type") == "function_call_output":
                        cid = str(item.get("call_id") or "")
                        tool_outputs[cid] = json.loads(item.get("output") or "{}")
                        if cid in tool_ev:
                            tool_ev[cid].set()
                    elif item.get("type") == "message":
                        has_img = any(p.get("type") == "input_image" for p in item.get("content", []))
                        if has_img and iid.startswith("img_f_"):
                            active_frame_ids.add(iid)
                            max_concurrent_frames = max(max_concurrent_frames, len(active_frame_ids))
                            if frame_idx < len(frame_events):
                                frame_events[frame_idx].set()
                            frame_idx += 1
                        elif has_img and iid.startswith("img_r_"):
                            active_recall_ids.add(iid)
                            max_concurrent_recalls = max(max_concurrent_recalls, len(active_recall_ids))
                elif mtype == "conversation.item.delete":
                    del_id = str(msg.get("item_id") or "")
                    deleted_ids.append(del_id)
                    active_frame_ids.discard(del_id)
                    active_recall_ids.discard(del_id)
                elif mtype == "response.create":
                    response_creates += 1
                    if rc_idx < len(resp_create_events):
                        resp_create_events[rc_idx].set()
                    rc_idx += 1

        rt = asyncio.create_task(_reader())
        try:
            # 1) First frame immediately triggers response.create (silent visual task)
            await asyncio.wait_for(frame_events[0].wait(), timeout=2.0)
            await asyncio.wait_for(resp_create_events[0].wait(), timeout=2.0)
            assert response_creates == 1

            # 2) While response is in-flight, visual deltas send frames WITHOUT duplicate response.create
            await ws.send(json.dumps({"type": "response.created", "response": {"id": "r1"}}))
            _set_seat_frame((230, 40, 40))
            await asyncio.wait_for(frame_events[1].wait(), timeout=2.0)
            await asyncio.sleep(0.05)
            assert response_creates == 1, "Must not emit response.create while response_in_flight"

            # 3) Server finishes response -> significant visual delta triggers a new response.create
            await ws.send(json.dumps({"type": "response.done", "response": {"id": "r1"}}))
            await asyncio.sleep(0.16)
            _set_seat_frame((40, 230, 40))
            await asyncio.wait_for(frame_events[2].wait(), timeout=2.0)
            await asyncio.wait_for(resp_create_events[1].wait(), timeout=2.0)
            assert response_creates == 2

            # 4) Send additional frames so total >= 6 -> verify conversation.item.delete bounds to <= 4
            colors = [(40, 40, 230), (230, 230, 40), (230, 40, 230), (40, 230, 230)]
            for idx, col in enumerate(colors, start=3):
                _set_seat_frame(col)
                await asyncio.wait_for(frame_events[idx].wait(), timeout=2.0)

            # 5) Pin a crop and recall twice -> second recall deletes first recall item ID
            async def _oa_call(cid: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
                tool_ev[cid] = asyncio.Event()
                await ws.send(
                    json.dumps(
                        {
                            "type": "response.function_call_arguments.done",
                            "call_id": cid,
                            "name": name,
                            "arguments": json.dumps(args),
                        }
                    )
                )
                await asyncio.wait_for(tool_ev[cid].wait(), timeout=2.0)
                return tool_outputs[cid]

            r_pin = await _oa_call("oa_pin", "memory_pin_crop", {"key": "k1", "box": [0, 0, 500, 500], "note": "c"})
            assert r_pin["ok"] is True
            r_rec1 = await _oa_call("oa_rec1", "memory_recall", {"keys": ["k1"]})
            assert r_rec1["ok"] is True and r_rec1["injected"] is True
            r_rec2 = await _oa_call("oa_rec2", "memory_recall", {"keys": ["k1"]})
            assert r_rec2["ok"] is True and r_rec2["injected"] is True

            await _oa_call("oa_done", "done", {"summary": "bounded context ok"})
        finally:
            rt.cancel()
            await asyncio.gather(rt, return_exceptions=True)

    async with websockets.serve(_handler, "127.0.0.1", 0) as server:
        cfg = LiveOmniConfig(
            protocol="openai_realtime",
            url=_server_url(server),
            fps_static=4.0,
            fps_active=20.0,
            motion_threshold=0.05,
            max_duration_s=10.0,
        )
        session = LiveOmniSession(actor, cfg)
        assert isinstance(session.adapter, OpenAIRealtimeAdapter)
        session.adapter.response_create_min_interval_s = 0.12
        result = await session.run("Observe screen updates")

    assert result.ok is True and result.done is True
    assert max_concurrent_frames <= 4
    assert max_concurrent_recalls <= 1
    assert any(d.startswith("img_f_") for d in deleted_ids)
    assert any(d.startswith("img_r_") for d in deleted_ids)


@pytest.mark.asyncio
async def test_cross_thread_pcm_delivery_from_os_thread():
    """PCM chunks delivered from a real OS threading.Thread arrive cleanly over Gemini Live WS."""
    websockets = pytest.importorskip("websockets")
    seat = _InstrumentedSeat(frame_delay_s=0.004)
    actor = FastActor(seat)
    audio = _FakeAudioTranscriber()
    chunks_to_send = [struct.pack("<160h", *[(i + c * 10) for i in range(160)]) for c in range(4)]
    received_pcm: list[bytes] = []

    async def _handler(ws: Any) -> None:
        await asyncio.wait_for(ws.recv(), timeout=2.0)  # setup
        await ws.send(json.dumps({"setupComplete": {}}))

        got_all = asyncio.Event()
        got_done = asyncio.Event()

        async def _reader() -> None:
            async for raw in ws:
                msg = json.loads(raw)
                if "realtimeInput" in msg and "audio" in msg["realtimeInput"]:
                    received_pcm.append(base64.b64decode(msg["realtimeInput"]["audio"]["data"]))
                    if len(received_pcm) >= len(chunks_to_send):
                        got_all.set()
                elif "toolResponse" in msg:
                    for fr in msg["toolResponse"].get("functionResponses", []):
                        if fr.get("id") == "done-thread":
                            got_done.set()

        rt = asyncio.create_task(_reader())
        try:
            def _os_audio_thread() -> None:
                for ch in chunks_to_send:
                    audio.push_pcm(ch)
                    time.sleep(0.01)

            t = threading.Thread(target=_os_audio_thread, daemon=True)
            t.start()
            await asyncio.wait_for(got_all.wait(), timeout=2.0)
            t.join(timeout=1.0)

            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {"id": "done-thread", "name": "done", "args": {"summary": "audio thread ok"}}
                            ]
                        }
                    }
                )
            )
            await asyncio.wait_for(got_done.wait(), timeout=2.0)
        finally:
            rt.cancel()
            await asyncio.gather(rt, return_exceptions=True)

    async with websockets.serve(_handler, "127.0.0.1", 0) as server:
        cfg = LiveOmniConfig(protocol="gemini_live", url=_server_url(server), max_duration_s=10.0)
        res = await LiveOmniSession(actor, cfg, audio_transcriber=audio).run("Stream audio from OS thread")

    assert res.ok is True and res.done is True
    assert received_pcm == chunks_to_send


@pytest.mark.asyncio
async def test_safety_guard_blocks_act_without_interrupting_safe_active_job():
    """Pre-submit ActionSafetyGuard blocks destructive act calls without interrupting an active safe job."""
    websockets = pytest.importorskip("websockets")
    seat = _InstrumentedSeat(frame_delay_s=0.004)
    actor = FastActor(seat)
    tool_resps: dict[str, dict[str, Any]] = {}
    resp_evs: dict[str, asyncio.Event] = {}

    async def _handler(ws: Any) -> None:
        await asyncio.wait_for(ws.recv(), timeout=2.0)
        await ws.send(json.dumps({"setupComplete": {}}))

        async def _reader() -> None:
            async for raw in ws:
                msg = json.loads(raw)
                if "toolResponse" in msg:
                    for fr in msg["toolResponse"].get("functionResponses", []):
                        cid = str(fr.get("id") or "")
                        tool_resps[cid] = fr["response"]
                        if cid in resp_evs:
                            resp_evs[cid].set()

        rt = asyncio.create_task(_reader())
        try:
            async def _call(cid: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
                resp_evs[cid] = asyncio.Event()
                await ws.send(json.dumps({"toolCall": {"functionCalls": [{"id": cid, "name": name, "args": args}]}}))
                await asyncio.wait_for(resp_evs[cid].wait(), timeout=2.0)
                return tool_resps[cid]

            # Start safe hold_and_track job
            r_hold = await _call(
                "safe-hold",
                "act",
                {"steps": [{"kind": "hold_and_track", "target": "@xy:500,500", "track_timeout_ms": 5000}]},
            )
            assert r_hold["ok"] is True
            await asyncio.wait_for(seat.first_button_down.wait(), timeout=1.0)
            assert seat.total_held_buttons() == 1

            # Attempt destructive click (target), destructive fill_many value, and destructive cue
            r_blk_target = await _call(
                "blk-target",
                "act",
                {"steps": [{"kind": "click", "target": "Delete Account"}], "replace": True},
            )
            assert r_blk_target["ok"] is False
            assert r_blk_target["error"] == "blocked_safety"
            assert r_blk_target["review_prompt"]["status"] == "review_required"
            assert seat.total_held_buttons() == 1, "Blocked act must NOT interrupt running safe job"

            r_blk_field = await _call(
                "blk-field",
                "act",
                {"steps": [{"kind": "fill_many", "fields": [["Command", "wipe disk"]]}], "replace": True},
            )
            assert r_blk_field["ok"] is False and r_blk_field["error"] == "blocked_safety"
            assert seat.total_held_buttons() == 1

            r_blk_cue = await _call(
                "blk-cue",
                "act",
                {
                    "steps": [
                        {
                            "kind": "watch_trigger",
                            "cues": [{"watch_box": [10, 10, 50, 50], "target": "Confirm Order"}],
                        }
                    ],
                    "replace": True,
                },
            )
            assert r_blk_cue["ok"] is False and r_blk_cue["error"] == "blocked_safety"
            assert seat.total_held_buttons() == 1

            await _call("done-safe", "done", {"summary": "safety preserved active hold"})
        finally:
            rt.cancel()
            await asyncio.gather(rt, return_exceptions=True)

    async with websockets.serve(_handler, "127.0.0.1", 0) as server:
        cfg = LiveOmniConfig(protocol="gemini_live", url=_server_url(server), max_duration_s=10.0)
        # Default actor.safety guard (no custom safety_guard passed) must be enforced pre-submit!
        session = LiveOmniSession(actor, cfg)
        res = await session.run("Hold safely and refuse destructive clicks")

    assert res.ok is True and res.done is True
    assert seat.total_held_buttons() == 0
    assert not seat.had_negative_balance


@pytest.mark.asyncio
async def test_malformed_json_tool_arguments_rejected_cleanly():
    """Malformed JSON tool arguments on done and act return invalid_json_arguments without executing."""
    websockets = pytest.importorskip("websockets")
    seat = _InstrumentedSeat(frame_delay_s=0.002)
    actor = FastActor(seat)
    tool_outputs: dict[str, dict[str, Any]] = {}
    tool_evs: dict[str, asyncio.Event] = {}

    async def _handler(ws: Any) -> None:
        async def _reader() -> None:
            async for raw in ws:
                msg = json.loads(raw)
                if msg.get("type") == "conversation.item.create":
                    item = msg.get("item", {})
                    if item.get("type") == "function_call_output":
                        cid = str(item.get("call_id") or "")
                        tool_outputs[cid] = json.loads(item.get("output") or "{}")
                        if cid in tool_evs:
                            tool_evs[cid].set()

        rt = asyncio.create_task(_reader())
        try:
            async def _send_raw_fc(cid: str, name: str, raw_args: str) -> dict[str, Any]:
                tool_evs[cid] = asyncio.Event()
                await ws.send(
                    json.dumps(
                        {
                            "type": "response.function_call_arguments.done",
                            "call_id": cid,
                            "name": name,
                            "arguments": raw_args,
                        }
                    )
                )
                await asyncio.wait_for(tool_evs[cid].wait(), timeout=2.0)
                return tool_outputs[cid]

            r_bad_done = await _send_raw_fc("bad-done", "done", "{not valid json")
            assert r_bad_done == {"ok": False, "error": "invalid_json_arguments"}

            r_bad_act = await _send_raw_fc("bad-act", "act", "[broken")
            assert r_bad_act == {"ok": False, "error": "invalid_json_arguments"}
            assert seat.events == [], "Malformed act must not dispatch motor inputs"

            r_ok_done = await _send_raw_fc("good-done", "done", json.dumps({"summary": "clean finish"}))
            assert r_ok_done["ok"] is True and r_ok_done["done"] is True
        finally:
            rt.cancel()
            await asyncio.gather(rt, return_exceptions=True)

    async with websockets.serve(_handler, "127.0.0.1", 0) as server:
        cfg = LiveOmniConfig(protocol="openai_realtime", url=_server_url(server), max_duration_s=10.0)
        res = await LiveOmniSession(actor, cfg).run("Reject bad JSON arguments")

    assert res.ok is True and res.done is True
    assert res.summary == "clean finish"


@pytest.mark.asyncio
async def test_caller_owned_motor_survives_run_and_session_reusable():
    """Caller-owned LiveMotorController stays open after run() & close(); owned session is reusable across runs."""
    websockets = pytest.importorskip("websockets")
    seat = _InstrumentedSeat(frame_delay_s=0.002)
    actor = FastActor(seat)
    run_counter = 0

    async def _handler(ws: Any) -> None:
        nonlocal run_counter
        run_counter += 1
        cur = run_counter
        await asyncio.wait_for(ws.recv(), timeout=2.0)  # setup
        await ws.send(json.dumps({"setupComplete": {}}))
        resp_evs: dict[str, asyncio.Event] = {}

        async def _reader() -> None:
            async for raw in ws:
                msg = json.loads(raw)
                if "toolResponse" in msg:
                    for fr in msg["toolResponse"].get("functionResponses", []):
                        cid = str(fr.get("id") or "")
                        if cid in resp_evs:
                            resp_evs[cid].set()

        rt = asyncio.create_task(_reader())
        try:
            resp_evs[f"act-{cur}"] = asyncio.Event()
            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": f"act-{cur}",
                                    "name": "act",
                                    "args": {"steps": [{"kind": "click", "target": "@xy:500,500"}]},
                                }
                            ]
                        }
                    }
                )
            )
            await asyncio.wait_for(resp_evs[f"act-{cur}"].wait(), timeout=2.0)
            await asyncio.sleep(0.03)

            resp_evs[f"done-{cur}"] = asyncio.Event()
            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {"id": f"done-{cur}", "name": "done", "args": {"summary": f"run {cur} ok"}}
                            ]
                        }
                    }
                )
            )
            await asyncio.wait_for(resp_evs[f"done-{cur}"].wait(), timeout=2.0)
        finally:
            rt.cancel()
            await asyncio.gather(rt, return_exceptions=True)

    async with websockets.serve(_handler, "127.0.0.1", 0) as server:
        cfg = LiveOmniConfig(protocol="gemini_live", url=_server_url(server), max_duration_s=10.0)

        # Part A: Caller-owned motor remains open & usable after session.run() and session.close()
        caller_motor = LiveMotorController(actor)
        sess_ext = LiveOmniSession(actor, cfg, motor=caller_motor)
        r_ext = await sess_ext.run("External motor run")
        assert r_ext.ok is True and r_ext.done is True
        assert caller_motor.active_state()["closed"] is False
        await sess_ext.close()
        assert caller_motor.active_state()["closed"] is False
        job_id = await caller_motor.submit([ActorStep(kind="click", target="@xy:400,400")])
        assert job_id.startswith("motor-")
        await caller_motor.wait_current(timeout=2.0)
        await caller_motor.close("caller_done")

        # Part B: Session owning its motor can execute 2 consecutive runs, then close() closes its motor
        sess_owned = LiveOmniSession(actor, cfg)
        r1 = await sess_owned.run("Owned run 1")
        r2 = await sess_owned.run("Owned run 2")
        assert r1.ok is True and r1.done is True
        assert r2.ok is True and r2.done is True
        assert sess_owned.motor.active_state()["closed"] is False
        await sess_owned.close()
        assert sess_owned.motor.active_state()["closed"] is True


@pytest.mark.asyncio
async def test_batched_memory_pin_crop_and_recall_execute_in_order():
    """Batched [memory_pin_crop, memory_recall] in one toolCall message executes strictly in arrival order."""
    websockets = pytest.importorskip("websockets")
    seat = _InstrumentedSeat(frame_delay_s=0.015)
    actor = FastActor(seat)
    response_order: list[str] = []
    tool_resps: dict[str, dict[str, Any]] = {}
    got_recall_img = asyncio.Event()
    got_done = asyncio.Event()

    async def _handler(ws: Any) -> None:
        await asyncio.wait_for(ws.recv(), timeout=2.0)
        await ws.send(json.dumps({"setupComplete": {}}))

        async def _reader() -> None:
            async for raw in ws:
                msg = json.loads(raw)
                if "clientContent" in msg:
                    for turn in msg["clientContent"].get("turns", []):
                        for part in turn.get("parts", []):
                            if "inlineData" in part:
                                got_recall_img.set()
                elif "toolResponse" in msg:
                    for fr in msg["toolResponse"].get("functionResponses", []):
                        cid = str(fr.get("id") or "")
                        response_order.append(cid)
                        tool_resps[cid] = fr["response"]
                        if cid == "b-done":
                            got_done.set()

        rt = asyncio.create_task(_reader())
        try:
            # Send pin_crop + recall + done in a single batched Gemini toolCall message
            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": "b-pin",
                                    "name": "memory_pin_crop",
                                    "args": {"key": "badge", "box": [100, 100, 400, 400], "note": "orange"},
                                },
                                {
                                    "id": "b-rec",
                                    "name": "memory_recall",
                                    "args": {"keys": ["badge"]},
                                },
                                {
                                    "id": "b-done",
                                    "name": "done",
                                    "args": {"summary": "batched order verified"},
                                },
                            ]
                        }
                    }
                )
            )
            await asyncio.wait_for(got_done.wait(), timeout=3.0)
            await asyncio.wait_for(got_recall_img.wait(), timeout=2.0)
        finally:
            rt.cancel()
            await asyncio.gather(rt, return_exceptions=True)

    async with websockets.serve(_handler, "127.0.0.1", 0) as server:
        cfg = LiveOmniConfig(protocol="gemini_live", url=_server_url(server), max_duration_s=10.0)
        res = await LiveOmniSession(actor, cfg).run("Pin then recall in one batch")

    assert res.ok is True and res.done is True
    assert response_order == ["b-pin", "b-rec", "b-done"]
    assert tool_resps["b-pin"]["ok"] is True
    assert tool_resps["b-rec"]["ok"] is True
    assert tool_resps["b-rec"]["recalled_keys"] == ["badge"]
    assert tool_resps["b-rec"]["injected"] is True


@pytest.mark.asyncio
async def test_max_duration_respected_against_hanging_close_and_releases_motor_first(
    monkeypatch: pytest.MonkeyPatch,
):
    """Against a peer that ignores WS Close frames, motor releases BEFORE ws.close() and max_duration_s stays bounded."""
    websockets = pytest.importorskip("websockets")
    seat = _InstrumentedSeat(frame_delay_s=0.004, with_release_all=True)
    actor = FastActor(seat)
    ws_close_started_at: list[float] = []
    peer_hold_sockets: list[asyncio.StreamWriter] = []

    def _ws_server_frame(payload_text: str) -> bytes:
        data = payload_text.encode("utf-8")
        n = len(data)
        if n < 126:
            hdr = bytes([0x81, n])
        elif n < 65536:
            hdr = struct.pack("!BBH", 0x81, 126, n)
        else:
            hdr = struct.pack("!BBQ", 0x81, 127, n)
        return hdr + data

    async def _raw_hanging_peer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        peer_hold_sockets.append(writer)
        try:
            req_bytes = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=2.0)
            key = ""
            for line in req_bytes.decode("latin1").split("\r\n"):
                if line.lower().startswith("sec-websocket-key:"):
                    key = line.split(":", 1)[1].strip()
                    break
            accept = base64.b64encode(
                hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
            ).decode("ascii")
            resp = (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
            )
            writer.write(resp.encode("ascii"))
            await writer.drain()

            # Wait briefly for setup frame, send setupComplete + long hold_and_track, then NEVER respond to Close
            await asyncio.sleep(0.02)
            writer.write(_ws_server_frame(json.dumps({"setupComplete": {}})))
            writer.write(
                _ws_server_frame(
                    json.dumps(
                        {
                            "toolCall": {
                                "functionCalls": [
                                    {
                                        "id": "hold-hang",
                                        "name": "act",
                                        "args": {
                                            "steps": [
                                                {
                                                    "kind": "hold_and_track",
                                                    "target": "@xy:500,500",
                                                    "track_timeout_ms": 5000,
                                                }
                                            ],
                                            "replace": True,
                                        },
                                    }
                                ]
                            }
                        }
                    )
                )
            )
            await writer.drain()
            # Hang indefinitely, ignoring all inbound frames including WS Close frames
            await asyncio.sleep(30.0)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    orig_connect = websockets.connect

    @functools.wraps(orig_connect)
    async def _spied_connect(*args: Any, **kwargs: Any) -> Any:
        ws = await orig_connect(*args, **kwargs)
        orig_close = ws.close

        async def _spied_close(*c_args: Any, **c_kwargs: Any) -> Any:
            ws_close_started_at.append(time.monotonic())
            return await orig_close(*c_args, **c_kwargs)

        ws.close = _spied_close  # type: ignore[method-assign]
        return ws

    monkeypatch.setattr(websockets, "connect", _spied_connect)

    raw_srv = await asyncio.start_server(_raw_hanging_peer, "127.0.0.1", 0)
    try:
        host, port = raw_srv.sockets[0].getsockname()[:2]
        cfg = LiveOmniConfig(
            protocol="gemini_live",
            url=f"ws://{host}:{port}",
            max_reconnects=0,
            max_duration_s=0.35,
        )
        t0 = time.monotonic()
        res = await LiveOmniSession(actor, cfg).run("Hold then timeout against hanging close")
        wall_s = time.monotonic() - t0
    finally:
        for w in peer_hold_sockets:
            w.close()
        raw_srv.close()
        await raw_srv.wait_closed()

    assert res.ok is False
    assert res.stop_reason == "timeout"
    assert wall_s < 1.8, f"Hanging peer Close stalled teardown for {wall_s:.2f}s"
    assert seat.total_held_buttons() == 0
    assert seat.total_held_keys() == 0
    assert not seat.had_negative_balance
    assert ws_close_started_at, "Expected ws.close() to be invoked"

    # Verify button release happened STRICTLY BEFORE ws.close() was called!
    release_times = [
        ts
        for ts, kind, val in seat.events
        if (kind == "button" and val == ("left", False)) or kind == "release_all"
    ]
    assert release_times, "Expected button release or release_all event"
    assert min(release_times) <= ws_close_started_at[0], (
        f"Motor release ({min(release_times):.4f}) happened AFTER ws.close() ({ws_close_started_at[0]:.4f})"
    )


class _NativeWaylandLiveSeat(_InstrumentedSeat):
    """NativeWaylandClient-faithful mock: aborts proc=None on CancelledError during capture_raw/key."""

    def __init__(self, *, frame_delay_s: float = 0.03, key_down_delay_s: float = 0.0) -> None:
        super().__init__(frame_delay_s=frame_delay_s, with_release_all=True)
        self.proc: Any = SimpleNamespace(returncode=None, pid=2001)
        self.start_calls: int = 0
        self.abort_proc_calls: int = 0
        self.key_down_delay_s: float = key_down_delay_s
        self.in_capture_raw = asyncio.Event()
        self.first_key_down = asyncio.Event()

    async def start(self) -> dict[str, Any]:
        self.start_calls += 1
        self.proc = SimpleNamespace(returncode=None, pid=2001 + self.start_calls)
        return {"ok": True}

    def _abort_proc(self) -> None:
        self.abort_proc_calls += 1
        self.proc = None
        for b in list(self.held_buttons):
            self.held_buttons[b] = 0
        for k in list(self.held_keys):
            self.held_keys[k] = 0
        self.held_mods = 0

    def _require_proc(self) -> None:
        if self.proc is None or getattr(self.proc, "returncode", None) is not None:
            raise RuntimeError("seatbox_wl process is not running")

    async def capture_raw(self, scale: float = 1.0) -> RawFrame:
        self._require_proc()
        self.in_capture_raw.set()
        try:
            return await super().capture_raw(scale=scale)
        except asyncio.CancelledError:
            self._abort_proc()
            raise

    async def move_abs(self, x: int, y: int) -> None:
        self._require_proc()
        await super().move_abs(x, y)

    async def button(self, name: str, down: bool) -> None:
        self._require_proc()
        await super().button(name, down)

    async def key(self, code: int, down: bool) -> None:
        self._require_proc()
        try:
            await super().key(code, down)
            if down:
                self.first_key_down.set()
                if self.key_down_delay_s > 0.0:
                    await asyncio.sleep(self.key_down_delay_s)
        except asyncio.CancelledError:
            self._abort_proc()
            raise

    async def modifiers(self, mask: int) -> None:
        self._require_proc()
        await super().modifiers(mask)


@pytest.mark.asyncio
async def test_wayland_client_survives_goaway_reconnect_done_and_recovers_after_interrupt():
    """Cooperative video_task drain preserves proc on goAway/done; mid-key cancel auto-recovers & survives for reuse."""
    websockets = pytest.importorskip("websockets")
    seat = _NativeWaylandLiveSeat(frame_delay_s=0.035, key_down_delay_s=0.09)
    actor = FastActor(seat)
    motor = LiveMotorController(actor, cooperative_grace_s=0.005, release_timeout_s=0.12)
    conn_num = 0
    conn2_frames_before_stop = 0
    conn2_frames_after_stop = 0
    stop_done_flag = False
    tool_resps: dict[str, dict[str, Any]] = {}

    async def _handler(ws: Any) -> None:
        nonlocal conn_num, conn2_frames_before_stop, conn2_frames_after_stop, stop_done_flag
        conn_num += 1
        cur_conn = conn_num
        await asyncio.wait_for(ws.recv(), timeout=2.0)  # setup
        await ws.send(json.dumps({"setupComplete": {}}))

        got_first_frame = asyncio.Event()
        got_post_stop_frame = asyncio.Event()
        resp_evs: dict[str, asyncio.Event] = {}

        async def _reader() -> None:
            nonlocal conn2_frames_before_stop, conn2_frames_after_stop
            async for raw in ws:
                msg = json.loads(raw)
                if "realtimeInput" in msg and "video" in msg["realtimeInput"]:
                    got_first_frame.set()
                    if cur_conn == 2:
                        if stop_done_flag:
                            conn2_frames_after_stop += 1
                            got_post_stop_frame.set()
                        else:
                            conn2_frames_before_stop += 1
                elif "toolResponse" in msg:
                    for fr in msg["toolResponse"].get("functionResponses", []):
                        cid = str(fr.get("id") or "")
                        tool_resps[cid] = fr["response"]
                        if cid in resp_evs:
                            resp_evs[cid].set()

        rt = asyncio.create_task(_reader())
        try:
            await asyncio.wait_for(got_first_frame.wait(), timeout=2.0)
            if cur_conn == 1:
                # Wait until capture_raw() is actively in-flight, then trigger goAway reconnect
                seat.in_capture_raw.clear()
                await asyncio.wait_for(seat.in_capture_raw.wait(), timeout=2.0)
                await ws.send(json.dumps({"goAway": {"timeLeft": "0s"}}))
                await asyncio.sleep(0.1)
                return

            # Connection 2: start slow type_text, then stop_current_action to force mid-key proc abort
            async def _call(cid: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
                resp_evs[cid] = asyncio.Event()
                await ws.send(
                    json.dumps({"toolCall": {"functionCalls": [{"id": cid, "name": name, "args": args}]}})
                )
                await asyncio.wait_for(resp_evs[cid].wait(), timeout=2.0)
                return tool_resps[cid]

            r_act = await _call(
                "c-type",
                "act",
                {"steps": [{"kind": "type_text", "text": "XYZ", "instant_paste": False}], "replace": True},
            )
            assert r_act["ok"] is True
            await asyncio.wait_for(seat.first_key_down.wait(), timeout=1.0)

            r_stop = await _call("c-stop", "stop_current_action", {"reason": "barge_stop"})
            assert r_stop["ok"] is True and r_stop["interrupted"] is True
            stop_done_flag = True

            # Verify video pump continues streaming frames AFTER proc was killed & auto-recovered!
            await asyncio.wait_for(got_post_stop_frame.wait(), timeout=2.0)

            # Wait until capture_raw() is actively in-flight again, then call done
            seat.in_capture_raw.clear()
            await asyncio.wait_for(seat.in_capture_raw.wait(), timeout=2.0)
            r_done = await _call("c-done", "done", {"summary": "survived goAway, stop recovery, and done"})
            assert r_done["ok"] is True and r_done["done"] is True
        finally:
            rt.cancel()
            await asyncio.gather(rt, return_exceptions=True)

    async with websockets.serve(_handler, "127.0.0.1", 0) as server:
        cfg = LiveOmniConfig(
            protocol="gemini_live",
            url=_server_url(server),
            fps_static=12.0,
            fps_active=12.0,
            max_reconnects=2,
            reconnect_backoff_s=0.05,
            max_duration_s=10.0,
        )
        session = LiveOmniSession(actor, cfg, motor=motor)
        res = await session.run("Verify Wayland survival and recovery")

    assert res.ok is True and res.done is True
    assert res.reconnects == 1
    assert conn2_frames_before_stop >= 1
    assert conn2_frames_after_stop >= 1
    # Exactly 1 abort_proc from forced mid-key stop_current_action; ZERO aborts from goAway or done!
    assert seat.abort_proc_calls == 1
    assert seat.start_calls == 1
    assert seat.proc is not None

    # Caller/MCP reuse after session.run() succeeds immediately without manual restart
    reuse_frame = await seat.capture_raw(scale=1.0)
    assert reuse_frame.width == seat.width
    reuse_res = await actor.run_chunk([ActorStep("click", target="@xy:500,500")])
    assert reuse_res.ok is True
    await motor.close("test_done")


@pytest.mark.asyncio
async def test_overlay_client_self_masked_concurrent_refcounting_and_explicit_hide_show():
    """Concurrent overlay.self_masked() refcounts HIDE (0->1) and SHOW (1->0) and stays consistent with hide/show."""
    oc = OverlayClient(binary="/nonexistent")
    oc._proc = SimpleNamespace(returncode=None)  # type: ignore[assignment]
    sent: list[tuple[str, bool]] = []

    async def _fake_send(cmd: str, *, wait_ack: bool = False) -> None:
        await asyncio.sleep(0.01)
        sent.append((cmd, wait_ack))

    oc._send = _fake_send  # type: ignore[method-assign]

    a_inside = asyncio.Event()
    b_inside = asyncio.Event()
    a_can_exit = asyncio.Event()
    b_can_exit = asyncio.Event()

    async def _task_a() -> None:
        async with oc.self_masked():
            a_inside.set()
            await a_can_exit.wait()

    async def _task_b() -> None:
        async with oc.self_masked():
            b_inside.set()
            await b_can_exit.wait()

    # Launch both tasks simultaneously to exercise both concurrent enter and staggered exit
    ta = asyncio.create_task(_task_a())
    tb = asyncio.create_task(_task_b())
    await asyncio.wait_for(asyncio.gather(a_inside.wait(), b_inside.wait()), timeout=1.0)

    # HIDE must have been sent exactly ONCE on 0 -> 1 transition
    assert sent == [("HIDE", True)]
    assert oc._mask_depth == 2
    assert oc._hidden is True

    # Task A exits while Task B is still inside -> overlay MUST stay hidden (no SHOW yet)
    a_can_exit.set()
    await asyncio.wait_for(ta, timeout=1.0)
    assert sent == [("HIDE", True)]
    assert oc._mask_depth == 1
    assert oc._hidden is True

    # Task B exits -> 1 -> 0 transition sends SHOW exactly ONCE
    b_can_exit.set()
    await asyncio.wait_for(tb, timeout=1.0)
    assert sent == [("HIDE", True), ("SHOW", True)]
    assert oc._mask_depth == 0
    assert oc._hidden is False

    # Explicit hide() + self_masked() keeps overlay hidden until explicit show()
    sent.clear()
    await oc.hide()
    assert sent == [("HIDE", True)]
    async with oc.self_masked():
        assert sent == [("HIDE", True)]
        assert oc._mask_depth == 1
    assert sent == [("HIDE", True)]  # still explicitly hidden
    assert oc._mask_depth == 0
    assert oc._hidden is True
    await oc.show()
    assert sent == [("HIDE", True), ("SHOW", True)]
    assert oc._hidden is False


def test_gemini_adapter_silent_screen_nudges_and_motor_feedback():
    """GeminiLiveAdapter nudges silent screens on visual delta/idle/motor completion without interrupting active motors."""
    adapter = GeminiLiveAdapter(
        visual_nudge_min_interval_s=1.0,
        idle_heartbeat_s=3.0,
        response_timeout_s=5.0,
    )
    jpeg = b"\xff\xd8\xff\xd9"

    # Post-setup goal marks turn in flight
    post = adapter.build_post_setup_messages("Play task")
    assert len(post) == 1 and post[0]["clientContent"]["turnComplete"] is True
    assert adapter.response_in_flight is True

    # While turn is in flight, no visual nudge is emitted
    m1 = adapter.build_video_messages(jpeg, is_first=False, significant_delta=True, now_s=100.5)
    assert len(m1) == 1 and "video" in m1[0]["realtimeInput"]

    # Server turnComplete clears response_in_flight
    for ev in adapter.parse_inbound({"serverContent": {"turnComplete": True}}):
        adapter.on_inbound_event(ev)
    assert adapter.response_in_flight is False

    # While a reactive motor job is actively running, visual delta does NOT interrupt it with a nudge
    m_run = adapter.build_video_messages(
        jpeg, is_first=False, significant_delta=True, now_s=101.0, motor_running=True
    )
    assert len(m_run) == 1

    # Once motor finishes with a note, immediate nudge is emitted
    m_done = adapter.build_video_messages(
        jpeg,
        is_first=False,
        significant_delta=False,
        now_s=101.2,
        motor_running=False,
        motor_note="Previous action completed.",
    )
    assert len(m_done) == 2
    assert "Previous action completed." in m_done[1]["realtimeInput"]["text"]
    assert adapter.response_in_flight is True

    # Safety timeout clears stuck response_in_flight and triggers idle/delta nudge
    m_timeout = adapter.build_video_messages(
        jpeg, is_first=False, significant_delta=True, now_s=107.0, motor_running=False
    )
    assert len(m_timeout) == 2
    assert "Screen updated" in m_timeout[1]["realtimeInput"]["text"]

    # NON_BLOCKING act declaration and SILENT scheduling for background reactive ack
    setup = adapter.build_setup_messages("g", "sys", LiveOmniConfig(protocol="gemini_live", model="gemini-4-live"))[0][
        "setup"
    ]
    act_decl = next(d for d in setup["tools"][0]["functionDeclarations"] if d["name"] == "act")
    assert act_decl.get("behavior") == "NON_BLOCKING"

    silent_resp = adapter.encode_tool_response(
        "c1",
        "act",
        {"ok": True, "status": "running_in_background", "silent": True},
    )[0]["toolResponse"]["functionResponses"][0]
    assert silent_resp.get("scheduling") == "SILENT"
    assert "silent" not in silent_resp["response"]
    assert adapter.response_in_flight is False

    # press_key alias normalizes cleanly to hotkey with key/keys field
    from seatbox.chunk_planner import _parse_steps_list

    parsed = _parse_steps_list([{"kind": "press_key", "key": "space"}], None)
    assert len(parsed) == 1 and parsed[0].kind == "hotkey" and parsed[0].keys == "space"


def test_wave41_reorder_and_tip_unsilent_and_fullres_splash() -> None:
    """Wave 41: reorder [autonomous, click] on Turn 1, send tips non-SILENT, probe full-res splash."""
    from seatbox.live_session import _ToolCallEvent

    async def _run() -> None:
        seat = _InstrumentedSeat()
        capture_scales: list[float] = []

        async def _spy_capture(fid: int, *args: Any, **kwargs: Any) -> Any:
            capture_scales.append(float(kwargs.get("scale", 1.0)))
            return SimpleNamespace(jpeg_bytes=seat._jpeg, frame_hash="h1")

        seat.capture = _spy_capture  # type: ignore[method-assign]
        submitted_kinds: list[list[str]] = []

        class _MockMotor:
            def active_state(self) -> dict[str, Any]:
                return {"running": False, "job_id": None, "interrupt_count": 0}

            async def submit(self, steps: list[Any], **kwargs: Any) -> str:
                submitted_kinds.append([s.kind for s in steps])
                return f"job-{len(submitted_kinds)}"

            async def close(self, reason: str = "") -> None:
                return None

        sent_payloads: list[dict[str, Any]] = []

        class _MockWS:
            async def send(self, raw: str) -> None:
                sent_payloads.append(json.loads(raw))

        actor = FastActor(seat)
        actor._apply_privacy_mask = lambda jpeg, region=None: jpeg  # type: ignore[method-assign]
        session = LiveOmniSession(
            actor=actor,
            config=LiveOmniConfig(protocol="gemini_live", model="gemini-4-live", prompt_profile="realtime-bench"),
            motor=_MockMotor(),  # type: ignore[arg-type]
        )
        ws = _MockWS()
        stop_ev = asyncio.Event()

        # 1) Turn 1 [watch_and_track, click] must reorder to [click, watch_and_track]
        ev1 = _ToolCallEvent(
            call_id="c1",
            name="act",
            args={
                "steps": [
                    {"kind": "watch_and_track", "repeat": 10},
                    {"kind": "click", "target": "Start"},
                ]
            },
        )
        await session._execute_tool(ws, ev1, stop_ev, stop_ev)
        assert submitted_kinds == [["click", "watch_and_track"]]

        # 2) Early hotkey tip must NOT be sent with scheduling="SILENT"
        ev2 = _ToolCallEvent(
            call_id="c2",
            name="act",
            args={"steps": [{"kind": "hotkey", "keys": "1"}]},
        )
        await session._execute_tool(ws, ev2, stop_ev, stop_ev)
        fn_resp = sent_payloads[-1]["toolResponse"]["functionResponses"][0]
        assert "tip" in fn_resp["response"]
        assert fn_resp.get("scheduling") != "SILENT"

        # 3) _splash_start_visible probes full-res frame (scale=1.0)
        session.actor._fast_ocr = SimpleNamespace(
            available=True,
            locate_targets=lambda jpeg, labels: [SimpleNamespace(status="found", point=(500.0, 740.0))],
        )
        assert await session._splash_start_visible(seat._jpeg) is True
        assert 1.0 in capture_scales

    asyncio.run(_run())


def test_wave52_watch_hijack_shield_and_faster_stalled_cc():
    """watch_and_track cannot preempt another running autonomous controller, and stalled turns escalate at 3.2s."""
    # 1) Faster stalled-turn clientContent escalation (>=3.2s, cooldown >=2.8s)
    adapter = GeminiLiveAdapter(visual_nudge_min_interval_s=0.8, idle_heartbeat_s=3.2, response_timeout_s=3.0)
    jpeg = b"\xff\xd8\xff\xd9"
    adapter._last_tool_call_s = 100.0
    adapter._last_activity_s = 100.0
    m_early = adapter.build_video_messages(jpeg, significant_delta=True, now_s=102.0)
    assert len(m_early) == 2 and "realtimeInput" in m_early[1]
    adapter.response_in_flight = False
    m_stall = adapter.build_video_messages(jpeg, significant_delta=True, now_s=103.5)
    assert len(m_stall) == 2 and m_stall[1]["clientContent"]["turnComplete"] is True
    # Cooldown prevents duplicate clientContent inside 2.8s
    adapter.response_in_flight = False
    m_cool = adapter.build_video_messages(jpeg, significant_delta=True, now_s=105.0)
    assert len(m_cool) == 2 and "realtimeInput" in m_cool[1]

    # 2) watch_and_track blocked from hijacking running select_by_speech, while specific controller can replace watch_and_track
    async def _run() -> None:
        from seatbox.live_session import _ToolCallEvent

        submitted: list[list[str]] = []
        running_state = {"running": True, "job_id": "job-1", "completed_count": 0, "interrupt_count": 0}

        class _Motor:
            def active_state(self) -> dict[str, Any]:
                return dict(running_state)

            async def submit(self, steps: list[Any], *, replace: bool, region: Any, reason: str) -> str:
                submitted.append([s.kind for s in steps])
                running_state["job_id"] = f"job-{len(submitted) + 1}"
                return running_state["job_id"]

            async def interrupt(self, reason: str) -> Any:
                return SimpleNamespace(interrupted=False, job_id="", reason=reason, latency_ms=0.0, released=True)

        class _Ws:
            def __init__(self) -> None:
                self.sent: list[dict[str, Any]] = []

            async def send(self, raw: str) -> None:
                self.sent.append(json.loads(raw))

        seat = _InstrumentedSeat()
        actor = FastActor(seat)
        actor._apply_privacy_mask = lambda jpeg, region=None: jpeg  # type: ignore[method-assign]
        actor._fast_ocr = SimpleNamespace(available=False, locate_targets=lambda *a, **k: [None])
        cfg = LiveOmniConfig(protocol="gemini_live", model="gemini-4-live", api_key="k")
        session = LiveOmniSession(actor=actor, config=cfg, motor=_Motor())  # type: ignore[arg-type]
        session._latest_masked_jpeg = seat._jpeg
        session._active_reactive_job = ("job-1", json.dumps(["select_by_speech"]))
        ws = _Ws()
        stop_ev = asyncio.Event()

        # Blocked: watch_and_track tries to hijack select_by_speech
        ev_hijack = _ToolCallEvent(call_id="c1", name="act", args={"steps": [{"kind": "watch_and_track", "repeat": 10}]})
        await session._execute_tool(ws, ev_hijack, stop_ev, stop_ev)
        resp1 = ws.sent[-1]["toolResponse"]["functionResponses"][0]["response"]
        assert resp1["status"] == "already_running"
        assert submitted == []

        # Allowed: speech_loop replaces a misrouted watch_and_track
        session._active_reactive_job = ("job-1", json.dumps(["watch_and_track"]))
        ev_fix = _ToolCallEvent(call_id="c2", name="act", args={"steps": [{"kind": "speech_loop", "key": "enter"}]})
        await session._execute_tool(ws, ev_fix, stop_ev, stop_ev)
        assert submitted == [["speech_loop"]]

    asyncio.run(_run())


def test_wave59_hotkey_tip_and_match_color_row_fallback() -> None:
    """Wave 59: hotkey tip leads with speech_loop; match_color_row fallback detects dim/specular/dead-zone bulbs."""
    from seatbox.live_session import _ToolCallEvent

    async def _run() -> None:
        import numpy as np
        import cv2

        # 1) hotkey tip leads with speech_loop (before watch_and_track) and includes its params
        seat = _InstrumentedSeat()
        actor = FastActor(seat)
        actor._apply_privacy_mask = lambda jpeg, region=None: jpeg  # type: ignore[method-assign]
        sent: list[dict[str, Any]] = []

        class _MockMotor:
            def active_state(self) -> dict[str, Any]:
                return {"running": False, "job_id": None, "interrupt_count": 0}

            async def submit(self, steps: list[Any], **kwargs: Any) -> str:
                return "job-1"

        class _MockWS:
            async def send(self, raw: str) -> None:
                sent.append(json.loads(raw))

        session = LiveOmniSession(
            actor=actor,
            config=LiveOmniConfig(protocol="gemini_live", model="gemini-4-live", prompt_profile="realtime-bench"),
            motor=_MockMotor(),  # type: ignore[arg-type]
        )
        ev = _ToolCallEvent(call_id="hk", name="act", args={"steps": [{"kind": "hotkey", "keys": "enter"}]})
        stop_ev = asyncio.Event()
        await session._execute_tool(_MockWS(), ev, stop_ev, stop_ev)
        tip = sent[-1]["toolResponse"]["functionResponses"][0]["response"]["tip"]
        assert tip.index("speech_loop") < tip.index("watch_and_track")
        assert "addressee=" in tip

        # 2) match_color_row fallback matches 3 dim/dead-zone bulbs (area ~2500, V=130) that fail primary pass
        h, w = 800, 1280
        rgb = np.full((h, w, 3), 18, dtype=np.uint8)
        # Small target dots above (red, green, blue)
        target_colors = [(220, 40, 40), (40, 220, 40), (40, 90, 220)]
        bulb_colors = [(200, 35, 35), (35, 200, 35), (140, 60, 130)]  # bulb #3 dim purple (V=140 -> fails primary V>155!)
        xs = [420, 640, 860]
        for x, tc, bc in zip(xs, target_colors, bulb_colors, strict=True):
            cv2.circle(rgb, (x, 280), 18, tc, -1)
            cv2.circle(rgb, (x, 480), 28, bc, -1)  # area ~ 2463 (inside old 2200..2800 dead zone!)
            cv2.circle(rgb, (x, 480), 6, (250, 250, 250), -1)  # specular white center

        clicked: list[tuple[int, int]] = []
        state = {"fixed": False}

        class _BulbSeat:
            width = w
            height = h

            async def capture_raw(self, scale: float = 1.0) -> Any:
                cur = rgb.copy()
                if state["fixed"]:
                    cv2.circle(cur, (xs[2], 480), 28, (40, 90, 220), -1)
                return SimpleNamespace(rgb=cur, width=w, height=h, frame_hash=f"f-{len(clicked)}")

            async def move_abs(self, x: int, y: int) -> None:
                self._xy = (x, y)

            async def button(self, name: str, down: bool) -> None:
                if down:
                    clicked.append(self._xy)
                    state["fixed"] = True

        actor2 = FastActor(_BulbSeat())
        res = await actor2.run_chunk([ActorStep("match_color_row", track_timeout_ms=5000)])
        assert res.ok, res
        assert len(clicked) == 1
        assert abs(clicked[0][0] - xs[2]) < 15 and abs(clicked[0][1] - 480) < 15

    asyncio.run(_run())


def test_wave61_goal_controller_mismatch_guard() -> None:
    """Wave 61: reject watch_and_track / watch_cue_bars when goal text clearly describes another task."""
    from seatbox.live_session import _ToolCallEvent, _controller_goal_mismatch

    melody_goal = (
        "Listen to the sample melody without pressing. Press Space on the final note of each matching phrase "
        "in continuous music. Skip even a one-note difference."
    )
    shuffle_goal = (
        "Watch which object hides the marker. Track it through the shuffle until the pick cue appears, "
        "then click the revealed match."
    )
    cue_goal = (
        "Watch the filmstrip countdown cue bars at Ready and press the numbered sound effect button at Play now."
    )
    assert _controller_goal_mismatch(["click", "watch_and_track"], melody_goal)
    assert _controller_goal_mismatch(["click", "watch_cue_bars"], melody_goal)
    assert _controller_goal_mismatch(["click", "watch_and_track"], shuffle_goal) == ""
    assert _controller_goal_mismatch(["click", "watch_cue_bars"], cue_goal) == ""
    assert _controller_goal_mismatch(["click", "watch_and_track"], "") == ""  # blank goal allowed

    async def _run() -> None:
        submitted: list[list[str]] = []
        sent: list[dict[str, Any]] = []

        class _MockMotor:
            def active_state(self) -> dict[str, Any]:
                return {"running": False, "job_id": None, "interrupt_count": 0}

            async def submit(self, steps: list[Any], **kwargs: Any) -> str:
                submitted.append([s.kind for s in steps])
                return "job-1"

        class _MockWS:
            async def send(self, raw: str) -> None:
                sent.append(json.loads(raw))

        seat = _InstrumentedSeat()
        actor = FastActor(seat)
        actor._active_goal = melody_goal
        actor._apply_privacy_mask = lambda jpeg, region=None: jpeg  # type: ignore[method-assign]
        session = LiveOmniSession(
            actor=actor,
            config=LiveOmniConfig(protocol="gemini_live", model="gemini-4-live", prompt_profile="realtime-bench"),
            motor=_MockMotor(),  # type: ignore[arg-type]
        )
        ws = _MockWS()
        stop_ev = asyncio.Event()

        # Misroute rejected cleanly without submitting or clicking Start
        ev_bad = _ToolCallEvent(
            call_id="bad",
            name="act",
            args={"steps": [{"kind": "click", "target": "Start"}, {"kind": "watch_and_track", "repeat": 10}]},
        )
        await session._execute_tool(ws, ev_bad, stop_ev, stop_ev)
        resp_bad = sent[-1]["toolResponse"]["functionResponses"][0]["response"]
        assert resp_bad["ok"] is False and resp_bad["error"] == "controller_mismatch"
        assert submitted == []

        # Correct controller submits immediately
        ev_ok = _ToolCallEvent(
            call_id="ok",
            name="act",
            args={"steps": [{"kind": "click", "target": "Start"}, {"kind": "audio_trigger", "keys": "space"}]},
        )
        await session._execute_tool(ws, ev_ok, stop_ev, stop_ev)
        assert submitted == [["click", "audio_trigger"]]

    asyncio.run(_run())


def test_wave62_full_controller_goal_mismatch_and_hotkey_guard() -> None:
    """Wave 62: reject audio_trigger on rhythm tasks and manual hotkey before speech_loop on stop-order loops."""
    from seatbox.live_session import _ToolCallEvent, _controller_goal_mismatch

    rhythm_goal = (
        "Start after the countdown. When a note reaches the keys, press its letter or click the key. "
        "Black keys work too. Watch for half beats and tempo shifts up to 150 BPM."
    )
    stop_loop_goal = (
        "You are Nova. Press Enter repeatedly to keep printing. Listen while printing and press Space "
        "immediately when told to stop. Ignore orders to Sam and don't stop quotes."
    )
    assert _controller_goal_mismatch(["click", "audio_trigger"], rhythm_goal)
    assert _controller_goal_mismatch(["click", "rhythm_lanes"], rhythm_goal) == ""
    assert _controller_goal_mismatch(["hotkey"], stop_loop_goal, used_speech_loop=False)
    assert _controller_goal_mismatch(["hotkey"], stop_loop_goal, used_speech_loop=True) == ""
    assert _controller_goal_mismatch(["click", "speech_loop"], stop_loop_goal) == ""
    # Explicit controller name in prompt bypasses mismatch guard for generic/custom evals
    assert _controller_goal_mismatch(["audio_trigger"], "Use audio_trigger on this long custom prompt to press space when ready.") == ""

    async def _run() -> None:
        submitted: list[list[str]] = []
        sent: list[dict[str, Any]] = []

        class _MockMotor:
            def active_state(self) -> dict[str, Any]:
                return {"running": False, "job_id": None, "interrupt_count": 0}

            async def submit(self, steps: list[Any], **kwargs: Any) -> str:
                submitted.append([s.kind for s in steps])
                return "job-1"

        class _MockWS:
            async def send(self, raw: str) -> None:
                sent.append(json.loads(raw))

        seat = _InstrumentedSeat()
        actor = FastActor(seat)
        actor._active_goal = stop_loop_goal
        actor._apply_privacy_mask = lambda jpeg, region=None: jpeg  # type: ignore[method-assign]
        session = LiveOmniSession(
            actor=actor,
            config=LiveOmniConfig(protocol="gemini_live", model="gemini-4-live", prompt_profile="realtime-bench"),
            motor=_MockMotor(),  # type: ignore[arg-type]
        )
        ws = _MockWS()
        stop_ev = asyncio.Event()

        ev_hk = _ToolCallEvent(call_id="hk", name="act", args={"steps": [{"kind": "hotkey", "keys": "enter"}]})
        await session._execute_tool(ws, ev_hk, stop_ev, stop_ev)
        resp_hk = sent[-1]["toolResponse"]["functionResponses"][0]["response"]
        assert resp_hk["ok"] is False and resp_hk["error"] == "controller_mismatch"
        assert submitted == []

        ev_sl = _ToolCallEvent(
            call_id="sl",
            name="act",
            args={"steps": [{"kind": "click", "target": "Start"}, {"kind": "speech_loop", "keys": "enter", "addressee": "Nova", "stop_keys": "space"}]},
        )
        await session._execute_tool(ws, ev_sl, stop_ev, stop_ev)
        assert submitted == [["click", "speech_loop"]]
        assert session._speech_loop_attempted is True

        # After speech_loop has been attempted, manual hotkey fallback is permitted
        ev_hk2 = _ToolCallEvent(call_id="hk2", name="act", args={"steps": [{"kind": "hotkey", "keys": "enter"}]})
        await session._execute_tool(ws, ev_hk2, stop_ev, stop_ev)
        assert submitted == [["click", "speech_loop"], ["hotkey"]]

    asyncio.run(_run())


def test_wave63_fill_cells_not_found_feedback_mentions_a1_refs() -> None:
    """Wave 63: fill_cells not_found feedback guides Gemini to A1 Name Box cell refs instead of 'visible button'."""
    from seatbox.fast_actor import ActorRunResult, StepOutcome
    from seatbox.live_session import _motor_feedback

    res = ActorRunResult(
        ok=False,
        status="escalate_planner",
        steps=[StepOutcome(index=0, kind="fill_cells", status="not_found", elapsed_ms=10.0)],
        total_ms=10.0,
    )
    msg = _motor_feedback(res)
    assert "column-row" in msg and "Name Box" in msg and "visible button" not in msg


def test_wave65_finite_solver_not_preempted_by_click_or_duplicate() -> None:
    """Wave 65: manual click or duplicate solver call must not preempt an in-flight solve_schedule_grid within 15s."""
    from seatbox.live_session import _ToolCallEvent

    async def _run() -> None:
        seat = _InstrumentedSeat()
        submitted: list[list[str]] = []
        sent: list[dict[str, Any]] = []
        running_flag = {"on": False}

        class _MockMotor:
            def active_state(self) -> dict[str, Any]:
                return {"running": running_flag["on"], "job_id": "motor-solver", "interrupt_count": 0}

            async def submit(self, steps: list[Any], **kwargs: Any) -> str:
                submitted.append([s.kind for s in steps])
                running_flag["on"] = True
                return "motor-solver"

            async def interrupt(self, reason: str = "") -> Any:
                running_flag["on"] = False
                return SimpleNamespace(interrupted=True, job_id="motor-solver", latency_ms=1.0, released=True, reason=reason)

        class _MockWS:
            async def send(self, raw: str) -> None:
                sent.append(json.loads(raw))

        actor = FastActor(seat)
        actor._active_goal = "Place all artists according to the arrival notes and schedule grid."
        actor._apply_privacy_mask = lambda jpeg, region=None: jpeg  # type: ignore[method-assign]
        session = LiveOmniSession(
            actor=actor,
            config=LiveOmniConfig(protocol="gemini_live", model="gemini-4-live"),
            motor=_MockMotor(),  # type: ignore[arg-type]
        )
        ws = _MockWS()
        stop_ev = asyncio.Event()

        ev_solve = _ToolCallEvent(call_id="s1", name="act", args={"steps": [{"kind": "solve_schedule_grid"}]})
        await session._execute_tool(ws, ev_solve, stop_ev, stop_ev)
        assert submitted == [["solve_schedule_grid"]]

        ev_click = _ToolCallEvent(call_id="c1", name="act", args={"steps": [{"kind": "click", "target": "@xy:900,800"}]})
        await session._execute_tool(ws, ev_click, stop_ev, stop_ev)
        resp_c1 = sent[-1]["toolResponse"]["functionResponses"][0]["response"]
        assert resp_c1["ok"] is True and resp_c1["status"] == "already_running"
        assert submitted == [["solve_schedule_grid"]]

        ev_dup = _ToolCallEvent(call_id="s2", name="act", args={"steps": [{"kind": "solve_schedule_grid"}]})
        await session._execute_tool(ws, ev_dup, stop_ev, stop_ev)
        resp_s2 = sent[-1]["toolResponse"]["functionResponses"][0]["response"]
        assert resp_s2["ok"] is True and resp_s2["status"] == "already_running"
        assert submitted == [["solve_schedule_grid"]]

        # Once solver finishes (running=False), subsequent click proceeds immediately
        running_flag["on"] = False
        ev_click2 = _ToolCallEvent(call_id="c2", name="act", args={"steps": [{"kind": "click", "target": "@xy:900,800"}]})
        await session._execute_tool(ws, ev_click2, stop_ev, stop_ev)
        assert submitted == [["solve_schedule_grid"], ["click"]]

    asyncio.run(_run())


def test_wave69_hold_and_track_missing_voice_targets_rejected() -> None:
    """Wave 69: hold_and_track without voice_targets or target fails fast pre-submit with missing_voice_targets."""
    from seatbox.live_session import _ToolCallEvent, _motor_feedback
    from seatbox.fast_actor import ActorRunResult, StepOutcome

    async def _run() -> None:
        seat = _InstrumentedSeat()
        submitted: list[list[str]] = []
        sent: list[dict[str, Any]] = []

        class _MockMotor:
            def active_state(self) -> dict[str, Any]:
                return {"running": False, "job_id": "", "interrupt_count": 0}

            async def submit(self, steps: list[Any], **kwargs: Any) -> str:
                submitted.append([s.kind for s in steps])
                return "motor-1"

            async def interrupt(self, reason: str = "") -> Any:
                return SimpleNamespace(interrupted=False, job_id="", latency_ms=0.0, released=True, reason=reason)

        class _MockWS:
            async def send(self, raw: str) -> None:
                sent.append(json.loads(raw))

        actor = FastActor(seat)
        actor._active_goal = "Hold the mouse button and follow the moving field; switch on each spoken request."
        actor._apply_privacy_mask = lambda jpeg, region=None: jpeg  # type: ignore[method-assign]
        session = LiveOmniSession(
            actor=actor,
            config=LiveOmniConfig(protocol="gemini_live", model="gemini-4-live"),
            motor=_MockMotor(),  # type: ignore[arg-type]
        )
        ws = _MockWS()
        stop_ev = asyncio.Event()

        # Missing both voice_targets and target -> rejected pre-submit
        ev_bad = _ToolCallEvent(
            call_id="ht-bad",
            name="act",
            args={"steps": [{"kind": "click", "target": "Start"}, {"kind": "hold_and_track", "release_on": "show everything"}]},
        )
        await session._execute_tool(ws, ev_bad, stop_ev, stop_ev)
        resp_bad = sent[-1]["toolResponse"]["functionResponses"][0]["response"]
        assert resp_bad["ok"] is False and resp_bad["error"] == "missing_voice_targets"
        assert submitted == []

        # With voice_targets -> allowed cleanly
        ev_ok = _ToolCallEvent(
            call_id="ht-ok",
            name="act",
            args={"steps": [{"kind": "click", "target": "Start"}, {"kind": "hold_and_track", "voice_targets": ["phone", "address"], "release_on": "show everything"}]},
        )
        await session._execute_tool(ws, ev_ok, stop_ev, stop_ev)
        assert submitted == [["click", "hold_and_track"]]

        # With explicit target (single-target hold) -> also allowed cleanly
        ev_tgt = _ToolCallEvent(
            call_id="ht-tgt",
            name="act",
            args={"steps": [{"kind": "hold_and_track", "target": "@xy:500,500"}]},
        )
        await session._execute_tool(ws, ev_tgt, stop_ev, stop_ev)
        assert submitted == [["click", "hold_and_track"], ["hold_and_track"]]

    asyncio.run(_run())
    fb = _motor_feedback(ActorRunResult(ok=False, status="escalate_planner", steps=[StepOutcome(index=0, kind="hold_and_track", status="not_found", elapsed_ms=10.0)], total_ms=10.0))
    assert "voice_targets" in fb








