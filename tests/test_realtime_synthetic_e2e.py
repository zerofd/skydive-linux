"""Synthetic local real-time DSP, LiveOmniSession mock-WS lifecycle, and ASan overlay E2E tests."""
from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from seatbox.audio_dsp import (
    AudioDSP,
    detect_reference_change,
    estimate_bpm,
    matches_phrase,
)
from seatbox.fast_actor import FastActor
from seatbox.live_protocols import _AUTONOMOUS_CONTROLLER_KINDS
from seatbox.live_runtime import LiveMotorController
from seatbox.live_session import LiveOmniConfig, LiveOmniSession
from seatbox.native_client import RawFrame
from seatbox.overlay import OverlayClient

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_JSON = REPO_ROOT / "docs" / "benchmarks" / "realtime_local_dsp.json"


def _midi_to_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _synth_melody(
    notes: list[int],
    *,
    rate: int = 16000,
    note_step_s: float = 0.45,
    note_dur_s: float = 0.30,
    start_s: float = 0.25,
) -> np.ndarray:
    total_s = start_s + len(notes) * note_step_s + 0.25
    n = int(round(total_s * rate))
    sig = np.zeros(n, dtype=np.float64)
    for idx, midi in enumerate(notes):
        t0 = start_s + idx * note_step_s
        i0 = int(round(t0 * rate))
        i1 = min(n, int(round((t0 + note_dur_s) * rate)))
        local_t = np.arange(i1 - i0, dtype=np.float64) / rate
        env = np.ones_like(local_t)
        atk = max(1, int(0.008 * rate))
        rel = max(1, int(0.015 * rate))
        env[:atk] = np.linspace(0.0, 1.0, atk)
        env[-rel:] = np.linspace(1.0, 0.0, rel)
        sig[i0:i1] += 0.55 * env * np.sin(2.0 * np.pi * _midi_to_hz(midi) * local_t)
    return sig.astype(np.float32)


def _feed_chunks(dsp: AudioDSP, sig: np.ndarray, rate: int = 16000, chunk: int = 320) -> list[Any]:
    events: list[Any] = []
    for pos in range(0, len(sig), chunk):
        part = sig[pos : pos + chunk]
        events.extend(dsp.feed(part, end_time=(pos + len(part)) / rate))
    return events


def _make_jpeg_and_rgb(width: int = 240, height: int = 160) -> tuple[np.ndarray, bytes]:
    im = Image.new("RGB", (width, height), (22, 26, 40))
    dr = ImageDraw.Draw(im)
    dr.rectangle((96, 56, 144, 104), fill=(240, 92, 42))
    rgb = np.asarray(im, dtype=np.uint8)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return rgb, buf.getvalue()


class _MockSeat:
    width = 240
    height = 160
    hypr = None

    def __init__(self) -> None:
        self._rgb, self._jpeg = _make_jpeg_and_rgb(self.width, self.height)
        self.held_buttons: dict[str, int] = {}
        self.held_keys: dict[int, int] = {}
        self.had_negative_balance = False
        self.key_down_event = asyncio.Event()
        self.release_all_calls = 0

    async def capture_raw(self, scale: float = 1.0) -> RawFrame:
        await asyncio.sleep(0.002)
        return RawFrame(rgb=self._rgb, mono_ms=time.monotonic() * 1000.0, width=self.width, height=self.height)

    async def capture(self, *args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(0.002)
        return SimpleNamespace(jpeg_bytes=self._jpeg, frame_hash="h1")

    async def capture_region(self, *args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(0.002)
        return SimpleNamespace(jpeg_bytes=self._jpeg, frame_hash="h1")

    async def move_abs(self, x: int, y: int) -> None:
        await asyncio.sleep(0)

    async def button(self, name: str, down: bool) -> None:
        cur = self.held_buttons.get(name, 0) + (1 if down else -1)
        if cur < 0:
            self.had_negative_balance = True
        self.held_buttons[name] = cur

    async def key(self, code: int, down: bool) -> None:
        cur = self.held_keys.get(code, 0) + (1 if down else -1)
        if cur < 0:
            self.had_negative_balance = True
        self.held_keys[code] = cur
        if down:
            self.key_down_event.set()

    async def modifiers(self, mask: int) -> None:
        await asyncio.sleep(0)

    async def release_all(self) -> dict[str, Any]:
        self.release_all_calls += 1
        self.held_buttons.clear()
        self.held_keys.clear()
        return {"ok": True}


def test_realtime_local_benchmark_artifact_flags() -> None:
    assert BENCH_JSON.is_file(), f"Missing benchmark artifact: {BENCH_JSON}"
    data = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    assert data.get("synthetic_local_not_blind_arena") is True
    assert data.get("not_a_real_model_run") is True
    assert data["audio_dsp"]["yin_pitch_pure_sine"]["exact_midi_accuracy"] == 1.0
    assert data["audio_dsp"]["yin_pitch_transposed_up5"]["exact_midi_accuracy"] == 1.0
    assert data["audio_dsp"]["detect_reference_change"]["matched"] is True
    assert data["live_classifiers"]["output_shape_ok"] is True
    assert data["live_classifiers"]["static_delta_zero"] is True
    assert data["live_protocols"]["all_tools_valid"] is True
    assert data["live_protocols"]["passthrough_ok"] is True


def test_audio_dsp_synthetic_phrase_match_transpose_reference_change_and_bpm() -> None:
    rate = 16000
    ref_a = [60, 62, 64, 67]  # C4 D4 E4 G4
    ref_a_transposed = [m + 5 for m in ref_a]  # F4 G4 A4 C5
    ref_b = [62, 65, 69, 72]  # D4 F4 A4 C5

    # Exact & transposed phrase matching through AudioDSP
    dsp_exact = AudioDSP(sample_rate=rate)
    events_exact = _feed_chunks(dsp_exact, _synth_melody(ref_a, rate=rate), rate=rate)
    midis_exact = [int(e.midi) for e in events_exact if e.tonal and e.midi is not None]
    assert midis_exact == ref_a
    assert matches_phrase(midis_exact, ref_a, transpose=False) is True
    assert matches_phrase(midis_exact, ref_a, transpose=True) is True

    dsp_trans = AudioDSP(sample_rate=rate)
    events_trans = _feed_chunks(dsp_trans, _synth_melody(ref_a_transposed, rate=rate), rate=rate)
    midis_trans = [int(e.midi) for e in events_trans if e.tonal and e.midi is not None]
    assert midis_trans == ref_a_transposed
    assert matches_phrase(midis_trans, ref_a, transpose=False) is False
    assert matches_phrase(midis_trans, ref_a, transpose=True) is True

    # Mid-track reference change after silence gap
    sig_combined = np.concatenate(
        [
            _synth_melody(ref_a, rate=rate, start_s=0.15),
            np.zeros(int(round(1.3 * rate)), dtype=np.float32),
            _synth_melody(ref_b, rate=rate, start_s=0.15),
        ]
    )
    dsp_gap = AudioDSP(sample_rate=rate)
    events_gap = _feed_chunks(dsp_gap, sig_combined, rate=rate)
    new_ref = detect_reference_change(events_gap, silence_gap_s=1.0, min_notes=3)
    assert new_ref == ref_b

    # BPM estimation (regular 120 BPM vs irregular rejection)
    regular_120 = [0.25 + i * 0.5 for i in range(10)]
    est = estimate_bpm(regular_120)
    assert est is not None and abs(est - 120.0) <= 0.5
    assert estimate_bpm([0.0, 0.21, 0.79, 1.02, 1.91, 2.12, 2.98]) is None


@pytest.mark.asyncio
async def test_live_omni_session_mock_ws_lifecycle() -> None:
    websockets = pytest.importorskip("websockets")
    seat = _MockSeat()
    actor = FastActor(seat)
    motor = LiveMotorController(actor)

    submitted_batches: list[tuple[list[Any], bool, str]] = []
    orig_submit = motor.submit

    async def _recording_submit(
        steps: list[Any],
        *,
        replace: bool = True,
        region: tuple[int, int, int, int] | None = None,
        reason: str = "live_act",
    ) -> str:
        submitted_batches.append((list(steps), replace, reason))
        return await orig_submit(steps, replace=replace, region=region, reason=reason)

    motor.submit = _recording_submit  # type: ignore[method-assign]

    connections = 0
    setup_messages: list[dict[str, Any]] = []
    tool_responses: dict[str, dict[str, Any]] = {}
    second_conn_ready = asyncio.Event()
    session_ref: list[LiveOmniSession] = []

    async def _handler(ws: Any) -> None:
        nonlocal connections
        connections += 1
        conn_id = connections

        raw_setup = await asyncio.wait_for(ws.recv(), timeout=5.0)
        setup_messages.append(json.loads(raw_setup))
        await ws.send(json.dumps({"setupComplete": {}}))

        # Wait for the post-setup goal prompt (clientContent) after prime frame
        for _ in range(5):
            raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
            msg = json.loads(raw)
            if "clientContent" in msg:
                break

        if conn_id == 1:
            # 1) General real-time tool call exercising _translate_realtime_tool_call defaults
            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {"id": "c1", "name": "audio_trigger", "args": {"keys": "space"}},
                            ]
                        }
                    }
                )
            )
            while "c1" not in tool_responses:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                for fr in (msg.get("toolResponse") or {}).get("functionResponses") or []:
                    tool_responses[fr["id"]] = fr["response"]

            # 2) Bundled [autonomous_controller, click] -> reordered to [click, autonomous_controller]
            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": "c2",
                                    "name": "act",
                                    "args": {
                                        "steps": [
                                            {"kind": "audio_trigger", "keys": "space"},
                                            {"kind": "click", "target": "@xy:120,80"},
                                        ],
                                        "replace": True,
                                    },
                                }
                            ]
                        }
                    }
                )
            )
            while "c2" not in tool_responses:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                for fr in (msg.get("toolResponse") or {}).get("functionResponses") or []:
                    tool_responses[fr["id"]] = fr["response"]

            # Wait for c2's fast batch (click -> invalid audio_trigger with no DSP) to finish
            # so c2's autonomous-job guard doesn't suppress c3's hold_key.
            drain_deadline = time.monotonic() + 3.0
            while motor.active_state()["running"] and time.monotonic() < drain_deadline:
                await asyncio.sleep(0.01)
            assert not motor.active_state()["running"]

            # 3) Start a non-autonomous long hold_key, then barge-in with replace=True
            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": "c3",
                                    "name": "act",
                                    "args": {
                                        "steps": [{"kind": "hold_key", "keys": "a", "hold_ms": 5000}],
                                        "replace": True,
                                    },
                                }
                            ]
                        }
                    }
                )
            )
            while "c3" not in tool_responses:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                for fr in (msg.get("toolResponse") or {}).get("functionResponses") or []:
                    tool_responses[fr["id"]] = fr["response"]

            await asyncio.wait_for(seat.key_down_event.wait(), timeout=3.0)

            await ws.send(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": "c4",
                                    "name": "act",
                                    "args": {
                                        "steps": [{"kind": "click", "target": "@xy:120,80"}],
                                        "replace": True,
                                    },
                                }
                            ]
                        }
                    }
                )
            )
            while "c4" not in tool_responses:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                for fr in (msg.get("toolResponse") or {}).get("functionResponses") or []:
                    tool_responses[fr["id"]] = fr["response"]

            # 4) Trigger go_away reconnect
            await ws.send(json.dumps({"goAway": {"timeLeft": "1s"}}))
            await asyncio.sleep(0.2)
        else:
            second_conn_ready.set()
            session_ref[0].abort()
            await asyncio.sleep(0.2)

    async with websockets.serve(_handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        cfg = LiveOmniConfig(
            protocol="gemini_live",
            url=f"ws://127.0.0.1:{port}",
            model="gemini-2.5-flash-native-audio-preview-09-2025",
            api_key="test-local-key",
            fps_static=2.0,
            fps_active=4.0,
            max_duration_s=15.0,
            setup_timeout_s=5.0,
            max_reconnects=2,
            reconnect_backoff_s=0.05,
        )
        session = LiveOmniSession(actor, config=cfg, motor=motor)
        session_ref.append(session)
        try:
            result = await asyncio.wait_for(session.run("Run synthetic lifecycle check"), timeout=15.0)
        finally:
            await motor.close("test_done")
            await session.close()

    assert second_conn_ready.is_set()
    assert connections == 2
    assert len(setup_messages) == 2
    assert result.stop_reason == "aborted"
    assert result.reconnects >= 1
    assert result.barge_ins >= 1
    assert result.tool_calls == 4

    # Check translated defaults on tool call #1 (audio_trigger)
    assert tool_responses["c1"]["ok"] is True
    first_step = submitted_batches[0][0][0]
    assert first_step.kind == "audio_trigger"
    assert first_step.repeat == 60
    assert first_step.sample_notes == -1
    assert first_step.transpose is True
    assert first_step.reset_on_pause_ms == 1000
    assert first_step.track_timeout_ms == 300000

    # Check reordering on tool call #2: [autonomous_controller, click] -> [click, autonomous_controller]
    assert tool_responses["c2"]["ok"] is True
    assert submitted_batches[1][0][0].kind == "click"
    assert submitted_batches[1][0][1].kind == "audio_trigger"
    assert submitted_batches[1][0][1].kind in _AUTONOMOUS_CONTROLLER_KINDS

    # Check barge-in on tool call #4 interrupting tool call #3's hold_key
    assert tool_responses["c3"]["ok"] is True
    assert tool_responses["c4"]["ok"] is True
    assert tool_responses["c4"]["barge_in"] is True

    # Held inputs cleanly released on interrupt/teardown
    assert all(v == 0 for v in seat.held_keys.values())
    assert all(v == 0 for v in seat.held_buttons.values())
    assert not seat.had_negative_balance


@pytest.mark.integration
@pytest.mark.asyncio
async def test_overlay_asan_headless_sway_integration() -> None:
    if shutil.which("sway") is None:
        pytest.skip("sway not installed")
    overlay_bin = REPO_ROOT / "native" / "seatbox_overlay_asan"
    if not overlay_bin.is_file():
        pytest.skip("native/seatbox_overlay_asan not built")

    import subprocess

    with tempfile.TemporaryDirectory(prefix="seatbox-ov-test-") as td:
        rt_dir = Path(td)
        rt_dir.chmod(0o700)
        cfg = rt_dir / "sway.cfg"
        cfg.write_text("output HEADLESS-1 resolution 1280x720\n", encoding="utf-8")
        supp = rt_dir / "lsan.supp"
        supp.write_text("leak:libfontconfig\n", encoding="utf-8")

        sway_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("WAYLAND_DISPLAY", "DISPLAY", "SWAYSOCK")
        }
        sway_env.update(
            {
                "XDG_RUNTIME_DIR": str(rt_dir),
                "WLR_BACKENDS": "headless",
                "WLR_RENDERER": "pixman",
                "WLR_LIBINPUT_NO_DEVICES": "1",
            }
        )
        sway = subprocess.Popen(
            ["sway", "-c", str(cfg)],
            env=sway_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            wayland_display = ""
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if sway.poll() is not None:
                    pytest.skip("headless sway exited early")
                for sock in rt_dir.glob("wayland-*"):
                    if sock.is_socket():
                        wayland_display = sock.name
                        break
                if wayland_display:
                    break
                await asyncio.sleep(0.05)
            if not wayland_display:
                pytest.skip("headless sway socket did not appear")

            ov_env = dict(sway_env)
            ov_env["WAYLAND_DISPLAY"] = wayland_display
            ov_env["LSAN_OPTIONS"] = f"suppressions={supp}:exitcode=42"
            ov_env["ASAN_OPTIONS"] = "exitcode=43"

            oc = OverlayClient(binary=str(overlay_bin), env=ov_env)
            started = await oc.start()
            assert started is True
            assert oc.running is True
            proc = oc._proc
            assert proc is not None

            await oc.status("error", "synthetic integration smoke")
            await oc.hide()
            assert oc._hidden is True
            assert oc.running is True
            await oc.show()
            assert oc._hidden is False
            assert oc.running is True

            await oc.close()
            assert oc.running is False
            # Clean exit confirms zero ASan/LSan errors (exitcode 42/43 otherwise).
            assert proc.returncode == 0, f"seatbox_overlay_asan exited with rc={proc.returncode}"
        finally:
            sway.terminate()
            try:
                sway.wait(timeout=2)
            except subprocess.TimeoutExpired:
                sway.kill()
                sway.wait(timeout=2)


def test_realtime_synthetic_e2e_no_top_level_websockets_importorskip() -> None:
    import ast

    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            fn = node.value.func
            if isinstance(fn, ast.Attribute) and fn.attr == "importorskip":
                args = [a.value for a in node.value.args if isinstance(a, ast.Constant)]
                assert "websockets" not in args, "Top-level importorskip('websockets') blocks pure unit collection"
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            fn = node.value.func
            if isinstance(fn, ast.Attribute) and fn.attr == "importorskip":
                args = [a.value for a in node.value.args if isinstance(a, ast.Constant)]
                assert "websockets" not in args, "Top-level importorskip('websockets') blocks pure unit collection"


def test_audio_trigger_defaults_single_source_of_truth() -> None:
    from seatbox import _live_protocols_schemas, planner_parsing

    rt_defaults = planner_parsing.REALTIME_TOOL_DEFAULTS
    assert _live_protocols_schemas.REALTIME_TOOL_DEFAULTS is rt_defaults
    assert rt_defaults["audio_trigger"]["sample_notes"] == planner_parsing.AUDIO_TRIGGER_DEFAULT_SAMPLE_NOTES
    assert planner_parsing.DEFAULT_STEP_REPEATS["audio_trigger"] == 20
    assert planner_parsing.DEFAULT_STEP_REPEATS["rhythm_lanes"] == 500

    name, translated = _live_protocols_schemas._translate_realtime_tool_call("audio_trigger", {"keys": "space"})
    assert name == "act"
    step = translated["steps"][0]
    for k, v in rt_defaults["audio_trigger"].items():
        assert step[k] == v

    parsed = planner_parsing._parse_steps_list([{"kind": "audio_trigger", "keys": "space"}], None)
    assert parsed[0].sample_notes == planner_parsing.AUDIO_TRIGGER_DEFAULT_SAMPLE_NOTES
    assert parsed[0].repeat == planner_parsing.DEFAULT_STEP_REPEATS["audio_trigger"]


@pytest.mark.asyncio
async def test_autonomous_controller_kinds_include_track_and_hold_with_turn1_reorder() -> None:
    from seatbox._live_session_dispatch import execute_live_tool
    from seatbox.live_protocols import _ToolCallEvent
    from seatbox.live_session import LiveOmniConfig, LiveOmniSession

    assert "track_object" in _AUTONOMOUS_CONTROLLER_KINDS
    assert "hold_and_track" in _AUTONOMOUS_CONTROLLER_KINDS

    seat = _MockSeat()
    submitted: list[list[str]] = []

    class _MockMotor:
        def active_state(self) -> dict[str, Any]:
            return {"running": False, "job_id": "", "interrupt_count": 0}

        async def submit(self, steps: list[Any], **kwargs: Any) -> str:
            submitted.append([s.kind for s in steps])
            return f"job-{len(submitted)}"

        async def interrupt(self, reason: str = "") -> Any:
            return SimpleNamespace(interrupted=False, job_id="", latency_ms=0.0, released=True, reason=reason)

    class _MockWS:
        async def send(self, raw: str) -> None:
            pass

    actor = FastActor(seat)
    actor._apply_privacy_mask = lambda jpeg, region=None: jpeg  # type: ignore[method-assign]
    session = LiveOmniSession(
        actor=actor,
        config=LiveOmniConfig(protocol="gemini_live", model="gemini-4-live"),
        motor=_MockMotor(),  # type: ignore[arg-type]
    )
    ws = _MockWS()
    stop_ev = asyncio.Event()

    # Turn 1: [hold_and_track(voice_targets), click Start] reorders to [click, hold_and_track]
    await execute_live_tool(
        session,
        ws,
        _ToolCallEvent(
            call_id="r1",
            name="act",
            args={
                "steps": [
                    {"kind": "hold_and_track", "voice_targets": ["phone"], "release_on": "release"},
                    {"kind": "click", "target": "@xy:120,80"},
                ]
            },
        ),
        stop_ev,
        stop_ev,
    )
    assert submitted[0] == ["click", "hold_and_track"]
    assert session._active_reactive_job is not None

    # Turn 2: [track_object(auto), click Start] reorders to [click, track_object]
    await execute_live_tool(
        session,
        ws,
        _ToolCallEvent(
            call_id="r2",
            name="act",
            args={
                "steps": [
                    {"kind": "track_object"},
                    {"kind": "click", "target": "@xy:120,80"},
                ]
            },
        ),
        stop_ev,
        stop_ev,
    )
    assert submitted[1] == ["click", "track_object"]
    assert session._active_reactive_job is not None

    # Turn 3: single-target hold_and_track stays interruptible (not registered as autonomous lock)
    await execute_live_tool(
        session,
        ws,
        _ToolCallEvent(
            call_id="r3",
            name="act",
            args={"steps": [{"kind": "hold_and_track", "target": "@xy:120,80"}]},
        ),
        stop_ev,
        stop_ev,
    )
    assert submitted[2] == ["hold_and_track"]
    assert session._active_reactive_job is None


@pytest.mark.asyncio
async def test_openai_compat_cue_classifier_strips_cache_prompt_on_400_and_caches() -> None:
    import httpx

    from seatbox.live_classifiers import _OpenAICompatCueClassifier

    seen_cache_prompt: list[bool] = []
    endpoint = "http://127.0.0.1:9/p0003-strict-clf/v1"
    other_endpoint = "http://127.0.0.1:9/p0003-unrelated-400/v1"

    def strict_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode())
        has_cp = "cache_prompt" in body
        seen_cache_prompt.append(has_cp)
        if has_cp:
            return httpx.Response(400, json={"error": {"message": "Unknown parameter: 'cache_prompt'"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"seen":"cue","key":"2"}'}}]})

    def unrelated_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode())
        seen_cache_prompt.append("cache_prompt" in body)
        return httpx.Response(400, json={"error": {"message": "invalid image format"}})

    _, jpeg = _make_jpeg_and_rgb(64, 48)
    async with httpx.AsyncClient(transport=httpx.MockTransport(strict_handler)) as http:
        clf1 = _OpenAICompatCueClassifier(endpoint, model="strict-m")
        clf1._client = http
        out1 = await clf1.classify(jpeg, "pick cue")
        assert out1 == {"seen": "cue", "key": "2"}
        assert seen_cache_prompt == [True, False]

        # Second call on same instance omits cache_prompt immediately
        out2 = await clf1.classify(jpeg, "pick cue")
        assert out2 == {"seen": "cue", "key": "2"}
        assert seen_cache_prompt == [True, False, False]

        # New instance for same endpoint/model reuses cached capability
        clf2 = _OpenAICompatCueClassifier(endpoint, model="strict-m")
        clf2._client = http
        out3 = await clf2.classify(jpeg, "pick cue")
        assert out3 == {"seen": "cue", "key": "2"}
        assert seen_cache_prompt == [True, False, False, False]

    # Unrelated 400 must NOT poison cache_prompt capability
    seen_cache_prompt.clear()
    async with httpx.AsyncClient(transport=httpx.MockTransport(unrelated_handler)) as http:
        clf_u = _OpenAICompatCueClassifier(other_endpoint, model="strict-m")
        clf_u._client = http
        assert await clf_u.classify(jpeg, "pick cue") is None
        assert await clf_u.classify(jpeg, "pick cue") is None
        assert seen_cache_prompt == [True, True]


def test_openai_realtime_adapter_response_timeout_recovery() -> None:
    from seatbox.live_protocols import OpenAIRealtimeAdapter

    adapter = OpenAIRealtimeAdapter(response_timeout_s=2.0, response_create_min_interval_s=0.1)
    _, jpeg = _make_jpeg_and_rgb(64, 48)

    out = adapter.encode_tool_response("c1", "act", {"ok": True})
    assert any(m.get("type") == "response.create" for m in out)
    assert adapter.response_in_flight is True
    assert adapter._response_started_s > 0.0
    started = adapter._response_started_s

    # Within timeout: must NOT emit duplicate response.create
    m_busy = adapter.build_video_messages(jpeg, significant_delta=True, now_s=started + 1.0)
    assert not any(m.get("type") == "response.create" for m in m_busy)
    assert adapter.response_in_flight is True

    # Past timeout: recovers and emits response.create on significant delta
    m_recover = adapter.build_video_messages(jpeg, significant_delta=True, now_s=started + 2.5)
    assert any(m.get("type") == "response.create" for m in m_recover)
    assert adapter.response_in_flight is True
    assert adapter._response_started_s == started + 2.5

    # Even without significant_delta, stale response_in_flight is cleared past timeout
    m_clear = adapter.build_video_messages(jpeg, significant_delta=False, now_s=started + 5.0)
    assert not any(m.get("type") == "response.create" for m in m_clear)
    assert adapter.response_in_flight is False
    assert adapter._response_started_s == 0.0


@pytest.mark.asyncio
async def test_live_session_dispatch_guards_arena_release_on_phrasing() -> None:
    from seatbox._live_session_dispatch import execute_live_tool
    from seatbox.live_protocols import _ToolCallEvent
    from seatbox.live_session import LiveOmniConfig, LiveOmniSession

    sent: list[dict[str, Any]] = []

    class _MockMotor:
        def active_state(self) -> dict[str, Any]:
            return {"running": False, "job_id": "", "interrupt_count": 0}

        async def submit(self, steps: list[Any], **kwargs: Any) -> str:
            return "job-1"

        async def interrupt(self, reason: str = "") -> Any:
            return SimpleNamespace(interrupted=False, job_id="", latency_ms=0.0, released=True, reason=reason)

    class _MockWS:
        async def send(self, raw: str) -> None:
            sent.append(json.loads(raw))

    stop_ev = asyncio.Event()
    ev = _ToolCallEvent(
        call_id="ht-missing",
        name="act",
        args={"steps": [{"kind": "hold_and_track"}]},
    )

    # Blind general mode must NOT leak Arena release_on phrasing or "click Start"
    gen_session = LiveOmniSession(
        actor=FastActor(_MockSeat()),
        config=LiveOmniConfig(protocol="gemini_live", model="gemini-4-live", prompt_profile="auto"),
        motor=_MockMotor(),  # type: ignore[arg-type]
    )
    await execute_live_tool(gen_session, _MockWS(), ev, stop_ev, stop_ev)
    gen_resp = sent[-1]["toolResponse"]["functionResponses"][0]["response"]
    assert gen_resp["ok"] is False and gen_resp["error"] == "missing_voice_targets"
    assert "show everything|let go" not in gen_resp["note"]
    assert "click Start" not in gen_resp["note"]

    # Arena profile keeps explicit Arena phrasing
    arena_session = LiveOmniSession(
        actor=FastActor(_MockSeat()),
        config=LiveOmniConfig(protocol="gemini_live", model="gemini-4-live", prompt_profile="realtime-bench"),
        motor=_MockMotor(),  # type: ignore[arg-type]
    )
    await execute_live_tool(arena_session, _MockWS(), ev, stop_ev, stop_ev)
    arena_resp = sent[-1]["toolResponse"]["functionResponses"][0]["response"]
    assert arena_resp["ok"] is False and arena_resp["error"] == "missing_voice_targets"
    assert "show everything|let go" in arena_resp["note"]


@pytest.mark.asyncio
async def test_chunk_planner_wait_settle_does_not_reset_empty_counter_and_shares_caps() -> None:
    import httpx

    from seatbox.chunk_planner import ChunkPlanner

    # Part A: empty, empty, wait_settle, empty, empty hits max_consecutive_empty_turns=4
    plan_seq = [
        {"steps": [], "done": False, "reply": "empty1"},
        {"steps": [], "done": False, "reply": "empty2"},
        {"steps": [{"kind": "wait_settle"}], "done": False, "reply": "waiting"},
        {"steps": [], "done": False, "reply": "empty3"},
        {"steps": [], "done": False, "reply": "empty4"},
    ]
    idx = 0

    def empty_handler(req: httpx.Request) -> httpx.Response:
        nonlocal idx
        obj = plan_seq[min(idx, len(plan_seq) - 1)]
        idx += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(obj)}}]})

    class _WaitSeat(_MockSeat):
        async def capture_diff(self, **kwargs: Any) -> Any:
            await asyncio.sleep(0.002)
            return SimpleNamespace(
                jpeg_bytes=self._jpeg,
                frame_hash="h1",
                changed=False,
                full_frame=False,
                geometry_seq=0,
            )

    async with httpx.AsyncClient(transport=httpx.MockTransport(empty_handler)) as http:
        planner = ChunkPlanner(
            _WaitSeat(),
            http_client=http,
            planner_url="http://localhost/p0003-wait/v1",
            planner_model="wait-m",
            planner_api_key="",
            planner_cli="off",
            max_consecutive_empty_turns=4,
        )
        res = await planner.execute("finish task", mode="live", max_rounds=8)
        assert res.ok is False
        assert res.status == "empty_plan_loop"
        assert res.rounds_executed == 5

    # Part B: shared _model_capabilities across planner instances avoids re-probing HTTP 400
    seen_re: list[bool] = []

    def cap_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode())
        has_re = "reasoning_effort" in body
        seen_re.append(has_re)
        if has_re:
            return httpx.Response(400, json={"error": "unsupported parameter: reasoning_effort"})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"steps":[],"done":true,"reply":"ok"}'}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(cap_handler)) as http:
        p1 = ChunkPlanner(
            _MockSeat(),
            http_client=http,
            planner_url="http://localhost/p0003-caps/v1",
            planner_model="shared-cap-m",
            planner_api_key="",
            planner_cli="off",
            reasoning_effort="low",
        )
        r1 = await p1.execute("done now", mode="live", max_rounds=1)
        assert r1.ok is True
        assert seen_re == [True, False]

        p2 = ChunkPlanner(
            _MockSeat(),
            http_client=http,
            planner_url="http://localhost/p0003-caps/v1",
            planner_model="shared-cap-m",
            planner_api_key="",
            planner_cli="off",
            reasoning_effort="low",
        )
        r2 = await p2.execute("done again", mode="live", max_rounds=1)
        assert r2.ok is True
        assert seen_re == [True, False, False]


def test_arena_hints_quarantined_from_planner_parsing_and_prompt_registry() -> None:
    from seatbox import planner_parsing, prompt_profiles_arena, prompt_registry

    pp_src = (REPO_ROOT / "seatbox" / "planner_parsing.py").read_text(encoding="utf-8")
    pr_src = (REPO_ROOT / "seatbox" / "prompt_registry.py").read_text(encoding="utf-8")

    assert "shell/cup shuffle" not in pp_src
    assert 'CHUNK_SYSTEM_PROMPT = """' not in pp_src
    assert "solve_schedule_grid" not in pr_src
    assert "watch_cue_bars" not in pr_src
    assert "bridge_gaps" not in pr_src
    assert "sort_topview" not in pr_src
    assert "select_by_speech" not in pr_src
    assert 'REALTIME_BENCH_ADDENDUM = """' not in pr_src

    assert planner_parsing.CHUNK_SYSTEM_PROMPT is prompt_profiles_arena.CHUNK_SYSTEM_PROMPT
    assert prompt_registry.REALTIME_BENCH_ADDENDUM is prompt_profiles_arena.REALTIME_BENCH_ADDENDUM
    rb_prompt, rb_names = prompt_registry.build_desktop_system_prompt(profile="realtime-bench")
    assert "realtime_bench" in rb_names
    assert "watch_and_track" in rb_prompt


@pytest.mark.asyncio
async def test_stop_current_action_honors_arbitrary_reason_in_blind_mode_but_guards_arena() -> None:
    """In blind mode stop_current_action interrupts active autonomous controllers without magic keywords."""
    from seatbox._live_session_dispatch import execute_live_tool
    from seatbox.live_protocols import _ToolCallEvent
    from seatbox.live_session import LiveOmniConfig, LiveOmniSession

    async def _run_case(*, prompt_profile: str, reason: str) -> tuple[dict[str, Any], list[str]]:
        interrupts: list[str] = []
        sent: list[dict[str, Any]] = []
        running = {"on": True}

        class _MockMotor:
            def active_state(self) -> dict[str, Any]:
                return {"running": running["on"], "job_id": "job-auto", "interrupt_count": len(interrupts)}

            async def submit(self, steps: list[Any], **kwargs: Any) -> str:
                return "job-auto"

            async def interrupt(self, r: str = "") -> Any:
                interrupts.append(r)
                running["on"] = False
                return SimpleNamespace(
                    interrupted=True,
                    job_id="job-auto",
                    latency_ms=1.2,
                    released=True,
                    reason=r,
                )

        class _MockWS:
            async def send(self, raw: str) -> None:
                sent.append(json.loads(raw))

        session = LiveOmniSession(
            actor=FastActor(_MockSeat()),
            config=LiveOmniConfig(
                protocol="gemini_live",
                model="gemini-4-live",
                prompt_profile=prompt_profile,
            ),
            motor=_MockMotor(),  # type: ignore[arg-type]
        )
        session._active_reactive_job = ("job-auto", json.dumps(["watch_and_track"]))
        stop_ev = asyncio.Event()
        await execute_live_tool(
            session,
            _MockWS(),
            _ToolCallEvent(call_id="stop-1", name="stop_current_action", args={"reason": reason}),
            stop_ev,
            stop_ev,
        )
        resp = sent[-1]["toolResponse"]["functionResponses"][0]["response"]
        return resp, interrupts

    # Blind mode: default/non-keyword and manual-sounding reasons must interrupt cleanly
    for reason in ("model_stop", "wrong target", "manual switch to next control"):
        resp, interrupts = await _run_case(prompt_profile="auto", reason=reason)
        assert resp["ok"] is True
        assert resp["interrupted"] is True, f"blind mode refused stop for reason={reason!r}: {resp}"
        assert resp["released"] is True
        assert interrupts == [reason]

    # Arena mode: preserves guardrail against vague/manual stop reasons while honoring explicit stop
    arena_guarded, arena_int_guarded = await _run_case(prompt_profile="realtime-bench", reason="model_stop")
    assert arena_guarded["ok"] is True
    assert arena_guarded["interrupted"] is False
    assert arena_guarded["status"] == "already_running"
    assert arena_int_guarded == []

    arena_manual, arena_int_manual = await _run_case(prompt_profile="realtime-bench", reason="manual click abort")
    assert arena_manual["ok"] is True
    assert arena_manual["interrupted"] is False
    assert arena_int_manual == []

    arena_explicit, arena_int_explicit = await _run_case(prompt_profile="realtime-bench", reason="user_said_stop")
    assert arena_explicit["ok"] is True
    assert arena_explicit["interrupted"] is True
    assert arena_int_explicit == ["user_said_stop"]


@pytest.mark.parametrize(
    "current_override,expected_substr",
    [
        ({"false_verified": -1}, "false_verified"),
        ({"false_verified": float("nan")}, "false_verified"),
        ({"false_verified": float("inf")}, "false_verified"),
        ({"false_verified": "invalid"}, "false_verified"),
        ({"false_verified": True}, "false_verified"),
        ({"verified_rate": 1.5}, "verified_rate"),
        ({"verified_rate": -0.1}, "verified_rate"),
        ({"verified_rate": float("nan")}, "verified_rate"),
        ({"verified_rate": float("-inf")}, "verified_rate"),
        ({"verified_rate": "invalid"}, "verified_rate"),
        ({"verified_rate": False}, "verified_rate"),
        ({"false_verified_rate": -0.2}, "false_verified_rate"),
        ({"suite": {"metrics": {"verified_completion_rate": 1.2}}}, "verified_completion_rate"),
        ({"suite": {"metrics": {"false_completions_per_claimed_success": "bad"}}}, "false_completions_per_claimed_success"),
        ({"verified_jobs": 12, "total_jobs": 10}, "verified_rate"),
    ],
)
def test_compare_reports_rejects_malformed_verification_metrics(
    current_override: dict[str, Any],
    expected_substr: str,
) -> None:
    """compare_reports must fail closed (ok=False) on non-finite, negative, or out-of-range metrics."""
    from bench_report import compare_reports

    baseline = {"cap_p95_ms": 10.0, "verified_rate": 1.0, "false_verified": 0}
    current = {"cap_p95_ms": 10.0, **current_override}
    report = compare_reports(baseline, current)
    assert report["ok"] is False, f"expected ok=False for {current_override!r}, got {report}"
    assert report["verdict"] == "REGRESSION"
    assert any(expected_substr in msg for msg in report["regressions"]), report["regressions"]
    assert not any("dropped below minimum threshold" in msg for msg in report["regressions"]), report["regressions"]

