"""Phase 3 end-to-end synthetic physics, timing, and audio-visual sync verification gates (100% local, £0)."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from seatbox.audio_dsp import AudioDSP, matches_phrase
from seatbox.audio_stream import SeatAudioTranscriber
from seatbox.fast_actor import ActorStep, FastActor
from seatbox.live_runtime import LiveMotorController
from seatbox.live_session import LiveOmniConfig, LiveOmniSession, LiveSessionResult
from seatbox.native_client import NativeWaylandClient, RawFrame
from seatbox.seat import SeatConfig, SeatManager, detect_drm_render_node
from seatbox.timing import monotonic_ms, monotonic_s
from seatbox.visual_stream import VisualEventStream


def _encode_jpeg(rgb: np.ndarray, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _midi_to_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _make_textured_target(size: int = 39, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    patch = rng.integers(30, 235, (size, size, 3), dtype=np.uint8)
    im = Image.fromarray(patch, mode="RGB")
    dr = ImageDraw.Draw(im)
    dr.rectangle((2, 2, size - 3, size - 3), outline=(250, 210, 40), width=3)
    dr.line((4, size // 2, size - 5, size // 2), fill=(255, 255, 255), width=3)
    dr.line((size // 2, 4, size // 2, size - 5), fill=(30, 220, 240), width=3)
    return np.asarray(im, dtype=np.uint8)


def _draw_patch(canvas: np.ndarray, patch: np.ndarray, cx: int, cy: int) -> None:
    h, w = canvas.shape[:2]
    ph, pw = patch.shape[:2]
    y0, x0 = cy - ph // 2, cx - pw // 2
    y1, x1 = y0 + ph, x0 + pw
    if y0 < 0 or x0 < 0 or y1 > h or x1 > w:
        raise ValueError("patch out of bounds")
    canvas[y0:y1, x0:x1] = patch


def _synth_phrase(
    notes: list[int],
    *,
    rate: int = 16000,
    note_step_s: float = 0.45,
    note_dur_s: float = 0.30,
    start_s: float = 0.25,
    lead_amp: float = 0.42,
    pad_notes: tuple[int, ...] = (),
    pad_amp: float = 0.0,
) -> np.ndarray:
    """Synthesize a lead melody phrase (clean or layered over chord accompaniment)."""
    total_s = start_s + len(notes) * note_step_s + 0.25
    n = int(round(total_s * rate))
    t = np.arange(n, dtype=np.float64) / rate
    sig = np.zeros(n, dtype=np.float64)

    if pad_notes and pad_amp > 0.0:
        per_voice = pad_amp / max(1, len(pad_notes))
        for midi in pad_notes:
            f0 = _midi_to_hz(midi)
            sig += per_voice * (
                0.80 * np.sin(2.0 * math.pi * f0 * t)
                + 0.20 * np.sin(2.0 * math.pi * 2.0 * f0 * t)
            )

    for idx, midi in enumerate(notes):
        t0 = start_s + idx * note_step_s
        t1 = t0 + note_dur_s
        i0 = int(round(t0 * rate))
        i1 = min(n, int(round(t1 * rate)))
        local_t = np.arange(i1 - i0, dtype=np.float64) / rate
        env = np.ones_like(local_t)
        atk = max(1, int(0.008 * rate))
        rel = max(1, int(0.015 * rate))
        env[:atk] = np.linspace(0.0, 1.0, atk)
        env[-rel:] = np.linspace(1.0, 0.0, rel)
        f0 = _midi_to_hz(midi)
        tone = (
            1.00 * np.sin(2.0 * math.pi * f0 * local_t)
            + 0.45 * np.sin(2.0 * math.pi * 2.0 * f0 * local_t)
            + 0.22 * np.sin(2.0 * math.pi * 3.0 * f0 * local_t)
        )
        sig[i0:i1] += lead_amp * env * (tone / 1.4)

    return np.clip(sig, -1.0, 1.0).astype(np.float32)


def _synth_tone_pcm16(freq_hz: float, duration_s: float, *, rate: int = 16000, amp: float = 0.45) -> bytes:
    n = int(round(duration_s * rate))
    t = np.arange(n, dtype=np.float64) / rate
    env = np.ones(n, dtype=np.float64)
    atk = max(1, int(0.005 * rate))
    rel = max(1, int(0.010 * rate))
    env[:atk] = np.linspace(0.0, 1.0, atk)
    env[-rel:] = np.linspace(1.0, 0.0, rel)
    sig = amp * env * (
        0.75 * np.sin(2.0 * math.pi * freq_hz * t)
        + 0.25 * np.sin(2.0 * math.pi * 2.0 * freq_hz * t)
    )
    return (np.clip(sig, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def _server_url(server: Any) -> str:
    sock = server.sockets[0]
    host, port = sock.getsockname()[:2]
    return f"ws://{host}:{port}"


# ---------------------------------------------------------------------------
# Gate 1: Zero-copy CAP_RAW sustained >= 60 FPS in real headless Sway
# ---------------------------------------------------------------------------
@pytest.mark.integration
@pytest.mark.asyncio
async def test_gate1_cap_raw_sustained_60fps_headless_sway_zero_shm_leaks() -> None:
    """Real headless Sway seat @ 1280x800: CAP_RAW sustains >= 60 FPS, valid non-blank RGB, zero SHM leaks."""
    if not shutil.which("sway"):
        pytest.skip("sway unavailable")

    shm_dir = Path("/dev/shm")
    before_shm = {p.name for p in shm_dir.glob("seatbox-raw-*")}
    expected_drm = detect_drm_render_node(use_gpu=True)

    mgr = SeatManager()
    res = mgr.create(SeatConfig(width=1280, height=800, enable_atspi=False, use_gpu=True))
    assert res["ok"] is True, res
    seat = res["handle"]
    assert seat.drm_render_node == expected_drm

    # Paint a non-black solid background onto HEADLESS-1 so rendered frames carry verifiable non-blank RGB pixels
    painted_bg = False
    swaymsg = shutil.which("swaymsg")
    if swaymsg and seat.swaysock:
        proc = subprocess.run(
            [swaymsg, "-s", seat.swaysock, "output", "HEADLESS-1", "bg", "#2a4c7d", "solid_color"],
            env=dict(seat.env),
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        painted_bg = proc.returncode == 0

    client = NativeWaylandClient(env=seat.env)
    own_shm: Path | None = None
    try:
        info = await client.start()
        assert info["ok"] is True, info
        assert client.proc is not None
        own_shm = shm_dir / f"seatbox-raw-{client.proc.pid}"

        # Warm up 3 frames so Sway commits the background and SHM segment is allocated
        for _ in range(3):
            warm = await client.capture_raw(scale=1.0)
            assert warm.rgb.shape == (800, 1280, 3)

        assert client._cap_raw_unsupported is False, "Expected zero-copy CAP_RAW path, fell back to JPEG"
        assert own_shm.exists(), f"Expected POSIX SHM segment {own_shm} to exist during CAP_RAW"

        n_frames = 75
        prev_mono = 0.0
        last_frame: RawFrame | None = None
        t0 = time.monotonic()
        for _ in range(n_frames):
            frame = await client.capture_raw(scale=1.0)
            assert isinstance(frame, RawFrame)
            assert frame.width == 1280 and frame.height == 800
            assert frame.rgb.shape == (800, 1280, 3)
            assert frame.rgb.dtype == np.uint8
            assert frame.rgb.flags.owndata
            assert frame.mono_ms >= prev_mono
            prev_mono = frame.mono_ms
            last_frame = frame
        elapsed_s = time.monotonic() - t0
        fps = n_frames / max(1e-6, elapsed_s)

        assert last_frame is not None
        assert int(last_frame.rgb.max()) > 0, "Captured frame is completely blank (all zeros)"
        if painted_bg:
            center_px = last_frame.rgb[400, 640]
            assert abs(int(center_px[0]) - 0x2A) <= 4
            assert abs(int(center_px[1]) - 0x4C) <= 4
            assert abs(int(center_px[2]) - 0x7D) <= 4

        print(
            f"[GATE 1] CAP_RAW 1280x800: {fps:.2f} FPS ({n_frames} frames in {elapsed_s*1000:.1f} ms, "
            f"drm={seat.drm_render_node or 'fallback'})"
        )
        assert fps >= 60.0, f"Sustained CAP_RAW FPS {fps:.2f} < 60.0"
    finally:
        await client.close()
        mgr.stop_all()

    if own_shm is not None:
        assert not own_shm.exists(), f"SHM segment leaked after teardown: {own_shm}"
    after_shm = {p.name for p in shm_dir.glob("seatbox-raw-*")}
    leaked = sorted(after_shm - before_shm)
    assert not leaked, f"Leaked /dev/shm/seatbox-raw-* files after teardown: {leaked}"


# ---------------------------------------------------------------------------
# Gate 2: Audio-visual clock skew <= 20 ms across PipeWire PCM -> AudioDSP -> VisualEventStream
# ---------------------------------------------------------------------------
def test_gate2_audio_visual_clock_skew_under_20ms() -> None:
    """Unified monotonic clock aligns PCM tap, AudioDSP onset, and VisualEventStream frame within <= 20.0 ms."""
    rate = 16000
    chunk_bytes = 640  # 20 ms @ 16 kHz mono s16le
    chunk_dur_s = 0.020

    tr = SeatAudioTranscriber("gate2_av_sync", enable_dsp=True, use_vad=False)
    assert tr.dsp is not None

    pcm_skew_ms: list[float] = []

    def _on_pcm(chunk: bytes, end_mono_s: float) -> None:
        assert len(chunk) == chunk_bytes
        pcm_skew_ms.append(abs(end_mono_s * 1000.0 - monotonic_ms()))

    tr.subscribe_pcm(_on_pcm)

    dark_rgb = np.full((90, 160, 3), (12, 16, 26), dtype=np.uint8)
    dark_jpeg = _encode_jpeg(dark_rgb)

    stream = VisualEventStream(client=None, change_threshold=0.02, min_event_gap_ms=100.0)
    stream.note_reference_frame(dark_jpeg, mono_ms=monotonic_ms())

    # 3 synchronized audio-visual onset bursts with distinct colors so all 3 transient keyframes stay distinct
    burst_specs = [
        (523.25, (240, 60, 60)),   # C5 + red flash
        (659.25, (60, 235, 90)),   # E5 + green flash
        (880.00, (70, 140, 250)),  # A5 + blue flash
    ]
    silence_lead = bytes(int(round(0.20 * rate)) * 2)  # 200 ms silence
    silence_tail = bytes(int(round(0.16 * rate)) * 2)  # 160 ms silence

    visual_flash_mono_ms: list[float] = []
    t_cursor = monotonic_s()

    def _feed_paced(pcm_bytes: bytes) -> None:
        nonlocal t_cursor
        assert len(pcm_bytes) % chunk_bytes == 0
        n_chunks = len(pcm_bytes) // chunk_bytes
        for i in range(n_chunks):
            t_cursor += chunk_dur_s
            rem = t_cursor - monotonic_s()
            if rem > 0.0:
                time.sleep(rem)
            seg = pcm_bytes[i * chunk_bytes : (i + 1) * chunk_bytes]
            tr.ingest_pcm(seg)

    try:
        # Establish sample clock with quiet lead-in
        _feed_paced(silence_lead)

        for freq_hz, rgb_col in burst_specs:
            # Visual flash happens right at the start of the tonal onset burst
            tone_pcm = _synth_tone_pcm16(freq_hz, 0.20, rate=rate, amp=0.45)
            # Push the visual flash immediately before chunk 0 completes so onset time and visual frame align
            t_onset_target = t_cursor
            rem0 = t_onset_target - monotonic_s()
            if rem0 > 0.0:
                time.sleep(rem0)
            flash_rgb = dark_rgb.copy()
            flash_rgb[15:75, 30:130] = rgb_col
            vis_ms = monotonic_ms()
            saved = stream.push_frame(_encode_jpeg(flash_rgb), mono_ms=vis_ms, frame_hash=f"flash-{freq_hz}")
            assert saved is True
            visual_flash_mono_ms.append(vis_ms)

            _feed_paced(tone_pcm)
            # Return screen to dark baseline between bursts
            stream.push_frame(dark_jpeg, mono_ms=monotonic_ms(), frame_hash="dark")
            _feed_paced(silence_tail)

        audio_events = [e for e in tr.dsp.since() if e.midi is not None]
        assert len(audio_events) == len(burst_specs), f"Expected {len(burst_specs)} DSP onsets, got {audio_events}"
        assert len(visual_flash_mono_ms) == len(burst_specs)

        # Verify every audio onset aligns to its paired visual keyframe timestamp within <= 20.0 ms
        skews_ms = [
            abs(ev.timestamp * 1000.0 - vis_ms)
            for ev, vis_ms in zip(audio_events, visual_flash_mono_ms, strict=True)
        ]
        max_av_skew_ms = max(skews_ms)
        max_pcm_skew_ms = max(pcm_skew_ms) if pcm_skew_ms else 999.0

        # Verify VisualEventStream pins all 3 transient flash frames using AudioDSP onset timestamps
        audio_onset_ms = [ev.timestamp * 1000.0 for ev in audio_events]
        pinned = stream.pop_transient_keyframes(
            dark_jpeg,
            max_frames=3,
            pinned_mono_ms=audio_onset_ms,
            pin_tag="AUDIO ONSET",
        )
        assert len(pinned) == 3
        assert all(kf.tag == "AUDIO ONSET" for kf in pinned)
        pinned_skews_ms = [
            abs(kf.mono_ms - onset_ms)
            for kf, onset_ms in zip(pinned, audio_onset_ms, strict=True)
        ]
        max_pinned_skew_ms = max(pinned_skews_ms)

        print(
            f"[GATE 2] AV clock skew: max_av={max_av_skew_ms:.2f} ms, "
            f"max_pinned={max_pinned_skew_ms:.2f} ms, max_pcm_tap={max_pcm_skew_ms:.2f} ms"
        )
        assert max_pcm_skew_ms <= 20.0, f"PCM tap skew {max_pcm_skew_ms:.2f} ms > 20.0 ms"
        assert max_av_skew_ms <= 20.0, f"Audio-visual clock skew {max_av_skew_ms:.2f} ms > 20.0 ms"
        assert max_pinned_skew_ms <= 20.0, f"Pinned keyframe skew {max_pinned_skew_ms:.2f} ms > 20.0 ms"
    finally:
        tr.unsubscribe_pcm(_on_pcm)
        tr.close()


# ---------------------------------------------------------------------------
# Gate 3: Barge-in release latency <= 50 ms with 0 stuck keys/buttons
#         (end-to-end through LiveOmniSession + LiveMotorController)
# ---------------------------------------------------------------------------
class _BargeInInstrumentedSeat:
    width = 240
    height = 160
    hypr = None

    def __init__(self) -> None:
        im = Image.new("RGB", (self.width, self.height), (20, 24, 38))
        dr = ImageDraw.Draw(im)
        dr.rectangle((106, 68, 134, 92), fill=(240, 82, 36))
        dr.line((114, 80, 126, 80), fill=(255, 255, 255), width=3)
        self._rgb = np.asarray(im, dtype=np.uint8)
        self._jpeg = _encode_jpeg(self._rgb)
        self.events: list[tuple[float, str, Any]] = []
        self.held_buttons: dict[str, int] = {}
        self.held_keys: dict[int, int] = {}
        self.held_mods: int = 0
        self.had_negative_balance = False
        self.first_button_down = asyncio.Event()
        self.first_key_down = asyncio.Event()

    async def capture_raw(self, scale: float = 1.0) -> RawFrame:
        await asyncio.sleep(0.004)
        return RawFrame(rgb=self._rgb, mono_ms=monotonic_ms(), width=self.width, height=self.height)

    async def capture(self, *args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(0.004)
        return SimpleNamespace(jpeg_bytes=self._jpeg, frame_hash="h1")

    async def capture_region(self, *args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(0.004)
        return SimpleNamespace(jpeg_bytes=self._jpeg, frame_hash="h1")

    async def move_abs(self, x: int, y: int) -> None:
        self.events.append((monotonic_s(), "move_abs", (int(x), int(y))))

    async def button(self, name: str, down: bool) -> None:
        self.events.append((monotonic_s(), "button", (name, bool(down))))
        cur = self.held_buttons.get(name, 0) + (1 if down else -1)
        if cur < 0:
            self.had_negative_balance = True
        self.held_buttons[name] = cur
        if down:
            self.first_button_down.set()

    async def key(self, code: int, down: bool) -> None:
        self.events.append((monotonic_s(), "key", (int(code), bool(down))))
        cur = self.held_keys.get(code, 0) + (1 if down else -1)
        if cur < 0:
            self.had_negative_balance = True
        self.held_keys[code] = cur
        if down:
            self.first_key_down.set()

    async def modifiers(self, mask: int) -> None:
        self.events.append((monotonic_s(), "modifiers", int(mask)))
        self.held_mods = int(mask)

    async def release_all(self) -> dict[str, Any]:
        self.events.append((monotonic_s(), "release_all", None))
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


@pytest.mark.asyncio
async def test_gate3_barge_in_release_under_50ms_zero_stuck_inputs_e2e_live_ws() -> None:
    """Loopback Gemini Live WS -> LiveOmniSession -> LiveMotorController: <=50ms barge-in on hold_and_track & hold_key."""
    websockets = pytest.importorskip("websockets")
    seat = _BargeInInstrumentedSeat()
    actor = FastActor(seat)
    motor = LiveMotorController(actor)

    timings: dict[str, float] = {}
    tool_responses: dict[str, dict[str, Any]] = {}

    async def _handler(ws: Any) -> None:
        raw_setup = await asyncio.wait_for(ws.recv(), timeout=2.0)
        assert "setup" in json.loads(raw_setup)
        await ws.send(json.dumps({"setupComplete": {}}))

        got_video = asyncio.Event()
        resp_events: dict[str, asyncio.Event] = {}

        async def _reader() -> None:
            async for raw in ws:
                msg = json.loads(raw)
                if "realtimeInput" in msg and "video" in msg["realtimeInput"]:
                    assert base64.b64decode(msg["realtimeInput"]["video"]["data"])
                    got_video.set()
                elif "toolResponse" in msg:
                    for fr in msg["toolResponse"].get("functionResponses", []):
                        cid = str(fr.get("id") or "")
                        tool_responses[cid] = fr
                        ev = resp_events.get(cid)
                        if ev is not None:
                            ev.set()

        reader_task = asyncio.create_task(_reader())
        try:
            await asyncio.wait_for(got_video.wait(), timeout=2.0)

            async def _call(cid: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
                resp_events[cid] = asyncio.Event()
                await ws.send(
                    json.dumps({"toolCall": {"functionCalls": [{"id": cid, "name": name, "args": args}]}})
                )
                await asyncio.wait_for(resp_events[cid].wait(), timeout=2.0)
                return tool_responses[cid]["response"]

            # Phase A: trigger long hold_and_track, then barge in mid-hold with act([click], replace=True)
            await _call(
                "call-hold-track",
                "act",
                {
                    "steps": [{"kind": "hold_and_track", "target": "@xy:500,500", "track_timeout_ms": 5000}],
                    "replace": True,
                },
            )
            await asyncio.wait_for(seat.first_button_down.wait(), timeout=1.0)
            await asyncio.sleep(0.035)
            assert seat.total_held_buttons() == 1

            timings["btn_barge_send"] = monotonic_s()
            resp_barge_btn = await _call(
                "call-barge-click-1",
                "act",
                {
                    "steps": [{"kind": "click", "target": "@xy:900,200"}],
                    "replace": True,
                },
            )
            assert resp_barge_btn["ok"] is True
            assert resp_barge_btn["barge_in"] is True
            await asyncio.sleep(0.04)

            # Phase B: trigger long hold_key, then barge in mid-hold with act([click], replace=True)
            await _call(
                "call-hold-key",
                "act",
                {
                    "steps": [{"kind": "hold_key", "keys": "w", "hold_ms": 5000}],
                    "replace": True,
                },
            )
            await asyncio.wait_for(seat.first_key_down.wait(), timeout=1.0)
            await asyncio.sleep(0.035)
            assert seat.total_held_keys() == 1

            timings["key_barge_send"] = monotonic_s()
            resp_barge_key = await _call(
                "call-barge-click-2",
                "act",
                {
                    "steps": [{"kind": "click", "target": "@xy:250,750"}],
                    "replace": True,
                },
            )
            assert resp_barge_key["ok"] is True
            assert resp_barge_key["barge_in"] is True
            await asyncio.sleep(0.04)

            await _call("call-done", "done", {"summary": "barge-in gate verified"})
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
        session = LiveOmniSession(actor, cfg, motor=motor)
        result = await session.run("Gate 3 end-to-end barge-in latency and input release check")

    assert isinstance(result, LiveSessionResult)
    assert result.ok is True and result.done is True
    assert result.barge_ins >= 2

    # Verify button("left", False) strictly precedes replacement move_abs(216, 32) and click press
    btn_events = [(i, ev) for i, ev in enumerate(seat.events) if ev[1] == "button"]
    assert len(btn_events) >= 4
    assert [ev[2] for _, ev in btn_events[:4]] == [
        ("left", True),
        ("left", False),
        ("left", True),
        ("left", False),
    ]
    hold_release_idx, hold_release_ev = btn_events[1]
    click1_press_idx = btn_events[2][0]
    click1_moves = [
        i
        for i, ev in enumerate(seat.events)
        if ev[1] == "move_abs" and abs(ev[2][0] - 216) <= 2 and abs(ev[2][1] - 32) <= 2
    ]
    assert click1_moves, f"Replacement click move_abs(216, 32) missing: {seat.events}"
    assert hold_release_idx < click1_moves[0] < click1_press_idx

    # Verify key("w"=17, False) strictly precedes replacement click 2 move_abs(60, 120)
    key_events = [(i, ev) for i, ev in enumerate(seat.events) if ev[1] == "key"]
    assert len(key_events) == 2
    assert key_events[0][1][2][1] is True and key_events[1][1][2][1] is False
    key_release_idx, key_release_ev = key_events[1]
    click2_moves = [
        i
        for i, ev in enumerate(seat.events)
        if ev[1] == "move_abs" and abs(ev[2][0] - 60) <= 2 and abs(ev[2][1] - 120) <= 2
    ]
    assert click2_moves, f"Replacement click2 move_abs(60, 120) missing: {seat.events}"
    assert key_release_idx < click2_moves[0]

    # Measure true end-to-end WS send -> input release latency
    btn_release_ms = (hold_release_ev[0] - timings["btn_barge_send"]) * 1000.0
    key_release_ms = (key_release_ev[0] - timings["key_barge_send"]) * 1000.0
    resp_btn_ms = float(tool_responses["call-barge-click-1"]["response"]["latency_ms"])
    resp_key_ms = float(tool_responses["call-barge-click-2"]["response"]["latency_ms"])

    print(
        f"[GATE 3] Barge-in WS->release: hold_and_track={btn_release_ms:.2f} ms (motor={resp_btn_ms:.2f} ms), "
        f"hold_key={key_release_ms:.2f} ms (motor={resp_key_ms:.2f} ms), "
        f"held_buttons={seat.total_held_buttons()}, held_keys={seat.total_held_keys()}"
    )
    assert 0.0 <= btn_release_ms <= 50.0, f"hold_and_track barge-in release took {btn_release_ms:.2f} ms > 50 ms"
    assert 0.0 <= key_release_ms <= 50.0, f"hold_key barge-in release took {key_release_ms:.2f} ms > 50 ms"
    assert resp_btn_ms <= 50.0 and resp_key_ms <= 50.0
    assert seat.total_held_buttons() == 0
    assert seat.total_held_keys() == 0
    assert seat.held_mods == 0
    assert not seat.had_negative_balance


# ---------------------------------------------------------------------------
# Gate 4: Polyphonic melody match F1 = 1.0, 0 false alarms on 1-semitone distractors
# ---------------------------------------------------------------------------
def test_gate4_polyphonic_melody_f1_perfect_zero_false_alarms() -> None:
    """AudioDSP achieves F1 == 1.0 on clean+accompanied targets and 0 false alarms on 1-semitone distractors."""
    rate = 16000
    chunk = 320  # 20 ms chunks
    target = [72, 76, 79, 81, 79]  # C5-E5-G5-A5-G5

    cases: list[tuple[str, np.ndarray, bool]] = [
        # Positives: clean + chord-accompanied + legato
        ("clean_target", _synth_phrase(target, rate=rate), True),
        (
            "bass_pad_target",
            _synth_phrase(target, rate=rate, pad_notes=(48, 55), pad_amp=0.16),
            True,
        ),
        (
            "triad_chord_target",
            _synth_phrase(target, rate=rate, pad_notes=(48, 52, 55), pad_amp=0.18),
            True,
        ),
        (
            "legato_pad_target",
            _synth_phrase(
                target,
                rate=rate,
                note_step_s=0.45,
                note_dur_s=0.45,
                lead_amp=0.38,
                pad_notes=(48, 55),
                pad_amp=0.18,
            ),
            True,
        ),
        # Negatives: 1-semitone-off distractors (clean + accompanied)
        ("clean_dist_note4_flat", _synth_phrase([72, 76, 79, 80, 79], rate=rate), False),
        (
            "pad_dist_note4_flat",
            _synth_phrase([72, 76, 79, 80, 79], rate=rate, pad_notes=(48, 55), pad_amp=0.16),
            False,
        ),
        (
            "pad_dist_note2_flat",
            _synth_phrase([72, 75, 79, 81, 79], rate=rate, pad_notes=(48, 55), pad_amp=0.16),
            False,
        ),
        (
            "pad_dist_note3_sharp",
            _synth_phrase([72, 76, 80, 81, 79], rate=rate, pad_notes=(48, 55), pad_amp=0.16),
            False,
        ),
    ]

    tp = fp = fn = tn = 0
    transpose_false_alarms = 0
    for label, pcm, truth in cases:
        dsp = AudioDSP(rate)
        for i in range(0, len(pcm), chunk):
            end = min(len(pcm), i + chunk)
            dsp.feed(pcm[i:end], end_time=end / rate)
        extracted = [int(e.midi) for e in dsp.since() if e.midi is not None]
        pred = matches_phrase(extracted, target, transpose=False)
        if truth and pred:
            tp += 1
        elif truth and not pred:
            fn += 1
            raise AssertionError(f"False negative on {label}: extracted={extracted}, target={target}")
        elif not truth and pred:
            fp += 1
            raise AssertionError(f"False alarm on {label}: extracted={extracted}, target={target}")
        else:
            tn += 1
        if not truth and matches_phrase(extracted, target, transpose=True):
            transpose_false_alarms += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    print(
        f"[GATE 4] Polyphonic melody: TP={tp}, FP={fp}, FN={fn}, TN={tn}, "
        f"precision={precision:.3f}, recall={recall:.3f}, F1={f1:.3f}"
    )
    assert fp == 0
    assert transpose_false_alarms == 0
    assert precision == 1.0
    assert recall == 1.0
    assert f1 == 1.0


# ---------------------------------------------------------------------------
# Gate 5: Velocity-lead visual servoing tracking error <= 6 px at 120 px/s
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_gate5_velocity_lead_servoing_error_under_6px_at_120px_s() -> None:
    """FastActor + servo_target @ 60 Hz capture_raw() tracks 120 px/s within <= 6.0 px and triggers <= 30 ms."""
    w, h = 640, 360
    vx_true = 120.0  # px/s
    lead_ms = 80.0
    lead_s = lead_ms / 1000.0
    start_x, start_y = 100.0, 180.0
    patch = _make_textured_target(size=39, seed=77)
    indicator_color = (30, 235, 80)
    frame_period_s = 1.0 / 60.0

    class _Servo60HzSeat:
        width, height = w, h
        hypr = None

        def __init__(self) -> None:
            self.t0: float | None = None
            self.next_tick: float | None = None
            self.indicator_shown_at: float | None = None
            self.raw_calls = 0
            self.jpeg_calls = 0
            self.moves: list[tuple[float, int, int]] = []
            self.keys: list[tuple[float, int, bool]] = []

        def _render(self, now: float) -> np.ndarray:
            if self.t0 is None:
                self.t0 = now
            elapsed = now - self.t0
            cx = int(round(min(w - 30, start_x + vx_true * elapsed)))
            cy = int(round(start_y))
            bg = np.full((h, w, 3), (18, 22, 34), dtype=np.uint8)
            _draw_patch(bg, patch, cx, cy)
            # Alignment indicator appears after 300 ms (~18 frames of steady-state tracking)
            if elapsed >= 0.30:
                if self.indicator_shown_at is None:
                    self.indicator_shown_at = now
                bg[30:80, 500:580] = indicator_color
            return bg

        async def capture_raw(self, scale: float = 1.0) -> RawFrame:
            self.raw_calls += 1
            now = monotonic_s()
            if self.next_tick is None:
                self.next_tick = now + frame_period_s
            else:
                rem = self.next_tick - now
                if rem > 0.0:
                    await asyncio.sleep(rem)
                now = monotonic_s()
                self.next_tick = max(self.next_tick + frame_period_s, now)
            return RawFrame(rgb=self._render(now), mono_ms=now * 1000.0, width=w, height=h)

        async def capture(self, *args: Any, **kwargs: Any) -> Any:
            self.jpeg_calls += 1
            now = monotonic_s()
            return SimpleNamespace(jpeg_bytes=_encode_jpeg(self._render(now)), frame_hash="")

        async def move_abs(self, x: int, y: int) -> None:
            self.moves.append((monotonic_s(), int(x), int(y)))

        async def key(self, k: int, down: bool) -> None:
            self.keys.append((monotonic_s(), int(k), bool(down)))

        async def modifiers(self, mask: int) -> None:
            return None

    seat = _Servo60HzSeat()
    start_nx = start_x * 1000.0 / (w - 1)
    start_ny = start_y * 1000.0 / (h - 1)
    step = ActorStep(
        "servo_target",
        target=f"@xy:{start_nx:.2f},{start_ny:.2f}",
        watch_box=(750.0, 50.0, 950.0, 250.0),
        lead_ms=lead_ms,
        trigger_color=indicator_color,
        trigger_keys="space",
        repeat=1,
        cooldown_ms=100.0,
        min_ratio=0.06,
        tolerance=65,
        track_timeout_ms=1500.0,
    )
    res = await FastActor(seat).run_chunk([step])
    assert res.ok, f"servo_target failed: {res}"
    assert seat.raw_calls >= 10
    assert seat.jpeg_calls == 0
    assert seat.t0 is not None and seat.indicator_shown_at is not None

    # Steady-state tracking error at arrival (t_mv + lead_s) after 5 warmup frames
    assert len(seat.moves) >= 8
    arrival_errors_px: list[float] = []
    for t_mv, mx, my in seat.moves[5:]:
        target_at_arrival_x = start_x + vx_true * ((t_mv + lead_s) - seat.t0)
        err_px = math.hypot(mx - target_at_arrival_x, my - start_y)
        arrival_errors_px.append(err_px)

    sorted_errs = sorted(arrival_errors_px)
    median_err_px = sorted_errs[len(sorted_errs) // 2]
    mean_err_px = sum(arrival_errors_px) / len(arrival_errors_px)

    # Trigger keys fired within <= 30 ms of alignment indicator appearing and cleanly released
    assert [(k, d) for _, k, d in seat.keys] == [(57, True), (57, False)]
    reaction_ms = (seat.keys[0][0] - seat.indicator_shown_at) * 1000.0

    print(
        f"[GATE 5] Velocity-lead servoing @ 120 px/s: median_err={median_err_px:.2f} px, "
        f"mean_err={mean_err_px:.2f} px, trigger_latency={reaction_ms:.2f} ms, "
        f"raw_frames={seat.raw_calls}"
    )
    assert median_err_px <= 6.0, f"Median steady-state arrival error {median_err_px:.2f} px > 6.0 px"
    assert mean_err_px <= 6.0, f"Mean steady-state arrival error {mean_err_px:.2f} px > 6.0 px"
    assert 0.0 <= reaction_ms <= 30.0, f"Alignment trigger latency {reaction_ms:.2f} ms > 30.0 ms"
