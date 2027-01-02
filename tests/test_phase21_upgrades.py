from __future__ import annotations

import io
import json
import time
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from seatbox.chunk_planner import ChunkPlanner
from seatbox.fast_actor import ActorStep, FastActor
from seatbox.speech_control import addressed_stop
from seatbox.visual_stream import VisualEventStream, compose_keyframe_strip


def _solid_jpg(rgb: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (320, 180), rgb).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_visual_stream_pins_voice_onset_and_builds_multiframe_grid():
    stream = VisualEventStream(client=None, min_event_gap_ms=100.0, change_threshold=0.01)
    colors = [
        (20, 20, 20),
        (220, 30, 30),
        (30, 220, 30),
        (30, 30, 220),
        (220, 220, 30),
        (220, 30, 220),
        (30, 220, 220),
    ]
    stream.push_frame(_solid_jpg(colors[0]), mono_ms=1000.0)
    for idx, col in enumerate(colors[1:], start=1):
        assert stream.push_frame(_solid_jpg(col), mono_ms=1000.0 + idx * 500.0)

    # Voice onset at 2050ms corresponds to frame at 2000ms (colors[2], green)
    frames = stream.pop_transient_keyframes(
        _solid_jpg((250, 250, 250)),
        max_frames=4,
        pinned_mono_ms=[2050.0],
    )
    assert len(frames) == 4
    tagged = [f for f in frames if f.tag == "VOICE ONSET"]
    assert len(tagged) == 1
    assert tagged[0].mono_ms == 2000.0

    strip = compose_keyframe_strip(frames, now_mono_ms=4500.0, max_frames=6, tile_width=440)
    assert strip
    with Image.open(io.BytesIO(strip)) as im:
        # 4 frames render as a 2-row x 3-col compact grid
        assert im.height > 300


@pytest.mark.parametrize("text,expected", [
    ("Stop!", True),
    ("Stop now!", True),
    ("Stop printing!", True),
    ("Nova, stop!", True),
    ("Please stop, Nova.", True),
    ("Sam, stop!", False),
    ("Stop, Sam!", False),
    ("Stop printing, Sam.", False),
    ("Don't stop!", False),
    ('He said "stop"', False),
])
def test_addressed_stop_accepts_direct_and_rejects_other_names(text, expected):
    assert addressed_stop(text, "Nova", require_name=False) is expected


async def test_realtime_payload_flags_and_400_fallback():
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        seen_payloads.append(body)
        if "reasoning_effort" in body or "response_format" in body:
            return httpx.Response(400, json={"error": {"message": "unsupported parameter"}})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"done":true,"steps":[],"reply":"ok"}'}}]},
        )

    class Screen:
        width, height = 320, 180
        hypr = None

        async def capture(self, *args, **kwargs):
            return SimpleNamespace(jpeg_bytes=_solid_jpg((40, 45, 55)), frame_hash="f1")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        planner = ChunkPlanner(
            Screen(),
            http_client=client,
            planner_url="http://localhost/v1",
            planner_api_key="",
            realtime=True,
        )
        res = await planner.execute("Inspect the current arrangement and confirm.", max_rounds=1)
        assert res.ok and res.reply == "ok"
        # Optional params are stripped one at a time so rejecting reasoning_effort keeps json_object recovery.
        assert len(seen_payloads) == 3
        assert seen_payloads[0]["reasoning_effort"] == "low"
        assert seen_payloads[0]["response_format"] == {"type": "json_object"}
        assert "reasoning_effort" not in seen_payloads[1]
        assert seen_payloads[1]["response_format"] == {"type": "json_object"}
        assert "reasoning_effort" not in seen_payloads[2]
        assert "response_format" not in seen_payloads[2]
        # Second call remembers unsupported params and skips them immediately
        res2 = await planner.execute("Inspect the current arrangement again.", max_rounds=1)
        assert res2.ok and len(seen_payloads) == 4
        assert "reasoning_effort" not in seen_payloads[3]
        assert "response_format" not in seen_payloads[3]


async def test_adaptive_reasoning_and_429_model_failover():
    seen: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        m = body["model"]
        seen.append((m, body.get("reasoning_effort")))
        if m == "primary-model" and len(seen) == 2:
            return httpx.Response(429, json={"error": {"message": "rate limited"}})
        if len(seen) == 1:
            return httpx.Response(
                200,
                json={"model": m, "choices": [{"message": {"content": '{"done":false,"steps":[{"kind":"hotkey","keys":"space"}],"reply":"r1"}'}}]},
            )
        return httpx.Response(
            200,
            json={"model": m, "choices": [{"message": {"content": '{"done":true,"steps":[],"reply":"r2"}'}}]},
        )

    class Screen:
        width, height = 320, 180
        hypr = None

        async def capture(self, *args, **kwargs):
            return SimpleNamespace(jpeg_bytes=_solid_jpg((40, 45, 55)), frame_hash="f1")

        async def key(self, k, down):
            pass

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        planner = ChunkPlanner(
            Screen(),
            http_client=client,
            planner_url="http://localhost/v1",
            planner_model="primary-model",
            planner_fallback_models=["backup-model"],
            planner_api_key="",
            realtime=True,
        )
        res = await planner.execute("Inspect and run the control sequence.", max_rounds=3)
        assert res.ok and res.reply == "r2"
        assert seen == [
            ("primary-model", "low"),
            ("primary-model", "none"),
            ("backup-model", "none"),
        ]


async def test_empty_200_body_fails_cleanly_without_raw_json_decode_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"", headers={"content-type": "application/json"})

    class Screen:
        width, height = 320, 180
        hypr = None

        async def capture(self, *args, **kwargs):
            return SimpleNamespace(jpeg_bytes=_solid_jpg((40, 45, 55)), frame_hash="f1")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        planner = ChunkPlanner(
            Screen(),
            http_client=client,
            planner_url="http://localhost/v1",
            planner_api_key="",
            realtime=True,
        )
        res = await planner.execute("Inspect the current arrangement and report.", max_rounds=1)
        assert not res.ok and "ValueError" in res.error


def test_safety_guard_allows_canvas_erase_tool_but_blocks_destructive_erase():
    from seatbox.safety_guard import ActionSafetyGuard

    guard = ActionSafetyGuard(review_mode="block")
    assert guard.inspect(target_label="Erase E", action_type="click").safe
    assert guard.inspect(target_label="Erase", action_type="click").safe
    assert not guard.inspect(target_label="Erase all data", action_type="click").safe
    assert not guard.inspect(target_label="Erase disk", action_type="click").safe


async def test_visual_stream_stop_waits_for_inflight_capture_without_cancel():
    import asyncio

    entered = asyncio.Event()
    finished = False

    class SlowCaptureClient:
        async def capture(self, *args, **kwargs):
            nonlocal finished
            entered.set()
            await asyncio.sleep(0.08)
            finished = True
            return SimpleNamespace(jpeg_bytes=_solid_jpg((90, 90, 90)), frame_hash="h1")

    stream = VisualEventStream(SlowCaptureClient(), target_fps=20.0)
    await stream.start()
    await asyncio.wait_for(entered.wait(), timeout=1.0)
    await stream.stop()
    assert finished is True


def test_parse_steps_aliases_type_to_type_text():
    from seatbox.chunk_planner import _parse_steps_list

    steps = _parse_steps_list([{"kind": "type", "text": "4200"}], None)
    assert len(steps) == 1 and steps[0].kind == "type_text" and steps[0].text == "4200"


async def test_audio_trigger_lookback_catches_sample_started_before_turn():
    now = time.monotonic()
    # Sample of 3 notes [60, 62, 64] began 1.0s BEFORE step start, then repeats after start
    sample_events = [
        SimpleNamespace(seq=1, timestamp=now - 1.0, midi=60),
        SimpleNamespace(seq=2, timestamp=now - 0.8, midi=62),
        SimpleNamespace(seq=3, timestamp=now - 0.6, midi=64),
        SimpleNamespace(seq=4, timestamp=now + 0.01, midi=60),
        SimpleNamespace(seq=5, timestamp=now + 0.02, midi=62),
        SimpleNamespace(seq=6, timestamp=now + 0.03, midi=64),
    ]

    class DSP:
        def since(self, seq=0):
            return [e for e in sample_events if e.seq > seq]

    class Seat:
        width, height = 240, 140
        hypr = None

        def __init__(self):
            self.keys = []

        async def key(self, k, down):
            self.keys.append((k, down))

    seat = Seat()
    actor = FastActor(seat, audio_source=SimpleNamespace(dsp=DSP()))
    step = ActorStep("audio_trigger", keys="space", sample_notes=3, repeat=1, track_timeout_ms=200)
    res = await actor.run_chunk([step])
    assert res.ok
    assert seat.keys == [(57, True), (57, False)]
