from __future__ import annotations

import asyncio
import io
import time
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from seatbox.audio_stream import SeatAudioTranscriber
from seatbox.chunk_planner import _parse_steps_list
from seatbox.fast_actor import ActorStep, FastActor


def frame(x=None):
    im = Image.new("RGB", (240, 140), "#171b25")
    if x:
        dr = ImageDraw.Draw(im)
        dr.rectangle((x-14, 59, x+14, 81), fill=(242, 80, 34))
        dr.line((x-4, 70, x+4, 70), fill="white", width=3)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    return SimpleNamespace(jpeg_bytes=buf.getvalue(), frame_hash="")


class Seat:
    width, height = 240, 140
    hypr = None

    def __init__(self, *frames):
        self.frames = list(frames)
        self.keys, self.buttons, self.moves = [], [], []

    async def capture(self, *args, **kw):
        await asyncio.sleep(0.002)
        return self.frames.pop(0) if len(self.frames) > 1 else self.frames[0]

    async def move_abs(self, x, y):
        self.moves.append((x, y))

    async def button(self, button, down):
        self.buttons.append((button, down))

    async def key(self, k, down):
        self.keys.append((k, down))


async def test_draw_path_preserves_vertices_and_crop():
    seat = Seat()
    steps = _parse_steps_list([{"kind": "draw_path", "points": [[0, 0], [500, 500], [1000, 0]],
                                "drag_duration_ms": 42}], (10, 20, 200, 100))
    result = await FastActor(seat).run_chunk(steps)
    assert result.ok and seat.buttons == [("left", True), ("left", False)]
    assert seat.moves[0] == (10, 20) and (110, 70) in seat.moves and seat.moves[-1] == (209, 20)
    assert len(seat.moves) >= 6


@pytest.mark.parametrize("bad", [[], [[0, 0]], [[0, 0], [1001, 500]], [[5, 5], [5, 5]], [[0, 0], [float('nan'), 3]]])
async def test_bad_path_fails_before_input(bad):
    seat = Seat()
    result = await FastActor(seat).run_chunk([ActorStep("draw_path", points=bad)])
    assert not result.ok and not seat.buttons and not seat.moves


@pytest.mark.parametrize("kind", ["draw_path", "hold_and_track", "hold_key"])
async def test_cancel_releases_input(kind):
    seat = Seat(frame(120))
    actor = FastActor(seat)
    step = ActorStep(kind, target="@xy:500,500", points=[[10, 50], [900, 700]], drag_duration_ms=2000,
                     keys="s", hold_ms=3000, track_timeout_ms=3000)
    task = asyncio.create_task(actor.run_chunk([step]))
    async with asyncio.timeout(1):
        while not seat.keys and not seat.buttons:
            await asyncio.sleep(.001)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [down for _, down in (seat.buttons or seat.keys)] == [True, False]


async def test_hold_and_track_follows_and_releases():
    seat = Seat(*(frame(x) for x in range(120, 164, 4)))
    actor = FastActor(seat)
    result = await actor.run_chunk([ActorStep("hold_and_track", target="@xy:500,500", track_timeout_ms=160)])
    assert result.ok and seat.buttons == [("left", True), ("left", False)]
    assert seat.moves[-1][0] - seat.moves[0][0] >= 16


async def test_watch_trigger_roi_rearms_and_ignores_distant_change():
    seat = Seat(frame(), frame(40), frame(120), frame(120), frame(), frame(120))
    actor = FastActor(seat)
    step = ActorStep("watch_trigger", watch_box=(400, 400, 600, 600), keys="1",
                     track_timeout_ms=130, color=(242, 80, 34), repeat=3, interval_ms=1)
    result = await actor.run_chunk([step])
    assert result.ok and seat.keys == [(2, True), (2, False)]
    assert result.steps[0].detail["frames"] >= 6


async def test_watch_trigger_timing_and_miss():
    seat = Seat(frame(), frame(40), frame(120))
    actor = FastActor(seat)
    step = ActorStep("watch_trigger", watch_box=(400, 400, 600, 600), keys="1", track_timeout_ms=100)
    result = await actor.run_chunk([step])
    assert result.ok and result.steps[0].detail["frames"] == 3 and len(seat.keys) == 2
    result = await actor.run_chunk([step])
    assert not result.ok and result.steps[0].status == "timeout" and len(seat.keys) == 2


async def test_speech_interrupt_prevents_rest_of_chunk():
    seat = Seat()
    src = SeatAudioTranscriber("test")
    src._record_line("Alex stop")
    actor = FastActor(seat, audio_source=src)
    speech = ActorStep("speech_loop", keys="enter", addressee="Alex", stop_keys="space", track_timeout_ms=650)
    task = asyncio.create_task(actor.run_chunk([speech, ActorStep("hotkey", keys="x")]))
    async with asyncio.timeout(1):
        while not seat.keys:
            await asyncio.sleep(.002)
    src._record_line("Alex don't stop")
    src._record_line("Alex said stop")
    src._record_line("Chris stop")
    await asyncio.sleep(.04)
    assert seat.keys == [(28, True), (28, False)]
    src._record_line("Alex, please stop")
    result = await task
    assert result.steps[0].status == "interrupted"
    assert seat.keys == [(28, True), (28, False), (57, True), (57, False)]


async def test_safety_blocks_before_motor_and_barrier():
    seat = Seat()
    result = await FastActor(seat).run_chunk([ActorStep("hold_and_track", target="Delete account")])
    assert result.status == "blocked_safety" and result.review_prompt
    assert not seat.moves and not seat.buttons


async def test_audio_trigger_from_live_events():
    class Source:
        def since(self, seq):
            return [SimpleNamespace(timestamp=time.monotonic(), seq=1, midi=60)] if not seq else []

    seat = Seat()
    actor = FastActor(seat, audio_source=SimpleNamespace(dsp=Source()))
    result = await actor.run_chunk([ActorStep("audio_trigger", keys="space", track_timeout_ms=100)])
    assert result.ok and seat.keys == [(57, True), (57, False)]


async def test_chrome_guard_blocks_sound_on_even_when_goal_mentions_sound():
    from seatbox.pointing import PointingResult

    seat = Seat()
    actor = FastActor(seat, guard_session_chrome=True)
    actor._active_goal = "1. Turn on sound. Watch the slideshow without clicking."
    hit = PointingResult(status="found", point=(880.0, 35.0), bbox=(850.0, 20.0, 910.0, 50.0), source="direct_xy")
    assert actor._check_chrome_guard("Sound on", hit)
    assert not actor._check_chrome_guard("Sound off", hit)


async def test_speech_loop_temporarily_tightens_partial_interval():
    seat = Seat()
    src = SeatAudioTranscriber("test", partial_interval_s=0.65)
    actor = FastActor(seat, audio_source=src)
    speech = ActorStep("speech_loop", keys="enter", addressee="Nova", stop_keys="space", track_timeout_ms=120)
    task = asyncio.create_task(actor.run_chunk([speech]))
    await asyncio.sleep(0.03)
    assert src.partial_interval_s <= 0.18
    await task
    assert src.partial_interval_s == pytest.approx(0.65)


async def test_hold_and_track_voice_switched_releases_and_tracks():
    def _card_frame(cx: int) -> SimpleNamespace:
        im = Image.new("RGB", (640, 400), (20, 26, 38))
        dr = ImageDraw.Draw(im)
        dr.rectangle((cx - 80, 160, cx + 80, 250), fill=(160, 230, 200))
        dr.text((cx - 45, 175), "Access code", fill=(10, 20, 30))
        dr.rectangle((cx - 60, 200, cx + 60, 238), fill=(255, 255, 255))
        dr.text((cx - 30, 212), "634618", fill=(10, 20, 30))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return SimpleNamespace(jpeg_bytes=buf.getvalue(), frame_hash="")

    seat = Seat(_card_frame(240), _card_frame(260), _card_frame(280), _card_frame(300))
    seat.width, seat.height = 640, 400
    src = SeatAudioTranscriber("test", partial_interval_s=0.65)
    actor = FastActor(seat, audio_source=src, use_fast_ocr=True)
    step = ActorStep(
        "hold_and_track",
        voice_targets=["phone number", "address", "access code"],
        release_on="show everything|let go",
        track_timeout_ms=260,
    )
    task = asyncio.create_task(actor.run_chunk([step]))
    await asyncio.sleep(0.03)
    src._record_line("Cover the access code")
    await asyncio.sleep(0.12)
    src._record_line("Let go show everything")
    res = await task
    assert res.ok
    assert src.partial_interval_s == pytest.approx(0.65)
    # Button must end cleanly released
    assert not seat.buttons or seat.buttons[-1] == ("left", False)


async def test_draw_paths_executes_multiple_strokes():
    seat = Seat()
    steps = _parse_steps_list(
        [{"kind": "draw_paths", "paths": [[[100, 500], [400, 500]], [[600, 500], [900, 500]]], "drag_duration_ms": 30}],
        None,
    )
    res = await FastActor(seat).run_chunk(steps)
    assert res.ok
    assert res.steps[0].detail.get("strokes") == 2
    assert seat.buttons == [("left", True), ("left", False), ("left", True), ("left", False)]


async def test_rhythm_lanes_fires_falling_note_and_echoes_highlight():
    def _kb_frame(note_lane: int | None = None, highlight_lane: int | None = None, echo_bar: bool = False) -> SimpleNamespace:
        im = Image.new("RGB", (640, 400), (24, 16, 40))
        dr = ImageDraw.Draw(im)
        # Draw 4 uniform white keys x=120..520, y=280..370
        dr.rectangle((120, 280, 520, 370), fill=(195, 190, 180))
        if highlight_lane is not None:
            cx = 120 + int((highlight_lane + 0.5) * 100)
            dr.rectangle((cx - 35, 320, cx + 35, 365), fill=(80, 220, 255))
        if note_lane is not None:
            cx = 120 + int((note_lane + 0.5) * 100)
            dr.rectangle((cx - 30, 248, cx + 30, 279), fill=(180, 200, 255))
        if echo_bar:
            dr.rectangle((120, 260, 520, 274), fill=(240, 230, 140))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return SimpleNamespace(jpeg_bytes=buf.getvalue(), frame_hash="")

    # Quiet -> falling note on lane 0 ('a') -> quiet -> partner highlight on lane 2 ('d') -> quiet -> echo bar
    seat = Seat(
        _kb_frame(),
        _kb_frame(note_lane=0),
        _kb_frame(),
        _kb_frame(highlight_lane=2),
        _kb_frame(),
        _kb_frame(echo_bar=True),
        _kb_frame(),
    )
    seat.width, seat.height = 640, 400
    step = ActorStep(
        "rhythm_lanes",
        keys="a,s,d,f",
        watch_box=(187.5, 700.0, 812.5, 925.0),
        repeat=2,
        cooldown_ms=10,
        track_timeout_ms=1000,
    )
    res = await FastActor(seat).run_chunk([step])
    assert res.ok
    # Key 'a' = evdev 30, key 'd' = evdev 32
    assert seat.keys == [(30, True), (30, False), (32, True), (32, False)]
    assert res.steps[0].detail.get("echoed") == 1


async def test_watch_cue_bars_classifies_async_and_fires_on_completion():
    def _bar_frame(width_px: int) -> SimpleNamespace:
        im = Image.new("RGB", (640, 400), (28, 22, 18))
        if width_px > 0:
            dr = ImageDraw.Draw(im)
            dr.rectangle((220, 80, 220 + width_px, 90), fill=(245, 205, 100))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return SimpleNamespace(jpeg_bytes=buf.getvalue(), frame_hash="")

    frames = [_bar_frame(0)] + [_bar_frame(160 - i * 4) for i in range(39)] + [_bar_frame(0), _bar_frame(0)]
    seat = Seat(*frames)
    seat.width, seat.height = 640, 400

    async def fake_clf(jpeg: bytes, prompt: str):
        await asyncio.sleep(0.01)
        return {"key": "2"}

    actor = FastActor(seat, classifier_fn=fake_clf)
    step = ActorStep("watch_cue_bars", keys="1,2,3", watch_box=(200, 120, 800, 320), repeat=1, track_timeout_ms=1500)
    res = await actor.run_chunk([step])
    assert res.ok
    # Key '2' = evdev 3
    assert seat.keys == [(3, True), (3, False)]


async def test_invalid_hotkey_returns_invalid_without_raising():
    seat = Seat(frame())
    res = await FastActor(seat).run_chunk([ActorStep("hotkey", keys="8,8,8,9,8")])
    assert not res.ok
    assert res.status == "escalate_planner"
    assert res.steps[0].status == "invalid"
    assert seat.keys == []


async def test_rhythm_lanes_separates_warm_partner_blocks_from_cool_play_blocks():
    def _kb_frame(cool_lane: int | None = None, warm_lane: int | None = None, echo_line: bool = False) -> SimpleNamespace:
        im = Image.new("RGB", (640, 400), (24, 16, 40))
        dr = ImageDraw.Draw(im)
        # Side borders + 4 bright white keys x=120..520, y=280..370
        dr.rectangle((0, 0, 118, 400), fill=(95, 18, 28))
        dr.rectangle((522, 0, 640, 400), fill=(95, 18, 28))
        dr.rectangle((120, 280, 520, 370), fill=(230, 226, 215))
        if cool_lane is not None:
            cx = 120 + int((cool_lane + 0.5) * 100)
            dr.rectangle((cx - 28, 248, cx + 28, 279), fill=(110, 210, 255))
        if warm_lane is not None:
            cx = 120 + int((warm_lane + 0.5) * 100)
            dr.rectangle((cx - 28, 248, cx + 28, 279), fill=(250, 190, 80))
        if echo_line:
            dr.rectangle((120, 266, 520, 270), fill=(120, 95, 155))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return SimpleNamespace(jpeg_bytes=buf.getvalue(), frame_hash="")

    seat = Seat(
        _kb_frame(),
        _kb_frame(warm_lane=2),  # partner 'd' -> record only, do NOT press!
        _kb_frame(),
        _kb_frame(cool_lane=0),  # player 'a' -> press immediately!
        _kb_frame(),
        _kb_frame(echo_line=True),  # echo line -> replay 'd'!
        _kb_frame(),
    )
    seat.width, seat.height = 640, 400
    step = ActorStep("rhythm_lanes", keys="a,s,d,f", repeat=2, cooldown_ms=10, track_timeout_ms=1000)
    res = await FastActor(seat).run_chunk([step])
    assert res.ok
    assert seat.keys == [(30, True), (30, False), (32, True), (32, False)]
    assert res.steps[0].detail.get("echoed") == 1


async def test_watch_cue_bars_two_phase_warm_to_cyan_onset():
    def _phase_frame(warm_w: int = 0, cyan_w: int = 0) -> SimpleNamespace:
        im = Image.new("RGB", (640, 400), (28, 22, 18))
        dr = ImageDraw.Draw(im)
        if warm_w > 0:
            dr.rectangle((220, 100, 220 + warm_w, 106), fill=(245, 205, 100))
        if cyan_w > 0:
            dr.rectangle((220, 100, 220 + cyan_w, 106), fill=(110, 240, 215))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return SimpleNamespace(jpeg_bytes=buf.getvalue(), frame_hash="")

    frames = (
        [_phase_frame()]
        + [_phase_frame(warm_w=20 + i * 18) for i in range(8)]
        + [_phase_frame(cyan_w=160), _phase_frame(cyan_w=140), _phase_frame(cyan_w=120)]
    )
    seat = Seat(*frames)
    seat.width, seat.height = 640, 400

    async def fake_clf(jpeg: bytes, prompt: str):
        return {"key": "3"}

    actor = FastActor(seat, classifier_fn=fake_clf)
    step = ActorStep("watch_cue_bars", keys="1,2,3", watch_box=(200, 220, 800, 290), repeat=1, track_timeout_ms=1500)
    res = await actor.run_chunk([step])
    assert res.ok
    # Key '3' = evdev 4
    assert seat.keys == [(4, True), (4, False)]


async def test_watch_cue_bars_ignores_sepia_countdown_leader():
    def _jpeg(im: Image.Image) -> SimpleNamespace:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return SimpleNamespace(jpeg_bytes=buf.getvalue(), frame_hash="")

    sepia = Image.new("RGB", (640, 400), (111, 90, 64))
    ImageDraw.Draw(sepia).ellipse((230, 85, 410, 265), outline=(232, 214, 175), width=6)

    dark_bg = Image.new("RGB", (640, 400), (42, 30, 17))
    real_warm = dark_bg.copy()
    ImageDraw.Draw(real_warm).rectangle((220, 100, 320, 106), fill=(245, 205, 100))
    real_cyan = dark_bg.copy()
    ImageDraw.Draw(real_cyan).rectangle((220, 100, 380, 106), fill=(110, 240, 215))

    frames = [_jpeg(sepia)] * 4 + [_jpeg(dark_bg)] * 2 + [_jpeg(real_warm)] * 6 + [_jpeg(real_cyan)] * 3
    seat = Seat(*frames)
    seat.width, seat.height = 640, 400
    calls = 0

    async def fake_clf(jpeg: bytes, prompt: str):
        nonlocal calls
        calls += 1
        return {"key": "2"}

    actor = FastActor(seat, classifier_fn=fake_clf)
    step = ActorStep("watch_cue_bars", keys="1,2,3", watch_box=(200, 246, 800, 268), repeat=2, track_timeout_ms=900)
    res = await actor.run_chunk([step])
    assert res.ok
    assert calls == 1
    assert seat.keys == [(3, True), (3, False)]


async def test_bridge_gaps_draws_flat_bridge_across_unbridged_gap():
    pytest.importorskip("cv2")
    im = Image.new("RGB", (640, 400), (22, 24, 52))
    dr = ImageDraw.Draw(im)
    # Two bright cool-toned ice platforms with an open dark gap x=220..360
    dr.rectangle((20, 285, 220, 390), fill=(115, 195, 235))
    dr.rectangle((20, 280, 220, 290), fill=(235, 245, 255))
    dr.rectangle((360, 285, 620, 390), fill=(115, 195, 235))
    dr.rectangle((360, 280, 620, 290), fill=(235, 245, 255))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    frame = SimpleNamespace(jpeg_bytes=buf.getvalue(), frame_hash="")
    seat = Seat(frame, frame)
    seat.width, seat.height = 640, 400
    step = ActorStep("bridge_gaps", repeat=1, track_timeout_ms=1000)
    res = await FastActor(seat).run_chunk([step])
    assert res.ok
    assert res.steps[0].detail.get("bridges") == 1
    assert seat.moves[0][0] < 220
    assert seat.moves[-1][0] > 360
    assert abs(seat.moves[0][1] - 280) <= 12
    assert abs(seat.moves[-1][1] - 280) <= 12


async def test_bridge_gaps_gradient_upslope_banks():
    pytest.importorskip("cv2")
    im = Image.new("RGB", (640, 400), (48, 52, 92))
    dr = ImageDraw.Draw(im)
    # Left bank lower (top=292), right bank higher (top=254) with realistic vertical cyan gradient
    for y in range(292, 360):
        t = (y - 292) / 68.0
        col = (int(160 - 105 * t), int(218 - 100 * t), int(244 - 72 * t))
        dr.line((15, y, 225, y), fill=col)
    dr.rectangle((15, 286, 225, 292), fill=(248, 242, 250))
    for y in range(254, 360):
        t = (y - 254) / 106.0
        col = (int(160 - 105 * t), int(218 - 100 * t), int(244 - 72 * t))
        dr.line((375, y, 560, y), fill=col)
    dr.rectangle((375, 248, 560, 254), fill=(248, 242, 250))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    frame = SimpleNamespace(jpeg_bytes=buf.getvalue(), frame_hash="")
    seat = Seat(frame, frame)
    seat.width, seat.height = 640, 400
    step = ActorStep("bridge_gaps", repeat=1, track_timeout_ms=1000)
    res = await FastActor(seat).run_chunk([step])
    assert res.ok
    assert res.steps[0].detail.get("bridges") == 1
    assert seat.moves[0][0] < 225
    assert seat.moves[-1][0] > 375
    assert abs(seat.moves[0][1] - 286) <= 10
    assert abs(seat.moves[-1][1] - 248) <= 10


async def test_sort_topview_picks_lifts_and_drops_into_bin():
    pytest.importorskip("cv2")
    # Build synthetic 640x400 frame with neutral right-side orthographic top view,
    # dark horizontal track, 3 bin letter clusters, red item, green lock crosshair,
    # and a red rule dot below the panel.
    im = Image.new("RGB", (640, 400), (20, 28, 42))
    dr = ImageDraw.Draw(im)
    # Right-side orthographic panel: x=448..624, y=168..292
    dr.rectangle((448, 168, 624, 292), fill=(228, 228, 228))
    # Dark horizontal belt: x=462..602, y=222..242
    dr.rectangle((462, 222, 602, 242), fill=(48, 52, 58))
    # 3 dark bin letter clusters (A, B, C) below belt
    dr.rectangle((500, 260, 508, 272), fill=(160, 160, 160))
    dr.rectangle((530, 260, 538, 272), fill=(160, 160, 160))
    dr.rectangle((560, 260, 568, 272), fill=(160, 160, 160))
    # Red item on the belt (past left gate margin)
    dr.ellipse((515, 227, 527, 239), fill=(230, 45, 45))
    # Bright green alignment crosshair inside panel (triggers immediate grasp)
    dr.rectangle((514, 206, 528, 210), fill=(30, 240, 80))
    # Red rule dot inside sidebar below panel (y=292..368)
    dr.ellipse((460, 315, 476, 331), fill=(230, 45, 45))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    frame = SimpleNamespace(jpeg_bytes=buf.getvalue(), frame_hash="")
    seat = Seat(frame, frame)
    seat.width, seat.height = 640, 400

    class FakeOCR:
        available = True

        def extract_text(self, _jpeg: bytes) -> str:
            return "red a"

    actor = FastActor(seat)
    actor._fast_ocr = FakeOCR()
    step = ActorStep("sort_topview", repeat=1, track_timeout_ms=5000)
    res = await actor.run_chunk([step])
    assert res.ok
    assert res.steps[0].detail.get("drops") == 1
    assert res.steps[0].detail.get("rules", {}).get("red") == "A"
    # Should have moved over belt item and later over bin A (x~504, y~266)
    assert any(510 <= x <= 538 and 220 <= y <= 244 for x, y in seat.moves)
    assert any(496 <= x <= 512 and 258 <= y <= 274 for x, y in seat.moves)
    # Key presses should include S (lower), Space (close/open), W (lift)
    key_codes = {code for code, _ in seat.keys}
    assert {17, 31, 57}.issubset(key_codes)

