"""v0.6 P0 contract & regression tests: Task 0, Task 8a, action/verification contract, privacy boundary, and 6 desktop fixes."""
from __future__ import annotations

import asyncio
import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from seatbox.adapters.browser_cdp import BrowserCdpAdapter
from seatbox.ax_worker import SeatAxWorker, build_isolated_atspi_env
from seatbox.baton import BatonController, BatonState
from seatbox.chunk_planner import ChunkPlanner
from seatbox.cli import build_parser
from seatbox.compiler import CompileError, TraceCompiler
from seatbox.fast_actor import ActorStep, FastActor
from seatbox.live_session import LiveOmniConfig, live_tool_declarations
from seatbox.mcp_server import validate_tool_args
from seatbox.pip_cockpit import PipCockpitController, PipSeatState, normalize_wayland_scroll
from seatbox.privacy_mask import PrivacyRedactionError, mask_jpeg_regions, redact_sensitive_text
from seatbox.procedures import Procedure, ProcedureRunner, ProcedureStep
from seatbox.router import ActionContext, ActionRouter
from seatbox.safety_guard import ActionSafetyGuard, ApprovalTokenStore
from seatbox.session_registry import SessionRegistry
from seatbox.settle import wait_for_settle
from seatbox.timing import FrameMeta


def _make_jpeg(color: tuple[int, int, int] = (24, 38, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def _make_frame(
    frame_id: int,
    *,
    frame_hash: str,
    changed: bool,
    full_frame: bool = False,
    jpeg_bytes: bytes = b"",
    geometry_seq: int = 1,
) -> FrameMeta:
    return FrameMeta(
        frame_id=frame_id,
        generation=1,
        capture_epoch_ms=1,
        capture_mono_ms=1.0,
        width=64,
        height=48,
        src_width=64,
        src_height=48,
        cap_ms=1.0,
        enc_ms=0.5,
        frame_hash=frame_hash,
        jpeg_bytes=jpeg_bytes,
        geometry_seq=geometry_seq,
        changed=changed,
        full_frame=full_frame,
    )


# ---------------------------------------------------------------------------
# Task 0: Desktop vs Realtime Profile Separation
# ---------------------------------------------------------------------------


def test_task0_live_config_and_tool_declarations_profile_separation():
    # Legacy default preserves realtime Arena behavior
    legacy_cfg = LiveOmniConfig()
    assert legacy_cfg.resolved_profile == "realtime"
    rt_tools = live_tool_declarations(profile="realtime")
    assert "solve_schedule_grid" in rt_tools[0]["description"]

    # Explicit desktop profile removes Arena 60-FPS game controller prompts/descriptions
    desk_cfg = LiveOmniConfig(profile="desktop", capabilities=("screen", "input"))
    assert desk_cfg.resolved_profile == "desktop"
    assert desk_cfg.capabilities == ("screen", "input")
    desk_tools = live_tool_declarations(profile="desktop")
    desc = desk_tools[0]["description"]
    for forbidden in ("solve_schedule_grid", "watch_and_track", "sort_topview", "Arrival notes", "Top view"):
        assert forbidden not in desc


def test_task0_chunk_planner_desktop_prompt_clean_and_records_profile():
    client = SimpleNamespace(width=1280, height=720, hypr=SimpleNamespace(available=False))
    planner = ChunkPlanner(client, profile="desktop")
    assert planner.profile == "desktop"
    assert planner.transport_kind == "http"
    assert "screen" in planner.capabilities

    # Ordinary desktop grid/toolbar titles must NEVER trigger Arena controller addenda
    prompt, addenda = planner._resolve_system_prompt(
        goal="Update the 18:00 arrival notes in the project table",
        mode="live",
        digest="[1] button 'Start' [2] label 'Top view · drag'",
    )
    assert "realtime_bench" not in addenda
    for arena_token in ("solve_schedule_grid", "sort_topview", "watch_and_track", "bridge_gaps"):
        assert arena_token not in prompt
    assert "Ctrl+K" in prompt

    # Default realtime profile stays quarantined (no Arena triggers)
    rt_planner = ChunkPlanner(client, profile="realtime", realtime=True)
    rt_prompt, rt_addenda = rt_planner._resolve_system_prompt(goal="Play round", mode="live", digest="")
    assert "realtime_bench" not in rt_addenda
    assert "realtime_live" not in rt_addenda
    assert "watch_and_track" not in rt_prompt

    # Explicit opt-in prompt_profile="realtime-bench" enables Arena-bench prompt
    bench_planner = ChunkPlanner(client, profile="realtime", realtime=True, prompt_profile="realtime-bench")
    bench_prompt, bench_addenda = bench_planner._resolve_system_prompt(goal="Play round", mode="live", digest="")
    assert "realtime_bench" in bench_addenda
    assert "watch_and_track" in bench_prompt


def test_task0_cli_and_mcp_profile_args():
    parser = build_parser()
    ns_default = parser.parse_args(["do", "click Save"])
    assert ns_default.profile == "desktop"
    ns_rt = parser.parse_args(["do", "--profile", "realtime", "play"])
    assert ns_rt.profile == "realtime"

    ok1, _ = validate_tool_args("seatbox_do", {"instruction": "click Save", "profile": "desktop"})
    ok2, _ = validate_tool_args("seatbox_do", {"instruction": "play", "profile": "realtime"})
    ok3, err3 = validate_tool_args("seatbox_do", {"instruction": "play", "profile": "invalid"})
    assert ok1 is True and ok2 is True and ok3 is False and "profile" in err3


# ---------------------------------------------------------------------------
# P0 Shared Action & Verification Contract Regressions
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fast_actor_capture_diff_strict_signature_priming_and_error_unknown():
    calls: list[dict[str, Any]] = []
    responses: list[Any] = []

    class _StrictCapDiffClient:
        width = 640
        height = 480
        geometry_seq = 1
        hypr = SimpleNamespace(available=False)

        async def capture_diff(
            self,
            frame_id: int,
            generation: int,
            quality: int = 80,
            cursor_x: int = -1,
            cursor_y: int = -1,
            overlay_cursor: bool = False,
            prev_hash: str = "",
        ) -> FrameMeta:
            # Strict signature matching NativeWaylandClient.capture_diff: `scale=` would raise TypeError!
            calls.append({"frame_id": frame_id, "generation": generation, "quality": quality, "prev_hash": prev_hash})
            item = responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    client = _StrictCapDiffClient()
    actor = FastActor(client, verify_effects=True, takeover_policy="off")

    # 1. Unprimed first full frame must NOT verify an action effect
    responses.append(_make_frame(1, frame_hash="h_init", changed=True, full_frame=True, jpeg_bytes=b"abc"))
    res_unprimed = await actor._verify_post_action_effect(should_verify=True)
    assert len(calls) == 1
    assert res_unprimed["effect_verified"] is False
    assert res_unprimed["verification_status"] == "unknown"
    assert res_unprimed["post_action_warning"] == "unprimed_cap_diff_baseline"

    # 2. Primed baseline + genuinely changed hash verifies cleanly
    responses.append(_make_frame(2, frame_hash="h_after", changed=True, full_frame=False, jpeg_bytes=b"diff"))
    res_ok = await actor._verify_post_action_effect(should_verify=True)
    assert res_ok["effect_verified"] is True
    assert res_ok["verification_status"] == "verified"

    # 3. Capture failure must return explicit unknown outcome (never silent `{}`)
    responses.append(RuntimeError("wl_pipe_broken"))
    res_err = await actor._verify_post_action_effect(should_verify=True)
    assert res_err["effect_verified"] is False
    assert res_err["verification_status"] == "unknown"
    assert "capture_diff_error:RuntimeError" in res_err["post_action_warning"]


@pytest.mark.asyncio
async def test_settle_static_frames_never_falsify_saw_change_and_rebaseline_on_geometry():
    class _StaticClient:
        geometry_seq = 1

        async def capture_diff(
            self,
            frame_id: int,
            generation: int,
            quality: int = 75,
            prev_hash: str = "",
        ) -> FrameMeta:
            return _make_frame(frame_id, frame_hash=prev_hash or "h0", changed=False, geometry_seq=self.geometry_seq)

    fid = [1]

    def next_id() -> int:
        fid[0] += 1
        return fid[0]

    sr = await wait_for_settle(
        _StaticClient(),
        frame_id_fn=next_id,
        prev_hash="h0",
        require_change=True,
        stable_frames=2,
        change_timeout_ms=15.0,
        settle_timeout_ms=250.0,
        poll_interval_ms=2.0,
    )
    assert sr.settled is True
    assert sr.saw_change is False
    assert sr.timed_out_waiting_for_change is True


@pytest.mark.asyncio
async def test_router_and_procedure_runner_never_promote_bare_ok_to_verified():
    class _BareOkAdapter:
        name = "atspi_direct"

        def supports(self, intent: dict[str, Any], ctx: ActionContext) -> bool:
            return True

        async def execute(self, intent: dict[str, Any], ctx: ActionContext) -> dict[str, Any]:
            return {"ok": True, "status": "ok"}

    router = ActionRouter([_BareOkAdapter()])
    res = await router.execute({"type": "activate", "target": "Save"})
    assert res["ok"] is True
    assert res["status"] == "completed_unverified"
    assert res["verified"] is False

    proc = Procedure(
        name="demo_save",
        app_class="gedit",
        app_version="1.0",
        steps=[ProcedureStep(action_type="activate", target="Save")],
    )
    runner = ProcedureRunner(router=router)
    run_res = await runner.run(proc, current_app_class="gedit", current_app_version="1.0")
    assert run_res["status"] == "completed_unverified"
    assert run_res["verified"] is False
    assert proc.success_count == 0

    # Compiler must reject unverified steps unconditionally
    trace = [
        {"kind": "action", "data": {"cmd": {"type": "activate", "target": "Save"}, "result": {"ok": True, "status": "completed_unverified"}}},
    ]
    with pytest.raises(CompileError, match="unverified_or_failed_step"):
        TraceCompiler().compile(trace, name="bad", app_class="gedit", app_version="1.0")


@pytest.mark.asyncio
async def test_browser_cdp_rejects_ambiguous_matching_tabs_and_supports_page_id():
    p1 = SimpleNamespace(url="https://example.test/invoice/1", page_id="tab-a")
    p2 = SimpleNamespace(url="https://example.test/invoice/2", page_id="tab-b")
    fake_browser = SimpleNamespace(contexts=[SimpleNamespace(pages=[p1, p2])], is_connected=lambda: True)

    cdp = BrowserCdpAdapter()
    cdp._browsers["http://127.0.0.1:9222"] = fake_browser

    page, err = await cdp._pick_page("http://127.0.0.1:9222", url_contains="invoice")
    assert page is None
    assert err.startswith("ambiguous_pages:2_matching:invoice")

    snap = await cdp.snapshot_dom("http://127.0.0.1:9222", url_contains="invoice")
    assert snap["ok"] is False and snap["status"] == "ambiguous"

    unique_page, err2 = await cdp._pick_page("http://127.0.0.1:9222", page_id="tab-b")
    assert unique_page is p2 and err2 == ""


@pytest.mark.asyncio
async def test_baton_latches_human_hold_before_awaiting_release_and_stays_paused_on_failure():
    release_started = asyncio.Event()
    allow_release_finish = asyncio.Event()
    mid_release_allowed: list[bool] = []
    gen = [1]

    class _Fence:
        def advance(self) -> int:
            gen[0] += 1
            return gen[0]

    class _Executor:
        def __init__(self, fail: bool = False) -> None:
            self.fail = fail

        async def release_all(self) -> dict[str, Any]:
            release_started.set()
            await allow_release_finish.wait()
            if self.fail:
                raise RuntimeError("ipc_stalled")
            return {"ok": True}

    rt = SimpleNamespace(fence=_Fence(), executor=_Executor(fail=True), seat=None)
    baton = BatonController(rt)

    task = asyncio.create_task(baton.request_human("login", note="2FA required"))
    await asyncio.wait_for(release_started.wait(), timeout=1.0)
    # While release_all is STILL pending, agent MUST already be blocked and fence advanced!
    allowed, reason = baton.check_agent_allowed()
    mid_release_allowed.append(allowed)
    assert allowed is False
    assert "human_baton_hold" in reason
    assert baton.state == BatonState.HUMAN_HOLD
    assert gen[0] == 2

    allow_release_finish.set()
    res = await task
    assert res["ok"] is True
    assert res["state"] == "HUMAN_HOLD"
    assert "release_error" in res
    # Failed release still stays latched in HUMAN_HOLD!
    assert baton.check_agent_allowed()[0] is False


def test_approval_token_context_binding_expires_on_material_change():
    store = ApprovalTokenStore(ttl_seconds=60.0)
    ctx_a = {
        "session_id": "s1",
        "seat_id": "seat-1",
        "origin": "https://mail.example.test",
        "observation_generation": 4,
        "goal_revision": 1,
    }
    tok = store.issue("click", "Send email", context=ctx_a)

    # Material change in goal_revision rejects AND expires the single-use token
    ctx_drift = dict(ctx_a, goal_revision=2)
    assert store.consume(tok, "click", "Send email", context=ctx_drift) is False
    # Even retrying with original context now fails because token was expired on drift
    assert store.consume(tok, "click", "Send email", context=ctx_a) is False

    # Matching context consumes cleanly once
    guard = ActionSafetyGuard(token_store=store)
    v1 = guard.inspect(target_label="Send email", action_type="click", context=ctx_a)
    assert v1.safe is False and v1.approval_token
    guard.approval_token = v1.approval_token
    v2 = guard.inspect(target_label="Send email", action_type="click", context=ctx_a)
    assert v2.safe is True and v2.reason == "approved_by_token"


def test_privacy_boundary_fail_closed_and_text_redaction(monkeypatch):
    raw_jpg = _make_jpeg()
    client_sway = SimpleNamespace(width=64, height=48, hypr=SimpleNamespace(available=False))
    actor = FastActor(client_sway, privacy_masking=True, privacy_fail_closed=True)
    # Without Hyprland or protected_rects_fn, fail-closed MUST raise rather than leak raw bytes
    with pytest.raises(PrivacyRedactionError, match="no_window_or_field_scanner_available"):
        actor._apply_privacy_mask(raw_jpg, None)

    # With protected_rects_fn on Sway, protected area IS blacked out
    actor_sway = FastActor(
        client_sway,
        privacy_masking=True,
        privacy_fail_closed=True,
        protected_rects_fn=lambda: [(0, 0, 32, 24)],
    )
    masked = actor_sway._apply_privacy_mask(raw_jpg, None)
    assert masked != raw_jpg
    assert actor_sway._privacy_masked_total == 1

    # Corrupt JPEG under fail_closed raises instead of returning unchanged bytes
    with pytest.raises(PrivacyRedactionError):
        mask_jpeg_regions(b"not-a-jpeg", [(0, 0, 10, 10)], src_size=(64, 48), fail_closed=True)

    # Sensitive text redaction covers URLs, Bearer tokens, and OpenAI/Google keys
    scrubbed = redact_sensitive_text(
        "https://api.example.test/v1?api_key=secret123 Authorization: Bearer tok_abcdef12345 sk-abc1234567890123"
    )
    assert "secret123" not in scrubbed
    assert "tok_abcdef12345" not in scrubbed
    assert "sk-abc1234567890123" not in scrubbed


def test_ax_worker_and_session_registry_strict_seat_isolation():
    env = build_isolated_atspi_env(
        atspi_address="unix:path=/tmp/seat1/atspi.sock",
        dbus_address="unix:path=/tmp/seat1/bus",
        base_env={
            "DISPLAY": ":0",
            "WAYLAND_DISPLAY": "wayland-0",
            "HYPRLAND_INSTANCE_SIGNATURE": "host-sig",
            "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus",
            "AT_SPI_BUS_ADDRESS": "unix:path=/run/user/1000/at-spi/bus_0",
        },
    )
    assert "DISPLAY" not in env
    assert "HYPRLAND_INSTANCE_SIGNATURE" not in env
    assert env["AT_SPI_BUS_ADDRESS"] == "unix:path=/tmp/seat1/atspi.sock"
    assert env["DBUS_SESSION_BUS_ADDRESS"] == "unix:path=/tmp/seat1/bus"
    assert env["SEATBOX_AX_ISOLATED"] == "1"

    # Missing private AT-SPI address fails closed without touching host tree
    worker = SeatAxWorker(seat_id="seat-empty", atspi_address="")
    res = worker.snapshot()
    assert res["ok"] is False and res["error"] == "isolated_seat_missing_atspi_address"

    # Two seats with same wayland socket basename in distinct runtime dirs stay distinct
    host_rt = SimpleNamespace(owner=SimpleNamespace(lock_path=Path("/tmp/host.lock")))
    reg = SessionRegistry(host_rt)  # type: ignore[arg-type]
    seat_a = SimpleNamespace(seat_id="seat-a", runtime_dir=Path("/tmp/seatbox-a"), wayland_display="wayland-1", is_healthy=lambda: True)
    seat_b = SimpleNamespace(seat_id="seat-b", runtime_dir=Path("/tmp/seatbox-b"), wayland_display="wayland-1", is_healthy=lambda: True)
    rt_a = SimpleNamespace(seat=seat_a)
    rt_b = SimpleNamespace(seat=seat_b)
    reg._runtimes["seat-a"] = rt_a  # type: ignore[assignment]
    reg._runtimes["seat-b"] = rt_b  # type: ignore[assignment]
    reg._seat_bindings["seat-a"] = ("/tmp/seatbox-a", "wayland-1")
    reg._seat_bindings["seat-b"] = ("/tmp/seatbox-b", "wayland-1")

    assert reg.get("seat-a", expected_runtime_dir="/tmp/seatbox-a", expected_wayland_display="wayland-1") is rt_a
    assert reg.get("seat-b", expected_runtime_dir="/tmp/seatbox-b", expected_wayland_display="wayland-1") is rt_b
    with pytest.raises(KeyError, match="seat_binding_mismatch:seat-a:runtime_dir"):
        reg.get("seat-a", expected_runtime_dir="/tmp/seatbox-b")
    with pytest.raises(KeyError, match="seat_binding_required"):
        reg.get("", allow_host_default=False)


@pytest.mark.asyncio
async def test_desktop_six_defects_scroll_sign_stuck_modifiers_and_cap_diff_sig():
    # Defect 1: Wayland scroll sign (+dy = down, -dy = up)
    assert normalize_wayland_scroll("up") == (0.0, -3.0)
    assert normalize_wayland_scroll("down") == (0.0, 3.0)
    assert normalize_wayland_scroll("smooth", delta_x=0.5, delta_y=2.0) == (1.5, 6.0)

    # Defect 2 & CAP_DIFF strict signature: modifier release + zero stuck keys on hand_back
    events: list[tuple[str, Any]] = []

    class _StrictSeatClient:
        width = 1280
        height = 720

        async def capture(self, frame_id: int, gen: int, scale: float = 0.5, quality: int = 72, overlay_cursor: bool = True) -> FrameMeta:
            return _make_frame(frame_id, frame_hash="h1", changed=True, jpeg_bytes=b"img1")

        async def capture_diff(
            self,
            frame_id: int,
            gen: int,
            quality: int = 72,
            cursor_x: int = -1,
            cursor_y: int = -1,
            overlay_cursor: bool = False,
            prev_hash: str = "",
        ) -> FrameMeta:
            events.append(("cap_diff", prev_hash))
            return _make_frame(frame_id, frame_hash="h2", changed=True, jpeg_bytes=b"img2")

        async def key(self, code: int, down: bool) -> None:
            events.append(("key", (code, down)))

        async def modifiers(self, mask: int) -> None:
            events.append(("modifiers", mask))

        async def button(self, code: int, down: bool) -> None:
            events.append(("button", (code, down)))

        async def release_all(self) -> dict[str, Any]:
            events.append(("release_all", True))
            return {"ok": True}

    seat = PipSeatState(seat_id="seat-1", wayland_display="wayland-2", client=_StrictSeatClient())
    ctrl = PipCockpitController(seats=[seat])
    assert await ctrl.poll_seat_frame(frame_id=1) == b"img1"
    assert await ctrl.poll_seat_frame(frame_id=2) == b"img2"
    assert ("cap_diff", "h1") in events

    await ctrl.take_over("seat-1")
    assert await ctrl.forward_key("Control_L", True) is True
    assert ("modifiers", 4) in events
    assert len(seat.held_keys) == 1
    # Hand back MUST release stuck modifier + reset modifiers(0)
    await ctrl.hand_back("seat-1")
    assert len(seat.held_keys) == 0
    assert ("modifiers", 0) in events
    assert ("release_all", True) in events


@pytest.mark.asyncio
async def test_fast_actor_honest_completed_unverified_default():
    class _MinClient:
        width = 640
        height = 480
        hypr = SimpleNamespace(available=False)

        async def scroll(self, dx: float, dy: float) -> None:
            return None

    actor = FastActor(_MinClient(), verify_effects=False, takeover_policy="off")
    res = await actor.run_chunk([ActorStep(kind="scroll", scroll_dy=3.0)])
    assert res.ok is True
    assert res.verified is False
    assert res.verification_status == "completed_unverified"
