"""Motion-tracking step handlers for FastActor (`watch_and_track`, `track_object`)."""
from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import deque as _deque
from typing import TYPE_CHECKING, Any

import httpx

from .actor_types import ActorRunResult, ActorStep, StepOutcome
from .pointing import PointingResult
from .timing import monotonic_ms

if TYPE_CHECKING:
    from ._fast_actor_ops import _RunContext
    from .fast_actor import FastActor

_log = logging.getLogger(__name__)

_TRACK_CAPTURE_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    TimeoutError,
    RuntimeError,
    ValueError,
    TypeError,
    SyntaxError,
    AttributeError,
    IndexError,
)
_TRACKER_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
    SyntaxError,
)
try:
    from PIL import Image as _PILImage
except ImportError:
    pass
else:
    _TRACK_CAPTURE_ERRORS = (*_TRACK_CAPTURE_ERRORS, _PILImage.DecompressionBombError)
    _TRACKER_ERRORS = (*_TRACKER_ERRORS, _PILImage.DecompressionBombError)
try:
    import cv2 as _cv2
except ImportError:
    pass
else:
    _TRACK_CAPTURE_ERRORS = (*_TRACK_CAPTURE_ERRORS, _cv2.error)
    _TRACKER_ERRORS = (*_TRACKER_ERRORS, _cv2.error)


async def run_watch_and_track(
    actor: FastActor,
    ctx: _RunContext,
    step: ActorStep,
    eff_region: tuple[int, int, int, int] | None,
) -> ActorRunResult | None:
    import numpy as _np

    from .tracking import analyze_reveal_and_motion_burst, decode_jpeg_gray

    cycles_req = max(1, min(20, int(step.repeat or 1)))
    first_timeout_ms = max(4000.0, float(step.track_timeout_ms or 18000.0))
    if first_timeout_ms <= 9500.0:
        first_timeout_ms = 18000.0
    idle_ms = max(2500.0, float(step.idle_timeout_ms or 8000.0))
    settle_ms = max(200.0, min(900.0, float(step.settle_ms if step.settle_ms is not None else 460.0)))
    wb = step.watch_box if step.watch_box is not None else (0.0, 0.0, 1000.0, 1000.0)
    cycle_reports: list[dict[str, Any]] = []

    transient_skips = 0
    while len(cycle_reports) < cycles_req:
        cyc = len(cycle_reports) + 1
        if actor._check_external_abort():
            return ctx.make_result(actor, ok=False, status="aborted")
        tk_cyc = actor.takeover.check()
        if tk_cyc.detected:
            return ctx.make_takeover_result(actor, tk_cyc)
        if actor.overlay is not None:
            await actor.overlay.status("working", f"Watching & tracking cycle {cyc}/{cycles_req}")

        cyc_t0 = monotonic_ms()
        cyc_budget_ms = first_timeout_ms if cyc == 1 else max(idle_ms, first_timeout_ms)
        burst_wait_ms = min(first_timeout_ms, 8000.0) if cyc == 1 else idle_ms
        ring: _deque[Any] = _deque(maxlen=480)
        move_flags: _deque[int] = _deque(maxlen=22)
        prev_g: Any = None
        mot: Any = None
        burst_meta: dict[str, Any] = {}

        _hypr_priv = getattr(actor.client, "hypr", None)
        raw_ok = (
            eff_region is None
            and not (actor.privacy_masking and bool(_hypr_priv is not None and getattr(_hypr_priv, "available", False)))
            and callable(getattr(actor.client, "capture_raw", None))
        )

        async def _grab_half_gray() -> Any:
            nonlocal raw_ok
            if raw_ok:
                try:
                    rf = await actor.client.capture_raw()
                    rgb = _np.asarray(rf.rgb, dtype=_np.uint8)
                    if rgb.ndim == 3 and rgb.shape[2] >= 3 and rgb.size > 0:
                        sub = rgb[::2, ::2, :3]
                        r_c = sub[:, :, 0].astype(_np.uint16)
                        g_c = sub[:, :, 1].astype(_np.uint16)
                        b_c = sub[:, :, 2].astype(_np.uint16)
                        return ((77 * r_c + 150 * g_c + 29 * b_c + 128) >> 8).astype(_np.uint8)
                    raw_ok = False
                except _TRACK_CAPTURE_ERRORS as exc:
                    _log.debug("capture_raw failed in run_watch_and_track._grab_half_gray: %s", exc)
                    raw_ok = False
            if eff_region is not None:
                rx, ry, rw, rh = eff_region
                fi = await actor.client.capture_region(actor._next_frame_id(), 1, rx, ry, rw, rh, quality=65)
            else:
                fi = await actor.client.capture(actor._next_frame_id(), 1, scale=0.5, quality=65, overlay_cursor=False)
            return decode_jpeg_gray(actor._apply_privacy_mask(fi.jpeg_bytes, eff_region))

        ov_ctx = actor.overlay.self_masked() if actor.overlay is not None else contextlib.nullcontext()
        async with ov_ctx:
            while (monotonic_ms() - cyc_t0) < burst_wait_ms:
                if actor._check_external_abort():
                    break
                try:
                    gray = await _grab_half_gray()
                except _TRACK_CAPTURE_ERRORS as exc:
                    _log.debug("frame capture failed in run_watch_and_track burst wait: %s", exc)
                    break
                gh, gw = gray.shape[:2]
                wx0 = max(0, min(gw - 2, int(round(wb[0] * (gw - 1) / 1000.0))))
                wy0 = max(0, min(gh - 2, int(round(wb[1] * (gh - 1) / 1000.0))))
                wx1 = max(wx0 + 2, min(gw, int(round(wb[2] * (gw - 1) / 1000.0))))
                wy1 = max(wy0 + 2, min(gh, int(round(wb[3] * (gh - 1) / 1000.0))))
                ring.append(gray)
                if prev_g is not None and prev_g.shape == gray.shape:
                    d = _np.abs(gray[wy0:wy1, wx0:wx1].astype(_np.int16) - prev_g[wy0:wy1, wx0:wx1].astype(_np.int16))
                    mpx = int(_np.count_nonzero(d > 16))
                    move_flags.append(1 if mpx >= 140 else 0)
                    if len(move_flags) >= 20 and sum(move_flags) >= 16 and len(ring) >= 24:
                        base_g = ring[-17]
                        d_span = _np.abs(
                            gray[wy0:wy1, wx0:wx1].astype(_np.int16)
                            - base_g[wy0:wy1, wx0:wx1].astype(_np.int16)
                        ) > 20
                        xs_s = _np.nonzero(d_span)[1]
                        if xs_s.size >= 220 and (int(xs_s.max()) - int(xs_s.min())) >= int((wx1 - wx0) * 0.14):
                            analyzed = analyze_reveal_and_motion_burst(list(ring), watch_box=wb)
                            if analyzed is not None:
                                mot, burst_meta = analyzed
                                break
                            move_flags.clear()
                prev_g = gray

            if mot is None:
                # No further motion burst -> multi-round sequence ended cleanly
                break

            settled = False
            still_since_w: float | None = None
            live_frames = 0
            follow_moves = 0
            last_follow_ms = 0.0
            t_live0 = monotonic_ms()
            while (monotonic_ms() - cyc_t0) < cyc_budget_ms + 12000.0:
                if actor._check_external_abort():
                    break
                try:
                    gray = await _grab_half_gray()
                    pt_now, _tmv, gmv = mot.update_gray(gray)
                except _TRACK_CAPTURE_ERRORS as exc:
                    _log.debug("tracking update failed in run_watch_and_track live loop: %s", exc)
                    break
                live_frames += 1
                now_ms = monotonic_ms()
                if step.follow_cursor and (now_ms - last_follow_ms) >= 16.0:
                    fx, fy = actor._norm_to_screen(pt_now, eff_region)
                    actor.takeover.note_agent_move(fx, fy)
                    await actor.client.move_abs(fx, fy)
                    last_follow_ms = now_ms
                    follow_moves += 1
                if gmv >= 1.5 or mot.last_roi_motion >= 0.08:
                    still_since_w = None
                else:
                    if still_since_w is None:
                        still_since_w = now_ms
                    elif (now_ms - still_since_w) >= settle_ms:
                        settled = True
                        break

        # Never click a stale estimate after timeout, cancellation or capture failure.
        if not settled or actor._check_external_abort():
            break
        if step.click_after and cycles_req > 1 and (monotonic_ms() - t_live0) < 900.0 and transient_skips < 20:
            # Skip transient reveal/lift bursts (<0.9s) so they never waste a round slot.
            transient_skips += 1
            continue
        takeover = actor.takeover.check()
        if takeover.detected:
            return ctx.make_takeover_result(actor, takeover)
        cur_pt = mot.point_norm
        live_fps = round(live_frames / max(0.01, (monotonic_ms() - t_live0) / 1000.0), 1)
        final_res = PointingResult(
            status="found",
            point=cur_pt,
            bbox=(
                max(0.0, cur_pt[0] - 18.0),
                max(0.0, cur_pt[1] - 18.0),
                min(1000.0, cur_pt[0] + 18.0),
                min(1000.0, cur_pt[1] + 18.0),
            ),
            source="local_tracker",
            match_count=1,
            corroborated=True,
        )
        if step.click_after:
            ok_click, blocked_v = await actor._execute_click(
                f"watch_tracked:{cyc}", final_res, eff_region, color="green",
            )
            if not ok_click:
                rp = actor._review_prompt_for(blocked_v)
                return ctx.make_result(
                    actor, ok=False, status="blocked_safety", review_prompt=rp, include_meta=False,
                )
            ctx.clicks += 1
        cycle_reports.append({
            "cycle": cyc,
            **burst_meta,
            "final_point": list(cur_pt),
            "live_frames": live_frames,
            "live_fps": live_fps,
            "follow_moves": follow_moves,
            "clicked": step.click_after,
        })
        if cyc < cycles_req:
            # Park pointer just outside the watch band to clear CSS :hover effects before next cycle
            ux, uy = actor._norm_to_screen((max(10.0, wb[0]), max(10.0, wb[1] - 40.0)), eff_region)
            actor.takeover.note_agent_move(ux, uy)
            await actor.client.move_abs(ux, uy)
            await asyncio.sleep(1.05)

    complete = len(cycle_reports) == cycles_req
    ctx.outcomes.append(StepOutcome(
        index=ctx.idx, kind=step.kind, status="ok" if complete else "not_found",
        elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
        detail={
            "cycles_requested": cycles_req,
            "cycles_completed": len(cycle_reports),
            "cycles": cycle_reports,
        },
    ))
    if not complete:
        return ctx.make_result(
            actor,
            ok=False,
            status="aborted" if actor._check_external_abort() else "escalate_planner",
        )
    return None


async def run_track_object(
    actor: FastActor,
    ctx: _RunContext,
    step: ActorStep,
    eff_region: tuple[int, int, int, int] | None,
    http: httpx.AsyncClient,
) -> ActorRunResult | None:
    from .tracking import LocalMotionTracker

    if actor.overlay is not None:
        await actor.overlay.status("working", f"Tracking motion: {step.target}")
    ov_ctx = actor.overlay.self_masked() if actor.overlay is not None else contextlib.nullcontext()
    async with ov_ctx:
        if eff_region is not None:
            rx, ry, rw, rh = eff_region
            f0 = await actor.client.capture_region(actor._next_frame_id(), 1, rx, ry, rw, rh, quality=78)
        else:
            f0 = await actor.client.capture(actor._next_frame_id(), 1, scale=0.5, quality=78, overlay_cursor=False)
        j0 = actor._apply_privacy_mask(f0.jpeg_bytes, eff_region)
        results, dh_ocr, dh_vlm, dh_kv = await actor._locate_batch(
            j0, [step.target], http, region=eff_region, zoom_refine=step.zoom_refine,
        )
        ctx.ocr_hits += dh_ocr
        ctx.vlm_calls += dh_vlm
        ctx.kv_hits += dh_kv
        t_res = results[0]
        if t_res is None or t_res.status != "found" or t_res.point is None:
            ctx.outcomes.append(StepOutcome(
                index=ctx.idx, kind=step.kind, status="not_found",
                elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                detail={"target": step.target},
            ))
            return ctx.make_result(actor, ok=False, status="escalate_planner")
        start_pt = t_res.point
        cur_pt = start_pt
        frames_tracked = 1
        saw_motion = False
        still_since: float | None = None
        t_track0 = monotonic_ms()
        max_ms = max(400.0, float(step.track_timeout_ms))
        settle_ms = max(150.0, float(step.settle_ms if step.settle_ms is not None else 650.0))
        try:
            tracker = LocalMotionTracker(j0, start_pt[0], start_pt[1])
        except _TRACKER_ERRORS as exc:
            _log.debug("LocalMotionTracker init failed in run_track_object: %s", exc)
            tracker = None
        if tracker is not None:
            while (monotonic_ms() - t_track0) < max_ms:
                if actor._check_external_abort():
                    break
                if eff_region is not None:
                    rx, ry, rw, rh = eff_region
                    fi = await actor.client.capture_region(actor._next_frame_id(), 1, rx, ry, rw, rh, quality=65)
                else:
                    fi = await actor.client.capture(actor._next_frame_id(), 1, scale=0.5, quality=65, overlay_cursor=False)
                frames_tracked += 1
                try:
                    new_pt, moved_px, _sc = tracker.update(fi.jpeg_bytes)
                except _TRACKER_ERRORS as exc:
                    _log.debug("LocalMotionTracker.update failed in run_track_object: %s", exc)
                    break
                cur_pt = new_pt
                total_disp = abs(cur_pt[0] - start_pt[0]) + abs(cur_pt[1] - start_pt[1])
                band_active = tracker.last_roi_motion >= 0.12
                if moved_px >= 2.2 or total_disp >= 16.0:
                    saw_motion = True
                    still_since = None
                elif saw_motion:
                    if band_active:
                        still_since = None
                    else:
                        now_ms = monotonic_ms()
                        if still_since is None:
                            still_since = now_ms
                        elif (now_ms - still_since) >= settle_ms:
                            break
                await asyncio.sleep(0.001)

    track_elapsed_ms = max(1.0, monotonic_ms() - t_track0)
    final_res = PointingResult(
        status="found",
        point=cur_pt,
        bbox=(
            max(0.0, cur_pt[0] - 18.0),
            max(0.0, cur_pt[1] - 18.0),
            min(1000.0, cur_pt[0] + 18.0),
            min(1000.0, cur_pt[1] + 18.0),
        ),
        source="local_tracker",
        match_count=1,
        corroborated=True,
    )
    if step.click_after:
        ok_click, blocked_v = await actor._execute_click(
            f"tracked:{step.target}", final_res, eff_region, color="green",
        )
        if not ok_click:
            rp = actor._review_prompt_for(blocked_v)
            return ctx.make_result(
                actor, ok=False, status="blocked_safety", review_prompt=rp, include_meta=False,
            )
        ctx.clicks += 1
    ctx.outcomes.append(StepOutcome(
        index=ctx.idx, kind=step.kind, status="ok",
        elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
        detail={
            "start_point": list(start_pt),
            "final_point": list(cur_pt),
            "frames_tracked": frames_tracked,
            "fps": round(frames_tracked / (track_elapsed_ms / 1000.0), 1),
            "saw_motion": saw_motion,
            "clicked": step.click_after,
        },
    ))
    return None
