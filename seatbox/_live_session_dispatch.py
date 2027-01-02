"""Tool call dispatch and cancellation handlers for LiveOmniSession."""
from __future__ import annotations

import asyncio
import contextlib
import json
from typing import TYPE_CHECKING, Any

from .live_classifiers import _looks_like_schedule_grid
from .live_protocols import (
    _AUTONOMOUS_CONTROLLER_KINDS,
    _CONTROLLER_GOAL_TERMS,
    _FINITE_SOLVER_KINDS,
    _GENERAL_REALTIME_TOOL_NAMES,
    _REACTIVE_STEP_KINDS,
    _ToolCallEvent,
    _controller_goal_mismatch,
    _translate_realtime_tool_call,
    _validated_live_steps,
)
from .timing import monotonic_ms, monotonic_s
from .visual_memory import normalize_key

if TYPE_CHECKING:
    from .live_session import LiveOmniSession


def _is_autonomous_step(step: dict[str, Any]) -> bool:
    """Return True when a step runs as a continuous autonomous controller (not a single-target hold/track)."""
    kind = step.get("kind")
    if kind == "track_object":
        return str(step.get("target") or "").strip().lower() in ("", "auto", "@auto")
    if kind == "hold_and_track":
        return bool(step.get("voice_targets")) or bool(step.get("release_on"))
    return kind in _AUTONOMOUS_CONTROLLER_KINDS


async def execute_live_tool(
    session: LiveOmniSession,
    ws: Any,
    ev: _ToolCallEvent,
    session_stop: asyncio.Event,
    conn_stop: asyncio.Event,
) -> None:
    t0 = monotonic_ms()
    session._tool_calls += 1
    session._last_tool_call_s = monotonic_s()
    name = ev.name
    args = ev.args
    call_id = ev.call_id
    response: dict[str, Any]
    should_stop_done = False

    try:
        if "_raw_arguments" in args:
            response = {"ok": False, "error": "invalid_json_arguments"}
        elif name == "act" or name in _GENERAL_REALTIME_TOOL_NAMES:
            if name in _GENERAL_REALTIME_TOOL_NAMES:
                name, args = _translate_realtime_tool_call(name, args)
            raw_steps = args.get("steps")
            if not isinstance(raw_steps, list) or not raw_steps:
                response = {"ok": False, "error": "missing_or_empty_steps"}
            else:
                try:
                    parsed_steps = _validated_live_steps(raw_steps, session.region)
                except Exception as exc:
                    response = {"ok": False, "error": f"invalid_steps:{session._scrub(str(exc))}"}
                else:
                    if not parsed_steps:
                        response = {"ok": False, "error": "no_valid_steps"}
                    else:
                        blocked = await session._check_safety(parsed_steps)
                        if blocked is not None:
                            response = blocked
                        else:
                            replace = bool(args.get("replace", True))
                            step_kinds = [s.kind for s in parsed_steps]
                            has_reactive = any(k in _REACTIVE_STEP_KINDS for k in step_kinds)
                            only_wait = all(k == "wait_settle" for k in step_kinds)
                            autonomous_steps = [
                                s
                                for s in raw_steps
                                if isinstance(s, dict) and _is_autonomous_step(s)
                            ]
                            has_autonomous = bool(autonomous_steps)
                            reactive_kinds = tuple(sorted({str(s.get("kind")) for s in autonomous_steps})) if has_autonomous else ()
                            reactive_sig = (
                                json.dumps(reactive_kinds)
                                if has_autonomous
                                else ""
                            )
                            is_arena_profile = session.config.is_arena_profile
                            # Reorder [autonomous_controller, click] -> [click, autonomous_controller] so a
                            # bundled trigger click never sits behind a 300s continuous controller.
                            if has_autonomous and session._tool_calls <= 3 and step_kinds and step_kinds[0] in _AUTONOMOUS_CONTROLLER_KINDS:
                                late_clicks = [s for s in parsed_steps if s.kind == "click"]
                                if late_clicks:
                                    parsed_steps = late_clicks + [s for s in parsed_steps if s.kind != "click"]
                                    step_kinds = [s.kind for s in parsed_steps]
                            # If Start was already clicked on an earlier turn, drop the redundant leading Start
                            # click so a bundled [click Start, <autonomous_controller>] never aborts with not_found.
                            if (
                                is_arena_profile
                                and has_autonomous
                                and len(parsed_steps) >= 2
                                and parsed_steps[0].kind == "click"
                                and "start" in str(getattr(parsed_steps[0], "target", "") or "").strip().lower()
                                and session._latest_masked_jpeg
                                and not await session._splash_start_visible(session._latest_masked_jpeg)
                            ):
                                parsed_steps = parsed_steps[1:]
                                step_kinds = [s.kind for s in parsed_steps]
                            st_before = session.motor.active_state()
                            active_is_autonomous = (
                                bool(st_before["running"])
                                and session._active_reactive_job is not None
                                and session._active_reactive_job[0] == st_before["job_id"]
                            )
                            active_is_solver = (
                                bool(st_before["running"])
                                and session._active_solver_job is not None
                                and session._active_solver_job[0] == st_before["job_id"]
                                and (monotonic_s() - session._active_solver_job[2]) < 15.0
                            )
                            solver_sig = (
                                json.dumps(sorted({k for k in step_kinds if k in _FINITE_SOLVER_KINDS}))
                                if any(k in _FINITE_SOLVER_KINDS for k in step_kinds)
                                else ""
                            )
                            active_kinds: list[str] = []
                            if active_is_autonomous and session._active_reactive_job is not None:
                                with contextlib.suppress(Exception):
                                    parsed_ak = json.loads(session._active_reactive_job[1])
                                    if isinstance(parsed_ak, list):
                                        active_kinds = [str(x) for x in parsed_ak]
                            watch_hijack = (
                                active_is_autonomous
                                and reactive_kinds == ("watch_and_track",)
                                and bool(active_kinds)
                                and "watch_and_track" not in active_kinds
                            )
                            if (
                                replace
                                and active_is_solver
                            ):
                                latency_ms = round(monotonic_ms() - t0, 3)
                                response = {
                                    "ok": True,
                                    "status": "already_running",
                                    "job_id": st_before["job_id"],
                                    "step_count": len(parsed_steps),
                                    "step_kinds": step_kinds,
                                    "barge_in": False,
                                    "latency_ms": latency_ms,
                                    "silent": True,
                                    "note": (
                                        "Solver is still executing in background; wait silently "
                                        "for it to finish placing items and submitting."
                                    ),
                                }
                            elif (
                                replace
                                and active_is_autonomous
                                and (
                                    (reactive_sig and session._active_reactive_job == (st_before["job_id"], reactive_sig))
                                    or not has_autonomous
                                    or watch_hijack
                                )
                            ):
                                latency_ms = round(monotonic_ms() - t0, 3)
                                response = {
                                    "ok": True,
                                    "status": "already_running",
                                    "job_id": st_before["job_id"],
                                    "step_count": len(parsed_steps),
                                    "step_kinds": step_kinds,
                                    "barge_in": False,
                                    "latency_ms": latency_ms,
                                    "silent": True,
                                    "note": (
                                        "Controller is already running in background; let it complete "
                                        "or call stop_current_action to cancel."
                                    ),
                                }
                            elif any(
                                isinstance(s, dict)
                                and s.get("kind") == "hold_and_track"
                                and not [str(v).strip() for v in (s.get("voice_targets") or []) if str(v).strip()]
                                and not str(s.get("target") or "").strip()
                                for s in raw_steps
                            ):
                                latency_ms = round(monotonic_ms() - t0, 3)
                                note = (
                                    (
                                        "hold_and_track needs voice_targets: [\"<field1>\", \"<field2>\", ...] "
                                        "(or an explicit target) — re-send [click Start (if still visible), "
                                        "{\"kind\": \"hold_and_track\", \"voice_targets\": [...], "
                                        "\"release_on\": \"show everything|let go\", \"track_timeout_ms\": 300000}]."
                                    )
                                    if is_arena_profile
                                    else (
                                        "hold_and_track needs voice_targets: [\"<target1>\", \"<target2>\", ...] "
                                        "(or an explicit target) with an optional release_on phrase."
                                    )
                                )
                                response = {
                                    "ok": False,
                                    "error": "missing_voice_targets",
                                    "latency_ms": latency_ms,
                                    "silent": False,
                                    "note": note,
                                }
                            elif is_arena_profile and (
                                mismatch_note := _controller_goal_mismatch(
                                    step_kinds,
                                    str(getattr(session.actor, "_active_goal", "") or ""),
                                    used_speech_loop=session._speech_loop_attempted,
                                )
                            ):
                                latency_ms = round(monotonic_ms() - t0, 3)
                                response = {
                                    "ok": False,
                                    "error": "controller_mismatch",
                                    "latency_ms": latency_ms,
                                    "silent": False,
                                    "note": mismatch_note,
                                }
                            elif (
                                is_arena_profile
                                and has_autonomous
                                and step_kinds
                                and step_kinds[0] in _AUTONOMOUS_CONTROLLER_KINDS
                                and session._tool_calls <= 3
                                and session._latest_masked_jpeg
                                and await session._splash_start_visible(session._latest_masked_jpeg)
                            ):
                                latency_ms = round(monotonic_ms() - t0, 3)
                                response = {
                                    "ok": False,
                                    "error": "start_button_visible",
                                    "latency_ms": latency_ms,
                                    "note": (
                                        "A 'Start' button is still visible on the splash screen. "
                                        "Bundle [{\"kind\": \"click\", \"target\": \"Start\"}, "
                                        f"{{\"kind\": \"{step_kinds[0]}\", ...}}] in ONE act call!"
                                    ),
                                }
                            elif (
                                is_arena_profile
                                and not has_reactive
                                and not has_autonomous
                                and step_kinds
                                and "solve_schedule_grid" not in step_kinds
                                and any(k in ("drag", "drag_many", "click") for k in step_kinds)
                                and session._latest_masked_jpeg
                                and (
                                    session._last_solve_grid_s == 0.0
                                    or (monotonic_s() - session._last_solve_grid_s) >= 20.0
                                )
                                and _looks_like_schedule_grid(session._latest_masked_jpeg)
                            ):
                                latency_ms = round(monotonic_ms() - t0, 3)
                                response = {
                                    "ok": False,
                                    "error": "schedule_grid_visible",
                                    "latency_ms": latency_ms,
                                    "silent": False,
                                    "note": (
                                        "A colored-header schedule grid with bottom circular badges "
                                        "and a corner orange checkmark is visible. Immediately call "
                                        "{\"kind\": \"solve_schedule_grid\", \"track_timeout_ms\": 15000} "
                                        "instead of dragging or clicking manually!"
                                    ),
                                }
                            else:
                                before_interrupts = int(st_before["interrupt_count"])
                                reason = "live_barge_in" if (replace and st_before["running"]) else "live_act"
                                job_id = await session.motor.submit(
                                    parsed_steps,
                                    replace=replace,
                                    region=session.region,
                                    reason=reason,
                                )
                                session._active_reactive_job = (job_id, reactive_sig) if reactive_sig else None
                                session._active_solver_job = (job_id, solver_sig, monotonic_s()) if solver_sig else None
                                latency_ms = round(monotonic_ms() - t0, 3)
                                st_after = session.motor.active_state()
                                did_barge = int(st_after["interrupt_count"]) > before_interrupts
                                if did_barge:
                                    session._barge_ins += 1
                                    session._trace(
                                        "live_barge_in",
                                        reason="act_replace",
                                        job_id=job_id,
                                        latency_ms=latency_ms,
                                        released=True,
                                    )
                                if call_id:
                                    session._call_to_job[call_id] = job_id
                                    if len(session._call_to_job) > 128:
                                        oldest = next(iter(session._call_to_job))
                                        session._call_to_job.pop(oldest, None)
                                # Handle race where toolCallCancellation arrived mid-submit
                                if call_id and call_id in session._cancelled_call_ids:
                                    receipt = await session.motor.interrupt("tool_call_cancellation")
                                    session._active_reactive_job = None
                                    session._active_solver_job = None
                                    if receipt.interrupted:
                                        session._barge_ins += 1
                                        session._trace(
                                            "live_barge_in",
                                            reason="tool_call_cancellation",
                                            job_id=receipt.job_id,
                                            latency_ms=receipt.latency_ms,
                                            released=receipt.released,
                                        )
                                    return
                                session._trace(
                                    "plan",
                                    ok=True,
                                    latency_ms=latency_ms,
                                    transport=session.config.protocol,
                                    tool="act",
                                    steps=step_kinds,
                                )
                                response = {
                                    "ok": True,
                                    "job_id": job_id,
                                    "step_count": len(parsed_steps),
                                    "step_kinds": step_kinds,
                                    "barge_in": did_barge,
                                    "latency_ms": latency_ms,
                                    "silent": True,
                                }
                                if has_reactive:
                                    session._manual_repeat_streak = 0
                                    if "speech_loop" in step_kinds:
                                        session._speech_loop_attempted = True
                                    if "solve_schedule_grid" in step_kinds:
                                        session._last_solve_grid_s = monotonic_s()
                                    response["status"] = "running_in_background"
                                    response["note"] = (
                                        "Reactive controller is actively running in background; "
                                        "do NOT re-call act for the same controller while running."
                                    )
                                elif only_wait:
                                    response["note"] = (
                                        "Video/audio already stream continuously; emit concrete actions "
                                        "(click, draw_path, drag, fill_cells, etc.) instead of wait_settle."
                                    )
                                elif is_arena_profile and step_kinds and all(
                                    k in ("click", "drag", "hotkey", "click_many", "drag_many")
                                    for k in step_kinds
                                ):
                                    session._manual_repeat_streak += 1
                                    if step_kinds == ["hotkey"] and (session._tool_calls <= 5 or session._manual_repeat_streak >= 2):
                                        response["tip"] = (
                                            "Do not press hotkey manually! Immediately call the matching 60-FPS local "
                                            "controller instead: speech_loop (keys='enter', interval_ms=140, "
                                            "addressee='<your name>', stop_keys='space', repeat=10, track_timeout_ms=300000) "
                                            "for spoken word/name+stop commands, audio_trigger for heard melody/tune "
                                            "matching, rhythm_lanes for falling piano notes, watch_cue_bars for Ready->Play now "
                                            "countdown cue bars, or watch_and_track ONLY for identical objects physically shuffling."
                                        )
                                        response["silent"] = False
                                    elif (
                                        step_kinds == ["click"]
                                        and session._manual_repeat_streak >= 2
                                        and not session._speech_loop_attempted
                                        and any(
                                            t in str(getattr(session.actor, "_active_goal", "") or "").lower()
                                            for t in _CONTROLLER_GOAL_TERMS["speech_loop"][1]
                                        )
                                    ):
                                        response["tip"] = (
                                            "Do NOT click manually! Immediately call speech_loop "
                                            "(keys='enter', interval_ms=140, addressee='<your name>', "
                                            "stop_keys='space', repeat=10, track_timeout_ms=300000) now!"
                                        )
                                        response["silent"] = False
                                    elif session._manual_repeat_streak in (3, 6):
                                        response["tip"] = (
                                            "Repeated manual step detected: if a 60-FPS local controller matches "
                                            "this task, call it immediately instead of repeating manual drag/click/hotkey: "
                                            "speech_loop (pressing Enter/button repeatedly while listening for your name + stop phrase), "
                                            "watch_and_track (identical shuffling objects), audio_trigger (heard melody/tune matching), "
                                            "rhythm_lanes (falling piano notes), watch_cue_bars (Ready->Play now countdown bars), "
                                            "hold_and_track (hold/redact moving labeled fields), sort_topview (top-view conveyor sorting), "
                                            "bridge_gaps (draw bridges across gaps), select_by_speech (pick thumbnails by spoken time), "
                                            "solve_schedule_grid (colored-header schedule grid), match_silhouettes (dashed slots), "
                                            "or match_color_row (target dots above cycling bulbs)."
                                        )
                                        response["silent"] = False
                                else:
                                    session._manual_repeat_streak = 0

        elif name == "stop_current_action":
            reason = str(args.get("reason") or "model_stop")
            reason_l = reason.lower()
            st_cur = session.motor.active_state()
            active_is_auto = (
                bool(st_cur["running"])
                and session._active_reactive_job is not None
                and session._active_reactive_job[0] == st_cur["job_id"]
            )
            manual_override = any(
                tok in reason_l for tok in ("manual", "click", "select", "switch", "previous", "next")
            )
            explicit_stop = (not manual_override) and any(
                tok in reason_l
                for tok in (
                    "user_said_stop",
                    "user_stop",
                    "user_barge",
                    "abort",
                    "cancel",
                    "barge",
                    "emergency",
                    "safety",
                    "done",
                    "complete",
                    "finished",
                    "exit",
                    "error",
                    "stuck",
                )
            )
            if session.config.is_arena_profile and active_is_auto and not explicit_stop:
                response = {
                    "ok": True,
                    "interrupted": False,
                    "status": "already_running",
                    "job_id": st_cur["job_id"],
                    "reason": reason,
                    "silent": True,
                    "note": (
                        "Autonomous reactive controller is running cleanly across levels; "
                        "wait for it to finish."
                    ),
                }
            else:
                receipt = await session.motor.interrupt(reason)
                session._active_reactive_job = None
                session._active_solver_job = None
                if receipt.interrupted:
                    session._barge_ins += 1
                    session._trace(
                        "live_barge_in",
                        reason=receipt.reason,
                        job_id=receipt.job_id,
                        latency_ms=receipt.latency_ms,
                        released=receipt.released,
                    )
                response = {
                    "ok": True,
                    "interrupted": receipt.interrupted,
                    "job_id": receipt.job_id,
                    "reason": receipt.reason,
                    "latency_ms": receipt.latency_ms,
                    "released": receipt.released,
                }

        elif name == "memory_set":
            ks = normalize_key(args.get("key"))
            if not ks:
                response = {"ok": False, "error": "invalid_key"}
            else:
                val = args.get("value")
                val_s = "" if val is None else str(val)[:400]
                session._memory[ks] = val_s
                while len(session._memory) > 64:
                    oldest = next(iter(session._memory))
                    session._memory.pop(oldest, None)
                response = {"ok": True, "key": ks, "memory_count": len(session._memory)}

        elif name == "memory_delete":
            ks = normalize_key(args.get("key"))
            if not ks:
                response = {"ok": False, "error": "invalid_key"}
            else:
                del_text = session._memory.pop(ks, None) is not None
                del_vis = session.visual_memory.delete(ks)
                response = {
                    "ok": True,
                    "key": ks,
                    "deleted_text": del_text,
                    "deleted_visual": del_vis,
                }

        elif name == "memory_pin_crop":
            ks = normalize_key(args.get("key"))
            box = args.get("box")
            note = str(args.get("note") or "")
            if not session._latest_masked_jpeg:
                await session._capture_masked_frame()
            item = (
                session.visual_memory.pin_crop(ks, session._latest_masked_jpeg, box, note=note)
                if isinstance(box, (list, tuple))
                else None
            )
            if item is None:
                response = {"ok": False, "error": "invalid_crop_or_key"}
            else:
                response = {
                    "ok": True,
                    "key": item.key,
                    "note": item.note,
                    "box": list(item.box_norm),
                    "visual_memory_keys": session.visual_memory.keys(),
                }

        elif name == "memory_recall":
            raw_keys = args.get("keys")
            req_keys: list[str] | None
            if raw_keys is None:
                req_keys = None
            elif isinstance(raw_keys, list):
                req_keys = [str(k) for k in raw_keys if k is not None]
            else:
                req_keys = [str(raw_keys)]
            sheet_jpeg = session.visual_memory.compose_recall_sheet(req_keys)
            desc = session.visual_memory.describe_items(req_keys)
            recalled_keys = [it.key for it in session.visual_memory.select_items(req_keys)]
            injected = False
            if sheet_jpeg:
                for recall_msg in session.adapter.build_recall_messages(
                    sheet_jpeg,
                    desc,
                    trigger_response=False,
                    now_s=monotonic_s(),
                ):
                    await session._send_json(ws, recall_msg)
                session._recall_sheets_sent += 1
                injected = True
            response = {
                "ok": True,
                "recalled_keys": recalled_keys,
                "summary": desc,
                "injected": injected,
            }

        elif name == "done":
            receipt = await session.motor.interrupt("session_done")
            session._done = True
            session._summary = str(args.get("summary") or "")
            should_stop_done = True
            latency_ms = round(monotonic_ms() - t0, 3)
            session._trace(
                "plan",
                ok=True,
                latency_ms=latency_ms,
                transport=session.config.protocol,
                tool="done",
                steps=[],
            )
            response = {
                "ok": True,
                "done": True,
                "summary": session._summary,
                "released": receipt.released,
            }

        else:
            response = {"ok": False, "error": f"unknown_tool:{name}"}

    except asyncio.CancelledError:
        raise
    except Exception as exc:
        response = {"ok": False, "error": f"{type(exc).__name__}: {session._scrub(str(exc))}"}

    elapsed_ms = round(monotonic_ms() - t0, 3)
    trace_extra: dict[str, Any] = {}
    if response.get("error") == "blocked_safety" and isinstance(response.get("review_prompt"), dict):
        rp = response["review_prompt"]
        trace_extra = {
            "safety_term": str(rp.get("matched_term") or "")[:40],
            "safety_action": str(rp.get("action_type") or "")[:40],
            "safety_source": str(rp.get("source") or "")[:24],
        }
    session._trace(
        "live_tool_call",
        tool=name,
        call_id=call_id,
        ok=bool(response.get("ok", False)),
        error=str(response.get("error") or "")[:120],
        latency_ms=elapsed_ms,
        **trace_extra,
    )

    if call_id and call_id in session._cancelled_call_ids and not should_stop_done:
        return

    for out_msg in session.adapter.encode_tool_response(call_id, name, response):
        with contextlib.suppress(Exception):
            await session._send_json(ws, out_msg)

    if should_stop_done:
        session_stop.set()
        conn_stop.set()


async def handle_live_cancellation(
    session: LiveOmniSession,
    call_ids: tuple[str, ...],
    inflight_tasks: dict[str, asyncio.Task[Any]],
) -> None:
    active_job_id = session.motor.active_state().get("job_id")
    should_interrupt_motor = False
    for cid in call_ids:
        session._cancelled_call_ids.add(cid)
        task = inflight_tasks.pop(cid, None)
        if task is not None and not task.done():
            task.cancel()
        mapped_job = session._call_to_job.get(cid)
        if mapped_job is not None and mapped_job == active_job_id:
            should_interrupt_motor = True
    if should_interrupt_motor:
        receipt = await session.motor.interrupt("tool_call_cancellation")
        if receipt.interrupted:
            session._barge_ins += 1
            session._trace(
                "live_barge_in",
                reason="tool_call_cancellation",
                job_id=receipt.job_id,
                latency_ms=receipt.latency_ms,
                released=receipt.released,
            )
