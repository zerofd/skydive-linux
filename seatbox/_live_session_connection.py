"""Single WebSocket connection lifecycle loop for LiveOmniSession."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from .live_classifiers import _compute_motion_delta, _looks_like_schedule_grid
from .live_protocols import (
    _FatalErrorEvent,
    _GoAwayEvent,
    _SetupCompleteEvent,
    _ToolCallCancelEvent,
    _ToolCallEvent,
    _TransientErrorEvent,
    _motor_feedback,
)
from .timing import monotonic_s

if TYPE_CHECKING:
    from .live_session import LiveOmniSession

_log = logging.getLogger(__name__)

_WS_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    TimeoutError,
    RuntimeError,
    ValueError,
    TypeError,
)
try:
    from websockets.exceptions import WebSocketException as _WebSocketException
except ImportError:
    pass
else:
    _WS_ERRORS = (_WebSocketException, *_WS_ERRORS)
_READER_ERRORS: tuple[type[Exception], ...] = (*_WS_ERRORS, KeyError, IndexError)
_FRAME_ERRORS: tuple[type[Exception], ...] = (*_WS_ERRORS, SyntaxError)

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore[assignment]
else:
    _FRAME_ERRORS = (*_FRAME_ERRORS, Image.DecompressionBombError)


async def run_live_connection(
    session: LiveOmniSession,
    ws: Any,
    *,
    goal: str,
    system_instruction: str,
    audio_queue: asyncio.Queue[tuple[bytes, float]],
    session_stop: asyncio.Event,
    deadline_s: float,
    duration_limit: float,
) -> tuple[str, str | None, int | None, bool]:
    """Run one connected WebSocket lifecycle.

    Returns `(outcome, error_msg, close_code, should_retry)` where outcome is one of:
    `"done"`, `"aborted"`, `"timeout"`, `"go_away"`, `"fatal_error"`, `"disconnected"`, `"setup_timeout"`.
    """
    session.adapter.reset_connection_state()
    conn_stop = asyncio.Event()
    setup_ready = asyncio.Event()
    if not session.adapter.requires_setup_ack:
        setup_ready.set()

    tool_queue: asyncio.Queue[_ToolCallEvent] = asyncio.Queue()
    inflight_tool_tasks: dict[str, asyncio.Task[Any]] = {}
    tracked_tasks: set[asyncio.Task[Any]] = set()
    fatal_outcome: list[tuple[str, str]] = []
    go_away_flag = False
    close_exc_holder: list[BaseException] = []

    def _track(t: asyncio.Task[Any]) -> None:
        tracked_tasks.add(t)
        t.add_done_callback(tracked_tasks.discard)

    # Send initial setup message(s) immediately upon connect
    try:
        for msg in session.adapter.build_setup_messages(goal, system_instruction, session.config):
            await session._send_json(ws, msg)
    except asyncio.CancelledError:
        raise
    except _WS_ERRORS as exc:
        return session._handle_close_exception(exc)

    async def _tool_worker() -> None:
        while not conn_stop.is_set() and not session._abort_event.is_set() and not session_stop.is_set():
            try:
                ev = await asyncio.wait_for(tool_queue.get(), timeout=0.1)
            except TimeoutError:
                continue
            except asyncio.CancelledError:
                raise
            if ev.call_id and ev.call_id in session._cancelled_call_ids:
                continue
            t = asyncio.create_task(
                session._execute_tool(ws, ev, session_stop, conn_stop),
                name=f"seatbox-live-tool-{ev.name}",
            )
            if ev.call_id:
                inflight_tool_tasks[ev.call_id] = t
            try:
                await t
            except asyncio.CancelledError:
                cur = asyncio.current_task()
                if cur is not None and cur.cancelling() > 0:
                    if not t.done():
                        t.cancel()
                        with contextlib.suppress(BaseException):
                            await t
                    raise
                continue
            finally:
                if ev.call_id:
                    inflight_tool_tasks.pop(ev.call_id, None)

    async def _reader_loop() -> None:
        nonlocal go_away_flag
        try:
            async for raw in ws:
                if isinstance(raw, bytes):
                    raw_str = raw.decode("utf-8", errors="replace")
                else:
                    raw_str = str(raw)
                try:
                    parsed = json.loads(raw_str)
                except json.JSONDecodeError:
                    continue
                if not isinstance(parsed, dict):
                    continue

                for ev in session.adapter.parse_inbound(parsed):
                    session.adapter.on_inbound_event(ev)
                    if isinstance(ev, _SetupCompleteEvent):
                        setup_ready.set()
                    elif isinstance(ev, _ToolCallEvent):
                        tool_queue.put_nowait(ev)
                    elif isinstance(ev, _ToolCallCancelEvent):
                        ct = asyncio.create_task(
                            session._handle_cancellation(ev.call_ids, inflight_tool_tasks),
                            name="seatbox-live-tool-cancel",
                        )
                        _track(ct)
                    elif isinstance(ev, _GoAwayEvent):
                        go_away_flag = True
                        conn_stop.set()
                        return
                    elif isinstance(ev, _FatalErrorEvent):
                        fatal_outcome.append((ev.stop_reason, session._scrub(ev.message)))
                        conn_stop.set()
                        return
                    elif isinstance(ev, _TransientErrorEvent):
                        _log.warning("Live protocol transient error: %s", session._scrub(ev.message))
        except asyncio.CancelledError:
            raise
        except _READER_ERRORS as exc:
            close_exc_holder.append(exc)
            conn_stop.set()
        else:
            conn_stop.set()

    reader_task = asyncio.create_task(_reader_loop(), name="seatbox-live-reader")
    tool_worker_task = asyncio.create_task(_tool_worker(), name="seatbox-live-tool-worker")

    async def _stop_early_tasks() -> None:
        conn_stop.set()
        early_tasks = [reader_task, tool_worker_task, *list(tracked_tasks)]
        for t in early_tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*early_tasks, return_exceptions=True)

    # Wait for setupComplete when required (Gemini Live)
    if not setup_ready.is_set():
        rem_deadline = deadline_s - monotonic_s()
        if rem_deadline <= 0.0:
            await _stop_early_tasks()
            return ("timeout", f"Session exceeded max_duration_s={duration_limit}", None, False)
        deadline_limited = rem_deadline <= session.config.setup_timeout_s
        rem_setup = min(session.config.setup_timeout_s, rem_deadline)
        setup_waiter = asyncio.create_task(setup_ready.wait(), name="seatbox-live-setup-wait")
        stop_waiter = asyncio.create_task(conn_stop.wait(), name="seatbox-live-stop-wait")
        abort_waiter = asyncio.create_task(session._abort_event.wait(), name="seatbox-live-abort-wait")
        try:
            done_set, pending_set = await asyncio.wait(
                {setup_waiter, stop_waiter, abort_waiter},
                timeout=rem_setup,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for p in (setup_waiter, stop_waiter, abort_waiter):
                if not p.done():
                    p.cancel()
            await asyncio.gather(setup_waiter, stop_waiter, abort_waiter, return_exceptions=True)

        if not setup_ready.is_set():
            await _stop_early_tasks()
            if session._abort_event.is_set():
                return ("aborted", None, None, False)
            if fatal_outcome:
                sr, fatal_msg = fatal_outcome[0]
                return (sr, fatal_msg, None, False)
            if close_exc_holder:
                return session._handle_close_exception(close_exc_holder[0])
            if not done_set:
                if deadline_limited or monotonic_s() >= deadline_s:
                    return ("timeout", f"Session exceeded max_duration_s={duration_limit}", None, False)
                return (
                    "setup_timeout",
                    f"Timed out waiting for setupComplete after {session.config.setup_timeout_s}s",
                    None,
                    False,
                )
            return session._handle_ws_eof(ws, default_reason="Connection closed before setupComplete")

    # Prime the live video buffer with Frame 1 before the post-setup goal prompt so Turn 1
    # never answers blind (especially on silent screens where Gemini Live sees realtimeInput.video).
    init_jpeg: bytes | None = None
    init_small: Any | None = None
    if session.adapter.requires_setup_ack and not session._done and not session_stop.is_set() and not conn_stop.is_set():
        try:
            init_jpeg, init_small = await session._capture_masked_frame()
            if init_jpeg and not session._done and not session_stop.is_set() and not conn_stop.is_set():
                await session._send_json(ws, session.adapter.encode_video_frame(init_jpeg))
                session._frames_sent += 1
                host = (urlsplit(session.config.url).hostname or "").lower()
                if host not in ("127.0.0.1", "localhost", "::1"):
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(conn_stop.wait(), timeout=0.35)
        except asyncio.CancelledError:
            await _stop_early_tasks()
            raise
        except _FRAME_ERRORS as exc:
            if session._done:
                await _stop_early_tasks()
                return ("done", None, 1000, False)
            _log.warning("Initial live frame prime failed: %s", session._scrub(str(exc)))
            init_jpeg, init_small = None, None

    if session._done:
        await _stop_early_tasks()
        return ("done", None, 1000, False)
    if session._abort_event.is_set():
        await _stop_early_tasks()
        return ("aborted", None, None, False)

    # Send post-setup goal prompt (e.g. Gemini clientContent)
    try:
        for post_msg in session.adapter.build_post_setup_messages(goal):
            if session._done or session_stop.is_set() or conn_stop.is_set():
                break
            await session._send_json(ws, post_msg)
    except asyncio.CancelledError:
        await _stop_early_tasks()
        raise
    except _WS_ERRORS as exc:
        await _stop_early_tasks()
        if session._done:
            return ("done", None, 1000, False)
        return session._handle_close_exception(exc)

    if session._done:
        await _stop_early_tasks()
        return ("done", None, 1000, False)

    async def _video_pump() -> None:
        static_iv = 1.0 / max(0.1, float(session.config.fps_static))
        active_iv = 1.0 / max(0.1, float(session.config.fps_active))
        poll_iv = min(static_iv, active_iv)
        prev_small: Any | None = init_small
        last_send_s = monotonic_s() if init_jpeg else 0.0
        first_frame = not bool(init_jpeg)
        last_completed = int(session.motor.active_state().get("completed_count", 0))

        while not conn_stop.is_set() and not session._abort_event.is_set() and not session_stop.is_set():
            mst_pre = session.motor.active_state()
            motor_running_pre = bool(mst_pre.get("running", False))
            has_pending_note = (
                (not motor_running_pre)
                and (
                    session._latest_motor_receipt is not None
                    or (not session._owns_motor and int(mst_pre.get("completed_count", 0)) > last_completed)
                )
            )
            try:
                jpeg, cur_small = await session._capture_masked_frame(
                    prev_small=prev_small,
                    allow_skip=(not first_frame and not has_pending_note),
                    motion_threshold=float(session.config.motion_threshold),
                    last_send_s=last_send_s,
                    static_iv=static_iv,
                    now_s=monotonic_s(),
                )
            except asyncio.CancelledError:
                raise
            except _FRAME_ERRORS as exc:
                _log.warning("Live video capture error: %s", session._scrub(str(exc)))
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(conn_stop.wait(), timeout=poll_iv)
                continue

            if not jpeg and not first_frame and not has_pending_note:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(conn_stop.wait(), timeout=poll_iv)
                continue

            if conn_stop.is_set() or session._abort_event.is_set() or session_stop.is_set():
                return

            now = monotonic_s()
            mst = session.motor.active_state()
            motor_running = bool(mst.get("running", False))
            cur_completed = int(mst.get("completed_count", 0))
            motor_note: str | None = None
            receipt = session._latest_motor_receipt
            if not motor_running:
                if receipt is not None:
                    motor_note = receipt[1]
                elif not session._owns_motor and cur_completed > last_completed:
                    motor_note = _motor_feedback(
                        mst.get("last_result"),
                        include_arena=session.config.is_arena_profile,
                    )
                last_completed = cur_completed

            delta = _compute_motion_delta(prev_small, cur_small)
            significant_delta = (not first_frame) and (delta > session.config.motion_threshold)
            should_send = (
                first_frame
                or bool(motor_note)
                or (significant_delta and (now - last_send_s) >= active_iv * 0.9)
                or ((now - last_send_s) >= static_iv * 0.95)
            )

            if should_send and jpeg:
                try:
                    out_msgs = session.adapter.build_video_messages(
                        jpeg,
                        is_first=first_frame,
                        significant_delta=significant_delta,
                        now_s=now,
                        motor_running=motor_running,
                        motor_note=motor_note,
                    )
                    for out_msg in out_msgs:
                        await session._send_json(ws, out_msg)
                    if receipt is not None and receipt == session._latest_motor_receipt and motor_note:
                        # An in-flight model response can suppress a text nudge.
                        # Keep the receipt pending until an actual update was sent.
                        if len(out_msgs) > 1 or session.config.protocol != "gemini_live":
                            session._latest_motor_receipt = None
                    session._frames_sent += 1
                    last_send_s = now
                    prev_small = cur_small
                    first_frame = False
                except asyncio.CancelledError:
                    raise
                except _WS_ERRORS as exc:
                    close_exc_holder.append(exc)
                    conn_stop.set()
                    return

            if (
                session.config.is_arena_profile
                and session.config.resolved_profile == "realtime"
                and session.config.protocol == "gemini_live"
                and not motor_running
                and not session._done
                and session._tool_calls >= 1
                and jpeg
                and np is not None
                and Image is not None
                and (now - session._last_solve_grid_s) >= 12.0
                and (now - session._last_grid_hint_s) >= 8.0
                and not getattr(session.adapter, "response_in_flight", False)
                and _looks_like_schedule_grid(jpeg)
            ):
                session._last_grid_hint_s = now
                try:
                    grid_nudge = {
                        "clientContent": {
                            "turns": [{
                                "role": "user",
                                "parts": [{
                                    "text": (
                                        "Visual check: a colored-header schedule grid with bottom circular badges "
                                        "and a corner orange checkmark is visible. Call "
                                        "{\"kind\": \"solve_schedule_grid\", \"track_timeout_ms\": 15000} "
                                        "immediately instead of dragging badges manually!"
                                    ),
                                }],
                            }],
                            "turnComplete": True,
                        }
                    }
                    if hasattr(session.adapter, "response_in_flight"):
                        session.adapter.response_in_flight = True
                    if hasattr(session.adapter, "_response_started_s"):
                        session.adapter._response_started_s = now
                    await session._send_json(ws, grid_nudge)
                except asyncio.CancelledError:
                    raise
                except _WS_ERRORS as exc:
                    close_exc_holder.append(exc)
                    conn_stop.set()
                    return

            if (
                session.config.is_arena_profile
                and session.config.resolved_profile == "realtime"
                and session.config.protocol == "gemini_live"
                and not motor_running
                and not session._done
                and session._tool_calls >= 1
                and session._idle_nudges_sent < 48
                and not getattr(session.adapter, "response_in_flight", False)
                and (now - session._last_tool_call_s) >= 5.0
                and (now - session._last_idle_nudge_s) >= 7.0
            ):
                session._last_idle_nudge_s = now
                session._idle_nudges_sent += 1
                try:
                    nudge = {
                        "clientContent": {
                            "turns": [{
                                "role": "user",
                                "parts": [{
                                    "text": (
                                        "No action taken for 5s. Inspect the current screen and continue immediately "
                                        "(fix any miss, retry any incomplete step, or finish the remaining item — "
                                        "never wait silently for a timer)."
                                    ),
                                }],
                            }],
                            "turnComplete": True,
                        }
                    }
                    if hasattr(session.adapter, "response_in_flight"):
                        session.adapter.response_in_flight = True
                    if hasattr(session.adapter, "_response_started_s"):
                        session.adapter._response_started_s = now
                    await session._send_json(ws, nudge)
                except asyncio.CancelledError:
                    raise
                except _WS_ERRORS as exc:
                    close_exc_holder.append(exc)
                    conn_stop.set()
                    return

            rem_deadline = deadline_s - monotonic_s()
            if rem_deadline <= 0.0:
                conn_stop.set()
                return
            sleep_s = min(poll_iv, rem_deadline)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(conn_stop.wait(), timeout=sleep_s)

    async def _audio_pump() -> None:
        while not conn_stop.is_set() and not session._abort_event.is_set() and not session_stop.is_set():
            try:
                pcm16, _mono_s = await asyncio.wait_for(audio_queue.get(), timeout=0.1)
            except TimeoutError:
                continue
            except asyncio.CancelledError:
                raise
            if not pcm16:
                continue
            try:
                await session._send_json(
                    ws,
                    session.adapter.encode_audio_chunk(pcm16, session.config.audio_sample_rate),
                )
                session._audio_chunks_sent += 1
            except asyncio.CancelledError:
                raise
            except _WS_ERRORS as exc:
                close_exc_holder.append(exc)
                conn_stop.set()
                return

    video_task = asyncio.create_task(_video_pump(), name="seatbox-live-video-pump")
    audio_task = (
        asyncio.create_task(_audio_pump(), name="seatbox-live-audio-pump")
        if session.audio_transcriber is not None
        else None
    )

    # Wait until connection ends, session finishes, abort fires, or max_duration_s expires
    rem_s = max(0.0, deadline_s - monotonic_s())
    wait_tasks: list[asyncio.Task[Any]] = [
        asyncio.create_task(conn_stop.wait(), name="seatbox-wait-conn-stop"),
        asyncio.create_task(session_stop.wait(), name="seatbox-wait-sess-stop"),
        asyncio.create_task(session._abort_event.wait(), name="seatbox-wait-abort"),
    ]
    try:
        done_w, _ = await asyncio.wait(wait_tasks, timeout=rem_s, return_when=asyncio.FIRST_COMPLETED)
        timed_out = not done_w
    finally:
        for wt in wait_tasks:
            if not wt.done():
                wt.cancel()
        await asyncio.gather(*wait_tasks, return_exceptions=True)

        # Cooperatively drain video_task first so in-flight capture_raw() completes cleanly
        # instead of triggering NativeWaylandClient._abort_proc() on CancelledError.
        conn_stop.set()
        if not video_task.done():
            await asyncio.wait({video_task}, timeout=0.5)
        to_cancel: list[asyncio.Task[Any]] = [
            reader_task,
            tool_worker_task,
            *list(tracked_tasks),
        ]
        if not video_task.done():
            to_cancel.insert(0, video_task)
        if audio_task is not None:
            to_cancel.append(audio_task)
        for t in to_cancel:
            if not t.done():
                t.cancel()
        await asyncio.gather(*to_cancel, return_exceptions=True)
        if video_task.done() and not video_task.cancelled():
            with contextlib.suppress(BaseException):
                video_task.exception()

    if session._done:
        return ("done", None, 1000, False)
    if session._abort_event.is_set():
        return ("aborted", None, None, False)
    if fatal_outcome:
        sr, fatal_msg = fatal_outcome[0]
        return (sr, fatal_msg, None, False)
    if go_away_flag:
        return ("go_away", "Server requested goAway reconnect", 1012, True)
    if timed_out or monotonic_s() >= deadline_s:
        return ("timeout", f"Session exceeded max_duration_s={duration_limit}", None, False)
    if close_exc_holder:
        return session._handle_close_exception(close_exc_holder[0])
    return session._handle_ws_eof(ws, default_reason="WebSocket connection closed")
