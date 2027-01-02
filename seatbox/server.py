"""Local HTTP + WebSocket Seatbox-Linux control daemon (FastAPI/Uvicorn, 127.0.0.1 only)."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import json
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, model_validator

from . import __version__
from .contracts import make_batch_result
from .frame_stream import FrameRingBuffer
from .hub import SwarmSeatHub
from .input_guard import UserInputConflict
from .policy import SecurityPolicy, is_allowed_ws_origin
from .privacy_mask import PrivacyRedactionError, mask_outbound_jpeg
from .runtime import SeatboxRuntime, build_runtime
from .safety_guard import ActionSafetyGuard, inspect_action_dict
from .seat import SeatConfig, validate_seat_config
from .vfs import TaskVFS


class BatchRequest(BaseModel):
    actions: list[dict[str, Any]]
    coord_space: str = "normalized"
    snapshot_after: bool = False
    observation_id: str | None = None
    seat_id: str | None = None


class ResumeRequest(BaseModel):
    observation_id: str
    seat_id: str | None = None


class BatonPauseRequest(BaseModel):
    reason: str
    note: str = ""
    seat_id: str | None = None


class SeatCreateRequest(BaseModel):
    owner_id: str = "http_client"
    seat_id: str | None = None
    width: int = 1280
    height: int = 720
    scale: float = 1.0
    transform: str = "normal"
    enable_atspi: bool = True
    wait_timeout_s: float = 0.0

    @model_validator(mode="after")
    def _validate_seat_fields(self) -> SeatCreateRequest:
        cfg = SeatConfig(
            seat_id=self.seat_id,
            width=self.width,
            height=self.height,
            scale=self.scale,
            transform=self.transform,
            enable_atspi=self.enable_atspi,
        )
        ok, err = validate_seat_config(cfg)
        if not ok:
            raise ValueError(f"invalid_seat_config:{err}")
        return self


class DaemonState:
    def __init__(self, policy: SecurityPolicy | None = None, hub: SwarmSeatHub | None = None) -> None:
        self._policy = policy
        self._rt = build_runtime(policy=policy)
        self.client = self._rt.client
        self.timing = self._rt.timing
        self.fence = self._rt.fence
        self.guard = self._rt.guard
        self.safety_guard = ActionSafetyGuard(review_mode="block")
        self.ax = self._rt.ax
        self.vfs = self._rt.vfs
        self.executor = self._rt.executor
        self.hub = hub or SwarmSeatHub()
        self._seat_runtimes: dict[str, SeatboxRuntime] = {}
        self._seat_rt_lock = asyncio.Lock()
        self.ring = FrameRingBuffer(
            client=self.client,
            fence=self.fence,
            cursor_getter=lambda: (self.executor.cursor_x, self.executor.cursor_y),
            target_fps=15.0,
        )
        self.info: dict[str, Any] = {}

    async def resolve_runtime(self, seat_id: str | None) -> tuple[SeatboxRuntime, str]:
        key = (seat_id or "").strip()
        if not key or key == "host":
            return self._rt, "host"
        async with self._seat_rt_lock:
            handle = self.hub.get_handle(key)
            if handle is None:
                stale = self._seat_runtimes.pop(key, None)
                if stale is not None:
                    with contextlib.suppress(Exception):
                        await stale.client.close()
                    stale.release_owner()
                raise KeyError(f"seat_not_found:{key}")
            rt = self._seat_runtimes.get(key)
            if rt is None:
                rt = build_runtime(policy=self._policy, seat=handle)
                rt.acquire_owner(f"http-{os.getpid()}-{key}")
                try:
                    await rt.client.start()
                    await rt.sync_cursor()
                except BaseException:
                    rt.release_owner()
                    raise
                self._seat_runtimes[key] = rt
            await self.hub.touch(key)
            return rt, key

    async def close_seat_runtime(self, seat_id: str) -> None:
        async with self._seat_rt_lock:
            rt = self._seat_runtimes.pop(seat_id, None)
        if rt is not None:
            with contextlib.suppress(Exception):
                await rt.executor.release_all()
            with contextlib.suppress(Exception):
                await rt.client.close()
            rt.release_owner()

    async def close_all_seat_runtimes(self) -> None:
        async with self._seat_rt_lock:
            items = list(self._seat_runtimes.items())
            self._seat_runtimes.clear()
        for _sid, rt in items:
            with contextlib.suppress(Exception):
                await rt.executor.release_all()
            with contextlib.suppress(Exception):
                await rt.client.close()
            rt.release_owner()


def create_app(
    enable_ring: bool = False,
    auth_token: str | None = None,
    policy: SecurityPolicy | None = None,
    hub: SwarmSeatHub | None = None,
) -> FastAPI:
    state = DaemonState(policy=policy, hub=hub)

    def _check_http_auth(request: Request) -> None:
        if not auth_token:
            return
        hdr = request.headers.get("authorization", "")
        if not hdr.startswith("Bearer ") or not hmac.compare_digest(hdr[7:], auth_token):
            state.executor.policy.record_audit_event(
                "http_auth_failed",
                {"path": str(request.url.path), "authorization": hdr},
            )
            raise HTTPException(status_code=401, detail="unauthorized")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state._rt.acquire_owner(f"http-{os.getpid()}-{id(_app)}")
        try:
            state.info = await state.client.start()
            await state._rt.sync_cursor()
            if enable_ring:
                await state.ring.start()
            await state.hub.start_reaper()
            yield
        finally:
            await state.close_all_seat_runtimes()
            await state.hub.close_all()
            await state.ring.stop()
            await state.executor.release_all()
            try:
                await state.client.close()
            finally:
                state._rt.release_owner()

    async def _http_runtime(seat_id: str | None) -> tuple[SeatboxRuntime, str]:
        try:
            return await state.resolve_runtime(seat_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc).strip("'")) from exc

    app = FastAPI(title="seatbox", version=__version__, lifespan=lifespan)

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        return {
            "ok": True,
            "auth_required": bool(auth_token),
            "wayland": state.info,
            "timing": state.timing.summary(),
        }

    def _active_app_for(rt: SeatboxRuntime) -> str:
        hypr = getattr(rt.client, "hypr", None)
        if hypr is None or not bool(getattr(hypr, "available", False)):
            return ""
        with contextlib.suppress(Exception):
            aw = hypr.active_window() or {}
            return str(aw.get("class") or aw.get("initialClass") or "").strip()
        return ""

    def _ax_nodes_for(rt: SeatboxRuntime) -> Any:
        ax = getattr(rt, "ax", None)
        fn = getattr(ax, "all_nodes", None)
        return fn() if callable(fn) else ()

    @app.get("/frame.jpg")
    async def get_frame(
        request: Request,
        scale: float = 0.6667,
        quality: int = 75,
        max_age_ms: float = 250.0,
        seat_id: str | None = None,
    ) -> Response:
        _check_http_auth(request)
        rt, seat_key = await _http_runtime(seat_id)
        f = (
            state.ring.latest(scale=scale, quality=quality, max_age_ms=max_age_ms, generation=rt.fence.generation)
            if (enable_ring and seat_key == "host")
            else None
        )
        if f is None:
            f = await rt.client.capture(
                frame_id=rt.fence.next_frame_id(),
                generation=rt.fence.generation,
                scale=scale,
                quality=quality,
                cursor_x=rt.executor.cursor_x,
                cursor_y=rt.executor.cursor_y,
                overlay_cursor=False,
            )
            rt.timing.record("captureNative", f.cap_ms)
            rt.timing.record("encodeTurboJPEG", f.enc_ms)
        try:
            outbound_jpeg, _masked_n = mask_outbound_jpeg(
                f.jpeg_bytes,
                src_size=(f.src_width, f.src_height),
                hypr=getattr(rt.client, "hypr", None),
                ax_nodes=_ax_nodes_for(rt),
                policy=getattr(rt.executor, "policy", None),
                quality=quality,
                fail_closed=True,
            )
        except PrivacyRedactionError as exc:
            raise HTTPException(status_code=503, detail=f"privacy_redaction_failed:{exc}") from exc
        win = rt.client.hypr.active_window() if rt.client.hypr.available else None
        obs = rt.observations.record(f, window=win, ax_revision=getattr(rt.ax, "revision", 0))
        return Response(
            content=outbound_jpeg,
            media_type="image/jpeg",
            headers={
                "X-Seat-Id": seat_key,
                "X-Observation-Id": obs.observation_id,
                "X-Frame-Id": str(f.frame_id),
                "X-Generation": str(f.generation),
                "X-Frame-Gen": str(f.generation),
                "X-Frame-Hash": f.frame_hash,
                "X-Cap-Ms": f"{f.cap_ms:.2f}",
                "X-Enc-Ms": f"{f.enc_ms:.2f}",
            },
        )

    @app.get("/ax")
    async def get_ax(
        request: Request,
        app_name: str | None = None,
        disable_diff: bool = False,
        seat_id: str | None = None,
    ) -> dict[str, Any]:
        _check_http_auth(request)
        rt, _seat_key = await _http_runtime(seat_id)
        return rt.ax.snapshot_atspi(app_filter=app_name, disable_diff=disable_diff)

    @app.post("/resume")
    async def resume(req: ResumeRequest, request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        rt, _seat_key = await _http_runtime(req.seat_id)
        async with rt.owner._async_lock:
            return rt.resume_after_takeover(req.observation_id)

    @app.get("/baton/status")
    async def baton_status(request: Request, seat_id: str | None = None) -> dict[str, Any]:
        _check_http_auth(request)
        rt, _seat_key = await _http_runtime(seat_id)
        assert rt.baton is not None
        return {"ok": True, **rt.baton.status()}

    @app.post("/baton/pause")
    async def baton_pause(req: BatonPauseRequest, request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        rt, _seat_key = await _http_runtime(req.seat_id)
        async with rt.owner._async_lock:
            assert rt.baton is not None
            return await rt.baton.request_human(req.reason, req.note)

    @app.post("/baton/resume")
    async def baton_resume(req: ResumeRequest, request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        rt, _seat_key = await _http_runtime(req.seat_id)
        async with rt.owner._async_lock:
            assert rt.baton is not None
            return rt.baton.resume_agent(req.observation_id)

    @app.post("/seats")
    async def hub_create_seat(req: SeatCreateRequest, request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        cfg = SeatConfig(
            seat_id=req.seat_id,
            width=req.width,
            height=req.height,
            scale=req.scale,
            transform=req.transform,
            enable_atspi=req.enable_atspi,
        )
        res = await state.hub.acquire_seat(req.owner_id, config=cfg, wait_timeout_s=req.wait_timeout_s)
        return {k: v for k, v in res.items() if k != "handle"}

    @app.get("/seats")
    async def hub_list_seats(request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        return await state.hub.list_seats()

    @app.delete("/seats/{seat_id}")
    async def hub_delete_seat(seat_id: str, request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        await state.close_seat_runtime(seat_id)
        return await state.hub.release_seat(seat_id)

    @app.post("/batch")
    async def run_batch(req: BatchRequest, request: Request) -> dict[str, Any]:
        _check_http_auth(request)
        rt, seat_key = await _http_runtime(req.seat_id)
        async with rt.owner._async_lock:
            assert rt.baton is not None
            b_ok, b_err = rt.baton.check_agent_allowed()
            if not b_ok:
                return make_batch_result(
                    ok=False,
                    status="blocked",
                    results=[],
                    total_actions=len(req.actions),
                    failed_step=0,
                    completed_prefix=0,
                    error=b_err,
                    reason="human_baton_hold",
                )
            if req.observation_id:
                obs_ok, obs_err = rt.validate_observation(req.observation_id)
                if not obs_ok:
                    return make_batch_result(
                        ok=False,
                        status="blocked",
                        results=[],
                        total_actions=len(req.actions),
                        failed_step=0,
                        completed_prefix=0,
                        error=obs_err,
                    )
            active_app = _active_app_for(rt)
            for idx_a, act in enumerate(req.actions):
                if not isinstance(act, dict):
                    continue
                verdict = inspect_action_dict(
                    state.safety_guard,
                    act,
                    active_app=active_app,
                    context={"seat_id": seat_key, "step": idx_a},
                )
                if not verdict.safe:
                    err_s = (
                        "unsafe_url_scheme_or_syntax"
                        if verdict.reason == "unsafe_url_scheme_or_syntax"
                        else f"blocked_safety:{verdict.matched_term}"
                    )
                    blocked = make_batch_result(
                        ok=False,
                        status="blocked",
                        results=[],
                        total_actions=len(req.actions),
                        failed_step=idx_a,
                        completed_prefix=0,
                        error=err_s,
                    )
                    blocked["review_prompt"] = verdict.to_review_prompt(include_token=False)
                    return blocked
            out = await rt.executor.execute_batch(req.actions, coord_space=req.coord_space)
            if req.snapshot_after:
                f = await rt.client.capture(
                    frame_id=rt.fence.next_frame_id(),
                    generation=rt.fence.generation,
                    scale=0.6667,
                    quality=75,
                    cursor_x=rt.executor.cursor_x,
                    cursor_y=rt.executor.cursor_y,
                    overlay_cursor=False,
                )
                try:
                    outbound_jpeg, _masked_n = mask_outbound_jpeg(
                        f.jpeg_bytes,
                        src_size=(f.src_width, f.src_height),
                        hypr=getattr(rt.client, "hypr", None),
                        ax_nodes=_ax_nodes_for(rt),
                        policy=getattr(rt.executor, "policy", None),
                        quality=75,
                        fail_closed=True,
                    )
                except PrivacyRedactionError as exc:
                    out["frame"] = {
                        "seat_id": seat_key,
                        "blocked": True,
                        "error": f"privacy_redaction_failed:{exc}",
                    }
                    return out
                win = rt.client.hypr.active_window() if rt.client.hypr.available else None
                obs = rt.observations.record(f, window=win, ax_revision=getattr(rt.ax, "revision", 0))
                out["frame"] = {
                    "seat_id": seat_key,
                    "observation_id": obs.observation_id,
                    "frame_id": f.frame_id,
                    "generation": f.generation,
                    "hash": f.frame_hash,
                    "jpeg_b64": base64.b64encode(outbound_jpeg).decode("ascii"),
                }
            return out

    @app.websocket("/ws")
    async def ws_control(ws: WebSocket) -> None:
        origin = ws.headers.get("origin")
        if not is_allowed_ws_origin(origin):
            state.executor.policy.record_audit_event("ws_origin_denied", {"origin": origin or ""})
            await ws.close(code=4403, reason="disallowed_origin")
            return
        if auth_token:
            hdr = ws.headers.get("authorization", "")
            if not hdr.startswith("Bearer ") or not hmac.compare_digest(hdr[7:], auth_token):
                state.executor.policy.record_audit_event("ws_auth_failed", {"authorization": hdr})
                await ws.close(code=4401, reason="unauthorized")
                return
        await ws.accept()
        session_vfs = TaskVFS()
        mutated_runtimes: dict[str, SeatboxRuntime] = {}
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    def _reject_const(tok: str) -> Any:
                        raise ValueError(f"non_standard_json_constant:{tok}")

                    msg = json.loads(raw, parse_constant=_reject_const)
                except (json.JSONDecodeError, ValueError) as exc:
                    await ws.send_json({"envelope": "seatbox_v1_event", "op": "error", "error": f"invalid_json: {exc}"})
                    continue
                if not isinstance(msg, dict):
                    await ws.send_json({"envelope": "seatbox_v1_event", "op": "error", "error": "invalid_payload_type"})
                    continue
                op = msg.get("op", "action")
                try:
                    rt, seat_key = await state.resolve_runtime(msg.get("seat_id"))
                except KeyError as exc:
                    await ws.send_json({"envelope": "seatbox_v1_event", "op": "error", "error": str(exc).strip("'")})
                    continue
                if op == "snapshot":
                    snap_quality = int(msg.get("quality", 75))
                    f = await rt.client.capture(
                        frame_id=rt.fence.next_frame_id(),
                        generation=rt.fence.generation,
                        scale=float(msg.get("scale", 0.6667)),
                        quality=snap_quality,
                        cursor_x=rt.executor.cursor_x,
                        cursor_y=rt.executor.cursor_y,
                        overlay_cursor=False,
                    )
                    try:
                        outbound_jpeg, _masked_n = mask_outbound_jpeg(
                            f.jpeg_bytes,
                            src_size=(f.src_width, f.src_height),
                            hypr=getattr(rt.client, "hypr", None),
                            ax_nodes=_ax_nodes_for(rt),
                            policy=getattr(rt.executor, "policy", None),
                            quality=snap_quality,
                            fail_closed=True,
                        )
                    except PrivacyRedactionError as exc:
                        await ws.send_json({
                            "envelope": "seatbox_v1_event",
                            "op": "error",
                            "error": f"privacy_redaction_failed:{exc}",
                        })
                        continue
                    win = rt.client.hypr.active_window() if rt.client.hypr.available else None
                    obs = rt.observations.record(f, window=win, ax_revision=getattr(rt.ax, "revision", 0))
                    await ws.send_json({
                        "envelope": "seatbox_v1_event",
                        "op": "frame",
                        "seat_id": seat_key,
                        "observation_id": obs.observation_id,
                        "frame_id": f.frame_id,
                        "gen": f.generation,
                        "input_video_capture_ntp_ms": f.capture_epoch_ms,
                        "hash": f.frame_hash,
                        "cap_ms": f.cap_ms,
                        "enc_ms": f.enc_ms,
                        "jpeg_b64": base64.b64encode(outbound_jpeg).decode("ascii"),
                    })
                elif op == "resume":
                    obs_id = str(msg.get("observation_id") or "")
                    async with rt.owner._async_lock:
                        res = rt.resume_after_takeover(obs_id)
                    await ws.send_json({"envelope": "seatbox_v1_event", "op": "resume.result", "result": res})
                elif op == "action":
                    obs_id_raw = msg.get("observation_id")
                    cmd = msg.get("command") or {}
                    async with rt.owner._async_lock:
                        assert rt.baton is not None
                        b_ok, b_err = rt.baton.check_agent_allowed()
                        if not b_ok:
                            await ws.send_json({
                                "envelope": "seatbox_v1_event",
                                "op": "computer.command.results",
                                "result": {"ok": False, "status": "blocked", "error": b_err, "reason": "human_baton_hold"},
                            })
                            continue
                        if obs_id_raw:
                            obs_ok, obs_err = rt.validate_observation(str(obs_id_raw))
                            if not obs_ok:
                                await ws.send_json({
                                    "envelope": "seatbox_v1_event",
                                    "op": "computer.command.results",
                                    "result": {"ok": False, "status": "blocked", "error": obs_err},
                                })
                                continue
                        if isinstance(cmd, dict):
                            verdict = inspect_action_dict(
                                state.safety_guard,
                                cmd,
                                active_app=_active_app_for(rt),
                                context={"seat_id": seat_key},
                            )
                            if not verdict.safe:
                                err_s = (
                                    "unsafe_url_scheme_or_syntax"
                                    if verdict.reason == "unsafe_url_scheme_or_syntax"
                                    else f"blocked_safety:{verdict.matched_term}"
                                )
                                await ws.send_json({
                                    "envelope": "seatbox_v1_event",
                                    "op": "computer.command.results",
                                    "result": {
                                        "ok": False,
                                        "status": "blocked",
                                        "error": err_s,
                                        "review_prompt": verdict.to_review_prompt(include_token=False),
                                    },
                                })
                                continue
                        mutated_runtimes[seat_key] = rt
                        try:
                            res = await rt.executor.execute(cmd, vfs=session_vfs)
                        except UserInputConflict as exc:
                            res = {"ok": False, "status": "interrupted", "interrupted": True, "error": str(exc)}
                    await ws.send_json({"envelope": "seatbox_v1_event", "op": "computer.command.results", "result": res})
                elif op == "timing":
                    await ws.send_json({"envelope": "seatbox_v1_event", "op": "telemetry.frame", "timing": rt.timing.summary()})
        except WebSocketDisconnect:
            pass
        finally:
            for rt in mutated_runtimes.values():
                async with rt.owner._async_lock:
                    with contextlib.suppress(Exception):
                        await rt.executor.release_all()

    return app
