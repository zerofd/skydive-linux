"""Low-latency stdio MCP server exposing Seatbox-Linux primitives to any MCP-compatible client."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import math
import os
import sys
from typing import Any
from urllib.parse import urlparse

import httpx

from . import __version__
from .adapters.atspi_adapter import AtspiSemanticAdapter
from .adapters.browser_cdp import BrowserCdpAdapter
from .adapters.vision_pointing import VisionPointingAdapter
from .agent import AgentConfig, SeatboxAgent, default_model_name
from .chunk_planner import ChunkPlanner, _parse_steps_list
from .contracts import make_batch_result
from .fast_actor import ActorStep, FastActor
from .input_guard import UserInputConflict
from .overlay import OverlayClient
from .pointing import normalize_pointing_url
from .policy import (
    is_loopback_host,
    resolve_api_key,
    resolve_live_api_key,
    validate_api_endpoint,
    validate_live_ws_endpoint,
)
from .privacy_mask import PrivacyRedactionError, mask_outbound_jpeg
from .procedures import ProcedureRunner, ProcedureStore, procedure_from_dict
from .router import ActionContext, ActionRouter
from .runtime import SeatboxRuntime, build_runtime
from .safety_guard import ActionSafetyGuard, inspect_action_dict, is_safe_open_url
from .seat import SeatConfig
from .session_registry import SessionRegistry
from .timing import monotonic_ms


from ._mcp_schemas import (
    _EMBEDDED_APPROVAL_TOKEN_RE as _EMBEDDED_APPROVAL_TOKEN_RE,
    _HEADLESS_RECOVERY_HINT_SUFFIX as _HEADLESS_RECOVERY_HINT_SUFFIX,
    _TOOL_BY_NAME,
    TOOLS,
    _json_type_matches as _json_type_matches,
    _sanitize_mcp_review_prompt,
    _scrub_mcp_error,
    _scrub_mcp_obj,
    _strip_approval_tokens,
    validate_tool_args,
)


class SeatboxMCPServer:
    def __init__(self) -> None:
        self._rt = build_runtime()
        self.client = self._rt.client
        self.timing = self._rt.timing
        self.fence = self._rt.fence
        self.guard = self._rt.guard
        self.safety_guard = ActionSafetyGuard(review_mode="block")
        self.ax = self._rt.ax
        self.vfs = self._rt.vfs
        self.executor = self._rt.executor
        self.sessions = SessionRegistry(self._rt)
        self.cdp = BrowserCdpAdapter()
        self.pointing = VisionPointingAdapter()
        self._overlays: dict[str, OverlayClient] = {}
        self._started = False
        self._last_hash = ""

    async def _get_overlay(self, seat_key: str, rt: SeatboxRuntime) -> OverlayClient | None:
        ov = self._overlays.get(seat_key)
        if ov is not None and ov.running:
            return ov
        raw_env = getattr(rt.client, "env", None)
        env = dict(raw_env) if raw_env else None
        ov = OverlayClient(env=env)
        if await ov.start():
            self._overlays[seat_key] = ov
            return ov
        return None

    @staticmethod
    def _parse_actor_steps(raw_steps: list[dict[str, Any]], default_region: tuple[int, int, int, int] | None) -> list[ActorStep]:
        return _parse_steps_list(raw_steps, default_region)

    async def _run_live_session(
        self,
        actor: FastActor,
        *,
        goal: str,
        transport: str,
        live_url: str = "",
        model: str = "",
        api_key: str = "",
        max_duration_s: float | None = None,
        region: tuple[int, int, int, int] | None = None,
        seat_key: str = "host",
        allowed_api_hosts: tuple[str, ...] | None = None,
        profile: str = "desktop",
    ) -> dict[str, Any]:
        if transport not in ("live-gemini", "live-openai"):
            return {
                "ok": False,
                "status": "failed",
                "seat_id": seat_key,
                "error": f"invalid_arguments:unsupported transport '{transport}'",
            }
        clean_url = str(live_url or "").strip()
        if clean_url:
            ep_ok, ep_err = validate_live_ws_endpoint(clean_url, allowed_hosts=allowed_api_hosts)
            if not ep_ok:
                status = "blocked" if ep_err.startswith("disallowed_") else "failed"
                err_out = ep_err if status == "blocked" else f"invalid_arguments:{ep_err}"
                return {
                    "ok": False,
                    "status": status,
                    "seat_id": seat_key,
                    "transport": transport,
                    "error": err_out,
                }
        elif allowed_api_hosts is not None:
            default_url = (
                "wss://generativelanguage.googleapis.com/ws/"
                "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
                if transport == "live-gemini"
                else "wss://api.openai.com/v1/realtime"
            )
            ep_ok, ep_err = validate_live_ws_endpoint(default_url, allowed_hosts=allowed_api_hosts)
            if not ep_ok:
                return {
                    "ok": False,
                    "status": "blocked",
                    "seat_id": seat_key,
                    "transport": transport,
                    "error": ep_err,
                }

        duration_s = 240.0
        if max_duration_s is not None:
            try:
                duration_s = float(max_duration_s)
            except (TypeError, ValueError):
                return {
                    "ok": False,
                    "status": "failed",
                    "seat_id": seat_key,
                    "transport": transport,
                    "error": "invalid_arguments:max_duration_s must be a number between 1 and 600",
                }
            if not math.isfinite(duration_s) or duration_s < 1.0 or duration_s > 600.0:
                return {
                    "ok": False,
                    "status": "failed",
                    "seat_id": seat_key,
                    "transport": transport,
                    "error": "invalid_arguments:max_duration_s must be between 1 and 600",
                }

        protocol = "gemini_live" if transport == "live-gemini" else "openai_realtime"
        resolved_key = resolve_live_api_key(transport, clean_url, str(api_key or ""))
        try:
            from .live_session import LiveOmniConfig, LiveOmniSession

            cfg = LiveOmniConfig(
                protocol=protocol,  # type: ignore[arg-type]
                url=clean_url,
                model=str(model or "").strip(),
                api_key=resolved_key,
                max_duration_s=duration_s,
                profile="realtime" if profile == "realtime" else "desktop",
            )
            session = LiveOmniSession(actor, cfg, region=region)
            try:
                res = await session.run(goal)
            finally:
                await session.close()
        except ImportError as exc:
            return {
                "ok": False,
                "status": "unavailable",
                "seat_id": seat_key,
                "transport": transport,
                "error": f"missing_dependency: {_scrub_mcp_error(exc)}",
            }
        return _strip_approval_tokens({
            "ok": res.ok,
            "status": "completed" if res.ok else res.stop_reason,
            "seat_id": seat_key,
            "profile": res.telemetry.get("profile", profile),
            "transport": transport,
            "capabilities": res.telemetry.get("capabilities", ["screen", "audio", "input"]),
            "protocol": res.protocol,
            "model": res.model,
            "done": res.done,
            "summary": _scrub_mcp_error(res.summary) if res.summary else res.summary,
            "elapsed_s": res.elapsed_s,
            "frames_sent": res.frames_sent,
            "audio_chunks_sent": res.audio_chunks_sent,
            "tool_calls": res.tool_calls,
            "barge_ins": res.barge_ins,
            "reconnects": res.reconnects,
            "stop_reason": res.stop_reason,
            "error": _scrub_mcp_error(res.error) if res.error else res.error,
            "memory": res.memory,
            "visual_memory_keys": res.visual_memory_keys,
            "telemetry": res.telemetry,
        })

    def _get_runtime(self, seat_id: str | None) -> tuple[SeatboxRuntime, str]:
        key = (seat_id or "").strip() or "host"
        return self.sessions.get(key), key

    def _get_last_hash(self, seat_key: str) -> str:
        return self._last_hash if seat_key == "host" else self.sessions.get_last_hash(seat_key)

    def _set_last_hash(self, seat_key: str, val: str) -> None:
        if seat_key == "host":
            self._last_hash = val
        self.sessions.set_last_hash(seat_key, val)

    async def _ensure_started(self) -> None:
        if not self._started:
            self._rt.acquire_owner(f"mcp-{os.getpid()}")
            try:
                await self.client.start()
                await self._rt.sync_cursor()
                self._started = True
            except BaseException:
                self._rt.release_owner()
                raise

    def _resolve_crop(self, crop: Any, coord_space: str, *, rt: SeatboxRuntime | None = None) -> tuple[int, int, int, int]:
        client = rt.client if rt is not None else self.client
        if not (isinstance(crop, list) and len(crop) == 4 and all(type(v) in (int, float) and math.isfinite(v) for v in crop)):
            raise ValueError("crop must be [x, y, w, h] of 4 finite numbers")
        x, y, w, h = [float(v) for v in crop]
        if coord_space == "normalized":
            if not (0 <= x < x + w <= 1000 and 0 <= y < y + h <= 1000):
                raise ValueError("normalized crop must satisfy 0 <= x < x+w <= 1000 and 0 <= y < y+h <= 1000")
            rx = int(round(x / 1000.0 * client.width))
            ry = int(round(y / 1000.0 * client.height))
            rw = max(1, int(round(w / 1000.0 * client.width)))
            rh = max(1, int(round(h / 1000.0 * client.height)))
            return rx, ry, rw, rh
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x >= client.width or y >= client.height:
            raise ValueError("screen crop must be inside display bounds with positive width and height")
        return int(round(x)), int(round(y)), int(round(w)), int(round(h))

    async def _capture(
        self,
        scale: float = 0.6667,
        quality: int = 82,
        crop: list[float] | None = None,
        coord_space: str = "normalized",
        *,
        rt: SeatboxRuntime | None = None,
        seat_key: str = "host",
    ):
        target_rt = rt if rt is not None else self._rt
        fid = target_rt.fence.next_frame_id()
        ov = self._overlays.get(seat_key)
        mask_ctx = ov.self_masked() if (ov is not None and ov.running) else contextlib.nullcontext()
        async with mask_ctx:
            if crop is not None:
                rx, ry, rw, rh = self._resolve_crop(crop, coord_space, rt=target_rt)
                frame = await target_rt.client.capture_region(
                    frame_id=fid,
                    generation=target_rt.fence.generation,
                    rx=rx, ry=ry, rw=rw, rh=rh,
                    quality=quality,
                    cursor_x=target_rt.executor.cursor_x,
                    cursor_y=target_rt.executor.cursor_y,
                    overlay_cursor=False,
                )
                self._set_last_hash(seat_key, "")
            else:
                frame = await target_rt.client.capture(
                    frame_id=fid,
                    generation=target_rt.fence.generation,
                    scale=scale,
                    quality=quality,
                    cursor_x=target_rt.executor.cursor_x,
                    cursor_y=target_rt.executor.cursor_y,
                    overlay_cursor=False,
                )
                # Only keep hash when capture matches default batch sampling parameters.
                self._set_last_hash(seat_key, frame.frame_hash if (round(scale, 4), quality) == (0.6667, 82) else "")
        target_rt.timing.record("captureNative", frame.cap_ms)
        target_rt.timing.record("encodeTurboJPEG", frame.enc_ms)
        return frame

    async def _settle_capture(self, prev_hash: str, max_ms: float, *, rt: SeatboxRuntime | None = None, seat_key: str = "host") -> Any:
        if not prev_hash or max_ms <= 0:
            return await self._capture(rt=rt, seat_key=seat_key)
        deadline = monotonic_ms() + max_ms
        while True:
            frame = await self._capture(rt=rt, seat_key=seat_key)
            if frame.frame_hash != prev_hash or monotonic_ms() >= deadline:
                return frame
            await asyncio.sleep(0.002)

    async def _handle_snapshot(self, args: dict[str, Any]) -> dict[str, Any]:
        rt, seat_key = self._get_runtime(args.get("seat_id"))
        crop_arg = args.get("crop")
        coord_space = str(args.get("coord_space", "normalized"))
        quality = int(args.get("quality", 82))
        crop_bbox = self._resolve_crop(crop_arg, coord_space, rt=rt) if crop_arg is not None else None
        frame = await self._capture(
            scale=float(args.get("scale", 0.6667)),
            quality=quality,
            crop=crop_arg,
            coord_space=coord_space,
            rt=rt,
            seat_key=seat_key,
        )
        ax = getattr(rt, "ax", None)
        all_nodes_fn = getattr(ax, "all_nodes", None)
        ax_nodes = all_nodes_fn() if callable(all_nodes_fn) else ()
        try:
            outbound_jpeg, masked_n = mask_outbound_jpeg(
                frame.jpeg_bytes,
                src_size=(frame.src_width, frame.src_height),
                hypr=getattr(rt.client, "hypr", None),
                ax_nodes=ax_nodes,
                policy=getattr(rt.executor, "policy", None),
                crop_bbox=crop_bbox,
                quality=quality,
                fail_closed=True,
            )
        except PrivacyRedactionError as exc:
            return {"content": [{"type": "text", "text": json.dumps({
                "ok": False,
                "status": "blocked",
                "error": f"privacy_redaction_failed:{exc}",
            })}]}
        win = rt.client.hypr.active_window() if rt.client.hypr.available else {}
        pos = rt.client.hypr.cursor_pos() if rt.client.hypr.available else None
        ax_res = rt.ax.snapshot_atspi(disable_diff=bool(args.get("disable_diff", False))) if args.get("include_ax", False) else {}
        obs = rt.observations.record(frame, window=win or None, ax_revision=getattr(rt.ax, "revision", 0))
        meta = {
            "seat_id": seat_key,
            "observation_id": obs.observation_id,
            "frame_id": frame.frame_id,
            "generation": frame.generation,
            "display": [frame.src_width, frame.src_height],
            "output_scale": frame.output_scale,
            "output_transform": frame.output_transform,
            "image": [frame.width, frame.height],
            "cursor": list(pos) if pos is not None else [rt.executor.cursor_x, rt.executor.cursor_y],
            "cap_ms": frame.cap_ms,
            "enc_ms": frame.enc_ms,
            "hash": frame.frame_hash,
            "privacy_masked_rects": masked_n,
            "active_window": {"class": win.get("class"), "title": win.get("title"), "address": win.get("address")} if win else None,
            "ax": ax_res,
        }
        return {
            "content": [
                {"type": "text", "text": json.dumps(meta)},
                {"type": "image", "data": base64.b64encode(outbound_jpeg).decode("ascii"), "mimeType": "image/jpeg"},
            ]
        }

    async def _handle_batch(self, args: dict[str, Any]) -> dict[str, Any]:
        rt, seat_key = self._get_runtime(args.get("seat_id"))
        batch_space = str(args["coord_space"]) if "coord_space" in args else None
        batch_speed = str(args["cursor_speed"]) if "cursor_speed" in args else None
        actions = args.get("actions", [])
        active_app = ""
        hypr = getattr(rt.client, "hypr", None)
        if hypr is not None and bool(getattr(hypr, "available", False)):
            with contextlib.suppress(Exception):
                aw = hypr.active_window() or {}
                active_app = str(aw.get("class") or aw.get("initialClass") or "").strip()
        if isinstance(actions, list):
            for idx_a, act in enumerate(actions):
                if not isinstance(act, dict):
                    continue
                atype_a = str(act.get("type") or "").strip().lower()
                if atype_a in ("navigate", "open_url"):
                    raw_url = act.get("url")
                    if raw_url is None:
                        raw_url = act.get("target") or act.get("href")
                    if raw_url is not None and str(raw_url).strip() and not is_safe_open_url(str(raw_url)):
                        payload = make_batch_result(
                            ok=False,
                            status="blocked",
                            results=[],
                            total_actions=len(actions),
                            failed_step=idx_a,
                            completed_prefix=0,
                            error="unsafe_url_scheme_or_syntax",
                        )
                        return {"content": [{"type": "text", "text": json.dumps(payload)}]}
                verdict = inspect_action_dict(
                    self.safety_guard,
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
                    payload = make_batch_result(
                        ok=False,
                        status="blocked",
                        results=[],
                        total_actions=len(actions),
                        failed_step=idx_a,
                        completed_prefix=0,
                        error=err_s,
                    )
                    payload["review_prompt"] = verdict.to_review_prompt(include_token=False)
                    return {"content": [{"type": "text", "text": json.dumps(payload)}]}
        assert rt.baton is not None
        b_ok, b_err = rt.baton.check_agent_allowed()
        if not b_ok:
            payload = make_batch_result(
                ok=False,
                status="blocked",
                results=[],
                total_actions=len(actions) if isinstance(actions, list) else 0,
                failed_step=0,
                completed_prefix=0,
                error=b_err,
                reason="human_baton_hold",
            )
            return {"content": [{"type": "text", "text": json.dumps(payload)}]}
        obs_id = args.get("observation_id")
        if obs_id:
            obs_ok, obs_err = rt.validate_observation(str(obs_id))
            if not obs_ok:
                payload = make_batch_result(
                    ok=False,
                    status="blocked",
                    results=[],
                    total_actions=len(actions) if isinstance(actions, list) else 0,
                    failed_step=0,
                    completed_prefix=0,
                    error=obs_err,
                )
                return {"content": [{"type": "text", "text": json.dumps(payload)}]}
        prev_hash = self._get_last_hash(seat_key) if actions else ""
        self._set_last_hash(seat_key, "")
        payload = await rt.executor.execute_batch(
            actions,
            coord_space=batch_space,
            cursor_speed=batch_speed,
        )
        interrupted = bool(payload.get("interrupted"))
        if not args.get("snapshot_after", True):
            return {"content": [{"type": "text", "text": json.dumps(payload)}]}
        quiet_actions = {"wait", "sleep", "clipboard_read", "vfs"}
        quiet_batch = isinstance(actions, list) and all(
            isinstance(act, dict) and str(act.get("type", "")).lower() in quiet_actions for act in actions
        )
        settle_ms = float(args.get("settle_ms", 0 if quiet_batch or interrupted or not payload.get("ok") else 50))
        if seat_key == "host":
            frame = await self._settle_capture(prev_hash, settle_ms)
        else:
            frame = await self._settle_capture(prev_hash, settle_ms, rt=rt, seat_key=seat_key)
        ax = getattr(rt, "ax", None)
        all_nodes_fn = getattr(ax, "all_nodes", None)
        ax_nodes = all_nodes_fn() if callable(all_nodes_fn) else ()
        try:
            outbound_jpeg, masked_n = mask_outbound_jpeg(
                frame.jpeg_bytes,
                src_size=(frame.src_width, frame.src_height),
                hypr=getattr(rt.client, "hypr", None),
                ax_nodes=ax_nodes,
                policy=getattr(rt.executor, "policy", None),
                quality=82,
                fail_closed=True,
            )
        except PrivacyRedactionError as exc:
            payload["frame"] = {
                "seat_id": seat_key,
                "blocked": True,
                "error": f"privacy_redaction_failed:{exc}",
            }
            return {"content": [{"type": "text", "text": json.dumps(payload)}]}
        win = rt.client.hypr.active_window() if rt.client.hypr.available else None
        obs = rt.observations.record(frame, window=win, ax_revision=getattr(rt.ax, "revision", 0))
        payload["frame"] = {
            "seat_id": seat_key,
            "observation_id": obs.observation_id,
            "frame_id": frame.frame_id,
            "generation": frame.generation,
            "cap_ms": frame.cap_ms,
            "enc_ms": frame.enc_ms,
            "hash": frame.frame_hash,
            "privacy_masked_rects": masked_n,
            "changed": (bool(prev_hash) and frame.frame_hash != prev_hash),
        }
        if args.get("include_ax", False):
            payload["ax"] = rt.ax.snapshot_atspi(disable_diff=False)
        return {
            "content": [
                {"type": "text", "text": json.dumps(payload)},
                {"type": "image", "data": base64.b64encode(outbound_jpeg).decode("ascii"), "mimeType": "image/jpeg"},
            ]
        }

    async def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        canonical = "seatbox_ax" if name == "seatbox_ax_state" else name
        if canonical not in _TOOL_BY_NAME:
            raise ValueError(f"Unknown tool: {name}")
        args_ok, args_err = validate_tool_args(name, args)
        if not args_ok:
            return {"content": [{"type": "text", "text": json.dumps({
                "ok": False,
                "status": "failed",
                "error": f"invalid_arguments:{args_err}",
            })}]}
        try:
            return await self._dispatch_tool(name, args)
        except KeyError as exc:
            err = str(exc).strip("'")
            if err.startswith("seat_not_found:"):
                return {"content": [{"type": "text", "text": json.dumps({
                    "ok": False,
                    "status": "absent",
                    "error": err,
                })}]}
            raise

    async def _dispatch_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "seatbox_seat_create":
            cfg = SeatConfig(
                width=int(args.get("width", 1920)),
                height=int(args.get("height", 1080)),
                scale=float(args.get("scale", 1.0)),
                transform=str(args.get("transform", "normal")),
                enable_atspi=bool(args.get("enable_atspi", True)),
                seat_id=args.get("seat_id"),
            )
            res = await self.sessions.create_seat(cfg)
            return {"content": [{"type": "text", "text": json.dumps(res)}]}
        if name == "seatbox_seat_list":
            return {"content": [{"type": "text", "text": json.dumps({"ok": True, "seats": self.sessions.list_seats()})}]}
        if name == "seatbox_seat_close":
            res = await self.sessions.close_seat(str(args.get("seat_id") or ""))
            return {"content": [{"type": "text", "text": json.dumps(res)}]}
        if name == "seatbox_procedure_list":
            store = ProcedureStore(args.get("store_path"))
            return {"content": [{"type": "text", "text": json.dumps({"ok": True, "path": str(store.path), "procedures": store.list_summaries()})}]}
        if name == "seatbox_procedure_save":
            store = ProcedureStore(args.get("store_path"))
            raw_proc = args.get("procedure")
            if not isinstance(raw_proc, dict):
                return {"content": [{"type": "text", "text": json.dumps({"ok": False, "status": "failed", "error": "procedure must be a JSON object"})}]}
            try:
                saved_proc = procedure_from_dict(raw_proc)
                store.save(saved_proc)
            except ValueError as exc:
                return {"content": [{"type": "text", "text": json.dumps({"ok": False, "status": "failed", "error": _scrub_mcp_error(exc)})}]}
            return {"content": [{"type": "text", "text": json.dumps({"ok": True, "status": "saved", "name": saved_proc.name, "path": str(store.path)})}]}
        if name == "seatbox_procedure_run":
            store = ProcedureStore(args.get("store_path"))
            proc_name = str(args.get("name") or "")
            proc = store.get(proc_name)
            if proc is None:
                return {"content": [{"type": "text", "text": json.dumps({
                    "ok": False, "status": "absent", "procedure": proc_name, "fallback_to_planner": True, "error": f"procedure_not_found:{proc_name}",
                })}]}
            seat_arg = args.get("seat_id")
            cdp_url = str(args.get("cdp_url") or "").strip()
            if not cdp_url and seat_arg:
                handle = self.sessions.seat_manager.attach(str(seat_arg))
                if handle is not None and handle.cdp_port:
                    cdp_url = f"http://127.0.0.1:{int(handle.cdp_port)}"
            rt_for_proc = self.sessions.get(str(seat_arg).strip()) if (seat_arg and str(seat_arg).strip() != "host") else self._rt
            router = ActionRouter([self.cdp, AtspiSemanticAdapter(ax=rt_for_proc.ax)], mode="semantic_only")
            runner = ProcedureRunner(rt_for_proc.executor, router=router)
            ctx = ActionContext(
                seat_id=(str(seat_arg).strip() if seat_arg else "host"),
                app_filter=args.get("app"),
                cdp_url=cdp_url or None,
                runtime=rt_for_proc,
            )
            params_d = dict(args.get("params") or {})
            for step in proc.steps:
                if step.action_type.strip().lower() == "navigate":
                    param_val = params_d.get(step.param_key) if step.param_key else None
                    nav_url = str(param_val if (param_val is not None and str(param_val).strip()) else (step.extra.get("url") or step.target or ""))
                    if nav_url and not is_safe_open_url(nav_url):
                        return {"content": [{"type": "text", "text": json.dumps({
                            "ok": False, "status": "blocked", "procedure": proc_name, "error": "unsafe_url_scheme_or_syntax",
                        })}]}
            res = await runner.run(
                proc,
                params=params_d,
                current_app_class=str(args.get("current_app_class") or ""),
                current_app_version=str(args.get("current_app_version") or ""),
                ctx=ctx,
            )
            # Persist updated success_count or drift_invalidated atomically
            store.save(proc)
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        if name == "seatbox_dom":
            seat_id_arg = args.get("seat_id")
            cdp_url = str(args.get("cdp_url") or "").strip()
            if not cdp_url and seat_id_arg:
                handle = self.sessions.seat_manager.attach(str(seat_id_arg))
                if handle is not None and handle.cdp_port:
                    cdp_url = f"http://127.0.0.1:{int(handle.cdp_port)}"
            res = await self.cdp.snapshot_dom(
                cdp_url,
                max_elements=int(args.get("max_elements", 120)),
                max_chars=int(args.get("max_chars", 4000)),
                include_hidden=bool(args.get("include_hidden", False)),
            )
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        seat_id = args.get("seat_id")
        if not seat_id or str(seat_id).strip() == "host":
            await self._ensure_started()
        if name == "seatbox_snapshot":
            return await self._handle_snapshot(args)
        if name == "seatbox_batch":
            return await self._handle_batch(args)

        if name == "seatbox_windows":
            clients = [
                {
                    "address": c.get("address"),
                    "class": c.get("class"),
                    "title": c.get("title"),
                    "workspace": (c.get("workspace") or {}).get("name"),
                    "at": c.get("at"),
                    "size": c.get("size"),
                    "pid": c.get("pid"),
                    "focused": c.get("focusHistoryID") == 0,
                }
                for c in (self.client.hypr.clients() if self.client.hypr.available else [])
            ]
            active = self.client.hypr.active_window() if self.client.hypr.available else {}
            pos = self.client.hypr.cursor_pos() if self.client.hypr.available else None
            return {"content": [{"type": "text", "text": json.dumps({
                "display": [self.client.width, self.client.height],
                "cursor": list(pos) if pos else [self.executor.cursor_x, self.executor.cursor_y],
                "active_window": {"address": active.get("address"), "class": active.get("class"), "title": active.get("title")} if active else None,
                "windows": clients,
            })}]}

        if name == "seatbox_focus":
            if args.get("workspace"):
                res = self.client.hypr.switch_workspace(args["workspace"])
                expected_addr = None
            else:
                res = self.client.hypr.focus_window(
                    address=args.get("address"),
                    window_class=args.get("window_class"),
                    title=args.get("title"),
                )
                expected_addr = res.get("address") or (res.get("window") or {}).get("address")
            if res.get("ok"):
                sync_info = await self.executor.sync_after_focus(expected_addr)
                self._last_hash = ""
                res = {**res, **sync_info}
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        if name in ("seatbox_ax", "seatbox_ax_state"):
            rt, seat_key = self._get_runtime(seat_id)
            win = rt.client.hypr.active_window() if rt.client.hypr.available else {}
            ax_res = rt.ax.snapshot_atspi(app_filter=args.get("app"), disable_diff=bool(args.get("disable_diff", False)))
            return {"content": [{"type": "text", "text": json.dumps({"seat_id": seat_key, "active_window": win, "ax": ax_res})}]}

        if name == "seatbox_run_subtask":
            rt, _seat_key = self._get_runtime(seat_id)
            assert rt.baton is not None
            b_ok, b_err = rt.baton.check_agent_allowed()
            if not b_ok:
                return {"content": [{"type": "text", "text": json.dumps({
                    "ok": False, "status": "blocked", "type": "run_subtask", "error": b_err, "reason": "human_baton_hold",
                })}]}
            sub = SeatboxAgent(
                config=AgentConfig(
                    api_base=str(args.get("api_base") or ""),
                    api_key=str(args.get("api_key") or ""),
                    model=str(args.get("model") or default_model_name()),
                    include_ax=bool(args.get("include_ax", False)),
                    max_turns=int(args.get("max_turns", 15)),
                ),
                runtime=rt,
            )
            try:
                res = await sub.run(str(args["goal"]))
            except httpx.HTTPError as exc:
                res = {"ok": False, "status": "unavailable", "error": f"subtask_endpoint_error: {_scrub_mcp_error(exc)}"}
            self._last_hash = ""
            res = _strip_approval_tokens(res)
            res = _scrub_mcp_obj(res)
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        if name == "seatbox_resume":
            rt, _seat_key = self._get_runtime(seat_id)
            res = rt.resume_after_takeover(str(args["observation_id"]))
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        if name == "seatbox_baton_pause":
            rt, _seat_key = self._get_runtime(seat_id)
            assert rt.baton is not None
            res = await rt.baton.request_human(str(args["reason"]), str(args.get("note", "")))
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        if name == "seatbox_baton_resume":
            rt, _seat_key = self._get_runtime(seat_id)
            assert rt.baton is not None
            res = rt.baton.resume_agent(str(args["observation_id"]))
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        if name == "seatbox_set_value":
            rt, _seat_key = self._get_runtime(seat_id)
            assert rt.baton is not None
            b_ok, b_err = rt.baton.check_agent_allowed()
            if not b_ok:
                return {"content": [{"type": "text", "text": json.dumps({
                    "ok": False, "status": "blocked", "type": "set_value", "error": b_err, "reason": "human_baton_hold",
                })}]}
            obs_id = args.get("observation_id")
            if obs_id:
                obs_ok, obs_err = rt.validate_observation(str(obs_id))
                if not obs_ok:
                    return {"content": [{"type": "text", "text": json.dumps({
                        "ok": False, "status": "blocked", "type": "set_value", "error": obs_err,
                    })}]}
            cmd = {"type": "set_value", "value": str(args["value"])}
            for k in ("target", "element_id", "app"):
                if k in args and args[k] is not None:
                    cmd[k] = args[k]
            try:
                res = await rt.executor.execute(cmd)
            except UserInputConflict as exc:
                res = {"ok": False, "status": "interrupted", "interrupted": True, "error": str(exc)}
            return {"content": [{"type": "text", "text": json.dumps(res)}]}

        if name == "seatbox_locate":
            rt, seat_key = self._get_runtime(seat_id)
            obs_id = args.get("observation_id")
            if obs_id:
                obs_ok, obs_err = rt.validate_observation(str(obs_id))
                if not obs_ok:
                    return {"content": [{"type": "text", "text": json.dumps({
                        "ok": False, "status": "blocked", "seat_id": seat_key, "error": obs_err,
                    })}]}
            crop_arg = args.get("crop")
            crop_rect: tuple[int, int, int, int] | None = (
                (int(crop_arg[0]), int(crop_arg[1]), int(crop_arg[2]), int(crop_arg[3]))
                if isinstance(crop_arg, list) and len(crop_arg) == 4
                else None
            )
            raw_loc_win = args.get("window")
            loc_win: dict[str, Any] | None = raw_loc_win if isinstance(raw_loc_win, dict) else (
                rt.client.hypr.active_window() if rt.client.hypr.available else None
            )
            loc = await self.pointing.locate(
                str(args["description"]),
                runtime=rt,
                window=loc_win,
                crop_rect=crop_rect,
                corroborate=bool(args.get("corroborate", False)),
                provider=str(args.get("provider") or "auto"),
            )
            loc["seat_id"] = seat_key
            return {"content": [{"type": "text", "text": json.dumps(loc)}]}

        if name == "seatbox_timing":
            return {"content": [{"type": "text", "text": json.dumps(self.timing.summary())}]}

        if name == "seatbox_run_chunk":
            rt, seat_key = self._get_runtime(seat_id)
            assert rt.baton is not None
            b_ok, b_err = rt.baton.check_agent_allowed()
            if not b_ok:
                return {"content": [{"type": "text", "text": json.dumps({
                    "ok": False, "status": "blocked", "seat_id": seat_key, "error": b_err, "reason": "human_baton_hold",
                })}]}
            default_reg: tuple[int, int, int, int] | None = None
            reg_arg = args.get("region")
            if isinstance(reg_arg, list) and len(reg_arg) == 4:
                default_reg = (int(reg_arg[0]), int(reg_arg[1]), int(reg_arg[2]), int(reg_arg[3]))
            elif args.get("window") and rt.client.hypr.available:
                run_win = rt.client.hypr.find_window(window=str(args["window"]))
                if run_win:
                    at = run_win.get("at") or [0, 0]
                    sz = run_win.get("size") or [0, 0]
                    if int(sz[0]) > 0 and int(sz[1]) > 0:
                        default_reg = (int(at[0]), int(at[1]), int(sz[0]), int(sz[1]))
            use_overlay = bool(args.get("overlay", seat_key == "host"))
            ov = await self._get_overlay(seat_key, rt) if use_overlay else None
            safety = ActionSafetyGuard(
                review_mode=str(args.get("safety_mode") or "block"),
                approval_token=str(args.get("approval_token") or ""),
            )
            actor = FastActor(
                rt.client,
                overlay=ov,
                safety=safety,
                pointing_url=args.get("pointing_url"),
                pointing_model=args.get("pointing_model"),
                use_fast_ocr=bool(args.get("use_fast_ocr", True)),
                takeover_policy=str(args.get("takeover_policy") or "mouse_and_keyboard"),
                verify_effects=bool(args.get("verify_effects", True)),
                include_review_token=False,
            )
            raw_steps = list(args.get("steps") or [])
            transport = str(args.get("transport") or "http").strip()
            if transport in ("live-gemini", "live-openai"):
                goal = str(args.get("instruction") or args.get("goal") or "").strip()
                if not goal:
                    goal = f"Execute desktop action chunk: {json.dumps(raw_steps, ensure_ascii=False)}"
                allowed_hosts = getattr(getattr(rt.executor, "policy", None), "allowed_api_hosts", None)
                payload = await self._run_live_session(
                    actor,
                    goal=goal,
                    transport=transport,
                    live_url=str(args.get("live_url") or ""),
                    model=str(args.get("planner_model") or ""),
                    api_key=str(args.get("planner_api_key") or ""),
                    max_duration_s=args.get("max_duration_s"),
                    region=default_reg,
                    seat_key=seat_key,
                    allowed_api_hosts=allowed_hosts,
                    profile=str(args.get("profile") or "desktop"),
                )
                return {"content": [{"type": "text", "text": json.dumps(payload)}]}
            steps = self._parse_actor_steps(raw_steps, default_reg)
            run_res = await actor.run_chunk(steps)
            payload = _strip_approval_tokens({
                "ok": run_res.ok,
                "status": run_res.status,
                "seat_id": seat_key,
                "total_ms": run_res.total_ms,
                "clicks_executed": run_res.clicks_executed,
                "fast_ocr_hits": run_res.fast_ocr_hits,
                "vlm_calls": run_res.vlm_calls,
                "kv_cache_hits": run_res.kv_cache_hits,
                "steering_message": run_res.steering_message,
                "review_prompt": _sanitize_mcp_review_prompt(run_res.review_prompt),
                "takeover": run_res.takeover,
                "privacy_masked_rects": run_res.privacy_masked_rects,
                "effect_warnings": run_res.effect_warnings,
                "steps": [
                    {
                        "index": s.index,
                        "kind": s.kind,
                        "status": s.status,
                        "elapsed_ms": s.elapsed_ms,
                        "detail": s.detail,
                    }
                    for s in run_res.steps
                ],
            })
            return {"content": [{"type": "text", "text": json.dumps(payload)}]}

        if name == "seatbox_annotate":
            rt, seat_key = self._get_runtime(seat_id)
            ov = await self._get_overlay(seat_key, rt)
            if ov is None:
                return {"content": [{"type": "text", "text": json.dumps({
                    "ok": False, "status": "unavailable", "seat_id": seat_key, "error": "overlay_unavailable",
                })}]}
            act = str(args["action"])
            rect = args.get("rect")
            pt = args.get("point")
            text = str(args.get("text") or "")
            if act == "card":
                if not (isinstance(rect, list) and len(rect) == 4):
                    return {"content": [{"type": "text", "text": json.dumps({
                        "ok": False, "status": "failed", "error": "card requires rect=[x,y,w,h]",
                    })}]}
                await ov.card(float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]), text)
            elif act == "box":
                if not (isinstance(rect, list) and len(rect) == 4):
                    return {"content": [{"type": "text", "text": json.dumps({
                        "ok": False, "status": "failed", "error": "box requires rect=[x1,y1,x2,y2]",
                    })}]}
                await ov.box(
                    float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]),
                    color=str(args.get("color") or "cyan"), label=text,
                )
            elif act == "status":
                await ov.status(str(args.get("state") or "working"), text)
            elif act == "cursor":
                if not (isinstance(pt, list) and len(pt) == 2):
                    return {"content": [{"type": "text", "text": json.dumps({
                        "ok": False, "status": "failed", "error": "cursor requires point=[x,y]",
                    })}]}
                await ov.cursor(float(pt[0]), float(pt[1]))
            elif act == "clear":
                await ov.clear()
            elif act == "clear_boxes":
                await ov.clear_boxes()
            elif act == "clear_cards":
                await ov.clear_cards()
            elif act == "hide":
                await ov.hide()
            elif act == "show":
                await ov.show()
            return {"content": [{"type": "text", "text": json.dumps({
                "ok": True, "status": "ready", "seat_id": seat_key, "action": act,
            })}]}

        if name == "seatbox_do":
            rt, seat_key = self._get_runtime(seat_id)
            mode = str(args.get("mode") or "live")
            if mode == "live":
                assert rt.baton is not None
                b_ok, b_err = rt.baton.check_agent_allowed()
                if not b_ok:
                    return {"content": [{"type": "text", "text": json.dumps({
                        "ok": False, "status": "blocked", "seat_id": seat_key, "error": b_err, "reason": "human_baton_hold",
                    })}]}
            default_reg = None
            reg_arg = args.get("region")
            if isinstance(reg_arg, list) and len(reg_arg) == 4:
                default_reg = (int(reg_arg[0]), int(reg_arg[1]), int(reg_arg[2]), int(reg_arg[3]))
            elif args.get("window") and rt.client.hypr.available:
                do_win = rt.client.hypr.find_window(window=str(args["window"]))
                if do_win:
                    at = do_win.get("at") or [0, 0]
                    sz = do_win.get("size") or [0, 0]
                    if int(sz[0]) > 0 and int(sz[1]) > 0:
                        default_reg = (int(at[0]), int(at[1]), int(sz[0]), int(sz[1]))
            use_overlay = bool(args.get("overlay", seat_key == "host"))
            ov = await self._get_overlay(seat_key, rt) if use_overlay else None
            transport = str(args.get("transport") or "http").strip()
            if transport in ("live-gemini", "live-openai"):
                if mode != "live":
                    return {"content": [{"type": "text", "text": json.dumps({
                        "ok": False,
                        "status": "failed",
                        "seat_id": seat_key,
                        "transport": transport,
                        "mode": mode,
                        "error": "invalid_arguments:live transport requires mode='live'",
                    })}]}
                live_actor = FastActor(
                    rt.client,
                    overlay=ov,
                    safety=ActionSafetyGuard(
                        review_mode=str(args.get("safety_mode") or "block"),
                        approval_token=str(args.get("approval_token") or ""),
                    ),
                    pointing_url=args.get("pointing_url"),
                    pointing_model=args.get("pointing_model"),
                    takeover_policy=str(args.get("takeover_policy") or "mouse_and_keyboard"),
                    verify_effects=bool(args.get("verify_effects", True)),
                    include_review_token=False,
                )
                ws_url = str(args.get("live_url") or "").strip()
                planner_url_arg = str(args.get("planner_url") or "").strip()
                if not ws_url and planner_url_arg.startswith(("ws://", "wss://")):
                    ws_url = planner_url_arg
                allowed_hosts = getattr(getattr(rt.executor, "policy", None), "allowed_api_hosts", None)
                live_payload = await self._run_live_session(
                    live_actor,
                    goal=str(args["instruction"]),
                    transport=transport,
                    live_url=ws_url,
                    model=str(args.get("planner_model") or ""),
                    api_key=str(args.get("planner_api_key") or ""),
                    max_duration_s=args.get("max_duration_s"),
                    region=default_reg,
                    seat_key=seat_key,
                    allowed_api_hosts=allowed_hosts,
                    profile=str(args.get("profile") or "desktop"),
                )
                return {"content": [{"type": "text", "text": json.dumps(live_payload)}]}
            allowed_hosts = getattr(getattr(rt.executor, "policy", None), "allowed_api_hosts", None)
            planner_url_arg = str(args.get("planner_url") or "").strip()
            eff_planner_url = (
                planner_url_arg
                or os.environ.get("SEATBOX_API_BASE")
                or os.environ.get("OPENAI_API_BASE")
                or ""
            ).strip()
            if eff_planner_url:
                norm_ep = normalize_pointing_url(eff_planner_url)
                ep_ok, ep_err = validate_api_endpoint(norm_ep, allowed_hosts)
                if not ep_ok:
                    return {"content": [{"type": "text", "text": json.dumps({
                        "ok": False,
                        "status": "blocked",
                        "seat_id": seat_key,
                        "error": _scrub_mcp_error(ep_err),
                    })}]}
                explicit_key = str(args.get("planner_api_key") or "").strip()
                resolved_key = explicit_key or resolve_api_key(norm_ep)
                has_real_key = bool(explicit_key) or (bool(resolved_key) and resolved_key != "local")
                parsed_ep = urlparse(norm_ep)
                ep_host = (parsed_ep.hostname or "").lower()
                if has_real_key and parsed_ep.scheme.lower() == "http" and not is_loopback_host(ep_host):
                    return {"content": [{"type": "text", "text": json.dumps({
                        "ok": False,
                        "status": "blocked",
                        "seat_id": seat_key,
                        "error": f"insecure_api_endpoint_with_key:{ep_host}",
                    })}]}
            planner = ChunkPlanner(
                rt.client,
                overlay=ov,
                safety=ActionSafetyGuard(
                    review_mode=str(args.get("safety_mode") or "block"),
                    approval_token=str(args.get("approval_token") or ""),
                ),
                planner_url=args.get("planner_url"),
                planner_api_key=args.get("planner_api_key"),
                allowed_api_hosts=allowed_hosts,
                planner_model=args.get("planner_model"),
                planner_cli=args.get("planner_cli"),
                pointing_url=args.get("pointing_url"),
                pointing_model=args.get("pointing_model"),
                takeover_policy=str(args.get("takeover_policy") or "mouse_and_keyboard"),
                verify_effects=bool(args.get("verify_effects", True)),
                profile="realtime" if str(args.get("profile") or "desktop") == "realtime" else "desktop",
                realtime=(str(args.get("profile") or "desktop") == "realtime"),
            )
            do_res = await planner.execute(
                str(args["instruction"]),
                mode=mode,
                region=default_reg,
                max_rounds=int(args.get("max_rounds", 4)),
            )
            return {"content": [{"type": "text", "text": json.dumps(_strip_approval_tokens({
                "ok": do_res.ok,
                "status": do_res.status,
                "profile": do_res.profile,
                "transport": do_res.transport,
                "capabilities": do_res.capabilities,
                "mode": do_res.mode,
                "route": do_res.route,
                "reply": do_res.reply,
                "seat_id": seat_key,
                "total_ms": do_res.total_ms,
                "planner_calls": do_res.planner_calls,
                "clicks_executed": do_res.clicks_executed,
                "fast_ocr_hits": do_res.fast_ocr_hits,
                "vlm_calls": do_res.vlm_calls,
                "kv_cache_hits": do_res.kv_cache_hits,
                "planned_steps": do_res.planned_steps,
                "review_prompt": _sanitize_mcp_review_prompt(do_res.review_prompt),
                "takeover": do_res.takeover,
                "effect_warnings": do_res.effect_warnings,
                "guide_boxes": do_res.guide_boxes,
                "error": _scrub_mcp_error(do_res.error) if do_res.error else do_res.error,
            }))}]}

        raise ValueError(f"Unknown tool: {name}")

    async def serve_stdio(self) -> None:
        loop = asyncio.get_running_loop()
        reader = asyncio.StreamReader(limit=16 * 1024 * 1024)
        protocol = asyncio.StreamReaderProtocol(reader)
        await loop.connect_read_pipe(lambda: protocol, sys.stdin)

        def send(obj: dict[str, Any]) -> None:
            sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
            sys.stdout.flush()

        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                try:
                    req = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {_scrub_mcp_error(exc)}"}})
                    continue
                req_id = req.get("id")
                method = req.get("method", "")
                params = req.get("params") or {}
                if method == "initialize":
                    send({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "seatbox", "version": __version__},
                        },
                    })
                elif method == "notifications/initialized":
                    continue
                elif method == "tools/list":
                    send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
                elif method == "tools/call":
                    try:
                        res = await self._call_tool(params.get("name", ""), params.get("arguments") or {})
                        send({"jsonrpc": "2.0", "id": req_id, "result": res})
                    except Exception as e:
                        send({"jsonrpc": "2.0", "id": req_id, "result": {"isError": True, "content": [{"type": "text", "text": _scrub_mcp_error(e)}]}})
                elif req_id is not None:
                    send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}})
        finally:
            for ov in list(self._overlays.values()):
                await ov.close()
            self._overlays.clear()
            await self.cdp.close()
            await self.sessions.close_all_isolated()
            if self._started:
                try:
                    await self.client.close()
                finally:
                    self._rt.release_owner()
