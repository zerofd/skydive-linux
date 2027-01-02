"""CLI entrypoint for seatbox (`bench`, `cap`, `ax`, `run`, `mcp`)."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from typing import Any

DEFAULT_GROUNDER_HOST = "127.0.0.1"
DEFAULT_GROUNDER_PORT = 11480

# Lazy module-level slots (keep cold CLI import fast while remaining monkeypatch-compatible)
SeatboxAgent: Any = None
WindowController: Any = None


async def cmd_bench(frames: int = 20, scale: float = 0.6667, quality: int = 75) -> None:
    from .native_client import NativeWaylandClient
    from .streaming_parser import StreamingCommandParser
    from .timing import FrameSubmissionFence

    client = NativeWaylandClient()
    info = await client.start()
    fence = FrameSubmissionFence()
    try:
        cap_totals = []
        cap_native = []
        enc_native = []
        sizes = []
        for i in range(frames):
            t0 = time.perf_counter()
            f = await client.capture(fence.next_frame_id(), fence.generation, scale=scale, quality=quality, cursor_x=640, cursor_y=360)
            dt = (time.perf_counter() - t0) * 1000.0
            if i > 0:  # skip cold first SHM allocation
                cap_totals.append(dt)
                cap_native.append(f.cap_ms)
                enc_native.append(f.enc_ms)
                sizes.append(len(f.jpeg_bytes))

        # Benchmark Hyprland IPC
        ipc_ms = []
        if client.hypr.available:
            for _ in range(20):
                t0 = time.perf_counter()
                client.hypr.cursor_pos()
                ipc_ms.append((time.perf_counter() - t0) * 1000.0)

        # Benchmark streaming parser throughput
        parser = StreamingCommandParser()
        sample_stream = '{"type":"move","x":412,"y":310}\n{"type":"click"}\n{"type":"text","text":"seatbox speed test 123"}\n{"type":"press","key":"enter"}\n'
        t0 = time.perf_counter()
        updates = 0
        for _ in range(100):
            parser.reset()
            for i in range(0, len(sample_stream), 3):
                updates += len(parser.feed(sample_stream[i : i + 3]))
        parse_ms = (time.perf_counter() - t0) * 1000.0 / 100.0

        avg_tot = sum(cap_totals) / len(cap_totals)
        report = {
            "wayland": info,
            "capture_steady_state": {
                "frames": len(cap_totals),
                "scale": scale,
                "quality": quality,
                "avg_total_ms": round(avg_tot, 2),
                "min_total_ms": round(min(cap_totals), 2),
                "avg_screencopy_ms": round(sum(cap_native) / len(cap_native), 2),
                "avg_turbojpeg_ms": round(sum(enc_native) / len(enc_native), 2),
                "fps": round(1000.0 / avg_tot, 1),
                "avg_jpeg_kb": round(sum(sizes) / len(sizes) / 1024.0, 1),
            },
            "hypr_ipc_avg_ms": round(sum(ipc_ms) / len(ipc_ms), 3) if ipc_ms else None,
            "stream_parser_4cmd_ms": round(parse_ms, 3),
        }
        print(json.dumps(report, indent=2))
    finally:
        await client.close()


async def cmd_cap(out_path: str, scale: float, quality: int) -> None:
    from .native_client import NativeWaylandClient
    from .timing import FrameSubmissionFence

    client = NativeWaylandClient()
    await client.start()
    fence = FrameSubmissionFence()
    try:
        pos = client.hypr.cursor_pos() if client.hypr.available else (-1, -1)
        cx, cy = pos if pos else (-1, -1)
        f = await client.capture(fence.next_frame_id(), fence.generation, scale=scale, quality=quality, cursor_x=cx, cursor_y=cy)
        with open(out_path, "wb") as fp:
            fp.write(f.jpeg_bytes)
        print(json.dumps({
            "saved": out_path,
            "w": f.width,
            "h": f.height,
            "cap_ms": f.cap_ms,
            "enc_ms": f.enc_ms,
            "bytes": len(f.jpeg_bytes),
            "hash": f.frame_hash,
        }))
    finally:
        await client.close()


def cmd_ax(app: str | None) -> None:
    from .ax_tree import AXTreeDiffer

    ax = AXTreeDiffer()
    res = ax.snapshot_atspi(app_filter=app, disable_diff=True)
    print(res.get("text", ""))
    print(f"--- count={res.get('count', 0)} mode={res.get('mode')} ---", file=sys.stderr)


def _parse_json_arg(raw: str, arg_name: str, *, expected: str = "valid JSON") -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        print(
            f"Error: invalid JSON for {arg_name} (line {exc.lineno}, column {exc.colno}): "
            f"{exc.msg}. Expected {expected}.",
            file=sys.stderr,
        )
        raise SystemExit(2) from None


async def cmd_doctor(as_json: bool = False) -> None:
    from .doctor import run_doctor

    rep = await run_doctor()
    if as_json:
        print(json.dumps(rep, indent=2))
    else:
        wl = rep["wayland"]
        print(f"mode: {rep['mode']}")
        print(f"binary: {'ok' if rep['binary']['exists'] else 'missing'} ({rep['binary']['path']})")
        print(
            f"wayland: {'ok' if wl.get('ok') else 'fail'} "
            f"({wl.get('w', 0)}x{wl.get('h', 0)}, "
            f"screencopy={wl.get('has_screencopy', False)}, "
            f"pointer={wl.get('has_pointer', False)}, "
            f"keyboard={wl.get('has_keyboard', False)})"
        )
        print(f"hyprland_ipc: {'ok' if rep['hyprland_ipc']['available'] else 'unavailable'}")
        print(f"clipboard: wl-copy={rep['clipboard']['wl_copy']} wl-paste={rep['clipboard']['wl_paste']}")
        opt = rep["optional"]
        print(f"optional: atspi={opt['atspi']} tracking_cv2={opt['tracking_cv2']} pillow={opt['pillow']}")

        iso = rep.get("isolated_seat") or {}
        if iso.get("available"):
            print(f"isolated_seat: ok (gpu_render={iso.get('gpu_render_available', False)})")
        else:
            print("isolated_seat: unavailable — fix: install sway and dbus-daemon or dbus-run-session")

        pt = rep.get("pointing") or {}
        pt_ep = pt.get("endpoint", "")
        pt_ocr = bool(pt.get("ocr_fallback"))
        if pt.get("reachable"):
            print(f"pointing: ok (endpoint={pt_ep}, ocr_fallback={pt_ocr})")
        elif pt_ocr:
            print(f"pointing: degraded (ocr_fallback=True, endpoint={pt_ep}) — fix: run `seatbox grounder start` for VLM pointing")
        else:
            print(f"pointing: unavailable (endpoint={pt_ep}, ocr_fallback=False) — fix: run `seatbox grounder start` or install tesseract")

        au = rep.get("audio") or {}
        au_whisper = bool(au.get("whisper_reachable"))
        au_fw = bool(au.get("faster_whisper_installed"))
        au_mic = str(au.get("mic_capture_tool") or "")
        if au.get("ptt_ready"):
            print(f"audio: ok (whisper={au_whisper}, faster_whisper={au_fw}, mic={au_mic or 'ok'})")
        else:
            au_hints: list[str] = []
            if not (au_whisper or au_fw):
                au_hints.append("start Whisper server or install faster-whisper")
            if not au_mic:
                au_hints.append("install pw-record or parec")
            print(
                f"audio: unavailable (whisper={au_whisper}, faster_whisper={au_fw}, mic={au_mic or 'missing'})"
                f" — fix: {' and '.join(au_hints)}"
            )

        md = rep.get("model") or {}
        md_cli = md.get("local_cli_providers") or []
        md_api = bool(md.get("api_key_configured"))
        md_gr = bool(md.get("local_grounder_reachable"))
        cli_str = ",".join(str(x) for x in md_cli) if md_cli else "none"
        if md.get("any_model_ready"):
            print(f"model: ok (api_key={md_api}, cli={cli_str}, grounder={md_gr})")
        else:
            print(
                f"model: unavailable (api_key={md_api}, cli={cli_str}, grounder={md_gr})"
                " — fix: set OPENAI_API_KEY/GEMINI_API_KEY/SEATBOX_API_KEY, install a CLI provider, or start the local grounder"
            )

        degraded = rep.get("degraded") or []
        if degraded:
            print(f"degraded: {', '.join(str(d) for d in degraded)}")
        else:
            print("degraded: none")
    if not rep["ok"]:
        raise SystemExit(1)


def _scrub_cli_error(text: Any, *, extra_secrets: tuple[str, ...] = ()) -> str:
    from .live_protocols import scrub_secrets
    from .privacy_mask import redact_sensitive_text

    return redact_sensitive_text(scrub_secrets(str(text or ""), secrets=extra_secrets), extra_secrets=extra_secrets)


def _warn_if_cli_api_key(args: argparse.Namespace) -> None:
    if str(getattr(args, "api_key", "") or "").strip():
        print(
            "Warning: --api-key exposes secrets in process listings; prefer env vars "
            "(OPENAI_API_KEY / GEMINI_API_KEY / SEATBOX_API_KEY).",
            file=sys.stderr,
        )


async def cmd_run(args: argparse.Namespace) -> None:
    from .agent import AgentConfig
    from .agent import SeatboxAgent as _SeatboxAgent
    from .policy import redact_for_log

    _warn_if_cli_api_key(args)
    agent_cls = SeatboxAgent if SeatboxAgent is not None else _SeatboxAgent
    cfg = AgentConfig(
        api_base=args.api_base or "",
        api_key=args.api_key or "",
        model=args.model,
        scale=args.scale,
        quality=args.quality,
        max_turns=args.max_turns,
        include_ax=args.ax,
        allow_ax_inspect=not args.no_ax,
    )
    agent = agent_cls(config=cfg)
    res = await agent.run(args.goal, on_event=lambda e: print(json.dumps(redact_for_log(e)), file=sys.stderr))
    print(json.dumps(res, indent=2))
    if not res.get("ok"):
        raise SystemExit(1)


async def cmd_win(args: argparse.Namespace) -> None:
    from .window_control import WindowController as _WindowController

    wc_cls = WindowController if WindowController is not None else _WindowController
    wc = wc_cls()
    try:
        if args.win_cmd == "cap":
            crop = [float(v) for v in args.crop.split(",")] if args.crop else None
            res = await wc.capture_window(args.target, quality=args.quality, crop=crop, auto_fit=not args.no_fit)
            if not res.get("ok"):
                print(json.dumps(res, indent=2))
                raise SystemExit(1)
            frame = res.pop("frame")
            with open(args.out, "wb") as fp:
                fp.write(frame.jpeg_bytes)
            res.update({"saved": args.out, "w": frame.width, "h": frame.height, "hash": frame.frame_hash, "bytes": len(frame.jpeg_bytes), "cap_ms": frame.cap_ms, "enc_ms": frame.enc_ms})
            print(json.dumps(res, indent=2))
        elif args.win_cmd == "act":
            actions = _parse_json_arg(args.actions, "actions", expected="a JSON array of action objects")
            res = await wc.act(
                args.target,
                actions,
                coord_space=args.coord_space,
                dry_run=args.dry_run,
                target_guard=not args.no_guard,
                auto_fit=not args.no_fit,
                focus=not args.no_focus,
                restore_focus=args.restore_focus,
            )
            print(json.dumps(res, indent=2))
            if not res.get("ok"):
                raise SystemExit(1)
        elif args.win_cmd == "fit":
            await wc.start()
            win = wc.hypr.find_window(window=args.target)
            if not win:
                print(json.dumps({"ok": False, "error": "window_not_found"}))
                raise SystemExit(1)
            print(json.dumps(wc.hypr.fit_window(win), indent=2))
    finally:
        await wc.close()


async def cmd_proc(args: argparse.Namespace) -> None:
    from .adapters.atspi_adapter import AtspiSemanticAdapter
    from .adapters.browser_cdp import BrowserCdpAdapter
    from .ax_tree import AXTreeDiffer
    from .compiler import CompileError, TraceCompiler
    from .procedures import ProcedureRunner, ProcedureStore
    from .router import ActionContext, ActionRouter

    store = ProcedureStore(args.store or None)
    if args.proc_cmd == "list":
        print(json.dumps({"ok": True, "path": str(store.path), "procedures": store.list_summaries()}, indent=2))
        return
    if args.proc_cmd == "compile":
        pmap = _parse_json_arg(args.param_map, "--param-map", expected="a JSON object") if args.param_map else {}
        prereqs = _parse_json_arg(args.prerequisites, "--prerequisites", expected="a JSON array") if args.prerequisites else []
        try:
            proc = TraceCompiler().compile_and_save(
                args.trace_path,
                store,
                name=args.name,
                app_class=args.app_class,
                app_version=args.app_version,
                param_map=pmap,
                prerequisites=prereqs,
            )
        except (CompileError, ValueError) as exc:
            print(json.dumps({"ok": False, "status": "failed", "error": _scrub_cli_error(exc)}, indent=2))
            raise SystemExit(1) from None
        print(json.dumps({
            "ok": True,
            "status": "compiled",
            "name": proc.name,
            "steps": len(proc.steps),
            "param_keys": [s.param_key for s in proc.steps if s.param_key],
            "path": str(store.path),
        }, indent=2))
        return
    if args.proc_cmd == "run":
        loaded_proc = store.get(args.name)
        if loaded_proc is None:
            print(json.dumps({"ok": False, "status": "absent", "error": f"procedure_not_found:{args.name}"}))
            raise SystemExit(1)
        params = _parse_json_arg(args.params, "--params", expected="a JSON object") if args.params else {}
        from .safety_guard import is_safe_open_url

        for step in loaded_proc.steps:
            if step.action_type.strip().lower() == "navigate":
                param_val = params.get(step.param_key) if step.param_key else None
                nav_url = str(param_val if (param_val is not None and str(param_val).strip()) else (step.extra.get("url") or step.target or ""))
                if nav_url and not is_safe_open_url(nav_url):
                    print(json.dumps({"ok": False, "status": "blocked", "error": "unsafe_url_scheme_or_syntax"}))
                    raise SystemExit(1)
        cdp = BrowserCdpAdapter()
        ax = AXTreeDiffer()
        router = ActionRouter([cdp, AtspiSemanticAdapter(ax=ax)], mode="semantic_only")
        runner = ProcedureRunner(router=router)
        try:
            ctx = ActionContext(app_filter=args.app or None, cdp_url=args.cdp_url or None)
            res = await runner.run(
                loaded_proc,
                params=params,
                current_app_class=args.app_class,
                current_app_version=args.app_version,
                ctx=ctx,
            )
            store.save(loaded_proc)
            print(json.dumps(res, indent=2))
            if not res.get("ok"):
                raise SystemExit(1)
        finally:
            await cdp.close()


def cmd_grounder(args: argparse.Namespace) -> None:
    from .grounder_server import (
        default_pid_file,
        ensure_grounder_running,
        grounder_health,
        resolve_grounder_paths,
        stop_grounder,
    )

    if args.grounder_cmd == "status":
        url = f"http://{args.host}:{args.port}"
        res = grounder_health(url)
        res["paths"] = resolve_grounder_paths()
        pid_file = default_pid_file(args.port)
        res["pid_file"] = str(pid_file)
        print(json.dumps(res, indent=2))
        if not res.get("ok"):
            raise SystemExit(1)
    elif args.grounder_cmd == "start":
        res = ensure_grounder_running(
            host=args.host,
            port=args.port,
            image_max_tokens=args.image_max_tokens,
            ctx_size=args.ctx_size,
            model_tier=getattr(args, "tier", "2b"),
            profile=getattr(args, "profile", ""),
            idle_ttl_s=float(getattr(args, "idle_ttl", 300.0)),
        )
        print(json.dumps(res, indent=2))
        if not res.get("ok"):
            raise SystemExit(1)
    elif args.grounder_cmd == "stop":
        res = stop_grounder(port=args.port)
        print(json.dumps(res, indent=2))
        if not res.get("ok"):
            raise SystemExit(1)


async def cmd_chunk(args: argparse.Namespace) -> None:
    from .fast_actor import FastActor
    from .mcp_server import SeatboxMCPServer
    from .native_client import NativeWaylandClient
    from .overlay import OverlayClient
    from .safety_guard import ActionSafetyGuard

    raw_steps = _parse_json_arg(args.steps, "steps", expected="a JSON array of ActorStep objects")
    if not isinstance(raw_steps, list):
        raise SystemExit("steps must be a JSON array of ActorStep objects")
    client = NativeWaylandClient()
    overlay = OverlayClient() if not args.no_overlay else None
    await client.start()
    if overlay is not None:
        if not await overlay.start():
            overlay = None
    try:
        default_reg: tuple[int, int, int, int] | None = None
        if args.region:
            vals = [int(v.strip()) for v in args.region.split(",")]
            if len(vals) != 4:
                raise SystemExit("--region must be x,y,w,h")
            default_reg = (vals[0], vals[1], vals[2], vals[3])
        elif args.window and client.hypr.available:
            win = client.hypr.find_window(window=args.window)
            if win:
                at = win.get("at") or [0, 0]
                sz = win.get("size") or [0, 0]
                if int(sz[0]) > 0 and int(sz[1]) > 0:
                    default_reg = (int(at[0]), int(at[1]), int(sz[0]), int(sz[1]))
        steps = SeatboxMCPServer._parse_actor_steps(raw_steps, default_reg)
        actor = FastActor(
            client,
            overlay=overlay,
            safety=ActionSafetyGuard(review_mode=args.safety_mode),
            pointing_url=args.pointing_url or None,
            pointing_model=args.pointing_model or None,
            use_fast_ocr=not args.no_ocr,
        )
        res = await actor.run_chunk(steps)
        payload = {
            "ok": res.ok,
            "status": res.status,
            "total_ms": res.total_ms,
            "clicks_executed": res.clicks_executed,
            "fast_ocr_hits": res.fast_ocr_hits,
            "vlm_calls": res.vlm_calls,
            "kv_cache_hits": res.kv_cache_hits,
            "steering_message": res.steering_message,
            "steps": [
                {"index": s.index, "kind": s.kind, "status": s.status, "elapsed_ms": s.elapsed_ms, "detail": s.detail}
                for s in res.steps
            ],
        }
        print(json.dumps(payload, indent=2))
        if not res.ok:
            raise SystemExit(1)
    finally:
        if overlay is not None:
            await overlay.close()
        await client.close()


def cmd_abort() -> None:
    from .fast_actor import default_abort_file

    p = default_abort_file()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"{time.time():.6f}\n", encoding="utf-8")
    print(json.dumps({"ok": True, "abort_file": str(p)}))


async def cmd_bench_compare(args: argparse.Namespace) -> None:
    from .chunk_planner import CHUNK_SYSTEM_PROMPT, REACTION_PROMPT
    from .grounder_server import grounder_health, resolve_grounder_paths
    from .prompt_registry import CORE_DESKTOP_KERNEL, estimate_tokens
    from .warm_providers import WarmProviderPool, WarmTurnRequest, probe_warm_providers

    provs = [p.strip() for p in str(args.providers or "").split(",") if p.strip()]
    legacy_tokens = estimate_tokens(CHUNK_SYSTEM_PROMPT + REACTION_PROMPT)
    core_tokens = estimate_tokens(CORE_DESKTOP_KERNEL)
    report: dict[str, Any] = {
        "prompt_tokens": {
            "legacy_monolith": legacy_tokens,
            "core_desktop_kernel": core_tokens,
            "reduction_pct": round((1.0 - (core_tokens / max(1, legacy_tokens))) * 100.0, 1),
        },
        "grounder": {
            "health": grounder_health(),
            "paths_2b": resolve_grounder_paths(model_tier="2b"),
            "paths_4b": resolve_grounder_paths(model_tier="4b"),
        },
        "warm_providers": probe_warm_providers(),
        "live_runs": {},
    }

    if args.live:
        pool = WarmProviderPool(isolated=True)
        try:
            for name in provs:
                info = report["warm_providers"].get(name) or {}
                if not info.get("available"):
                    report["live_runs"][name] = {"ok": False, "error": "not_installed"}
                    continue
                try:
                    r1 = await pool.send_turn(
                        name,
                        WarmTurnRequest(
                            prompt='Return ONLY JSON: {"steps":[],"done":true,"reply":"ok"}',
                            system_prompt=CORE_DESKTOP_KERNEL,
                            effort="low",
                            new_session=True,
                            timeout_s=30.0,
                        ),
                    )
                    r2 = await pool.send_turn(
                        name,
                        WarmTurnRequest(
                            prompt='Return ONLY JSON: {"steps":[],"done":true,"reply":"ok2"}',
                            system_prompt=CORE_DESKTOP_KERNEL,
                            effort="low",
                            new_session=False,
                            timeout_s=30.0,
                        ),
                    )
                    report["live_runs"][name] = {
                        "ok": True,
                        "turn1_ms": r1.latency_ms,
                        "turn1_first_token_ms": r1.first_token_ms,
                        "turn2_warm_ms": r2.latency_ms,
                        "turn2_first_token_ms": r2.first_token_ms,
                        "turn2_warm_hit": r2.warm_session_hit,
                    }
                except Exception as exc:
                    report["live_runs"][name] = {"ok": False, "error": _scrub_cli_error(f"{type(exc).__name__}:{exc}")}
        finally:
            await pool.close_all()

    print(json.dumps(report, indent=2))


async def cmd_do(args: argparse.Namespace) -> None:
    import math

    from .chunk_planner import ChunkPlanner
    from .native_client import NativeWaylandClient
    from .overlay import OverlayClient
    from .policy import resolve_live_api_key, validate_live_ws_endpoint
    from .safety_guard import ActionSafetyGuard

    _warn_if_cli_api_key(args)
    transport = str(getattr(args, "transport", "http") or "http")
    live_url = ""
    max_duration_s = 240.0
    if transport in ("live-gemini", "live-openai"):
        if args.mode != "live":
            print(json.dumps({
                "ok": False,
                "status": "failed",
                "transport": transport,
                "mode": args.mode,
                "error": "live transport requires --mode live",
            }, indent=2))
            raise SystemExit(1)
        live_url = str(getattr(args, "live_url", "") or "").strip()
        if not live_url and (args.api_base or "").strip().startswith(("ws://", "wss://")):
            live_url = args.api_base.strip()
        if live_url:
            ep_ok, ep_err = validate_live_ws_endpoint(live_url)
            if not ep_ok:
                print(json.dumps({
                    "ok": False,
                    "status": "failed",
                    "transport": transport,
                    "error": ep_err,
                }, indent=2))
                raise SystemExit(1)
        raw_max_dur = getattr(args, "max_duration", 240.0)
        try:
            max_duration_s = float(raw_max_dur)
        except (TypeError, ValueError):
            print(json.dumps({
                "ok": False,
                "status": "failed",
                "transport": transport,
                "error": "invalid_max_duration: must be a number between 1 and 600",
            }, indent=2))
            raise SystemExit(1) from None
        if not math.isfinite(max_duration_s) or max_duration_s < 1.0 or max_duration_s > 600.0:
            print(json.dumps({
                "ok": False,
                "status": "failed",
                "transport": transport,
                "error": "invalid_max_duration: must be between 1 and 600 seconds",
            }, indent=2))
            raise SystemExit(1)

    client = NativeWaylandClient()
    overlay = OverlayClient() if not args.no_overlay else None
    await client.start()
    if overlay is not None and not await overlay.start():
        overlay = None
    try:
        reg = None
        if args.region:
            vals = [int(v.strip()) for v in args.region.split(",")]
            if len(vals) != 4:
                raise SystemExit("--region must be x,y,w,h")
            reg = (vals[0], vals[1], vals[2], vals[3])
        elif args.window and client.hypr.available:
            w = client.hypr.find_window(window=args.window)
            if w:
                at, sz = w.get("at") or [0, 0], w.get("size") or [0, 0]
                if int(sz[0]) > 0 and int(sz[1]) > 0:
                    reg = (int(at[0]), int(at[1]), int(sz[0]), int(sz[1]))
        ephemeral = bool(getattr(args, "ephemeral", False))
        session_store = None
        app_memory = None
        profile_store = None
        active_session_id = ""
        if not ephemeral:
            import os as _os
            from pathlib import Path as _Path

            from .app_memory import AppMemoryStore
            from .provider_profiles import ProfileStore
            from .session_store import SessionStore

            data_root = _Path(_os.environ.get("XDG_DATA_HOME") or (_Path.home() / ".local" / "share")) / "seatbox"
            session_store = SessionStore(data_root / "sessions.sqlite3")
            app_memory = AppMemoryStore(data_root / "app_memory.sqlite3")
            profile_store = ProfileStore()
            req_sid = str(getattr(args, "session", "") or "").strip()
            if req_sid:
                active_session_id = req_sid
            elif not getattr(args, "fresh", False):
                latest = session_store.latest_session()
                if latest is not None:
                    active_session_id = latest.session_id
            if not active_session_id:
                rec = session_store.create_session(title=args.instruction, provider=str(args.planner_cli or transport))
                active_session_id = rec.session_id

        if transport in ("live-gemini", "live-openai"):
            protocol = "gemini_live" if transport == "live-gemini" else "openai_realtime"
            api_key = resolve_live_api_key(transport, live_url, args.api_key or "")
            try:
                from .fast_actor import FastActor
                from .live_session import LiveOmniConfig, LiveOmniSession

                actor = FastActor(
                    client,
                    overlay=overlay,
                    safety=ActionSafetyGuard(
                        review_mode=args.safety_mode,
                        approval_token=args.approval_token,
                    ),
                    pointing_url=args.pointing_url or None,
                    pointing_model=args.pointing_model or None,
                    takeover_policy=args.takeover_policy,
                    verify_effects=not args.no_verify,
                )
                cfg = LiveOmniConfig(
                    protocol=protocol,  # type: ignore[arg-type]
                    url=live_url,
                    model=args.model or "",
                    api_key=api_key,
                    max_duration_s=max_duration_s,
                    profile=getattr(args, "profile", "desktop"),
                )
                session = LiveOmniSession(
                    actor,
                    cfg,
                    region=reg,
                    session_store=session_store,
                    session_id=active_session_id,
                    app_memory=app_memory,
                    ephemeral=ephemeral,
                )
                try:
                    live_res = await session.run(args.instruction)
                finally:
                    await session.close()
            except ImportError as exc:
                print(json.dumps({
                    "ok": False,
                    "status": "unavailable",
                    "transport": transport,
                    "error": f"missing_dependency: {_scrub_cli_error(exc, extra_secrets=(api_key,) if api_key else ())}",
                }, indent=2))
                raise SystemExit(1) from None
            print(json.dumps({
                "ok": live_res.ok,
                "status": "completed" if live_res.ok else live_res.stop_reason,
                "profile": live_res.telemetry.get("profile", getattr(args, "profile", "desktop")),
                "transport": transport,
                "capabilities": live_res.telemetry.get("capabilities", ["screen", "audio", "input"]),
                "protocol": live_res.protocol,
                "model": live_res.model,
                "done": live_res.done,
                "summary": _scrub_cli_error(live_res.summary, extra_secrets=(api_key,) if api_key else ()) if live_res.summary else live_res.summary,
                "elapsed_s": live_res.elapsed_s,
                "frames_sent": live_res.frames_sent,
                "audio_chunks_sent": live_res.audio_chunks_sent,
                "tool_calls": live_res.tool_calls,
                "barge_ins": live_res.barge_ins,
                "reconnects": live_res.reconnects,
                "stop_reason": live_res.stop_reason,
                "error": _scrub_cli_error(live_res.error, extra_secrets=(api_key,) if api_key else ()) if live_res.error else live_res.error,
                "memory": live_res.memory,
                "visual_memory_keys": live_res.visual_memory_keys,
                "telemetry": live_res.telemetry,
            }, indent=2))
            if not live_res.ok:
                raise SystemExit(1)
            return

        planner = ChunkPlanner(
            client,
            overlay=overlay,
            safety=ActionSafetyGuard(
                review_mode=args.safety_mode,
                approval_token=args.approval_token,
            ),
            planner_url=args.api_base or None,
            planner_api_key=args.api_key or None,
            planner_model=args.model or None,
            planner_cli=args.planner_cli,
            pointing_url=args.pointing_url or None,
            pointing_model=args.pointing_model or None,
            takeover_policy=args.takeover_policy,
            verify_effects=not args.no_verify,
            conversation_mode=args.conversation_mode,
            max_in_prefix_images=args.max_prefix_images,
            profile=getattr(args, "profile", "desktop"),
            realtime=(getattr(args, "profile", "desktop") == "realtime"),
            app_memory=app_memory,
            session_store=session_store,
            session_id=active_session_id,
            profile_store=profile_store,
            profile_name=str(getattr(args, "profile_name", "") or ""),
            ephemeral=ephemeral,
        )
        res = await planner.execute(
            args.instruction,
            mode=args.mode,
            region=reg,
            max_rounds=args.max_rounds,
            hover_clear_timeout_s=args.hover_clear,
        )
        print(json.dumps({
            "ok": res.ok,
            "status": res.status,
            "profile": res.profile,
            "transport": res.transport,
            "capabilities": res.capabilities,
            "mode": res.mode,
            "route": res.route,
            "reply": res.reply,
            "total_ms": res.total_ms,
            "planner_calls": res.planner_calls,
            "rounds_executed": res.rounds_executed,
            "conversation_mode": res.conversation_mode,
            "prompt_tokens": res.prompt_tokens,
            "cached_prompt_tokens": res.cached_prompt_tokens,
            "kv_cache_hit_rate": res.kv_cache_hit_rate,
            "reflection_triggers": res.reflection_triggers,
            "clicks_executed": res.clicks_executed,
            "fast_ocr_hits": res.fast_ocr_hits,
            "vlm_calls": res.vlm_calls,
            "kv_cache_hits": res.kv_cache_hits,
            "planned_steps": res.planned_steps,
            "review_prompt": res.review_prompt,
            "takeover": res.takeover,
            "effect_warnings": res.effect_warnings,
            "guide_boxes": res.guide_boxes,
            "guide_arrows": res.guide_arrows,
            "error": _scrub_cli_error(res.error, extra_secrets=(args.api_key,) if args.api_key else ()) if res.error else res.error,
        }, indent=2))
        if not res.ok:
            raise SystemExit(1)
    finally:
        if overlay is not None:
            await overlay.close()
        await client.close()


def build_parser() -> argparse.ArgumentParser:
    from . import __version__

    p = argparse.ArgumentParser(prog="seatbox", description="Wayland/wlroots computer-use engine and MCP server")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bench", help="Benchmark native Wayland capture, TurboJPEG, HyprIPC, and streaming parser")
    b.add_argument("--frames", type=int, default=20)
    b.add_argument("--scale", type=float, default=0.6667)
    b.add_argument("--quality", type=int, default=75)

    c = sub.add_parser("cap", help="Capture one JPEG frame")
    c.add_argument("out", nargs="?", default="/tmp/seatbox_cap.jpg")
    c.add_argument("--scale", type=float, default=0.6667)
    c.add_argument("--quality", type=int, default=75)

    a = sub.add_parser("ax", help="Dump compact AT-SPI2 accessibility tree")
    a.add_argument("--app", default=None)

    r = sub.add_parser("run", help="Run real-time streaming CUA loop for a goal")
    r.add_argument("goal")
    r.add_argument("--model", default="", help="Model ID (defaults to SEATBOX_MODEL or gpt-4o-mini)")
    r.add_argument("--api-base", default="")
    r.add_argument("--api-key", default="")
    r.add_argument("--scale", type=float, default=0.6667)
    r.add_argument("--quality", type=int, default=82)
    r.add_argument("--max-turns", type=int, default=30)
    ax = r.add_mutually_exclusive_group()
    ax.add_argument("--ax", action="store_true", help="Include accessibility data every turn")
    ax.add_argument("--no-ax", action="store_true", help="Disable on-demand accessibility inspection too")

    dr = sub.add_parser("doctor", help="Check Wayland capture/input, Hyprland IPC, clipboard, and optional deps")
    dr.add_argument("--json", action="store_true", help="Emit JSON readiness report")

    sub.add_parser("mcp", help="Run stdio MCP server")

    wn = sub.add_parser("win", help="Window-scoped capture, fit, and guarded actions (Hyprland)")
    wsub = wn.add_subparsers(dest="win_cmd", required=True)
    wc = wsub.add_parser("cap", help="Capture target window via native 7ms CAP_REGION")
    wc.add_argument("target")
    wc.add_argument("out", nargs="?", default="/tmp/seatbox_win.jpg")
    wc.add_argument("--quality", type=int, default=82)
    wc.add_argument("--crop", default="")
    wc.add_argument("--no-fit", action="store_true")
    wa = wsub.add_parser("act", help="Run guarded window-scoped actions")
    wa.add_argument("target")
    wa.add_argument("actions", help="JSON list of action dicts")
    wa.add_argument("--coord-space", choices=["normalized", "window", "screen"], default="normalized")
    wa.add_argument("--dry-run", action="store_true")
    wa.add_argument("--no-guard", action="store_true")
    wa.add_argument("--no-fit", action="store_true")
    wa.add_argument("--no-focus", action="store_true")
    wa.add_argument("--restore-focus", action="store_true")
    wf = wsub.add_parser("fit", help="Move floating target window cleanly inside monitor bounds")
    wf.add_argument("target")

    pr = sub.add_parser("proc", help="List or replay saved 0-VLM parameterized procedures")
    psub = pr.add_subparsers(dest="proc_cmd", required=True)
    pl = psub.add_parser("list", help="List procedures in the ProcedureStore")
    pl.add_argument("--store", default="", help="Optional path to procedures.json")
    prun = psub.add_parser("run", help="Replay a saved procedure at 0 VLM calls")
    prun.add_argument("name")
    prun.add_argument("--app-class", required=True)
    prun.add_argument("--app-version", required=True)
    prun.add_argument("--params", default="{}", help="JSON object of parameter values")
    prun.add_argument("--cdp-url", default="", help="Optional loopback CDP URL for browser procedures")
    prun.add_argument("--app", default="", help="Optional AT-SPI application filter")
    prun.add_argument("--store", default="", help="Optional path to procedures.json")

    pcomp = psub.add_parser("compile", help="Compile a verified JSONL TaskTrace into a secret-free Procedure")
    pcomp.add_argument("trace_path", help="Path to JSONL TaskTrace file")
    pcomp.add_argument("--name", required=True)
    pcomp.add_argument("--app-class", required=True)
    pcomp.add_argument("--app-version", required=True)
    pcomp.add_argument("--param-map", default="{}", help="Optional JSON mapping target/selector/step_N -> param_key")
    pcomp.add_argument("--prerequisites", default="[]", help="Optional JSON list of prerequisite dicts")
    pcomp.add_argument("--store", default="", help="Optional path to procedures.json")

    sv = sub.add_parser("serve", help="Run local HTTP + WebSocket Seatbox daemon (127.0.0.1)")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8799)
    sv.add_argument("--ring", action="store_true", help="Enable background 15 FPS ring buffer")
    sv.add_argument("--allow-remote", action="store_true", help="Explicitly allow binding non-loopback host (requires --auth-token)")
    sv.add_argument("--auth-token", default="", help="Bearer auth token (or set SEATBOX_AUTH_TOKEN)")

    gr = sub.add_parser("grounder", help="Manage local Vulkan llama-server GUI grounder (:11480)")
    gr.add_argument("--host", default=DEFAULT_GROUNDER_HOST)
    gr.add_argument("--port", type=int, default=DEFAULT_GROUNDER_PORT)
    gsub = gr.add_subparsers(dest="grounder_cmd", required=True)
    gsub.add_parser("status", help="Check local grounder health and model paths")
    gstart = gsub.add_parser("start", help="Start local Vulkan llama-server if not running")
    gstart.add_argument("--image-max-tokens", type=int, default=None)
    gstart.add_argument("--ctx-size", type=int, default=4096)
    gstart.add_argument("--tier", choices=["2b", "4b"], default="2b")
    gstart.add_argument("--profile", default="", help="Optional grounder profile (e.g. dive-vision-0.8b, qwen3vl-2b, qwen3vl-4b)")
    gstart.add_argument("--idle-ttl", type=float, default=300.0)
    gsub.add_parser("stop", help="Stop managed local grounder process")

    ch = sub.add_parser("chunk", help="Execute a FastActor micro-plan JSON array locally")
    ch.add_argument("steps", help="JSON array of ActorStep dicts")
    ch.add_argument("--window", default="", help="Optional Hyprland window title/class substring")
    ch.add_argument("--region", default="", help="Optional screen pixel crop x,y,w,h")
    ch.add_argument("--no-overlay", action="store_true", help="Disable native Wayland Glass HUD overlay")
    ch.add_argument("--no-ocr", action="store_true", help="Skip Tier-1 FastOCR and go straight to VLM")
    ch.add_argument("--safety-mode", choices=["block", "countdown_cancel"], default="block")
    ch.add_argument("--pointing-url", default="")
    ch.add_argument("--pointing-model", default="")

    sub.add_parser("abort", help="Signal instant FastActor abort via $XDG_RUNTIME_DIR/seatbox-abort (for Hyprland hotkey)")

    do_p = sub.add_parser("do", help="Run a natural-language desktop command via <1ms instant grammar or split-brain ChunkPlanner")
    do_p.add_argument("instruction", help='Natural-language command (e.g. "scroll down", "click Apply", "drag A to B")')
    do_p.add_argument("--profile", choices=["desktop", "realtime"], default="desktop", help="Execution profile (desktop or realtime)")
    do_p.add_argument("--mode", choices=["live", "dry_run", "guide"], default="live")
    do_p.add_argument("--window", default="")
    do_p.add_argument("--region", default="")
    do_p.add_argument("--no-overlay", action="store_true")
    do_p.add_argument("--safety-mode", choices=["block", "countdown_cancel", "prompt"], default="block")
    do_p.add_argument("--approval-token", default="", help="One-time approval token from a prior Review Pause")
    do_p.add_argument("--session", default="", help="Resume a specific persistent session ID")
    do_p.add_argument("--fresh", action="store_true", help="Start a new persistent session instead of resuming latest")
    do_p.add_argument("--ephemeral", action="store_true", help="Disable persistent session/app-memory reads and writes")
    do_p.add_argument("--profile-name", default="", help="Named provider account profile from ProfileStore")
    do_p.add_argument("--takeover-policy", choices=["mouse_and_keyboard", "keyboard_only", "off"], default="mouse_and_keyboard")
    do_p.add_argument("--no-verify", action="store_true", help="Disable post-action CAP_DIFF effect verification")
    do_p.add_argument("--planner-cli", choices=["auto", "claude", "codex", "opencode", "agy", "off"], default=None)
    do_p.add_argument("--hover-clear", type=float, default=0.0, help="Seconds to wait for guide hover-to-clear")
    do_p.add_argument("--api-base", default="")
    do_p.add_argument("--api-key", default="")
    do_p.add_argument("--model", default="")
    do_p.add_argument(
        "--transport",
        choices=["http", "live-gemini", "live-openai"],
        default="http",
        help="Planner transport: http (ChunkPlanner), live-gemini, or live-openai",
    )
    do_p.add_argument("--live-url", default="", help="Optional WebSocket URL override for live transports")
    do_p.add_argument("--max-duration", type=float, default=240.0, help="Maximum duration in seconds for live transports (1..600)")
    do_p.add_argument("--pointing-url", default="")
    do_p.add_argument("--pointing-model", default="")
    do_p.add_argument("--conversation-mode", choices=["prefix_cache", "single_turn"], default="prefix_cache")
    do_p.add_argument("--max-prefix-images", type=int, default=2)
    do_p.add_argument("--max-rounds", type=int, default=16)

    conn_p = sub.add_parser("connect", help="Register seatbox stdio MCP server in a coding agent host config")
    conn_p.add_argument("host", choices=["claude-code", "codex", "opencode", "cursor", "antigravity", "all"])
    conn_p.add_argument("--dry-run", action="store_true", help="Preview config changes without writing files")
    conn_p.add_argument("--config-path", default="", help="Optional explicit config file path override")

    bar_p = sub.add_parser("bar", help="Launch sleek floating dark-glass command & live-steering bar (Hyprland/Wayland)")
    bar_p.add_argument("--profile", choices=["desktop", "realtime"], default="desktop")
    bar_p.add_argument("--mode", choices=["live", "dry_run", "guide"], default="live")
    bar_p.add_argument("--window", default="")
    bar_p.add_argument("--api-base", default="")
    bar_p.add_argument("--api-key", default="")
    bar_p.add_argument("--model", default="")
    bar_p.add_argument("--no-overlay", action="store_true")

    pip_p = sub.add_parser("pip", help="Open interactive Multi-Seat PiP Cockpit streaming isolated headless Sway seat(s)")
    pip_p.add_argument("wayland_display", nargs="+", help="One or more WAYLAND_DISPLAYs of isolated seats (e.g. wayland-2)")
    pip_p.add_argument("--width", type=int, default=640)
    pip_p.add_argument("--height", type=int, default=440)
    pip_p.add_argument("--fps", type=float, default=30.0)

    ctrl_p = sub.add_parser("control", help="Send sub-1ms command over private Seatbox control socket (for Hyprland binds)")
    ctrl_p.add_argument("action", choices=["abort", "pause", "resume", "steer", "status", "toggle-bar", "toggle-pip"])
    ctrl_p.add_argument("--text", default="", help="Text payload for `steer`")

    hb_p = sub.add_parser("install-hypr-binds", help="Print (or with --apply, install) Hyprland instant-abort & toggle keybinds")
    hb_p.add_argument("--apply", action="store_true", help="Append snippet to ~/.config/hypr/hyprland.conf if missing")
    hb_p.add_argument("--config", default="", help="Optional Hyprland config file path override")

    bc_p = sub.add_parser("bench-compare", help="Benchmark Core Kernel token savings, warm BYOS turns, and local grounder latency")
    bc_p.add_argument("--providers", default="codex,agy,opencode", help="Comma-separated BYOS providers to probe/bench")
    bc_p.add_argument("--live", action="store_true", help="Run live warm Turn 1 + Turn 2 latency measurements against installed CLIs")

    pv_p = sub.add_parser("providers", help="Inspect supported CLIs, API presets, named accounts, and live /models")
    pv_sub = pv_p.add_subparsers(dest="providers_cmd", required=True)
    pv_sub.add_parser("list", help="List detected CLIs, API presets, and saved profiles")
    pv_models = pv_sub.add_parser("models", help="Refresh chat models from an OpenAI-compatible base URL")
    pv_models.add_argument("base_url")
    pv_models.add_argument("--api-key-env", default="")

    vc_p = sub.add_parser("voice", help="Check local voice capabilities (faster-whisper, HTTP Whisper, TTS)")
    vc_sub = vc_p.add_subparsers(dest="voice_cmd", required=True)
    vc_sub.add_parser("status", help="Show local STT, capture, and TTS readiness")

    ss_p = sub.add_parser("sessions", help="List or search saved persistent Seatbox sessions")
    ss_sub = ss_p.add_subparsers(dest="sessions_cmd", required=True)
    ss_list = ss_sub.add_parser("list", help="List recent sessions")
    ss_list.add_argument("--limit", type=int, default=20)
    ss_search = ss_sub.add_parser("search", help="BM25 search past session turns")
    ss_search.add_argument("query")
    ss_search.add_argument("--limit", type=int, default=8)
    ss_sub.add_parser("resume", help="Show the latest session ID and compact handoff preview")

    mem_p = sub.add_parser("memory", help="Inspect, search, or export local App UI Memory facts")
    mem_sub = mem_p.add_subparsers(dest="memory_cmd", required=True)
    mem_list = mem_sub.add_parser("list", help="List saved facts for an app class")
    mem_list.add_argument("--app", default="")
    mem_search = mem_sub.add_parser("search", help="BM25 search saved UI facts")
    mem_search.add_argument("query")
    mem_search.add_argument("--app", default="")
    mem_search.add_argument("--limit", type=int, default=12)
    mem_exp = mem_sub.add_parser("export", help="Export readable Markdown snapshots (`memory.md`, `scratchpad.md`)")
    mem_exp.add_argument("--out-dir", default="")

    md_p = sub.add_parser("models", help="Manage SHA-256-verified local Apache-2.0 GGUF grounder packs")
    md_sub = md_p.add_subparsers(dest="models_cmd", required=True)
    md_sub.add_parser("list", help="List available grounder packs and install state")
    md_inst = md_sub.add_parser("install", help="Download and SHA-256-verify a local grounder pack")
    md_inst.add_argument("profile")
    md_ver = md_sub.add_parser("verify", help="Verify SHA-256 integrity of an installed pack")
    md_ver.add_argument("profile")
    md_rm = md_sub.add_parser("remove", help="Archive/remove an installed grounder pack directory")
    md_rm.add_argument("profile")

    desk_p = sub.add_parser("desktop", help="Unified Seatbox desktop overlay, offline demo & model setup")
    desk_p.add_argument("--offline-demo", action="store_true", help="Run the zero-account verified offline draft exercise")
    desk_p.add_argument("--show-models", action="store_true", help="Print honest model-tier & connection options as JSON")
    desk_p.add_argument("--export-html", default="", help="Write the ui-craft unified desktop cockpit HTML preview to PATH")
    desk_p.add_argument("--profile", choices=["desktop", "realtime"], default="desktop")
    desk_p.add_argument("--mode", choices=["live", "dry_run", "guide"], default="live")
    return p


def main(argv: list[str] | None = None) -> None:
    p = build_parser()
    args = p.parse_args(argv)
    if args.cmd == "bench":
        asyncio.run(cmd_bench(args.frames, args.scale, args.quality))
    elif args.cmd == "cap":
        asyncio.run(cmd_cap(args.out, args.scale, args.quality))
    elif args.cmd == "ax":
        cmd_ax(args.app)
    elif args.cmd == "run":
        asyncio.run(cmd_run(args))
    elif args.cmd == "doctor":
        asyncio.run(cmd_doctor(as_json=args.json))
    elif args.cmd == "mcp":
        from .mcp_server import SeatboxMCPServer

        asyncio.run(SeatboxMCPServer().serve_stdio())
    elif args.cmd == "win":
        asyncio.run(cmd_win(args))
    elif args.cmd == "proc":
        asyncio.run(cmd_proc(args))
    elif args.cmd == "serve":
        import os
        import uvicorn
        from .policy import validate_serve_binding
        from .server import create_app

        if str(getattr(args, "auth_token", "") or "").strip():
            print(
                "Warning: --auth-token exposes secrets in process listings; prefer SEATBOX_AUTH_TOKEN.",
                file=sys.stderr,
            )
        token = args.auth_token or os.environ.get("SEATBOX_AUTH_TOKEN", "")
        validate_serve_binding(args.host, allow_remote=args.allow_remote, auth_token=token)
        uvicorn.run(
            create_app(enable_ring=args.ring, auth_token=token or None),
            host=args.host,
            port=args.port,
            log_level="warning",
        )
    elif args.cmd == "grounder":
        cmd_grounder(args)
    elif args.cmd == "chunk":
        asyncio.run(cmd_chunk(args))
    elif args.cmd == "abort":
        cmd_abort()
    elif args.cmd == "do":
        asyncio.run(cmd_do(args))
    elif args.cmd == "connect":
        from pathlib import Path
        from .connect import SUPPORTED_HOSTS, connect_host

        hosts = SUPPORTED_HOSTS if args.host == "all" else (args.host,)
        override = Path(args.config_path) if args.config_path else None
        results = [connect_host(h, config_path=override, dry_run=args.dry_run) for h in hosts]
        print(json.dumps(results[0] if len(results) == 1 else {"hosts": results}, indent=2))
    elif args.cmd == "bar":
        from .command_bar import run_command_bar

        _warn_if_cli_api_key(args)
        run_command_bar(
            default_mode=args.mode,
            profile=getattr(args, "profile", "desktop"),
            window_target=args.window,
            planner_url=args.api_base,
            planner_model=args.model,
            planner_api_key=args.api_key,
            use_overlay=not args.no_overlay,
        )
    elif args.cmd == "pip":
        from .command_bar import run_seat_pip_viewer

        run_seat_pip_viewer(args.wayland_display, width=args.width, height=args.height, fps=args.fps)
    elif args.cmd == "control":
        from .control_socket import send_control_command

        res = send_control_command(args.action, text=args.text)
        print(json.dumps(res, indent=2))
        if not res.get("ok"):
            raise SystemExit(1)
    elif args.cmd == "install-hypr-binds":
        from pathlib import Path
        from .control_socket import HYPR_BINDS_SNIPPET, hyprland_abort_bind_configured

        target = Path(args.config) if args.config else (Path.home() / ".config" / "hypr" / "hyprland.conf")
        already = hyprland_abort_bind_configured([target])
        if args.apply:
            if not already:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("a", encoding="utf-8") as fp:
                    fp.write("\n" + HYPR_BINDS_SNIPPET)
            print(json.dumps({"ok": True, "path": str(target), "applied": not already, "already_configured": already}, indent=2))
        else:
            print(HYPR_BINDS_SNIPPET.rstrip())
    elif args.cmd == "bench-compare":
        asyncio.run(cmd_bench_compare(args))
    elif args.cmd == "providers":
        import os
        from dataclasses import asdict
        from .provider_profiles import ProfileStore, detect_available_providers, fetch_openai_compatible_models

        if args.providers_cmd == "list":
            print(json.dumps({
                "providers": detect_available_providers(),
                "profiles": [asdict(p) for p in ProfileStore().load().values()],
            }, indent=2))
        elif args.providers_cmd == "models":
            key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
            res = fetch_openai_compatible_models(args.base_url, api_key=key)
            print(json.dumps(res, indent=2))
            if not res.get("ok"):
                raise SystemExit(1)
    elif args.cmd == "voice":
        from .voice_engine import probe_voice_capabilities

        if args.voice_cmd == "status":
            print(json.dumps(probe_voice_capabilities(), indent=2))
    elif args.cmd == "sessions":
        from dataclasses import asdict
        from .session_store import SessionStore

        store = SessionStore()
        if args.sessions_cmd == "list":
            print(json.dumps([asdict(s) for s in store.list_sessions(limit=args.limit)], indent=2))
        elif args.sessions_cmd == "search":
            print(json.dumps([asdict(t) for t in store.search_turns(args.query, limit=args.limit)], indent=2))
        elif args.sessions_cmd == "resume":
            latest = store.latest_session()
            if latest is None:
                print(json.dumps({"ok": False, "error": "no_sessions"}, indent=2))
            else:
                print(json.dumps({
                    "ok": True,
                    "session": asdict(latest),
                    "handoff": store.build_handoff_context(latest.session_id),
                }, indent=2))
    elif args.cmd == "memory":
        import os
        from dataclasses import asdict
        from pathlib import Path
        from .app_memory import AppMemoryStore

        data_root = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share")) / "seatbox"
        mem = AppMemoryStore(data_root / "app_memory.sqlite3")
        if args.memory_cmd == "list":
            facts = mem.query(app_class=args.app) if args.app else mem.search_bm25("", limit=50)
            print(json.dumps([asdict(f) for f in facts], indent=2))
        elif args.memory_cmd == "search":
            facts = mem.search_bm25(args.query, app_class=args.app, limit=args.limit)
            print(json.dumps([asdict(f) for f in facts], indent=2))
        elif args.memory_cmd == "export":
            out_dir = Path(args.out_dir) if args.out_dir else (data_root / "memory")
            print(json.dumps(mem.export_markdown(out_dir), indent=2))
    elif args.cmd == "models":
        from .model_manager import install_pack, list_packs, remove_pack, verify_pack

        if args.models_cmd == "list":
            print(json.dumps({"packs": list_packs()}, indent=2))
        elif args.models_cmd == "install":
            res = install_pack(args.profile)
            print(json.dumps(res, indent=2))
            if not res.get("ok"):
                raise SystemExit(1)
        elif args.models_cmd == "verify":
            res = verify_pack(args.profile)
            print(json.dumps(res, indent=2))
            if not res.get("ok"):
                raise SystemExit(1)
        elif args.models_cmd == "remove":
            print(json.dumps(remove_pack(args.profile), indent=2))
    elif args.cmd == "desktop":
        from dataclasses import asdict
        from pathlib import Path

        from .desktop_app import (
            LocalWhisperPTT,
            probe_model_connections,
            render_desktop_cockpit_html,
            run_try_offline_demo,
        )

        if args.offline_demo:
            receipt = run_try_offline_demo()
            print(json.dumps(receipt.to_dict(), indent=2))
            if not receipt.ok:
                raise SystemExit(1)
        elif args.show_models:
            opts = [asdict(o) for o in probe_model_connections()]
            print(json.dumps({"options": opts, "whisper_ptt_ready": LocalWhisperPTT().is_available()}, indent=2))
        elif args.export_html:
            out_p = Path(args.export_html)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(
                render_desktop_cockpit_html(whisper_ready=LocalWhisperPTT().is_available()),
                encoding="utf-8",
            )
            print(json.dumps({"ok": True, "path": str(out_p)}, indent=2))
        else:
            from .command_bar import run_command_bar

            run_command_bar(default_mode=args.mode, profile=args.profile)


if __name__ == "__main__":
    main()
