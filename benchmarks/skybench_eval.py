"""Run Seatbox's general desktop agent on official SkyBench challenges inside isolated Sway seats.

Imports the unmodified `skybench.py` module from `--skybench-dir` so challenge generation,
SHA-256 verification, HTTP grading server, and result JSON formatting match upstream SkyBench
byte-for-byte. Each seed runs in a fresh headless Sway seat with zero task-specific hints and
pure desktop vision/input (`profile="desktop"`, `prompt_profile="desktop"`, no CDP/DOM actions).
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from seatbox.chunk_planner import ChunkPlanner
from seatbox.native_client import NativeWaylandClient, find_wl_binary
from seatbox.safety_guard import ActionSafetyGuard
from seatbox.seat import SeatConfig, SeatManager
from seatbox.seat_apps import SeatAppLauncher

DEFAULT_PLANNER_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


def _load_skybench(skybench_dir: Path) -> Any:
    path = skybench_dir / "skybench.py"
    if not path.is_file():
        raise FileNotFoundError(f"skybench.py not found under {skybench_dir}")
    spec = importlib.util.spec_from_file_location("seatbox_skybench_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate Seatbox on SkyBench inside isolated headless Sway seats.")
    p.add_argument("--skybench-dir", type=Path, required=True, help="Path to unmodified 0xtigerclaw/skybench checkout.")
    p.add_argument("--challenge", default="job-application", help="SkyBench challenge name (e.g. job-application, jump-desk).")
    p.add_argument("--seeds", default="101,102,103,104,105", help="Comma-separated integer seeds.")
    p.add_argument("--model", default="gemini-2.5-flash", help="Vision planner model name.")
    p.add_argument("--planner-url", default=DEFAULT_PLANNER_URL, help="OpenAI-compatible chat completions base URL.")
    p.add_argument("--planner-key-env", default="GOOGLE_API_KEY", help="Env var holding the planner API key.")
    p.add_argument("--pointing-url", default="", help="Optional local VLM pointing server URL.")
    p.add_argument("--agent-version", default="0.7.0", help="Agent version recorded in SkyBench result JSON.")
    p.add_argument("--where", default="cloud", choices=("offline", "hybrid", "cloud", "unknown"))
    p.add_argument("--billing", default="api", choices=("local", "api", "subscription", "unknown"))
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=800)
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument("--out-dir", type=Path, required=True, help="Directory to write official SkyBench JSON results + traces.")
    p.add_argument("--request-timeout-s", type=float, default=90.0)
    p.add_argument("--wait-load-s", type=float, default=1.5)
    return p


async def _run_one_seed(sb: Any, args: argparse.Namespace, seed: int, api_key: str, wl_bin: Path) -> dict[str, Any]:
    info, make, page, digest = sb.load(args.challenge)
    limit_s = int(info["limit_seconds"])
    max_steps = int(info["max_steps"])
    prompt = str(info["prompt"])
    data, expected = make(seed)
    run = sb.Run(data)
    server = sb.make_server(run, page)
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    url = f"http://127.0.0.1:{server.server_port}/{run.token}/"

    manager = SeatManager()
    client: NativeWaylandClient | None = None
    seat = None
    trace_path = args.out_dir / f"trace-{args.challenge}-{seed}.jsonl"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    trace_fp = trace_path.open("w", encoding="utf-8")
    token_usage = {"prompt_tokens": 0, "cached_prompt_tokens": 0, "completion_tokens": 0}

    def _trace(payload: dict[str, Any]) -> None:
        clean: dict[str, Any] = {"ts": round(time.time(), 3)}
        for k, v in payload.items():
            if isinstance(v, (bytes, bytearray)):
                clean[k] = f"<bytes:{len(v)}>"
            else:
                clean[k] = v
        for tk in ("prompt_tokens", "cached_prompt_tokens", "completion_tokens"):
            val = clean.get(tk)
            if isinstance(val, (int, float)):
                token_usage[tk] = max(token_usage[tk], int(val))
        trace_fp.write(json.dumps(clean, default=str) + "\n")
        trace_fp.flush()

    outcome = "agent_ended"
    agent_summary: dict[str, Any] = {}
    t_began = time.monotonic()
    try:
        seat = manager.create(
            SeatConfig(width=args.width, height=args.height, enable_atspi=False, use_gpu=bool(args.use_gpu))
        )["handle"]
        seat.env.update(HOME=str(seat.runtime_dir), XDG_CONFIG_HOME=str(seat.runtime_dir / "config"))
        boot = SeatAppLauncher().launch_chromium(
            seat,
            url=url,
            extra_args=[
                "--start-fullscreen",
                "--no-proxy-server",
                "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
                "--test-type",
            ],
        )
        if not boot.get("ok"):
            raise RuntimeError(f"chromium_launch_failed:{boot.get('error', 'unknown')}")

        if not run.loaded.wait(45):
            raise RuntimeError("skybench_page_never_loaded")

        client = NativeWaylandClient(wl_bin, env=seat.env)
        started = await client.start()
        if not started.get("ok"):
            raise RuntimeError(f"wayland_client_failed:{started.get('error', 'unknown')}")

        await asyncio.sleep(max(0.5, float(args.wait_load_s)))
        run.start()
        t_began = run.began or time.monotonic()

        planner = ChunkPlanner(
            client,
            safety=ActionSafetyGuard(review_mode="block"),
            planner_url=args.planner_url,
            planner_api_key=api_key,
            planner_model=args.model,
            planner_cli="off",
            pointing_url=args.pointing_url or None,
            profile="desktop",
            prompt_profile="desktop",
            ephemeral=True,
            use_fast_ocr=True,
            guard_session_chrome=False,
            request_timeout_s=float(args.request_timeout_s),
            trace_fn=_trace,
        )
        try:
            task = asyncio.create_task(planner.execute(prompt, mode="live", max_rounds=max_steps))
            deadline = t_began + limit_s
            timed_out = False
            while not task.done():
                if run.done.is_set():
                    planner.abort()
                    try:
                        await asyncio.wait_for(task, timeout=3.0)
                    except (TimeoutError, asyncio.CancelledError):
                        task.cancel()
                        try:
                            await task
                        except (asyncio.CancelledError, Exception):
                            pass
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    outcome = "timeout"
                    planner.abort()
                    try:
                        await asyncio.wait_for(task, timeout=3.0)
                    except (TimeoutError, asyncio.CancelledError):
                        task.cancel()
                        try:
                            await task
                        except (asyncio.CancelledError, Exception):
                            pass
                    break
                await asyncio.sleep(0.2)
            if task.done() and not task.cancelled():
                try:
                    res = task.result()
                    agent_summary = {
                        "ok": bool(res.ok),
                        "status": str(res.status),
                        "error": str(res.error or ""),
                        "planner_calls": int(res.planner_calls),
                        "clicks_executed": int(res.clicks_executed),
                        "fast_ocr_hits": int(res.fast_ocr_hits),
                        "vlm_calls": int(res.vlm_calls),
                        "prompt_tokens": int(res.prompt_tokens),
                        "cached_prompt_tokens": int(res.cached_prompt_tokens),
                        "completion_tokens": int(getattr(res, "completion_tokens", 0)),
                    }
                except Exception as exc:
                    agent_summary = {"ok": False, "status": "error", "error": str(exc)}
            elif getattr(planner, "last_telemetry", None):
                tel = dict(planner.last_telemetry)
                agent_summary = {
                    "ok": bool(run.done.is_set() and not timed_out),
                    "status": "submitted" if (run.done.is_set() and not timed_out) else outcome,
                    "error": "",
                    "planner_calls": int(tel.get("planner_calls", 0)),
                    "clicks_executed": int(tel.get("clicks_executed", 0)),
                    "fast_ocr_hits": int(tel.get("fast_ocr_hits", 0)),
                    "vlm_calls": int(tel.get("vlm_calls", 0)),
                    "prompt_tokens": int(tel.get("prompt_tokens", 0)),
                    "cached_prompt_tokens": int(tel.get("cached_prompt_tokens", 0)),
                    "completion_tokens": int(tel.get("completion_tokens", 0)),
                }
            # Give a just-clicked Save draft POST a moment to arrive without blocking on timeout.
            if not timed_out:
                wait_end = time.monotonic() + 1.5
                while not run.done.is_set() and time.monotonic() < wait_end:
                    await asyncio.sleep(0.05)
        finally:
            await planner.aclose()
    finally:
        trace_fp.close()
        if client is not None:
            try:
                await client.close()
            except Exception:
                pass
        if seat is not None:
            try:
                manager.stop(seat.seat_id)
            except Exception:
                pass
        with run.lock:
            if run.answer is not None and outcome != "timeout":
                outcome = "submitted"
            ended = run.ended or time.monotonic()
            run.done.set()
            events = sorted(run.events)
        server.shutdown()
        server.server_close()

    for tk in ("prompt_tokens", "cached_prompt_tokens", "completion_tokens"):
        val = agent_summary.get(tk)
        if isinstance(val, (int, float)):
            token_usage[tk] = max(token_usage[tk], int(val))

    checks = sb.grade(expected, run.answer, info.get("sentence_fields", ()))
    result = {
        "format": sb.FORMAT,
        "challenge": args.challenge,
        "challenge_sha256": digest,
        "seed": seed,
        "agent": "seatbox",
        "agent_version": args.agent_version,
        "model": args.model,
        "runs_where": args.where,
        "mode": "command",
        "max_steps": max_steps,
        "step_limit_sent": True,
        "billing": args.billing,
        "cost": None,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "machine": sb.machine(),
        "limit_seconds": limit_s,
        "outcome": outcome,
        "seconds": round(ended - t_began, 2),
        "answer": run.answer,
        "checks": checks,
        "passed": all(checks.values()),
        "score": sb.score(checks),
        "helped": 0,
        "video": None,
        "events": events,
    }
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_file = args.out_dir / f"seatbox-{args.challenge}-{seed}-{stamp}.json"
    out_file.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    n_ok = sum(1 for v in checks.values() if v)
    n_tot = len(checks)
    print(
        f"[{args.challenge} seed={seed}] {'PASS' if result['passed'] else 'FAIL'} "
        f"outcome={outcome} score={result['score']}/100 fields={n_ok}/{n_tot} "
        f"elapsed={result['seconds']}s tokens={token_usage} agent={agent_summary}",
        flush=True,
    )
    return {
        "seed": seed,
        "file": str(out_file),
        "passed": bool(result["passed"]),
        "score": float(result["score"]),
        "fields_right": n_ok,
        "fields_total": n_tot,
        "outcome": outcome,
        "seconds": float(result["seconds"]),
        "token_usage": token_usage,
        "agent": agent_summary,
        "hard_wrong": [k for k in info.get("hard_fields", ()) if not checks.get(k, False)],
        "wrong_fields": [k for k, v in checks.items() if not v],
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    api_key = os.environ.get(args.planner_key_env, "") if args.planner_key_env else ""
    if not api_key and not args.planner_url.startswith(("http://127.0.0.1", "http://localhost")):
        print(f"Missing API key in env var {args.planner_key_env!r}", file=sys.stderr)
        return 2
    wl_bin, _wl_src = find_wl_binary()
    if not wl_bin.exists():
        print(f"seatbox_wl binary not found ({wl_bin}); build native/ first", file=sys.stderr)
        return 2
    sb = _load_skybench(args.skybench_dir)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        rows.append(asyncio.run(_run_one_seed(sb, args, seed, api_key, wl_bin)))
    summary = {
        "challenge": args.challenge,
        "model": args.model,
        "planner_url": args.planner_url,
        "pointing_url": args.pointing_url or None,
        "forms_passed": sum(1 for r in rows if r["passed"]),
        "forms_total": len(rows),
        "fields_right": sum(r["fields_right"] for r in rows),
        "fields_total": sum(r["fields_total"] for r in rows),
        "mean_score": round(sum(r["score"] for r in rows) / max(1, len(rows)), 2),
        "token_usage": {
            tk: sum(int(r.get("token_usage", {}).get(tk, 0)) for r in rows)
            for tk in ("prompt_tokens", "cached_prompt_tokens", "completion_tokens")
        },
        "rows": rows,
    }
    (args.out_dir / f"summary-{args.challenge}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "rows"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
