"""Reproducible isolated multi-seat Wayland latency & isolation benchmark.

Measures concurrent headless Sway seats (zero host cursor hijacking, zero model calls,
zero network/API accounts): boot time, parallel capture latency, private clipboard
isolation, secret env stripping, RSS memory per seat, and clean process teardown.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import secrets
import shutil
import statistics
import subprocess
from itertools import count
from pathlib import Path
from typing import Any

from seatbox.native_client import NativeWaylandClient
from seatbox.seat import SeatConfig, SeatHandle, SeatManager
from seatbox.timing import monotonic_ms


def _stats(samples: list[float]) -> dict[str, Any]:
    s = sorted(samples)
    return {
        "n": len(s),
        "p50_ms": round(statistics.median(s), 3),
        "p95_ms": round(s[math.ceil(0.95 * len(s)) - 1], 3),
        "max_ms": round(s[-1], 3),
    }


def _read_rss_mib(pids: list[int]) -> float:
    total_kb = 0
    seen: set[int] = set()
    for pid in pids:
        if pid in seen or pid <= 0:
            continue
        seen.add(pid)
        try:
            for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        total_kb += int(parts[1])
                    break
        except OSError:
            continue
    return round(total_kb / 1024.0, 2)


def _check_clipboard_isolation(handles: list[SeatHandle]) -> dict[str, Any]:
    wl_copy = shutil.which("wl-copy")
    wl_paste = shutil.which("wl-paste")
    if not (wl_copy and wl_paste) or len(handles) < 2:
        return {"tested": False, "reason": "wl-copy/wl-paste unavailable or <2 seats"}

    tokens = {h.seat_id: f"seatbox-canary-{h.seat_id}-{secrets.token_hex(6)}" for h in handles}
    copy_procs: list[subprocess.Popen[Any]] = []
    try:
        for h in handles:
            env = dict(h.env)
            # Keep copy server running per seat until all pastes complete.
            p = subprocess.Popen(
                [wl_copy, "--foreground", "--type", "text/plain", tokens[h.seat_id]],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            copy_procs.append(p)
        # Allow wl-copy clients to claim seat selection.
        import time
        time.sleep(0.15)
        observed: dict[str, str] = {}
        ok = True
        for h in handles:
            res = subprocess.run(
                [wl_paste, "--no-newline"],
                env=dict(h.env),
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            val = res.stdout.strip()
            observed[h.seat_id] = "match" if val == tokens[h.seat_id] else f"mismatch(rc={res.returncode})"
            if val != tokens[h.seat_id]:
                ok = False
        return {"tested": True, "isolated": ok, "seats": observed}
    finally:
        for p in copy_procs:
            if p.poll() is None:
                p.terminate()
        for p in copy_procs:
            try:
                p.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                p.kill()


async def _capture_seat(handle: SeatHandle, frames: int, scale: float, quality: int) -> dict[str, Any]:
    nc = NativeWaylandClient(env=handle.env)
    ids = count(1)
    times: list[float] = []
    try:
        await nc.start()
        # Warmup frame (ensures wl_shm buffer pool is allocated).
        await nc.capture(next(ids), 1, scale=scale, quality=quality, overlay_cursor=False)
        for _ in range(frames):
            t0 = monotonic_ms()
            frame = await nc.capture(next(ids), 1, scale=scale, quality=quality, overlay_cursor=False)
            if not frame.jpeg_bytes:
                raise RuntimeError(f"empty frame on seat {handle.seat_id}")
            times.append(monotonic_ms() - t0)
        cap_w = max(1, int(round(handle.output["w"] * scale)))
        cap_h = max(1, int(round(handle.output["h"] * scale)))
        pids = list(handle.tracked_pids())
        nc_pid = getattr(nc.proc, "pid", None) if nc.proc is not None else None
        if isinstance(nc_pid, int) and nc_pid > 0:
            pids.append(nc_pid)
        rss_mib = _read_rss_mib(pids)
        return {
            "seat_id": handle.seat_id,
            "resolution": f"{handle.output['w']}x{handle.output['h']}",
            "capture_scale": scale,
            "capture_resolution": f"{cap_w}x{cap_h}",
            "jpeg_quality": quality,
            "rss_mib": rss_mib,
            "capture": _stats(times),
        }
    finally:
        await nc.close()


async def run_benchmark(seats: int, frames: int, width: int, height: int, *, use_gpu: bool = False) -> dict[str, Any]:
    canary_key = "SEATBOX_API_KEY"
    prev_canary = os.environ.get(canary_key)
    os.environ[canary_key] = "sk-canary-never-leak-to-seat"

    mgr = SeatManager()
    handles: list[SeatHandle] = []
    try:
        for idx in range(seats):
            res = mgr.create(
                SeatConfig(
                    seat_id=f"bench-{idx}",
                    width=width,
                    height=height,
                    scale=1.0,
                    enable_atspi=False,
                    use_gpu=use_gpu,
                )
            )
            if not res.get("ok"):
                raise RuntimeError(f"Failed to start seat {idx}: {res.get('error')}")
            handles.append(res["handle"])

        env_clean = all(canary_key not in h.env for h in handles)
        clipboard = _check_clipboard_isolation(handles)

        scale = round(1280.0 / width, 4) if width > 1280 else 1.0
        quality = 75
        cap_res = f"{max(1, int(round(width * scale)))}x{max(1, int(round(height * scale)))}"
        wall_t0 = monotonic_ms()
        per_seat_cap = await asyncio.gather(
            *[_capture_seat(h, frames, scale=scale, quality=quality) for h in handles]
        )
        wall_ms = round(monotonic_ms() - wall_t0, 2)

        seat_rows = []
        for h, cap in zip(handles, per_seat_cap, strict=True):
            seat_rows.append(
                {
                    "seat_id": h.seat_id,
                    "boot_ms": h.boot_ms,
                    "healthy": h.is_healthy(),
                    **cap,
                }
            )
    finally:
        if prev_canary is None:
            os.environ.pop(canary_key, None)
        else:
            os.environ[canary_key] = prev_canary
        teardown = [mgr.stop(h.seat_id) for h in list(handles)]

    orphans = any(bool(t.get("orphans_alive")) for t in teardown)
    runtime_left = any(h.runtime_dir.exists() for h in handles)
    return {
        "kind": "infra_isolation_benchmark",
        "not_a_real_model_run": True,
        "seats": seats,
        "frames_per_seat": frames,
        "output_resolution": f"{width}x{height}",
        "capture_scale": scale,
        "capture_resolution": cap_res,
        "jpeg_quality": quality,
        "renderer": "gpu" if use_gpu else "pixman_headless",
        "parallel_wall_ms": wall_ms,
        "host_secret_stripped": env_clean,
        "clipboard_isolation": clipboard,
        "clean_teardown": (not orphans) and (not runtime_left),
        "orphans_alive": orphans,
        "runtime_dirs_left": runtime_left,
        "per_seat": seat_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seats", type=int, default=2)
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()
    if args.seats < 1 or args.frames < 1:
        parser.error("--seats and --frames must be positive")
    result = asyncio.run(run_benchmark(args.seats, args.frames, args.width, args.height, use_gpu=args.gpu))
    encoded = json.dumps(result, indent=2) + "\n"
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()
