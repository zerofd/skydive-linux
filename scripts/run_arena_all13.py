#!/usr/bin/env python3
"""Run unmodified English Arena ladders in separate headless Sway seats.

Playwright only prepares the public guide and watches for the terminal export.
The planner receives the official prompt, Wayland pixels and isolated audio.
Use scripts/arena_proof.py to verify the downloaded results offline.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import functools
import http.server
import json
import os
import shutil
import subprocess
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from playwright.async_api import async_playwright

from seatbox.audio_stream import SeatAudioTranscriber
from seatbox.chunk_planner import ChunkPlanner
from seatbox.fast_actor import FastActor
from seatbox.live_session import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OPENAI_MODEL,
    LiveOmniConfig,
    LiveOmniSession,
    _build_adapter,
    _classify_error_text,
    _classify_ws_close,
    _close_ws_bounded,
    _extract_http_status,
    _FatalErrorEvent,
    _import_websockets,
    _SetupCompleteEvent,
    _TransientErrorEvent,
    _ws_connect_params,
    scrub_secrets,
)
from seatbox.native_client import NativeWaylandClient, find_wl_binary
from seatbox.pointing import normalize_pointing_url
from seatbox.safety_guard import ActionSafetyGuard
from seatbox.seat import SeatConfig, SeatManager, detect_drm_render_node
from seatbox.seat_apps import SeatAppLauncher
from seatbox.timing import monotonic_ms

if __package__:
    from .arena_proof import TASKS, atomic, check_export, digest, summarize, verify_task
else:
    from arena_proof import TASKS, atomic, check_export, digest, summarize, verify_task

PROJECT = Path(__file__).resolve().parents[1]
TRANSPORTS = ("http", "live-gemini", "live-openai")


@dataclass
class PreflightResult:
    ok: bool
    transport: str
    reason: str = "ok"
    detail: str = ""
    healthy_models: list[str] = field(default_factory=list)
    failed_models: dict[str, str] = field(default_factory=dict)
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "transport": self.transport,
            "reason": self.reason,
            "detail": self.detail,
            "healthy_models": list(self.healthy_models),
            "failed_models": dict(self.failed_models),
            "elapsed_ms": self.elapsed_ms,
        }


def _resolve_use_gpu(requested: bool | None) -> bool:
    has_drm = detect_drm_render_node(use_gpu=True) is not None
    if requested is None:
        return has_drm
    return bool(requested) and has_drm


def _safe_url_host(url: str) -> str | None:
    raw = str(url or "").strip()
    if not raw:
        return None
    try:
        return urlsplit(raw).hostname
    except ValueError:
        return None


def _resolve_live_url(args: Any) -> str:
    live_url = str(getattr(args, "live_url", "") or "").strip()
    if live_url:
        return live_url
    planner_url = str(getattr(args, "planner_url", "") or "").strip()
    if planner_url.startswith(("ws://", "wss://")):
        return planner_url
    return ""


def _resolve_model(transport: str, planner_model: str) -> str:
    model = (planner_model or "").strip()
    if model:
        return model
    if transport == "live-gemini":
        return DEFAULT_GEMINI_MODEL
    if transport == "live-openai":
        return DEFAULT_OPENAI_MODEL
    return ""


def _classify_http_failure(status: int, body_text: str) -> str:
    if status in (401, 403):
        return "auth_error"
    if status == 429:
        return "quota_exhausted"
    classified = _classify_error_text(str(status), body_text)
    if classified is not None:
        return classified
    return f"http_{status}"


async def run_preflight_check(
    *,
    transport: str = "http",
    planner_url: str = "",
    live_url: str = "",
    planner_model: str = "",
    planner_fallbacks: list[str] | tuple[str, ...] = (),
    api_key: str = "",
    timeout_s: float = 8.0,
) -> PreflightResult:
    """Run a fast single-probe auth/quota preflight check before launching any seats."""
    t0 = time.perf_counter()
    secrets = (api_key,) if api_key else ()

    def _elapsed() -> float:
        return round((time.perf_counter() - t0) * 1000.0, 2)

    if transport not in TRANSPORTS:
        return PreflightResult(
            ok=False,
            transport=str(transport),
            reason="invalid_transport",
            detail=f"Unsupported transport: {transport!r}",
            elapsed_ms=_elapsed(),
        )

    if transport == "http":
        raw_models = [planner_model, *(planner_fallbacks or ())]
        models: list[str] = []
        for m in raw_models:
            ms = str(m or "").strip()
            if ms and ms not in models:
                models.append(ms)
        if not planner_url or not models:
            return PreflightResult(
                ok=False,
                transport="http",
                reason="invalid_config",
                detail="planner_url and planner_model are required for http transport",
                elapsed_ms=_elapsed(),
            )
        raw_http_url = str(planner_url).strip()
        try:
            parsed_http = urlsplit(raw_http_url)
            _ = parsed_http.port
        except ValueError:
            return PreflightResult(
                ok=False,
                transport="http",
                reason="invalid_url",
                detail=scrub_secrets(f"Malformed planner_url: {raw_http_url}", secrets=secrets),
                failed_models={m: "invalid_url" for m in models},
                elapsed_ms=_elapsed(),
            )
        if parsed_http.scheme.lower() not in ("http", "https") or not parsed_http.hostname:
            return PreflightResult(
                ok=False,
                transport="http",
                reason="invalid_url",
                detail=scrub_secrets(
                    f"planner_url must use http or https with a valid host: {raw_http_url}",
                    secrets=secrets,
                ),
                failed_models={m: "invalid_url" for m in models},
                elapsed_ms=_elapsed(),
            )
        try:
            endpoint = normalize_pointing_url(raw_http_url)
            parsed_ep = urlsplit(endpoint)
            _ = parsed_ep.port
            if parsed_ep.scheme.lower() not in ("http", "https") or not parsed_ep.hostname:
                raise ValueError("invalid normalized endpoint")
        except ValueError:
            return PreflightResult(
                ok=False,
                transport="http",
                reason="invalid_url",
                detail=scrub_secrets(f"Malformed planner_url: {raw_http_url}", secrets=secrets),
                failed_models={m: "invalid_url" for m in models},
                elapsed_ms=_elapsed(),
            )
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        healthy: list[str] = []
        failed: dict[str, str] = {}
        last_detail = ""
        client_timeout = httpx.Timeout(timeout_s, connect=min(4.0, timeout_s))
        async with httpx.AsyncClient(trust_env=False, timeout=client_timeout) as http_client:
            for model in models:
                payload = {
                    "model": model,
                    "messages": [{"role": "user", "content": "ping"}],
                    "max_tokens": 1,
                }
                try:
                    resp = await http_client.post(endpoint, headers=headers, json=payload)
                except httpx.InvalidURL as exc:
                    reason = "invalid_url"
                    failed[model] = reason
                    last_detail = scrub_secrets(f"{type(exc).__name__}: {exc}", secrets=secrets)
                    continue
                except (httpx.HTTPError, TimeoutError, OSError) as exc:
                    reason = "connection_error"
                    failed[model] = reason
                    last_detail = scrub_secrets(f"{type(exc).__name__}: {exc}", secrets=secrets)
                    continue

                if 200 <= resp.status_code < 300:
                    try:
                        parsed_body = resp.json()
                    except (ValueError, json.JSONDecodeError):
                        failed[model] = "invalid_response"
                        last_detail = scrub_secrets(
                            f"HTTP {resp.status_code} returned non-JSON response",
                            secrets=secrets,
                        )
                        continue
                    if not isinstance(parsed_body, dict):
                        failed[model] = "invalid_response"
                        last_detail = scrub_secrets(
                            f"HTTP {resp.status_code} returned non-object JSON",
                            secrets=secrets,
                        )
                        continue
                    err_obj = parsed_body.get("error")
                    if err_obj:
                        if isinstance(err_obj, dict):
                            err_code = str(err_obj.get("code") or err_obj.get("type") or err_obj.get("status") or "")
                            err_msg = str(err_obj.get("message") or "")
                        else:
                            err_code = ""
                            err_msg = str(err_obj)
                        reason = _classify_error_text(err_code, err_msg) or "protocol_error"
                        failed[model] = reason
                        last_detail = scrub_secrets(
                            f"HTTP {resp.status_code} error payload ({reason}): {err_msg or err_code}".strip(),
                            secrets=secrets,
                        )
                        continue
                    healthy.append(model)
                    return PreflightResult(
                        ok=True,
                        transport="http",
                        reason="ok",
                        detail="",
                        healthy_models=healthy,
                        failed_models=failed,
                        elapsed_ms=_elapsed(),
                    )

                body_preview = ""
                with contextlib.suppress(Exception):
                    body_preview = resp.text[:400]
                reason = _classify_http_failure(resp.status_code, body_preview)
                failed[model] = reason
                last_detail = scrub_secrets(f"HTTP {resp.status_code} ({reason})", secrets=secrets)

        reasons = list(failed.values())
        if reasons and all(r == "quota_exhausted" for r in reasons):
            agg_reason = "quota_exhausted"
        elif "auth_error" in reasons:
            agg_reason = "auth_error"
        elif "quota_exhausted" in reasons:
            agg_reason = "quota_exhausted"
        else:
            agg_reason = reasons[0] if reasons else "preflight_failed"
        return PreflightResult(
            ok=False,
            transport="http",
            reason=agg_reason,
            detail=scrub_secrets(last_detail, secrets=secrets),
            healthy_models=healthy,
            failed_models=failed,
            elapsed_ms=_elapsed(),
        )

    # Live WebSocket preflight (live-gemini / live-openai)
    try:
        ws_mod = _import_websockets()
    except ImportError as exc:
        return PreflightResult(
            ok=False,
            transport=transport,
            reason="missing_dependency",
            detail=scrub_secrets(str(exc), secrets=secrets),
            elapsed_ms=_elapsed(),
        )

    protocol = "gemini_live" if transport == "live-gemini" else "openai_realtime"
    model = _resolve_model(transport, planner_model)
    ws_url = live_url.strip() or (planner_url.strip() if planner_url.strip().startswith(("ws://", "wss://")) else "")
    cfg = LiveOmniConfig(
        protocol=protocol,  # type: ignore[arg-type]
        url=ws_url,
        model=model,
        api_key=api_key,
        setup_timeout_s=timeout_s,
    )
    adapter = _build_adapter(protocol)
    try:
        spec = adapter.build_connect_spec(cfg)
        parsed_ws = urlsplit(spec.url)
        _ = parsed_ws.port
    except ValueError:
        return PreflightResult(
            ok=False,
            transport=transport,
            reason="invalid_url",
            detail=scrub_secrets(f"Malformed live WebSocket URL: {ws_url}", secrets=secrets),
            failed_models={model: "invalid_url"},
            elapsed_ms=_elapsed(),
        )
    if parsed_ws.scheme.lower() not in ("ws", "wss") or not parsed_ws.hostname:
        return PreflightResult(
            ok=False,
            transport=transport,
            reason="invalid_url",
            detail=scrub_secrets(
                f"Live WebSocket URL must use ws or wss with a valid host: {ws_url}",
                secrets=secrets,
            ),
            failed_models={spec.model: "invalid_url"},
            elapsed_ms=_elapsed(),
        )
    parsed_host = parsed_ws.hostname.lower()
    is_loopback = parsed_host in ("127.0.0.1", "localhost", "::1")

    if not is_loopback and not api_key:
        return PreflightResult(
            ok=False,
            transport=transport,
            reason="auth_error",
            detail="Missing API key for non-loopback live WebSocket endpoint",
            failed_models={spec.model: "auth_error"},
            elapsed_ms=_elapsed(),
        )

    connect_params = _ws_connect_params(ws_mod.connect)
    connect_kwargs: dict[str, Any] = {
        "additional_headers": spec.headers or None,
        "open_timeout": timeout_s,
        "max_size": 2 * 1024 * 1024,
    }
    if "close_timeout" in connect_params:
        connect_kwargs["close_timeout"] = 1.0
    if is_loopback and "proxy" in connect_params:
        connect_kwargs["proxy"] = None

    ws = None
    try:
        ws = await ws_mod.connect(spec.url, **connect_kwargs)
    except Exception as exc:
        http_status = _extract_http_status(exc)
        if http_status in (401, 403):
            reason = "auth_error"
            detail = f"Handshake rejected with HTTP {http_status}"
        elif http_status == 429:
            reason = "quota_exhausted"
            detail = "Handshake rejected with HTTP 429"
        elif http_status is not None and 400 <= http_status < 500:
            reason = f"http_{http_status}"
            detail = f"Handshake rejected with HTTP {http_status}"
        else:
            reason = "connection_error"
            detail = f"{type(exc).__name__}: {exc}"
        return PreflightResult(
            ok=False,
            transport=transport,
            reason=reason,
            detail=scrub_secrets(detail, secrets=secrets),
            failed_models={spec.model: reason},
            elapsed_ms=_elapsed(),
        )

    def _ws_close_result(exc: BaseException) -> PreflightResult:
        rcvd = getattr(exc, "rcvd", None)
        if rcvd is not None:
            code = int(getattr(rcvd, "code", 1006))
            reason_txt = str(getattr(rcvd, "reason", "") or "")
        else:
            code = 1006
            reason_txt = str(exc)
        _is_fatal, stop_reason = _classify_ws_close(code, reason_txt)
        return PreflightResult(
            ok=False,
            transport=transport,
            reason=stop_reason,
            detail=scrub_secrets(f"WebSocket closed ({code}): {reason_txt}".strip(), secrets=secrets),
            failed_models={spec.model: stop_reason},
            elapsed_ms=_elapsed(),
        )

    try:
        try:
            for setup_msg in adapter.build_setup_messages("", "preflight", cfg):
                await ws.send(json.dumps(setup_msg, separators=(",", ":"), ensure_ascii=False))
        except Exception as exc:
            return _ws_close_result(exc)

        wait_budget = timeout_s if adapter.requires_setup_ack else min(timeout_s, 0.35)
        deadline = time.perf_counter() + max(0.05, wait_budget)
        while True:
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                if adapter.requires_setup_ack:
                    return PreflightResult(
                        ok=False,
                        transport=transport,
                        reason="setup_timeout",
                        detail=f"Timed out waiting for setupComplete after {timeout_s}s",
                        failed_models={spec.model: "setup_timeout"},
                        elapsed_ms=_elapsed(),
                    )
                return PreflightResult(
                    ok=True,
                    transport=transport,
                    reason="ok",
                    healthy_models=[spec.model],
                    elapsed_ms=_elapsed(),
                )
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=rem)
            except TimeoutError:
                if adapter.requires_setup_ack:
                    return PreflightResult(
                        ok=False,
                        transport=transport,
                        reason="setup_timeout",
                        detail=f"Timed out waiting for setupComplete after {timeout_s}s",
                        failed_models={spec.model: "setup_timeout"},
                        elapsed_ms=_elapsed(),
                    )
                return PreflightResult(
                    ok=True,
                    transport=transport,
                    reason="ok",
                    healthy_models=[spec.model],
                    elapsed_ms=_elapsed(),
                )
            except Exception as exc:
                return _ws_close_result(exc)

            raw_str = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
            try:
                parsed = json.loads(raw_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed, dict):
                continue

            if protocol == "openai_realtime":
                raw_type = str(parsed.get("type") or "")
                if raw_type == "session.updated":
                    return PreflightResult(
                        ok=True,
                        transport=transport,
                        reason="ok",
                        healthy_models=[spec.model],
                        elapsed_ms=_elapsed(),
                    )
                if raw_type == "session.created":
                    # Wait for session.updated or an error/close frame rather than accepting initial greeting.
                    continue

            for ev in adapter.parse_inbound(parsed):
                if isinstance(ev, _SetupCompleteEvent) and protocol != "openai_realtime":
                    return PreflightResult(
                        ok=True,
                        transport=transport,
                        reason="ok",
                        healthy_models=[spec.model],
                        elapsed_ms=_elapsed(),
                    )
                if isinstance(ev, _FatalErrorEvent):
                    return PreflightResult(
                        ok=False,
                        transport=transport,
                        reason=ev.stop_reason,
                        detail=scrub_secrets(ev.message, secrets=secrets),
                        failed_models={spec.model: ev.stop_reason},
                        elapsed_ms=_elapsed(),
                    )
                if isinstance(ev, _TransientErrorEvent):
                    reason = scrub_secrets(ev.code.strip(), secrets=secrets) or "protocol_error"
                    return PreflightResult(
                        ok=False,
                        transport=transport,
                        reason=reason,
                        detail=scrub_secrets(ev.message, secrets=secrets),
                        failed_models={spec.model: reason},
                        elapsed_ms=_elapsed(),
                    )
    finally:
        await _close_ws_bounded(ws, timeout=1.0)


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


class Evidence:
    def __init__(self, folder: Path):
        self.folder = folder
        self.started = monotonic_ms()
        self.out = (folder / "events.jsonl").open("x")
        self.plans: list[float] = []
        self.models: Counter[str] = Counter()
        self.errors: Counter[str] = Counter()
        self.requests = self.reused = self.frames = 0

    def __call__(self, event: dict[str, Any]) -> None:
        row = {**event, "at_ms": round(event.get("at_ms", monotonic_ms()) - self.started, 2)}
        if row["event"] == "observation":
            self.frames += 1
            for key in ("jpeg", "strip"):
                data = row.pop(key, None)
                if data:
                    name = f"{self.frames:04d}-{key}.jpg"
                    (self.folder / name).write_bytes(data)
                    row[key] = name
        if row["event"] == "plan" and row["ok"]:
            self.plans.append(row["latency_ms"])
        if row["event"] == "request":
            self.requests += 1
            self.reused += int(row.get("connection_reused", False))
            self.models[row.get("model") or "unreported"] += 1
        if row["event"] == "live_connect":
            self.requests += 1
            self.models[row.get("model") or "unreported"] += 1
        if row["event"] == "failure":
            self.errors[row["reason"]] += 1
        self.out.write(json.dumps(row, allow_nan=False) + "\n")
        if row["event"] != "input":
            self.out.flush()


class RecordedSeat(NativeWaylandClient):
    def __init__(self, env, trace):
        super().__init__(env=env)
        self.trace = trace
        self.xy = None

    async def move_abs(self, x, y):
        await super().move_abs(x, y)
        self.xy = [x, y]
        self.trace(dict(event="input", kind="move", xy=self.xy))

    async def button(self, name, down):
        await super().button(name, down)
        self.trace(dict(event="input", kind="button", name=name, down=down, xy=self.xy))

    async def key(self, evdev_code, down):
        await super().key(evdev_code, down)
        self.trace(dict(event="input", kind="key", code=evdev_code, down=down))

    async def scroll(self, dx, dy):
        await super().scroll(dx, dy)
        self.trace(dict(event="input", kind="scroll", dx=dx, dy=dy))


async def prepare(page, audio, url, standalone, folder):
    # Probe only silence on about:blank, before loading the benchmark.
    await page.goto("about:blank")
    await page.evaluate("""() => {
        const ctx = window.testAudio = new AudioContext();
        const n = ctx.createConstantSource(); n.offset.value = 0;
        n.connect(ctx.destination); n.start(); return ctx.resume();
    }""")
    for _ in range(24):
        await asyncio.sleep(.12)
        proof = audio.graph.check(audio.sink_name)
        if proof["streams"] and audio.samples_captured:
            break
    else:
        raise RuntimeError("silent_playback_probe_failed")
    await page.goto(url, wait_until="domcontentloaded")
    await page.locator("#agentGuide").click(timeout=12000)
    prompt = await page.locator("#prompt").input_value(timeout=5000)
    if not prompt or len(prompt) > 5000:
        raise RuntimeError("unexpected_prompt")
    (folder / "prompt.txt").write_text(prompt)
    if standalone:
        await page.locator("#guideClose").click()
    else:
        await page.locator("#copy").click()
        await asyncio.sleep(.55)
        if await page.locator("#close").is_visible():
            await page.locator("#close").click()
        await page.get_by_text("AI Agent", exact=False).first.wait_for(state="visible", timeout=5000)
    await asyncio.sleep(.6)
    return prompt, proof


async def export(page, standalone, folder):
    path = folder / "official.json"
    if standalone:
        # The standalone player persists the completed report instead of
        # offering the other tasks' download. Only after the agent has stopped.
        records = await page.evaluate("() => localStorage.getItem('livecua.arena.A1.runs.v1.1')")
        atomic(path, json.loads(records)[-1])
    else:
        async with page.expect_download(timeout=10000) as dl:
            await page.locator("section.result #download").click(timeout=5000)
        await (await dl.value).save_as(path)
    return json.loads(path.read_text())


async def play(planner, prompt, trace):
    while True:
        result = await planner.execute(prompt, max_rounds=36)
        if result.status in ("aborted", "user_takeover", "blocked_safety"):
            raise RuntimeError("agent_" + result.status)
        if not result.ok:
            reason = result.error.split(":", 2)[0]
            if "HTTPStatusError" in result.error:
                reason = "http_" + result.error.rsplit(":", 1)[-1]
            trace(dict(event="failure", reason=reason))
            if reason in ("http_401", "http_403"):
                raise RuntimeError("planner_authentication")
            await asyncio.sleep(5 if reason == "http_429" else 1)
        else:
            await asyncio.sleep(.25)


async def play_live(
    session: LiveOmniSession,
    prompt: str,
    trace: Evidence,
    live_stats: dict[str, Any],
    timeout_s: float,
    *,
    stop_event: asyncio.Event | None = None,
) -> None:
    deadline = time.monotonic() + max(1.0, float(timeout_s))
    consecutive_errors = 0

    def _accumulate_result(res: Any) -> None:
        live_stats["frames_sent"] = int(live_stats.get("frames_sent", 0)) + int(res.frames_sent)
        live_stats["audio_chunks_sent"] = int(live_stats.get("audio_chunks_sent", 0)) + int(res.audio_chunks_sent)
        live_stats["tool_calls"] = int(live_stats.get("tool_calls", 0)) + int(res.tool_calls)
        live_stats["barge_ins"] = int(live_stats.get("barge_ins", 0)) + int(res.barge_ins)
        live_stats["reconnects"] = int(live_stats.get("reconnects", 0)) + int(res.reconnects)
        live_stats["stop_reason"] = res.stop_reason

    def _accumulate_in_flight() -> None:
        live_stats["frames_sent"] = int(live_stats.get("frames_sent", 0)) + int(getattr(session, "_frames_sent", 0))
        live_stats["audio_chunks_sent"] = int(live_stats.get("audio_chunks_sent", 0)) + int(
            getattr(session, "_audio_chunks_sent", 0)
        )
        live_stats["tool_calls"] = int(live_stats.get("tool_calls", 0)) + int(getattr(session, "_tool_calls", 0))
        live_stats["barge_ins"] = int(live_stats.get("barge_ins", 0)) + int(getattr(session, "_barge_ins", 0))
        live_stats["reconnects"] = int(live_stats.get("reconnects", 0)) + int(getattr(session, "_reconnects", 0))

    while True:
        if stop_event is not None and stop_event.is_set():
            return
        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        recorded = False
        try:
            res = await session.run(prompt, max_duration_s=rem)
            _accumulate_result(res)
            recorded = True
        finally:
            if not recorded:
                _accumulate_in_flight()
                live_stats["stop_reason"] = (
                    "aborted" if (stop_event is not None and stop_event.is_set()) else "cancelled"
                )

        if res.stop_reason in ("auth_error", "quota_exhausted"):
            trace(dict(event="failure", reason=res.stop_reason))
            raise RuntimeError(f"live_{res.stop_reason}")
        if res.stop_reason == "aborted":
            return
        if res.stop_reason == "timeout":
            break
        if res.stop_reason == "done":
            consecutive_errors = 0
            if stop_event is not None and stop_event.is_set():
                return
            await asyncio.sleep(0.25)
            continue

        trace(dict(event="failure", reason=res.stop_reason or "live_error"))
        consecutive_errors += 1
        if consecutive_errors >= 3:
            raise RuntimeError(f"live_{res.stop_reason or 'error'}")
        if stop_event is not None and stop_event.is_set():
            return
        await asyncio.sleep(1.0)


async def compete(page, client, runner, prompt, trace, standalone, audio, timeout, *, live_stats=None):
    # No browser state reaches play(). Only the official terminal UI ends a run.
    selector = "#results.show" if standalone else "section.result #download"
    stop_event = asyncio.Event()
    terminal = asyncio.create_task(page.locator(selector).wait_for(state="visible", timeout=0))
    if isinstance(runner, LiveOmniSession):
        stats_dict = live_stats if live_stats is not None else {}
        agent = asyncio.create_task(
            play_live(runner, prompt, trace, stats_dict, timeout, stop_event=stop_event)
        )
    else:
        agent = asyncio.create_task(play(runner, prompt, trace))
    start = time.monotonic()
    try:
        while True:
            remaining = timeout - (time.monotonic() - start)
            if remaining <= 0:
                return False
            done, _ = await asyncio.wait(
                [agent, terminal],
                timeout=min(3.0, remaining),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if terminal in done:
                try:
                    await terminal
                except Exception as exc:
                    if live_stats is not None:
                        live_stats["stop_reason"] = f"terminal_wait_error:{type(exc).__name__}"
                    raise
                return True
            if agent in done:
                await agent
                return terminal.done() and not terminal.cancelled() and terminal.exception() is None
            audio.graph.check(audio.sink_name)
            if audio._proc.poll() is not None:
                raise RuntimeError("recorder_exited")
    finally:
        stop_event.set()
        runner.abort()
        if isinstance(runner, LiveOmniSession) and not agent.done():
            with contextlib.suppress(TimeoutError, Exception):
                await asyncio.wait_for(asyncio.shield(agent), timeout=2.0)
        for job in (terminal, agent):
            if not job.done():
                job.cancel()
        await asyncio.gather(terminal, agent, return_exceptions=True)
        with contextlib.suppress(Exception):
            await client.release_all()


async def run_one(args, port, code, *, preflight_summary: dict[str, Any] | None = None):
    folder = args.out_dir / code
    folder.mkdir()
    trace = Evidence(folder)
    transport = str(getattr(args, "transport", "http") or "http")
    use_gpu = _resolve_use_gpu(getattr(args, "use_gpu", None))
    row: dict[str, Any] = dict(
        code=code,
        task=TASKS[code],
        status="failed",
        score=None,
        complete=False,
        manifest=digest(args.out_dir / "manifest.json"),
        started=datetime.now(UTC).isoformat(),
        transport=transport,
        use_gpu=use_gpu,
    )
    if preflight_summary is not None:
        row["preflight"] = preflight_summary
    live_stats: dict[str, Any] = {
        "frames_sent": 0,
        "audio_chunks_sent": 0,
        "tool_calls": 0,
        "barge_ins": 0,
        "reconnects": 0,
        "stop_reason": "",
    }
    manager = SeatManager()
    client = audio = None
    finished = False
    started = time.monotonic()
    stage = "seat"
    try:
        seat = manager.create(
            SeatConfig(width=args.width, height=args.height, enable_atspi=False, use_gpu=use_gpu)
        )["handle"]
        row["use_gpu"] = bool(seat.drm_render_node)
        stage = "audio"
        audio = SeatAudioTranscriber(seat.seat_id, partial_interval_s=.65)
        status = audio.start()
        if not status["ok"]:
            raise RuntimeError(status["error"].split(":")[0])
        seat.env.update(audio.env_overrides)
        seat.env.update(HOME=str(seat.runtime_dir), XDG_CONFIG_HOME=str(seat.runtime_dir / "config"))
        stage = "browser"
        boot = SeatAppLauncher().launch_chromium(seat, extra_args=[
            "--autoplay-policy=no-user-gesture-required", "--start-fullscreen",
            "--no-proxy-server", "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1", "--test-type",
        ])
        if not boot["ok"]:
            raise RuntimeError("no_chromium")
        client = RecordedSeat(seat.env, trace)
        if not (await client.start()).get("ok"):
            raise RuntimeError("no_wayland")
        standalone = code == "A1"
        url = f"http://127.0.0.1:{port}/" + (
            "cups.html?lang=en&role=agent" if standalone else f"index.html?lang=en#{TASKS[code]}"
        )
        stage = "prepare"
        api_key = os.environ.get(args.planner_key_env, "") if args.planner_key_env else ""
        async with async_playwright() as pw:
            br = await pw.chromium.connect_over_cdp(boot["cdp_url"])
            page = br.contexts[0].pages[0]
            prompt, row["audio"] = await prepare(page, audio, url, standalone, folder)
            await client.move_abs(5, args.height // 2)
            await asyncio.sleep(.3)
            initial = await client.capture(888800, 1, scale=1, quality=88, overlay_cursor=False)
            (folder / "initial.jpg").write_bytes(initial.jpeg_bytes)
            stage = "play"
            if transport in ("live-gemini", "live-openai"):
                actor = FastActor(
                    client,
                    safety=ActionSafetyGuard(review_mode="block"),
                    pointing_url=args.pointing_url,
                    use_fast_ocr=True,
                    takeover_policy="off",
                    privacy_masking=False,
                    audio_source=audio,
                )
                live_cfg = LiveOmniConfig(
                    protocol="gemini_live" if transport == "live-gemini" else "openai_realtime",
                    url=_resolve_live_url(args),
                    model=_resolve_model(transport, args.planner_model),
                    api_key=api_key,
                    max_duration_s=float(args.task_timeout),
                )
                session = LiveOmniSession(
                    actor,
                    live_cfg,
                    audio_transcriber=audio,
                    trace_fn=trace,
                )
                try:
                    print(
                        f"{code} playing ({transport}, gpu={row['use_gpu']}), "
                        f"seat ready in {time.monotonic()-started:.1f}s",
                        flush=True,
                    )
                    finished = await compete(
                        page, client, session, prompt, trace, standalone, audio,
                        args.task_timeout, live_stats=live_stats,
                    )
                finally:
                    await session.close()
            else:
                async with ChunkPlanner(
                    client, planner_url=args.planner_url, planner_cli="off", planner_model=args.planner_model,
                    planner_fallback_models=args.planner_fallbacks,
                    planner_api_key=api_key,
                    pointing_url=args.pointing_url, context_digest_fn=None, takeover_policy="off",
                    privacy_masking=False, enable_visual_stream=True, audio_source=audio, realtime=True,
                    trace_fn=trace, stream_http=args.stream, max_in_prefix_images=2, max_prefix_turns=6,
                ) as planner:
                    print(
                        f"{code} playing ({transport}, gpu={row['use_gpu']}), "
                        f"seat ready in {time.monotonic()-started:.1f}s",
                        flush=True,
                    )
                    finished = await compete(page, client, planner, prompt, trace, standalone, audio, args.task_timeout)
            stage = "export"
            await page.screenshot(path=str(folder / "final.jpg"), type="jpeg", quality=90)
            if finished:
                row.update(check_export(code, await export(page, standalone, folder)))
                row["status"] = "scored"
            else:
                row["status"] = "timeout"
            await br.close()
    except Exception as exc:
        row["failure_stage"] = stage
        row["error"] = type(exc).__name__
        import traceback
        print(code, stage, type(exc).__name__, traceback.extract_tb(exc.__traceback__)[-1].lineno,
              str(exc).splitlines()[0][:110] if isinstance(exc, (ValueError, RuntimeError)) else "", flush=True)
    finally:
        if client:
            with contextlib.suppress(Exception):
                await client.close()
        manager.stop_all()
        if audio:
            row.update(utterances=audio.utterances_transcribed, dropped=audio.dropped_utterances,
                       decode_errors=audio.decode_errors, samples=audio.samples_captured,
                       dsp_events=len(audio.dsp.since()) if audio.dsp else 0)
            audio.close()
        trace.out.close()
    if transport in ("live-gemini", "live-openai"):
        row.update(live_stats)
    row.update(elapsed_s=round(time.monotonic() - started, 2), plan_ms=trace.plans, requests=trace.requests,
               connections_reused=trace.reused, models=dict(trace.models), errors=dict(trace.errors),
               hashes={p.name: digest(p) for p in sorted(folder.iterdir()) if p.is_file()})
    atomic(folder / "result.json", row)
    print(f"{code} {row['status']} score={row['score']} complete={row['complete']} "
          f"rounds={row.get('rounds')} elapsed={row['elapsed_s']}s calls={row['requests']} errs={row['errors']}", flush=True)
    return row


def revision(where):
    return subprocess.check_output(["git", "-C", str(where), "rev-parse", "HEAD"], text=True, timeout=15).strip()


def _manifest_for_resume_compare(data: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in data.items() if k != "preflight"}


def initialize(args, *, preflight: PreflightResult | None = None):
    folder, arena = args.out_dir, args.arena_dir
    folder.mkdir(parents=True, exist_ok=True)
    scripts = [Path(__file__), Path(__file__).with_name("arena_proof.py")]
    sources = [*sorted((PROJECT / "seatbox").rglob("*.py")), *scripts]
    sources = {str(p.relative_to(PROJECT)): digest(p) for p in sources}
    transport = str(getattr(args, "transport", "http") or "http")
    use_gpu = _resolve_use_gpu(getattr(args, "use_gpu", None))
    live_url = _resolve_live_url(args)
    manifest: dict[str, Any] = dict(
        tasks=args.tasks,
        agent_commit=revision(PROJECT),
        code=sources,
        native_sha256=digest(find_wl_binary()[0]),
        arena_commit=revision(arena),
        arena_tree={str(p.relative_to(arena)): digest(p) for p in sorted(arena.rglob("*")) if p.is_file()},
        reference_sha256=digest(arena / "README.md"),
        width=args.width,
        height=args.height,
        chromium=subprocess.check_output([args.chromium, "--version"], text=True, timeout=15).strip(),
        timeout=args.task_timeout,
        model=_resolve_model(transport, args.planner_model),
        fallback_models=list(args.planner_fallbacks),
        stream=args.stream,
        planner_host=_safe_url_host(args.planner_url) if args.planner_url else None,
        transport=transport,
        use_gpu=use_gpu,
        live_host=_safe_url_host(live_url) if (transport != "http" and live_url) else None,
        preflight_check=bool(getattr(args, "preflight_check", True)),
    )
    if preflight is not None:
        manifest["preflight"] = preflight.to_dict()
    target = folder / "manifest.json"
    if target.exists():
        existing = json.loads(target.read_text())
        if not args.resume or _manifest_for_resume_compare(existing) != _manifest_for_resume_compare(manifest):
            raise ValueError("Use a fresh output directory or --resume with identical code and settings")
    else:
        if any(folder.iterdir()):
            raise ValueError("Output directory not empty")
        shutil.copyfile(arena / "README.md", folder / "reference.md")
        atomic(target, manifest)


def _record_preflight_failure(args: Any, preflight: PreflightResult) -> None:
    folder = Path(args.out_dir)
    target = folder / "manifest.json"
    if target.exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        return
    transport = str(getattr(args, "transport", "http") or "http")
    use_gpu = _resolve_use_gpu(getattr(args, "use_gpu", None))
    live_url = _resolve_live_url(args)
    payload: dict[str, Any] = {
        "status": "preflight_failed",
        "tasks": list(args.tasks),
        "transport": transport,
        "use_gpu": use_gpu,
        "model": _resolve_model(transport, args.planner_model),
        "fallback_models": list(args.planner_fallbacks),
        "planner_host": _safe_url_host(args.planner_url) if args.planner_url else None,
        "live_host": _safe_url_host(live_url) if (transport != "http" and live_url) else None,
        "preflight": preflight.to_dict(),
    }
    atomic(target, payload)


async def main_async(args):
    prev_chromium = os.environ.get("SEATBOX_CHROMIUM_BIN")
    os.environ["SEATBOX_CHROMIUM_BIN"] = args.chromium
    try:
        return await _main_async_inner(args)
    finally:
        if prev_chromium is None:
            os.environ.pop("SEATBOX_CHROMIUM_BIN", None)
        else:
            os.environ["SEATBOX_CHROMIUM_BIN"] = prev_chromium


async def _main_async_inner(args):
    transport = str(getattr(args, "transport", "http") or "http")
    preflight: PreflightResult | None = None
    if getattr(args, "preflight_check", True):
        api_key = os.environ.get(args.planner_key_env, "") if args.planner_key_env else ""
        preflight = await run_preflight_check(
            transport=transport,
            planner_url=args.planner_url,
            live_url=_resolve_live_url(args),
            planner_model=_resolve_model(transport, args.planner_model),
            planner_fallbacks=args.planner_fallbacks,
            api_key=api_key,
        )
        if not preflight.ok:
            _record_preflight_failure(args, preflight)
            print(json.dumps({"ok": False, "stage": "preflight", "preflight": preflight.to_dict()}), flush=True)
            return 1

    initialize(args, preflight=preflight)
    preflight_summary = preflight.to_dict() if preflight is not None else {"ok": True, "transport": transport, "reason": "skipped"}
    handler = functools.partial(Quiet, directory=str(args.arena_dir))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for code in args.tasks:
                if (args.out_dir / code / "result.json").is_file():
                    verify_task(args.out_dir, code)
                    continue
                if (args.out_dir / code).exists():
                    raise RuntimeError(f"Preserve incomplete {code} before resuming")
                row = await run_one(args, server.server_address[1], code, preflight_summary=preflight_summary)
                atomic(args.out_dir / "summary.json", summarize(args.out_dir))
                if row.get("failure_stage") in ("seat", "audio", "browser", "prepare"):
                    break
        finally:
            server.shutdown()
            thread.join(2)
    summary = summarize(args.out_dir)
    atomic(args.out_dir / "summary.json", summary)
    print({k: v for k, v in summary.items() if k != "tasks"})
    return int(bool(summary["missing"]))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arena-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tasks", default=",".join(TASKS), help="comma-separated IDs or task names")
    ap.add_argument("--transport", choices=TRANSPORTS, default="http",
                    help="Planner transport: http (ChunkPlanner), live-gemini, or live-openai")
    ap.add_argument("--live-url", default="", help="Optional WebSocket URL override for live transports")
    ap.add_argument("--planner-url", default="", help="OpenAI-compatible vision API (or WS URL for live transports)")
    ap.add_argument("--planner-model", default="")
    ap.add_argument("--planner-fallbacks", default="", help="comma-separated fallback vision models on 429/502")
    ap.add_argument("--planner-key-env", default="SEATBOX_API_KEY")
    ap.add_argument("--pointing-url", default="http://127.0.0.1:11480")
    ap.add_argument("--chromium", default=shutil.which("chromium"))
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=800)
    ap.add_argument("--task-timeout", type=int, default=1200)
    gpu_grp = ap.add_mutually_exclusive_group()
    gpu_grp.add_argument("--gpu", dest="use_gpu", action="store_true", default=None,
                         help="Force hardware GPU DRM render node for headless seats")
    gpu_grp.add_argument("--swiftshader", dest="use_gpu", action="store_false",
                         help="Force SwiftShader software rendering for headless seats")
    ap.add_argument("--preflight-check", action=argparse.BooleanOptionalAction, default=True,
                    help="Probe endpoint quota/auth before launching any headless seats (default: enabled)")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--resume", action="store_true")
    return ap


def main(argv: list[str] | None = None):
    ap = build_parser()
    args = ap.parse_args(argv)
    args.planner_fallbacks = [m.strip() for m in args.planner_fallbacks.split(",") if m.strip()]
    names = {v: k for k, v in TASKS.items()}
    args.tasks = [names.get(x.strip().lower(), x.strip().upper()) for x in args.tasks.split(",")]
    if len(set(args.tasks)) != len(args.tasks) or not all(c in TASKS for c in args.tasks):
        ap.error("unknown or duplicate task")
    if args.task_timeout <= 0:
        ap.error("provide a positive deadline")
    if args.transport == "http" and (not args.planner_url or not args.planner_model):
        ap.error("provide explicit --planner-url and --planner-model for http transport")
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
