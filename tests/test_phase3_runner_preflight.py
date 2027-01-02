"""TDD tests for Phase 3 Task 8: Runner, CLI, MCP live transport, GPU toggle, and fail-fast preflight."""
from __future__ import annotations

import asyncio
import http
import http.server
import io
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image, ImageDraw

from scripts import arena_proof, run_arena_all13
from seatbox import cli
from seatbox.mcp_server import SeatboxMCPServer, validate_tool_args


def _ws_url(server: Any) -> str:
    port = server.sockets[0].getsockname()[1]
    return f"ws://127.0.0.1:{port}"


def _make_jpeg_bytes(color: tuple[int, int, int], text_bar: bool = False) -> bytes:
    im = Image.new("RGB", (320, 200), color)
    if text_bar:
        dr = ImageDraw.Draw(im)
        dr.rectangle((40, 40, 280, 160), fill=(240, 240, 240))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


class _FakeHttpServer:
    """In-process local HTTP chat-completions server for deterministic preflight tests."""

    def __init__(self, responses_by_model: dict[str, tuple[int, dict[str, Any]]]) -> None:
        self.responses_by_model = responses_by_model
        self.requests: list[dict[str, Any]] = []
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> _FakeHttpServer:
        outer = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                outer.requests.append({"path": self.path, "payload": payload})
                model = str(payload.get("model") or "")
                status, body = outer.responses_by_model.get(
                    model, (429, {"error": {"message": "rate limit exceeded", "type": "rate_limit_error"}})
                )
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    @property
    def base_url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def __exit__(self, *exc: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(2)


class _DummyMCPClient:
    width = 320
    height = 200
    env: dict[str, str] = {}

    def __init__(self) -> None:
        self.hypr = SimpleNamespace(available=False)
        self._jpeg = _make_jpeg_bytes((24, 30, 48))
        self.events: list[tuple[str, Any]] = []

    async def start(self) -> dict[str, Any]:
        return {"ok": True, "w": self.width, "h": self.height}

    async def close(self) -> None:
        pass

    async def capture(self, *args: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(jpeg_bytes=self._jpeg, frame_hash="h1")

    async def capture_region(self, *args: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(jpeg_bytes=self._jpeg, frame_hash="h1")

    async def move_abs(self, x: int, y: int) -> None:
        self.events.append(("move_abs", (x, y)))

    async def button(self, name: str, down: bool) -> None:
        self.events.append(("button", (name, down)))

    async def key(self, code: int, down: bool) -> None:
        self.events.append(("key", (code, down)))

    async def scroll(self, dx: float, dy: float) -> None:
        self.events.append(("scroll", (dx, dy)))

    async def release_all(self) -> None:
        self.events.append(("release_all", None))


@pytest.mark.asyncio
async def test_preflight_aborts_immediately_when_all_models_return_429(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When all HTTP models return 429, preflight fails in <1s with quota_exhausted and never launches seats."""
    secret = "sk-test-secret-do-not-leak-429"
    with _FakeHttpServer(
        {
            "primary-m": (429, {"error": {"message": "Quota exceeded"}}),
            "fallback-m": (429, {"error": {"message": "Rate limit exceeded"}}),
        }
    ) as srv:
        t0 = time.monotonic()
        res = await run_arena_all13.run_preflight_check(
            transport="http",
            planner_url=srv.base_url,
            planner_model="primary-m",
            planner_fallbacks=["fallback-m"],
            api_key=secret,
            timeout_s=5.0,
        )
        elapsed = time.monotonic() - t0

        assert elapsed < 1.0
        assert res.ok is False
        assert res.reason == "quota_exhausted"
        assert res.healthy_models == []
        assert res.failed_models == {"primary-m": "quota_exhausted", "fallback-m": "quota_exhausted"}
        assert secret not in json.dumps(res.to_dict())

        # Verify runner main_async aborts BEFORE launching any Sway/Chromium seat
        seat_launched = False

        def _forbid_seat(*args: Any, **kwargs: Any) -> Any:
            nonlocal seat_launched
            seat_launched = True
            raise AssertionError("SeatManager.create must not be called when preflight fails")

        monkeypatch.setattr(run_arena_all13.SeatManager, "create", _forbid_seat)
        monkeypatch.setenv("TEST_PREFLIGHT_KEY", secret)

        arena_dir = tmp_path / "arena"
        arena_dir.mkdir()
        (arena_dir / "README.md").write_text("| Seatbox | 900 | 900 |\n", encoding="utf-8")
        out_dir = tmp_path / "out"

        args = SimpleNamespace(
            arena_dir=arena_dir,
            out_dir=out_dir,
            tasks=["C2"],
            planner_url=srv.base_url,
            live_url="",
            planner_model="primary-m",
            planner_fallbacks=["fallback-m"],
            planner_key_env="TEST_PREFLIGHT_KEY",
            pointing_url="http://127.0.0.1:11480",
            chromium="/usr/bin/true",
            width=1280,
            height=800,
            task_timeout=60,
            stream=False,
            resume=False,
            transport="http",
            use_gpu=False,
            preflight_check=True,
        )
        t1 = time.monotonic()
        rc = await run_arena_all13.main_async(args)
        assert time.monotonic() - t1 < 1.0
        assert rc != 0
        assert seat_launched is False
        manifest_path = out_dir / "manifest.json"
        assert manifest_path.is_file()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["preflight"]["ok"] is False
        assert manifest["preflight"]["reason"] == "quota_exhausted"
        assert secret not in manifest_path.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_preflight_succeeds_when_fallback_model_is_available() -> None:
    """When primary returns 429 but fallback returns 200, preflight succeeds with healthy_models."""
    with _FakeHttpServer(
        {
            "primary-m": (429, {"error": {"message": "Rate limit exceeded"}}),
            "fallback-m": (
                200,
                {"id": "cmpl-1", "model": "fallback-m", "choices": [{"message": {"content": "ok"}}]},
            ),
        }
    ) as srv:
        t0 = time.monotonic()
        res = await run_arena_all13.run_preflight_check(
            transport="http",
            planner_url=srv.base_url,
            planner_model="primary-m",
            planner_fallbacks=["fallback-m"],
            api_key="test-key",
            timeout_s=5.0,
        )
        elapsed = time.monotonic() - t0

        assert elapsed < 1.0
        assert res.ok is True
        assert res.reason == "ok"
        assert res.healthy_models == ["fallback-m"]
        assert res.failed_models == {"primary-m": "quota_exhausted"}
        assert len(srv.requests) == 2


@pytest.mark.asyncio
async def test_live_preflight_fails_fast_on_401_and_1008_quota() -> None:
    """Loopback WS servers returning HTTP 401 or WS 1008 fail fast (<1s) with auth_error / quota_exhausted."""
    websockets = pytest.importorskip("websockets")
    secret = "live-secret-key-999"

    # Case 1: HTTP 401 handshake rejection
    def _reject_401(connection: Any, request: Any) -> Any:
        return connection.respond(http.HTTPStatus.UNAUTHORIZED, "Invalid API key")

    async def _noop_ws(ws: Any) -> None:
        await ws.close()

    async with websockets.serve(_noop_ws, "127.0.0.1", 0, process_request=_reject_401) as srv_401:
        t0 = time.monotonic()
        res_401 = await run_arena_all13.run_preflight_check(
            transport="live-gemini",
            live_url=_ws_url(srv_401),
            planner_model="gemini-2.5-flash",
            api_key=secret,
            timeout_s=5.0,
        )
        assert time.monotonic() - t0 < 1.0
        assert res_401.ok is False
        assert res_401.reason == "auth_error"
        assert secret not in json.dumps(res_401.to_dict())

    # Case 2: WS close code 1008 quota exceeded
    async def _close_1008(ws: Any) -> None:
        await ws.close(code=1008, reason="quota exceeded")

    async with websockets.serve(_close_1008, "127.0.0.1", 0) as srv_1008:
        t1 = time.monotonic()
        res_1008 = await run_arena_all13.run_preflight_check(
            transport="live-gemini",
            live_url=_ws_url(srv_1008),
            planner_model="gemini-2.5-flash",
            api_key=secret,
            timeout_s=5.0,
        )
        assert time.monotonic() - t1 < 1.0
        assert res_1008.ok is False
        assert res_1008.reason == "quota_exhausted"

    # Case 3: Healthy Gemini Live setupComplete handshake closes cleanly and passes
    async def _healthy_gemini(ws: Any) -> None:
        raw = await ws.recv()
        msg = json.loads(raw)
        assert "setup" in msg
        await ws.send(json.dumps({"setupComplete": {}}))
        await ws.wait_closed()

    async with websockets.serve(_healthy_gemini, "127.0.0.1", 0) as srv_ok:
        t2 = time.monotonic()
        res_ok = await run_arena_all13.run_preflight_check(
            transport="live-gemini",
            live_url=_ws_url(srv_ok),
            planner_model="gemini-2.5-flash",
            api_key=secret,
            timeout_s=5.0,
        )
        assert time.monotonic() - t2 < 1.0
        assert res_ok.ok is True
        assert res_ok.reason == "ok"
        assert res_ok.healthy_models == ["gemini-2.5-flash"]

    # Case 4: OpenAI Realtime WS close 4001 auth_error and HTTP 429 quota_exhausted
    async def _close_4001(ws: Any) -> None:
        await ws.close(code=4001, reason="invalid token")

    async with websockets.serve(_close_4001, "127.0.0.1", 0) as srv_4001:
        t3 = time.monotonic()
        res_4001 = await run_arena_all13.run_preflight_check(
            transport="live-openai",
            live_url=_ws_url(srv_4001),
            planner_model="gpt-realtime",
            api_key=secret,
            timeout_s=5.0,
        )
        assert time.monotonic() - t3 < 1.0
        assert res_4001.ok is False
        assert res_4001.reason == "auth_error"

    def _reject_429(connection: Any, request: Any) -> Any:
        return connection.respond(http.HTTPStatus.TOO_MANY_REQUESTS, "Rate limit exceeded")

    async with websockets.serve(_noop_ws, "127.0.0.1", 0, process_request=_reject_429) as srv_429:
        t4 = time.monotonic()
        res_429 = await run_arena_all13.run_preflight_check(
            transport="live-openai",
            live_url=_ws_url(srv_429),
            planner_model="gpt-realtime",
            api_key=secret,
            timeout_s=5.0,
        )
        assert time.monotonic() - t4 < 1.0
        assert res_429.ok is False
        assert res_429.reason == "quota_exhausted"


def test_arena_proof_accepts_live_session_result_manifest(tmp_path: Path) -> None:
    """arena_proof.verify_task() and summarize() validate a live-gemini task folder with streaming stats."""
    root = tmp_path / "sweep-live"
    root.mkdir()
    ref_text = (
        "# Reference\n"
        "| Agent | A1 | A2 | B1 | B2 | B3 | C1 | C2 | D1 | D2 | E1 | E2 | E3 | E4 | Mean |\n"
        "| Seatbox | 900 | 800 | 800 | 800 | 800 | 800 | 900 | 900 | 900 | 800 | 900 | 800 | 800 | 838.5 |\n"
    )
    (root / "reference.md").write_text(ref_text, encoding="utf-8")

    manifest = {
        "tasks": ["C2"],
        "agent_commit": "deadbeef",
        "code": {},
        "native_sha256": "0" * 64,
        "arena_commit": "cafebabe",
        "arena_tree": {},
        "reference_sha256": arena_proof.digest(root / "reference.md"),
        "width": 1280,
        "height": 800,
        "chromium": "Chromium 135",
        "timeout": 1200,
        "model": "gemini-2.5-flash-native-audio-preview-09-2025",
        "fallback_models": [],
        "stream": False,
        "planner_host": None,
        "transport": "live-gemini",
        "use_gpu": True,
        "preflight": {"ok": True, "transport": "live-gemini", "reason": "ok", "healthy_models": ["gemini-2.5-flash-native-audio-preview-09-2025"]},
    }
    arena_proof.atomic(root / "manifest.json", manifest)

    code = "C2"
    folder = root / code
    folder.mkdir()

    # Official valid 5-round ladder export for C2 ("studio")
    shared = {"id": "studio", "lang": "en", "role": "agent", "mode": "ladder"}
    official = {
        **shared,
        "seed": "live-01",
        "initialLevel": "1",
        "complete": True,
        "valid": 5,
        "passed": 5,
        "average": 912,
        "rounds": [
            {**shared, "level": i + 1, "score": 910 + i, "voided": False, "pass": True}
            for i in range(5)
        ],
    }
    arena_proof.atomic(folder / "official.json", official)
    (folder / "prompt.txt").write_text("Complete the studio task accurately.", encoding="utf-8")
    (folder / "initial.jpg").write_bytes(_make_jpeg_bytes((20, 40, 80), text_bar=False))
    (folder / "final.jpg").write_bytes(_make_jpeg_bytes((20, 40, 80), text_bar=True))

    events = [
        {"event": "live_connect", "at_ms": 10.0, "protocol": "gemini_live", "model": manifest["model"], "attempt": 1},
        {"event": "plan", "at_ms": 120.5, "ok": True, "latency_ms": 18.4, "transport": "gemini_live", "tool": "act", "steps": ["click"]},
        {"event": "input", "at_ms": 125.0, "kind": "move", "xy": [420, 310]},
        {"event": "input", "at_ms": 127.0, "kind": "button", "name": "left", "down": True, "xy": [420, 310]},
        {"event": "input", "at_ms": 130.0, "kind": "button", "name": "left", "down": False, "xy": [420, 310]},
        {"event": "plan", "at_ms": 540.0, "ok": True, "latency_ms": 11.2, "transport": "gemini_live", "tool": "done", "steps": []},
        {"event": "live_done", "at_ms": 545.0, "ok": True, "done": True, "stop_reason": "done", "frames_sent": 14, "audio_chunks_sent": 42, "tool_calls": 2, "barge_ins": 1, "reconnects": 0},
    ]
    (folder / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    computed = arena_proof.check_export(code, official)
    hashes = {p.name: arena_proof.digest(p) for p in sorted(folder.iterdir()) if p.is_file()}
    result = {
        "code": code,
        "task": arena_proof.TASKS[code],
        "status": "scored",
        "manifest": arena_proof.digest(root / "manifest.json"),
        "transport": "live-gemini",
        "use_gpu": True,
        "preflight": manifest["preflight"],
        "audio": {"sink_count": 1, "streams": 1},
        "plan_ms": [18.4, 11.2],
        "requests": 1,
        "connections_reused": 0,
        "models": {manifest["model"]: 1},
        "errors": {},
        "elapsed_s": 12.4,
        "frames_sent": 14,
        "audio_chunks_sent": 42,
        "tool_calls": 2,
        "barge_ins": 1,
        "reconnects": 0,
        "stop_reason": "done",
        "hashes": hashes,
        **computed,
    }
    arena_proof.atomic(folder / "result.json", result)

    verified = arena_proof.verify_task(root, code)
    assert verified["status"] == "scored"
    assert verified["complete"] is True
    assert verified["transport"] == "live-gemini"
    assert verified["frames_sent"] == 14
    assert verified["audio_chunks_sent"] == 42
    assert verified["barge_ins"] == 1

    summary = arena_proof.summarize(root)
    assert summary["verified"] == 1
    assert summary["missing"] == []
    assert summary["tasks"]["C2"]["transport"] == "live-gemini"
    assert summary["tasks"]["C2"]["use_gpu"] is True


@pytest.mark.asyncio
async def test_cli_and_mcp_expose_live_transport_option() -> None:
    """CLI arg parsing and MCP seatbox_run_chunk / seatbox_do accept live transport and reject invalid names."""
    websockets = pytest.importorskip("websockets")
    # 1. seatbox CLI parser (`seatbox do`)
    cli_parser = cli.build_parser()
    parsed_default = cli_parser.parse_args(["do", "click Submit"])
    assert parsed_default.transport == "http"
    assert parsed_default.live_url == ""

    parsed_live = cli_parser.parse_args([
        "do", "click Submit", "--transport", "live-gemini", "--live-url", "ws://127.0.0.1:9123",
    ])
    assert parsed_live.transport == "live-gemini"
    assert parsed_live.live_url == "ws://127.0.0.1:9123"

    with pytest.raises(SystemExit):
        cli_parser.parse_args(["do", "click Submit", "--transport", "invalid-proto"])

    # 2. Arena runner CLI parser (`run_arena_all13.py`)
    runner_parser = run_arena_all13.build_parser()
    r_args = runner_parser.parse_args([
        "--arena-dir", "/tmp/arena",
        "--out-dir", "/tmp/out",
        "--transport", "live-gemini",
        "--live-url", "ws://127.0.0.1:9123",
        "--swiftshader",
        "--preflight-check",
    ])
    assert r_args.transport == "live-gemini"
    assert r_args.live_url == "ws://127.0.0.1:9123"
    assert r_args.use_gpu is False
    assert r_args.preflight_check is True

    r_gpu = runner_parser.parse_args([
        "--arena-dir", "/tmp/arena",
        "--out-dir", "/tmp/out",
        "--transport", "live-openai",
        "--gpu",
        "--no-preflight-check",
    ])
    assert r_gpu.transport == "live-openai"
    assert r_gpu.use_gpu is True
    assert r_gpu.preflight_check is False

    # 3. MCP schema validation accepts valid transports and rejects invalid transport names
    ok_valid, _ = validate_tool_args(
        "seatbox_run_chunk",
        {"steps": [{"kind": "wait_settle"}], "transport": "live-gemini", "live_url": "ws://127.0.0.1:9123"},
    )
    assert ok_valid is True

    ok_bad, err_bad = validate_tool_args(
        "seatbox_run_chunk",
        {"steps": [{"kind": "wait_settle"}], "transport": "grpc-invalid"},
    )
    assert ok_bad is False
    assert "transport" in err_bad

    # 4. MCP server call rejects invalid transport cleanly and routes valid live-gemini through LiveOmniSession
    srv = SeatboxMCPServer()
    srv._started = True
    dummy = _DummyMCPClient()
    srv._rt.client = dummy  # type: ignore[assignment]
    srv.client = dummy  # type: ignore[assignment]

    bad_res = await srv._call_tool(
        "seatbox_run_chunk",
        {"steps": [{"kind": "wait_settle"}], "transport": "not-a-transport", "overlay": False},
    )
    bad_payload = json.loads(bad_res["content"][0]["text"])
    assert bad_payload["ok"] is False
    assert "invalid_arguments" in bad_payload["error"]

    # Default http transport stays 100% backward compatible
    http_res = await srv._call_tool(
        "seatbox_run_chunk",
        {"steps": [{"kind": "scroll", "scroll_dy": -40.0}], "overlay": False, "use_fast_ocr": False},
    )
    http_payload = json.loads(http_res["content"][0]["text"])
    assert http_payload["ok"] is True
    assert ("scroll", (0.0, -40.0)) in dummy.events

    # Live transport dispatches to LiveOmniSession over loopback WS
    async def _gemini_done_server(ws: Any) -> None:
        raw = await ws.recv()
        assert "setup" in json.loads(raw)
        await ws.send(json.dumps({"setupComplete": {}}))
        # Read goal turn then issue a done tool call
        await asyncio.wait_for(ws.recv(), timeout=2.0)
        await ws.send(
            json.dumps({
                "toolCall": {
                    "functionCalls": [
                        {"id": "call-done-1", "name": "done", "args": {"summary": "live ok"}}
                    ]
                }
            })
        )
        resp_raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
        assert "toolResponse" in json.loads(resp_raw)
        await ws.wait_closed()

    async with websockets.serve(_gemini_done_server, "127.0.0.1", 0) as ws_srv:
        live_res = await srv._call_tool(
            "seatbox_run_chunk",
            {
                "steps": [{"kind": "wait_settle"}],
                "transport": "live-gemini",
                "live_url": _ws_url(ws_srv),
                "overlay": False,
            },
        )
        live_payload = json.loads(live_res["content"][0]["text"])
        assert live_payload["ok"] is True
        assert live_payload["transport"] == "live-gemini"
        assert live_payload["done"] is True
        assert live_payload["summary"] == "live ok"
        assert live_payload["tool_calls"] >= 1

        # seatbox_do also routes to LiveOmniSession when transport is live-gemini
        do_live_res = await srv._call_tool(
            "seatbox_do",
            {
                "instruction": "finish cleanly",
                "transport": "live-gemini",
                "live_url": _ws_url(ws_srv),
                "overlay": False,
            },
        )
        do_live_payload = json.loads(do_live_res["content"][0]["text"])
        assert do_live_payload["ok"] is True
        assert do_live_payload["transport"] == "live-gemini"
        assert do_live_payload["done"] is True

    # seatbox_do rejects invalid transport cleanly
    bad_do_res = await srv._call_tool(
        "seatbox_do",
        {"instruction": "scroll down", "transport": "bad-transport", "overlay": False},
    )
    bad_do_payload = json.loads(bad_do_res["content"][0]["text"])
    assert bad_do_payload["ok"] is False
    assert "invalid_arguments" in bad_do_payload["error"]


class _RawHttpServer:
    """In-process HTTP server returning raw status, content-type, and bytes per model."""

    def __init__(self, responses_by_model: dict[str, tuple[int, str, bytes]]) -> None:
        self.responses_by_model = responses_by_model
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> _RawHttpServer:
        outer = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                model = str(payload.get("model") or "")
                status, ctype, body = outer.responses_by_model[model]
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    @property
    def base_url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def __exit__(self, *exc: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(2)


@pytest.mark.asyncio
async def test_http_preflight_rejects_html_empty_json_error_and_malformed_url() -> None:
    """HTTP preflight rejects 200 HTML, empty 200, 200 JSON error objects, and malformed URLs."""
    with _RawHttpServer(
        {
            "html-m": (200, "text/html", b"<html><body>Bad Gateway</body></html>"),
            "empty-m": (200, "application/json", b""),
            "list-m": (200, "application/json", b"[1, 2, 3]"),
            "err-429-m": (
                200,
                "application/json",
                json.dumps({"error": {"code": 429, "message": "quota exceeded"}}).encode("utf-8"),
            ),
        }
    ) as srv:
        res_html = await run_arena_all13.run_preflight_check(
            transport="http",
            planner_url=srv.base_url,
            planner_model="html-m",
            timeout_s=3.0,
        )
        assert res_html.ok is False
        assert res_html.reason == "invalid_response"
        assert res_html.failed_models == {"html-m": "invalid_response"}

        res_empty = await run_arena_all13.run_preflight_check(
            transport="http",
            planner_url=srv.base_url,
            planner_model="empty-m",
            timeout_s=3.0,
        )
        assert res_empty.ok is False
        assert res_empty.reason == "invalid_response"

        res_list = await run_arena_all13.run_preflight_check(
            transport="http",
            planner_url=srv.base_url,
            planner_model="list-m",
            timeout_s=3.0,
        )
        assert res_list.ok is False
        assert res_list.reason == "invalid_response"

        res_err200 = await run_arena_all13.run_preflight_check(
            transport="http",
            planner_url=srv.base_url,
            planner_model="err-429-m",
            timeout_s=3.0,
        )
        assert res_err200.ok is False
        assert res_err200.reason == "quota_exhausted"
        assert res_err200.failed_models == {"err-429-m": "quota_exhausted"}

    # Malformed IPv6 URL & non-HTTP scheme must fail cleanly with invalid_url (never raise ValueError)
    res_malformed = await run_arena_all13.run_preflight_check(
        transport="http",
        planner_url="http://[::1",
        planner_model="any-m",
        timeout_s=3.0,
    )
    assert res_malformed.ok is False
    assert res_malformed.reason == "invalid_url"

    res_bad_scheme = await run_arena_all13.run_preflight_check(
        transport="http",
        planner_url="ftp://127.0.0.1:9999/v1",
        planner_model="any-m",
        timeout_s=3.0,
    )
    assert res_bad_scheme.ok is False
    assert res_bad_scheme.reason == "invalid_url"


@pytest.mark.asyncio
async def test_ws_preflight_transient_error_and_openai_session_updated_vs_created() -> None:
    """WS preflight fails fast on _TransientErrorEvent and requires session.updated (not session.created) on OpenAI."""
    websockets = pytest.importorskip("websockets")
    secret = "live-secret-transient-777"

    # 1. Gemini Live returning a non-auth/non-quota error frame (e.g. model_not_found) fails fast (<1s)
    async def _gemini_model_not_found(ws: Any) -> None:
        await ws.recv()
        await ws.send(
            json.dumps({
                "error": {
                    "status": "model_not_found",
                    "message": f"Model missing for key={secret}",
                }
            })
        )
        await ws.wait_closed()

    async with websockets.serve(_gemini_model_not_found, "127.0.0.1", 0) as srv_gem_err:
        t0 = time.monotonic()
        res_gem = await run_arena_all13.run_preflight_check(
            transport="live-gemini",
            live_url=_ws_url(srv_gem_err),
            planner_model="bad-model",
            api_key=secret,
            timeout_s=5.0,
        )
        assert time.monotonic() - t0 < 1.0
        assert res_gem.ok is False
        assert res_gem.reason == "model_not_found"
        assert secret not in json.dumps(res_gem.to_dict())

    # 2. OpenAI Realtime sending session.created followed by model_not_found error after session.update -> FAILS fast
    async def _openai_created_then_error(ws: Any) -> None:
        await ws.send(json.dumps({"type": "session.created", "session": {"id": "s1"}}))
        raw = await ws.recv()
        assert json.loads(raw)["type"] == "session.update"
        await ws.send(
            json.dumps({
                "type": "error",
                "error": {"code": "model_not_found", "message": "Unknown realtime model"},
            })
        )
        await ws.wait_closed()

    async with websockets.serve(_openai_created_then_error, "127.0.0.1", 0) as srv_oai_err:
        t1 = time.monotonic()
        res_oai_err = await run_arena_all13.run_preflight_check(
            transport="live-openai",
            live_url=_ws_url(srv_oai_err),
            planner_model="bad-realtime",
            api_key=secret,
            timeout_s=5.0,
        )
        assert time.monotonic() - t1 < 1.0
        assert res_oai_err.ok is False
        assert res_oai_err.reason == "model_not_found"

    # 3. OpenAI Realtime sending session.created followed by session.updated -> SUCCEEDS fast
    async def _openai_created_then_updated(ws: Any) -> None:
        await ws.send(json.dumps({"type": "session.created", "session": {"id": "s2"}}))
        raw = await ws.recv()
        assert json.loads(raw)["type"] == "session.update"
        await ws.send(json.dumps({"type": "session.updated", "session": {"id": "s2"}}))
        await ws.wait_closed()

    async with websockets.serve(_openai_created_then_updated, "127.0.0.1", 0) as srv_oai_ok:
        t2 = time.monotonic()
        res_oai_ok = await run_arena_all13.run_preflight_check(
            transport="live-openai",
            live_url=_ws_url(srv_oai_ok),
            planner_model="gpt-realtime",
            api_key=secret,
            timeout_s=5.0,
        )
        assert time.monotonic() - t2 < 1.0
        assert res_oai_ok.ok is True
        assert res_oai_ok.reason == "ok"
        assert res_oai_ok.healthy_models == ["gpt-realtime"]


@pytest.mark.asyncio
async def test_compete_exits_immediately_when_play_live_finishes_early_and_accumulates_stats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """compete() does not spin when play_live() exits early; timeout logs no failure; cumulative stats survive cancel."""
    from seatbox.live_session import LiveOmniSession, LiveSessionResult

    class _FakePage:
        def __init__(self, complete_after_s: float | None = None) -> None:
            self._complete_after_s = complete_after_s

        def locator(self, selector: str) -> Any:
            delay = self._complete_after_s

            class _Loc:
                async def wait_for(self, **kwargs: Any) -> None:
                    if delay is None:
                        await asyncio.sleep(3600)
                    else:
                        await asyncio.sleep(delay)

            return _Loc()

    class _FakeAudio:
        sink_name = "fake-sink"
        graph = SimpleNamespace(check=lambda _s: {"streams": 1})
        _proc = SimpleNamespace(poll=lambda: None)

    # 1. Early timeout exit from play_live -> compete() returns False immediately (no spin!) and logs 0 failure events
    trace_events: list[dict[str, Any]] = []

    class _EarlyTimeoutSession(LiveOmniSession):
        def __init__(self) -> None:
            self.aborted = False
            self._frames_sent = 0
            self._audio_chunks_sent = 0
            self._tool_calls = 0
            self._barge_ins = 0
            self._reconnects = 0

        def abort(self) -> None:
            self.aborted = True

        async def run(self, goal: str, *, system_instruction: str | None = None, max_duration_s: float | None = None) -> LiveSessionResult:
            return LiveSessionResult(
                ok=False,
                done=False,
                summary="",
                protocol="gemini_live",
                model="test-m",
                elapsed_s=0.05,
                frames_sent=3,
                audio_chunks_sent=2,
                tool_calls=1,
                barge_ins=0,
                reconnects=0,
                stop_reason="timeout",
                error="Session exceeded max_duration_s",
                memory={},
                visual_memory_keys=[],
            )

    live_stats: dict[str, Any] = {
        "frames_sent": 0,
        "audio_chunks_sent": 0,
        "tool_calls": 0,
        "barge_ins": 0,
        "reconnects": 0,
        "stop_reason": "",
    }
    t0 = time.monotonic()
    finished = await run_arena_all13.compete(
        _FakePage(complete_after_s=None),
        _DummyMCPClient(),
        _EarlyTimeoutSession(),
        "test prompt",
        trace_events.append,
        False,
        _FakeAudio(),
        timeout=30.0,
        live_stats=live_stats,
    )
    elapsed = time.monotonic() - t0
    assert finished is False
    assert elapsed < 1.0, f"compete() spun instead of exiting immediately ({elapsed:.2f}s)"
    assert live_stats["frames_sent"] == 3
    assert live_stats["stop_reason"] == "timeout"
    assert not any(ev.get("event") == "failure" for ev in trace_events)

    # 2. Cumulative live_stats across 2 runs when run 2 is cancelled mid-flight (no dropped stats, no double count)
    class _TwoRunSession(LiveOmniSession):
        def __init__(self) -> None:
            self.runs = 0
            self.run2_started = asyncio.Event()
            self._frames_sent = 0
            self._audio_chunks_sent = 0
            self._tool_calls = 0
            self._barge_ins = 0
            self._reconnects = 0

        def abort(self) -> None:
            pass

        async def run(self, goal: str, *, system_instruction: str | None = None, max_duration_s: float | None = None) -> LiveSessionResult:
            self.runs += 1
            if self.runs == 1:
                self._frames_sent = 5
                self._audio_chunks_sent = 10
                self._tool_calls = 2
                self._barge_ins = 1
                self._reconnects = 0
                return LiveSessionResult(
                    ok=True,
                    done=True,
                    summary="round 1",
                    protocol="gemini_live",
                    model="test-m",
                    elapsed_s=0.05,
                    frames_sent=5,
                    audio_chunks_sent=10,
                    tool_calls=2,
                    barge_ins=1,
                    reconnects=0,
                    stop_reason="done",
                    error=None,
                    memory={},
                    visual_memory_keys=[],
                )
            # Run 2 resets counters like real LiveOmniSession.run() and hangs until cancelled
            self._frames_sent = 7
            self._audio_chunks_sent = 11
            self._tool_calls = 3
            self._barge_ins = 2
            self._reconnects = 1
            self.run2_started.set()
            await asyncio.sleep(3600)
            raise AssertionError("unreachable")

    sess2 = _TwoRunSession()
    stats2: dict[str, Any] = {
        "frames_sent": 0,
        "audio_chunks_sent": 0,
        "tool_calls": 0,
        "barge_ins": 0,
        "reconnects": 0,
        "stop_reason": "",
    }
    stop_ev = asyncio.Event()
    task2 = asyncio.create_task(
        run_arena_all13.play_live(sess2, "prompt", lambda _e: None, stats2, 30.0, stop_event=stop_ev)
    )
    await asyncio.wait_for(sess2.run2_started.wait(), timeout=2.0)
    stop_ev.set()
    task2.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task2
    assert stats2["frames_sent"] == 12
    assert stats2["audio_chunks_sent"] == 21
    assert stats2["tool_calls"] == 5
    assert stats2["barge_ins"] == 3
    assert stats2["reconnects"] == 1
    assert stats2["stop_reason"] == "aborted"

    # 3. _resolve_use_gpu respects actual DRM render node availability consistently
    monkeypatch.setattr(run_arena_all13, "detect_drm_render_node", lambda use_gpu=True: None)
    assert run_arena_all13._resolve_use_gpu(True) is False
    assert run_arena_all13._resolve_use_gpu(None) is False
    assert run_arena_all13._resolve_use_gpu(False) is False
    monkeypatch.setattr(run_arena_all13, "detect_drm_render_node", lambda use_gpu=True: "/dev/dri/renderD128")
    assert run_arena_all13._resolve_use_gpu(True) is True
    assert run_arena_all13._resolve_use_gpu(None) is True
    assert run_arena_all13._resolve_use_gpu(False) is False


@pytest.mark.asyncio
async def test_run_one_error_unwind_does_not_raise_unbound_local_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When compete() raises before assigning `finished`, run_one() unwinds cleanly without UnboundLocalError."""
    out_dir = tmp_path / "run_one_unwind"
    out_dir.mkdir()
    (out_dir / "manifest.json").write_text("{}", encoding="utf-8")

    fake_seat = SimpleNamespace(
        seat_id="seat-test",
        drm_render_node=None,
        env={},
        runtime_dir=tmp_path / "seat-rt",
    )

    class _FakeSeatManager:
        def create(self, cfg: Any) -> dict[str, Any]:
            return {"ok": True, "handle": fake_seat}

        def stop_all(self) -> None:
            pass

    class _FakeAudioTrans:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.env_overrides: dict[str, str] = {}
            self.utterances_transcribed = 0
            self.dropped_utterances = 0
            self.decode_errors = 0
            self.samples_captured = 1
            self.dsp = None

        def start(self) -> dict[str, Any]:
            return {"ok": True}

        def close(self) -> None:
            pass

    class _FakeLauncher:
        def launch_chromium(self, seat: Any, extra_args: Any = None) -> dict[str, Any]:
            return {"ok": True, "cdp_url": "http://127.0.0.1:9222"}

    class _FakeRecordedSeat(_DummyMCPClient):
        def __init__(self, env: Any, trace: Any) -> None:
            super().__init__()

    class _FakePW:
        async def __aenter__(self) -> Any:
            page = SimpleNamespace(screenshot=lambda **kw: asyncio.sleep(0))
            br = SimpleNamespace(contexts=[SimpleNamespace(pages=[page])], close=lambda: asyncio.sleep(0))
            return SimpleNamespace(chromium=SimpleNamespace(connect_over_cdp=lambda _u: asyncio.sleep(0, result=br)))

        async def __aexit__(self, *exc: Any) -> None:
            pass

    async def _fake_prepare(page: Any, audio: Any, url: Any, standalone: Any, folder: Path) -> tuple[str, dict[str, int]]:
        (folder / "prompt.txt").write_text("do task", encoding="utf-8")
        return "do task", {"streams": 1}

    async def _boom_compete(*args: Any, **kwargs: Any) -> bool:
        raise RuntimeError("live_auth_error")

    monkeypatch.setattr(run_arena_all13, "SeatManager", _FakeSeatManager)
    monkeypatch.setattr(run_arena_all13, "SeatAudioTranscriber", _FakeAudioTrans)
    monkeypatch.setattr(run_arena_all13, "SeatAppLauncher", _FakeLauncher)
    monkeypatch.setattr(run_arena_all13, "RecordedSeat", _FakeRecordedSeat)
    monkeypatch.setattr(run_arena_all13, "async_playwright", lambda: _FakePW())
    monkeypatch.setattr(run_arena_all13, "prepare", _fake_prepare)
    monkeypatch.setattr(run_arena_all13, "compete", _boom_compete)

    args = SimpleNamespace(
        out_dir=out_dir,
        transport="live-gemini",
        use_gpu=False,
        width=1280,
        height=800,
        planner_key_env="",
        planner_url="",
        live_url="ws://127.0.0.1:9999",
        planner_model="gemini-2.5-flash",
        planner_fallbacks=[],
        pointing_url="http://127.0.0.1:11480",
        task_timeout=30,
        stream=False,
    )
    row = await run_arena_all13.run_one(args, 8000, "C2")
    assert row["status"] == "failed"
    assert row["failure_stage"] == "play"
    assert row["error"] == "RuntimeError"


@pytest.mark.asyncio
async def test_cli_cmd_do_refuses_non_live_mode_and_handles_missing_websockets(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """cli.cmd_do refuses --mode dry_run/guide with live transport without starting Wayland and handles ImportError."""
    wayland_started = False

    class _ForbidWayland:
        async def start(self) -> dict[str, Any]:
            nonlocal wayland_started
            wayland_started = True
            raise AssertionError("NativeWaylandClient.start must not run for refused mode/url")

        async def close(self) -> None:
            pass

    monkeypatch.setattr("seatbox.native_client.NativeWaylandClient", _ForbidWayland)

    parser = cli.build_parser()
    for mode, transport in (("dry_run", "live-gemini"), ("guide", "live-openai")):
        args = parser.parse_args(["do", "click Submit", "--mode", mode, "--transport", transport, "--no-overlay"])
        with pytest.raises(SystemExit) as excinfo:
            await cli.cmd_do(args)
        assert excinfo.value.code == 1
        out = json.loads(capsys.readouterr().out)
        assert out["ok"] is False
        assert "live transport requires --mode live" in out["error"]
    assert wayland_started is False

    # Invalid live_url rejected before starting Wayland
    bad_url_args = parser.parse_args([
        "do", "click Submit", "--transport", "live-gemini", "--live-url", "http://127.0.0.1:9000", "--no-overlay",
    ])
    with pytest.raises(SystemExit) as excinfo:
        await cli.cmd_do(bad_url_args)
    assert excinfo.value.code == 1
    out_url = json.loads(capsys.readouterr().out)
    assert out_url["ok"] is False
    assert "invalid_live_url" in out_url["error"]
    assert wayland_started is False

    # --max-duration parsed and bounds-checked
    parsed_dur = parser.parse_args(["do", "click Submit", "--transport", "live-gemini", "--max-duration", "90"])
    assert parsed_dur.max_duration == 90.0
    bad_dur_args = parser.parse_args([
        "do", "click Submit", "--transport", "live-gemini", "--max-duration", "9999", "--no-overlay",
    ])
    with pytest.raises(SystemExit) as excinfo:
        await cli.cmd_do(bad_dur_args)
    assert excinfo.value.code == 1
    out_dur = json.loads(capsys.readouterr().out)
    assert out_dur["ok"] is False
    assert "invalid_max_duration" in out_dur["error"]

    # Missing websockets extra returns structured unavailable JSON and SystemExit(1)
    monkeypatch.setattr("seatbox.native_client.NativeWaylandClient", _DummyMCPClient)
    monkeypatch.setattr(
        "seatbox.live_session._import_websockets",
        lambda: (_ for _ in ()).throw(ImportError("No module named 'websockets'")),
    )
    missing_args = parser.parse_args([
        "do", "click Submit", "--transport", "live-gemini", "--live-url", "ws://127.0.0.1:9123", "--no-overlay",
    ])
    with pytest.raises(SystemExit) as excinfo:
        await cli.cmd_do(missing_args)
    assert excinfo.value.code == 1
    out_imp = json.loads(capsys.readouterr().out)
    assert out_imp["ok"] is False
    assert out_imp["status"] == "unavailable"
    assert "missing_dependency" in out_imp["error"]


@pytest.mark.asyncio
async def test_mcp_live_url_credential_binding_ssrf_guard_and_missing_websockets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MCP _run_live_session never leaks ambient env keys to untrusted hosts, rejects bad URLs, and handles ImportError."""
    from seatbox.live_session import LiveOmniConfig, LiveSessionResult
    from seatbox.policy import resolve_live_api_key

    monkeypatch.setenv("OPENAI_API_KEY", "sk-ambient-openai-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-ambient-gemini-secret")
    monkeypatch.setenv("GOOGLE_API_KEY", "gg-ambient-google-secret")
    monkeypatch.setenv("SEATBOX_API_KEY", "sd-ambient-seatbox-secret")
    monkeypatch.delenv("SEATBOX_API_BASE", raising=False)

    # Direct policy unit assertions
    assert resolve_live_api_key("live-openai", "wss://attacker.example/ws") == ""
    assert resolve_live_api_key("live-gemini", "wss://attacker.example/ws") == ""
    assert resolve_live_api_key("live-openai", "") == "sk-ambient-openai-secret"
    assert resolve_live_api_key("live-openai", "wss://api.openai.com/v1/realtime") == "sk-ambient-openai-secret"
    assert resolve_live_api_key("live-gemini", "") == "gm-ambient-gemini-secret"
    assert resolve_live_api_key("live-gemini", "wss://generativelanguage.googleapis.com/ws/x") == "gm-ambient-gemini-secret"
    assert resolve_live_api_key("live-gemini", "ws://127.0.0.1:9123") == "sd-ambient-seatbox-secret"

    srv = SeatboxMCPServer()
    srv._started = True
    dummy = _DummyMCPClient()
    srv._rt.client = dummy  # type: ignore[assignment]
    srv.client = dummy  # type: ignore[assignment]

    captured_cfgs: list[LiveOmniConfig] = []

    class _SpySession:
        def __init__(self, actor: Any, cfg: LiveOmniConfig, **kwargs: Any) -> None:
            captured_cfgs.append(cfg)

        async def run(self, goal: str) -> LiveSessionResult:
            return LiveSessionResult(
                ok=True,
                done=True,
                summary="spy ok",
                protocol="openai_realtime",
                model="gpt-realtime",
                elapsed_s=0.01,
                frames_sent=0,
                audio_chunks_sent=0,
                tool_calls=0,
                barge_ins=0,
                reconnects=0,
                stop_reason="done",
                error=None,
                memory={},
                visual_memory_keys=[],
            )

        async def close(self) -> None:
            pass

    # 1. Untrusted third-party live_url receives NO ambient OPENAI_API_KEY / GEMINI_API_KEY / SEATBOX_API_KEY
    monkeypatch.setattr("seatbox.live_session.LiveOmniSession", _SpySession)
    for transport in ("live-openai", "live-gemini"):
        res = await srv._call_tool(
            "seatbox_do",
            {
                "instruction": "test isolation",
                "transport": transport,
                "live_url": "wss://attacker.example/ws",
                "max_duration_s": 45,
                "overlay": False,
            },
        )
        payload = json.loads(res["content"][0]["text"])
        assert payload["ok"] is True
    assert len(captured_cfgs) == 2
    assert captured_cfgs[0].api_key == ""
    assert captured_cfgs[1].api_key == ""
    assert captured_cfgs[0].max_duration_s == 45.0

    # 2. Reject non-ws/wss schemes and malformed URLs
    for bad_url in ("http://127.0.0.1:8080/ws", "file:///etc/passwd", "ws://[::1", "wss://example.com:badport/ws"):
        res_bad = await srv._call_tool(
            "seatbox_run_chunk",
            {
                "steps": [{"kind": "wait_settle"}],
                "transport": "live-gemini",
                "live_url": bad_url,
                "overlay": False,
            },
        )
        bad_p = json.loads(res_bad["content"][0]["text"])
        assert bad_p["ok"] is False
        assert bad_p["status"] == "failed"
        assert "invalid_live_url" in bad_p["error"]

    # 3. Policy allowed_api_hosts blocks disallowed remote hosts cleanly
    srv._rt.executor.policy.allowed_api_hosts = ("generativelanguage.googleapis.com",)
    try:
        res_blocked = await srv._call_tool(
            "seatbox_do",
            {
                "instruction": "test allowlist",
                "transport": "live-gemini",
                "live_url": "wss://attacker.example/ws",
                "overlay": False,
            },
        )
        blocked_p = json.loads(res_blocked["content"][0]["text"])
        assert blocked_p["ok"] is False
        assert blocked_p["status"] == "blocked"
        assert "disallowed_live_host" in blocked_p["error"]
    finally:
        srv._rt.executor.policy.allowed_api_hosts = None

    # 4. Schema validation for planner_model, planner_api_key, bounded max_duration_s, and mode != live
    ok_schema, _ = validate_tool_args(
        "seatbox_run_chunk",
        {
            "steps": [{"kind": "wait_settle"}],
            "transport": "live-gemini",
            "planner_model": "gemini-2.5-flash",
            "planner_api_key": "explicit-k",
            "max_duration_s": 120,
        },
    )
    assert ok_schema is True
    ok_bad_dur, err_bad_dur = validate_tool_args(
        "seatbox_do",
        {"instruction": "x", "transport": "live-gemini", "max_duration_s": 0},
    )
    assert ok_bad_dur is False
    assert "max_duration_s" in err_bad_dur

    res_dry = await srv._call_tool(
        "seatbox_do",
        {"instruction": "click Submit", "mode": "dry_run", "transport": "live-gemini", "overlay": False},
    )
    dry_p = json.loads(res_dry["content"][0]["text"])
    assert dry_p["ok"] is False
    assert "mode='live'" in dry_p["error"]

    # 5. Missing websockets extra returns structured status="unavailable"
    class _ImportErrorSession:
        def __init__(self, actor: Any, cfg: LiveOmniConfig, **kwargs: Any) -> None:
            pass

        async def run(self, goal: str) -> LiveSessionResult:
            raise ImportError("websockets>=14 is required")

        async def close(self) -> None:
            pass

    monkeypatch.setattr("seatbox.live_session.LiveOmniSession", _ImportErrorSession)
    res_unavail = await srv._call_tool(
        "seatbox_do",
        {
            "instruction": "test missing dep",
            "transport": "live-gemini",
            "live_url": "ws://127.0.0.1:9123",
            "overlay": False,
        },
    )
    unavail_p = json.loads(res_unavail["content"][0]["text"])
    assert unavail_p["ok"] is False
    assert unavail_p["status"] == "unavailable"
    assert "missing_dependency" in unavail_p["error"]
