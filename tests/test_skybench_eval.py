"""Unit tests for the standalone SkyBench runners (no browser or network required)."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import benchmarks.skybench_eval as sb_eval
from benchmarks.skybench_eval import _load_skybench, _run_one_seed, build_parser as build_eval_parser
from benchmarks.skybench_runner import build_parser as build_runner_parser


class _FakeRun:
    def __init__(self, _data: Any) -> None:
        self.token = "tok123"
        self.loaded = threading.Event()
        self.loaded.set()
        self.done = threading.Event()
        self.lock = threading.Lock()
        self.began: float | None = None
        self.ended: float | None = None
        self.answer: dict[str, Any] | None = None
        self.events: list[str] = []

    def start(self) -> None:
        self.began = time.monotonic()


class _FakeServer:
    server_port = 49152

    def serve_forever(self) -> None:
        return None

    def shutdown(self) -> None:
        return None

    def server_close(self) -> None:
        return None


class _FakeSkybench:
    FORMAT = "skybench-1"

    def __init__(self, run_ref: list[_FakeRun], *, limit_seconds: int = 10) -> None:
        self._run_ref = run_ref
        self._limit_seconds = limit_seconds

    def load(self, _challenge: str) -> tuple[dict[str, Any], Any, str, str]:
        info = {
            "limit_seconds": self._limit_seconds,
            "max_steps": 5,
            "prompt": "Fill the form",
            "sentence_fields": (),
            "hard_fields": (),
        }
        return info, lambda _seed: ({}, {"name": "Alice"}), "<html></html>", "deadbeef"

    def Run(self, data: Any) -> _FakeRun:  # noqa: N802
        r = _FakeRun(data)
        self._run_ref.append(r)
        return r

    def make_server(self, _run: _FakeRun, _page: str) -> _FakeServer:
        return _FakeServer()

    def machine(self) -> str:
        return "test-machine"

    def grade(self, expected: dict[str, Any], answer: dict[str, Any] | None, _sentence: Any) -> dict[str, bool]:
        if answer is None:
            return {k: False for k in expected}
        return {k: answer.get(k) == v for k, v in expected.items()}

    def score(self, checks: dict[str, bool]) -> float:
        if not checks:
            return 0.0
        return round(100.0 * sum(1 for v in checks.values() if v) / len(checks), 1)


def _install_fake_env(monkeypatch: pytest.MonkeyPatch, planner_factory: Any) -> dict[str, Any]:
    state: dict[str, Any] = {"stopped": [], "closed": [], "planner_closed": 0}

    class _FakeSeatManager:
        def create(self, _cfg: Any) -> dict[str, Any]:
            return {"handle": SimpleNamespace(seat_id="seat-1", env={}, runtime_dir=Path("/tmp/sb-seat-test"))}

        def stop(self, seat_id: str) -> dict[str, Any]:
            state["stopped"].append(seat_id)
            return {"ok": True}

    class _FakeLauncher:
        def launch_chromium(self, _seat: Any, url: str, extra_args: list[str]) -> dict[str, Any]:
            assert url.startswith("http://127.0.0.1:")
            assert "--start-fullscreen" in extra_args
            return {"ok": True}

    class _FakeClient:
        def __init__(self, _wl_bin: Path, env: dict[str, str]) -> None:
            self.env = env

        async def start(self) -> dict[str, Any]:
            return {"ok": True}

        async def close(self) -> None:
            state["closed"].append(True)

    monkeypatch.setattr(sb_eval, "SeatManager", _FakeSeatManager)
    monkeypatch.setattr(sb_eval, "SeatAppLauncher", _FakeLauncher)
    monkeypatch.setattr(sb_eval, "NativeWaylandClient", _FakeClient)
    monkeypatch.setattr(sb_eval, "ChunkPlanner", planner_factory)
    return state


def _make_args(tmp_path: Path) -> Any:
    return build_eval_parser().parse_args(
        ["--skybench-dir", str(tmp_path), "--out-dir", str(tmp_path / "out"), "--wait-load-s", "0.5"]
    )


def test_skybench_runner_parser_defaults() -> None:
    args = build_runner_parser().parse_args(["--prompt", "Fill form", "--url", "http://127.0.0.1:9999/abc/"])
    assert args.model == "gemini-2.5-flash"
    assert args.steps == 40
    assert args.planner_key_env == "GOOGLE_API_KEY"
    assert args.use_gpu is False


def test_skybench_eval_parser_defaults() -> None:
    args = build_eval_parser().parse_args(
        ["--skybench-dir", "/tmp/skybench", "--out-dir", "/tmp/out"]
    )
    assert args.challenge == "job-application"
    assert args.seeds == "101,102,103,104,105"
    assert args.where == "cloud"
    assert args.billing == "api"


def test_load_skybench_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="skybench.py"):
        _load_skybench(tmp_path)


async def test_run_one_seed_cancel_cleanup_and_last_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs: list[_FakeRun] = []
    sb = _FakeSkybench(runs, limit_seconds=10)
    cancelled_seen = False
    aborted_seen = False
    closed_seen = False

    class _FakePlanner:
        def __init__(self, _client: Any, **kwargs: Any) -> None:
            self._trace_fn = kwargs["trace_fn"]
            self.last_telemetry: dict[str, Any] = {}

        def abort(self) -> None:
            nonlocal aborted_seen
            aborted_seen = True

        async def execute(self, _prompt: str, mode: str, max_rounds: int) -> Any:
            nonlocal cancelled_seen
            assert mode == "live" and max_rounds == 5
            self._trace_fn({"prompt_tokens": 120, "cached_prompt_tokens": 40, "completion_tokens": 15, "blob": b"x"})
            self.last_telemetry = {
                "planner_calls": 3,
                "clicks_executed": 2,
                "fast_ocr_hits": 1,
                "vlm_calls": 2,
                "prompt_tokens": 250,
                "cached_prompt_tokens": 90,
            }
            # Mark submitted while execute() is still blocked; wait must cancel cleanly.
            run = runs[-1]
            with run.lock:
                run.answer = {"name": "Alice"}
                run.ended = time.monotonic()
                run.done.set()
            try:
                await asyncio.sleep(60.0)
            except asyncio.CancelledError:
                cancelled_seen = True
                raise

        async def aclose(self) -> None:
            nonlocal closed_seen
            closed_seen = True

    state = _install_fake_env(monkeypatch, _FakePlanner)
    row = await _run_one_seed(sb, _make_args(tmp_path), 101, "k", tmp_path / "wl")

    assert aborted_seen is True
    assert cancelled_seen is True
    assert closed_seen is True
    assert state["stopped"] == ["seat-1"]
    assert row["passed"] is True
    assert row["outcome"] == "submitted"
    assert row["agent"]["status"] == "submitted"
    assert row["agent"]["planner_calls"] == 3
    assert row["agent"]["prompt_tokens"] == 250
    assert row["token_usage"] == {
        "prompt_tokens": 250,
        "cached_prompt_tokens": 90,
        "completion_tokens": 15,
    }
    saved = json.loads(Path(row["file"]).read_text(encoding="utf-8"))
    assert saved["outcome"] == "submitted"
    assert saved["passed"] is True


async def test_run_one_seed_timeout_not_overwritten_by_late_post(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs: list[_FakeRun] = []
    sb = _FakeSkybench(runs, limit_seconds=0)

    class _SlowPlanner:
        def __init__(self, _client: Any, **kwargs: Any) -> None:
            self._trace_fn = kwargs["trace_fn"]
            self.last_telemetry: dict[str, Any] = {
                "planner_calls": 1,
                "clicks_executed": 0,
                "fast_ocr_hits": 0,
                "vlm_calls": 1,
                "prompt_tokens": 80,
                "cached_prompt_tokens": 0,
            }

        def abort(self) -> None:
            # Simulate a late POST arriving after timeout fired.
            run = runs[-1]
            with run.lock:
                run.answer = {"name": "Alice"}
                run.done.set()

        async def execute(self, _prompt: str, mode: str, max_rounds: int) -> Any:
            self._trace_fn({"prompt_tokens": 80, "completion_tokens": 10})
            await asyncio.sleep(60.0)

        async def aclose(self) -> None:
            return None

    _install_fake_env(monkeypatch, _SlowPlanner)
    row = await _run_one_seed(sb, _make_args(tmp_path), 102, "k", tmp_path / "wl")

    assert row["outcome"] == "timeout"
    assert row["agent"]["status"] == "timeout"
    assert row["token_usage"] == {
        "prompt_tokens": 80,
        "cached_prompt_tokens": 0,
        "completion_tokens": 10,
    }
    saved = json.loads(Path(row["file"]).read_text(encoding="utf-8"))
    assert saved["outcome"] == "timeout"


async def test_run_one_seed_async_wait_loop_does_not_block_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs: list[_FakeRun] = []
    sb = _FakeSkybench(runs, limit_seconds=10)
    ticks = 0
    stop_ticking = False

    async def _ticker() -> None:
        nonlocal ticks
        while not stop_ticking:
            ticks += 1
            await asyncio.sleep(0.02)

    class _QuickFinishPlanner:
        def __init__(self, _client: Any, **kwargs: Any) -> None:
            self._trace_fn = kwargs["trace_fn"]
            self.last_telemetry: dict[str, Any] = {}

        def abort(self) -> None:
            return None

        async def execute(self, _prompt: str, mode: str, max_rounds: int) -> Any:
            self._trace_fn({"prompt_tokens": 55, "cached_prompt_tokens": 11, "completion_tokens": 7})
            # Finish cleanly while run.done is unset so the 1.5s async grace wait executes.
            return SimpleNamespace(
                ok=True,
                status="completed",
                error="",
                planner_calls=1,
                clicks_executed=1,
                fast_ocr_hits=0,
                vlm_calls=1,
                prompt_tokens=55,
                cached_prompt_tokens=11,
            )

        async def aclose(self) -> None:
            return None

    _install_fake_env(monkeypatch, _QuickFinishPlanner)
    ticker_task = asyncio.create_task(_ticker())
    try:
        # Set run.done from a coroutine after 0.25s; if wait loop blocked synchronously this would stall.
        async def _late_submit() -> None:
            await asyncio.sleep(0.65)
            with runs[-1].lock:
                runs[-1].answer = {"name": "Alice"}
                runs[-1].done.set()

        submitter = asyncio.create_task(_late_submit())
        row = await _run_one_seed(sb, _make_args(tmp_path), 103, "k", tmp_path / "wl")
        await submitter
    finally:
        stop_ticking = True
        await ticker_task

    assert ticks >= 5, f"event loop appeared blocked during post-finish wait (ticks={ticks})"
    assert row["outcome"] == "submitted"
    assert row["passed"] is True
    assert row["token_usage"] == {
        "prompt_tokens": 55,
        "cached_prompt_tokens": 11,
        "completion_tokens": 7,
    }
