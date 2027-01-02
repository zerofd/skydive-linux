"""Regression tests closing remaining A-tier audit gaps across retry, safety, telemetry, overlay, and prompts."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from seatbox import live_protocols, mcp_server, planner_parsing, prompt_profiles_arena, retry_utils
from seatbox.chunk_planner import ChunkPlanner
from seatbox.fs_safety import atomic_write_bytes
from seatbox.overlay import OverlayClient


class _DummyScreen:
    def __init__(self, w: int = 320, h: int = 200) -> None:
        self.width = w
        self.height = h
        self.env: dict[str, str] = {}

    async def capture(self, *_args, **_kwargs):
        from PIL import Image
        import io

        buf = io.BytesIO()
        Image.new("RGB", (self.width, self.height), (255, 255, 255)).save(buf, format="JPEG")
        return SimpleNamespace(
            jpeg_bytes=buf.getvalue(),
            width=self.width,
            height=self.height,
            frame_hash="dummy",
            cap_ms=1.0,
            enc_ms=1.0,
        )

    async def cursor_pos(self):
        return (10, 10)

    async def click(self, *_a, **_kw):
        return {"ok": True}

    async def release_all(self):
        return {"ok": True}


def test_retry_utils_avoids_false_positive_429_and_clamps_cooldown() -> None:
    assert retry_utils.extract_rate_limit_retry_after(RuntimeError("frame 429 dropped")) == (False, None)
    assert retry_utils.extract_rate_limit_retry_after(RuntimeError("HTTP 429 Too Many Requests"))[0] is True
    assert retry_utils.clamp_rate_limit_cooldown(None) == retry_utils.DEFAULT_COOLDOWN_FALLBACK_S
    assert retry_utils.clamp_rate_limit_cooldown(1.0) == retry_utils.DEFAULT_COOLDOWN_MIN_S
    assert retry_utils.clamp_rate_limit_cooldown(120.0) == retry_utils.DEFAULT_COOLDOWN_MAX_S
    wait_s = retry_utils.compute_rate_limit_wait(None, 0, base_s=1.0)
    assert 0.75 <= wait_s <= 1.25


def test_fs_safety_rejects_symlink_before_dotdot_collapse(tmp_path: Path) -> None:
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_dir"
    os.symlink(real_dir, sym_dir)
    evil = sym_dir / ".." / "real" / "ok2.json"
    with pytest.raises(ValueError, match="symlink directory"):
        atomic_write_bytes(evil, b'{"x":1}', reject_symlink=True)
    assert not (real_dir / "ok2.json").exists()


@pytest.mark.asyncio
async def test_overlay_hide_failure_reverts_explicit_hidden(tmp_path: Path) -> None:
    fake = tmp_path / "fake_overlay.py"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "print('READY 1280 720', flush=True)\n"
        "for line in sys.stdin:\n"
        "    if line.strip() == 'HIDE':\n"
        "        print('ERR TIMEOUT', flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    oc = OverlayClient(binary=str(fake), ack_timeout=0.5)
    assert await oc.start() is True
    assert oc._explicit_hidden is False
    await oc.hide()
    assert oc._explicit_hidden is False
    assert oc._hidden is False
    assert oc.running is False


def test_strip_approval_tokens_does_not_mark_unrelated_dicts_as_review() -> None:
    cleaned = mcp_server._strip_approval_tokens({"note": "hi", "approval_token": "skv_apv_1234567890"})
    assert "approval_token" not in cleaned
    assert cleaned["token_redacted"] is True
    assert "approval_required" not in cleaned
    assert "resume_hint" not in cleaned

    review = mcp_server._strip_approval_tokens({
        "status": "review_required",
        "action_type": "click",
        "target": "Delete",
        "approval_token": "skv_apv_1234567890",
    })
    assert "approval_token" not in review
    assert review["token_redacted"] is True
    assert review["approval_required"] is True
    assert "Delete" in review["resume_hint"]


@pytest.mark.asyncio
async def test_mcp_batch_blocks_unsafe_target_and_href_urls() -> None:
    srv = mcp_server.SeatboxMCPServer()
    for key in ("target", "href"):
        out = await srv._handle_batch({
            "actions": [{"type": "navigate", key: "javascript:alert(1)"}],
        })
        payload = json.loads(out["content"][0]["text"])
        assert payload["ok"] is False
        assert payload["error"] == "unsafe_url_scheme_or_syntax"


def test_extract_usage_tokens_reads_completion_tokens_variants() -> None:
    assert planner_parsing.extract_usage_tokens({
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 42,
            "prompt_tokens_details": {"cached_tokens": 25},
        }
    }) == (100, 25, 42)
    assert planner_parsing.extract_usage_tokens({
        "usage": {"input_tokens": 90, "output_tokens": 18, "cache_read_input_tokens": 10}
    }) == (90, 10, 18)
    assert planner_parsing.extract_usage_tokens({
        "timings": {"prompt_n": 30, "cache_n": 70, "predicted_n": 15}
    }) == (100, 70, 15)


@pytest.mark.asyncio
async def test_chunk_planner_tracks_completion_tokens_and_normalized_empty_steps() -> None:
    traces: list[dict] = []
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            content = json.dumps({"done": False, "reply": "bad", "steps": ["not-a-dict", 123]})
        else:
            content = json.dumps({"done": True, "reply": "ok", "steps": []})
        return httpx.Response(200, json={
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 17},
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        planner = ChunkPlanner(
            _DummyScreen(),
            http_client=http,
            planner_url="http://localhost/v1",
            planner_model="m",
            planner_api_key="",
            planner_cli="off",
            trace_fn=traces.append,
        )
        res = await planner.execute("test", mode="live", max_rounds=4)
        assert res.ok is True
        assert res.completion_tokens == 34
        assert planner.last_telemetry["completion_tokens"] == 34
        plan_traces = [t for t in traces if "empty_steps" in t]
        assert len(plan_traces) == 2
        assert plan_traces[0]["empty_steps"] is True
        assert plan_traces[0]["completion_tokens"] == 17
        assert plan_traces[1]["completion_tokens"] == 34


def test_realtime_tool_translation_sets_sane_continuous_defaults() -> None:
    name, args = live_protocols._translate_realtime_tool_call("audio_trigger", {"keys": "space"})
    assert name == "act"
    step = args["steps"][0]
    assert step["repeat"] == 60
    assert step["sample_notes"] == -1
    assert step["transpose"] is True
    assert step["reset_on_pause_ms"] == 1000
    assert step["track_timeout_ms"] == 300000

    _, r_args = live_protocols._translate_realtime_tool_call("rhythm_lanes", {"keys": "a,s,d"})
    assert r_args["steps"][0]["repeat"] == 500


def test_arena_prompts_isolated_in_prompt_profiles_arena() -> None:
    assert hasattr(prompt_profiles_arena, "TURN1_STRATEGY_CHECKLIST")
    assert hasattr(prompt_profiles_arena, "REACTION_PROMPT")
    assert hasattr(prompt_profiles_arena, "LIVE_PROMPT")
    assert planner_parsing.REACTION_PROMPT is prompt_profiles_arena.REACTION_PROMPT
    assert planner_parsing.LIVE_PROMPT is prompt_profiles_arena.LIVE_PROMPT
