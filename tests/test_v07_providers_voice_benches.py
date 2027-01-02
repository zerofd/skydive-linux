"""Unit tests for v0.7 providers, OS keyring, Anthropic translation, voice engine, grounder profiles, and benches."""
from __future__ import annotations

import os
import stat
from pathlib import Path
from types import SimpleNamespace

import httpx

from bench_models import ProviderBenchRow, render_markdown, score_plan_json
from bench_screenspot import evaluate_point_in_bbox, normalize_bbox, summarize_results, GroundingSampleResult
from benchmarks.osworld_adapter import OSWorldSeatboxAgent, step_to_pyautogui
from seatbox.app_memory import AppMemoryStore
from seatbox.grounder_server import parse_grounder_point, resolve_grounder_paths
from seatbox.keyring_store import delete_secret, get_secret, set_secret
from seatbox.planner_transport import _anthropic_to_openai_response, _is_anthropic_url, _openai_to_anthropic_request
from seatbox.provider_profiles import (
    ProfileStore,
    ProviderProfile,
    detect_available_providers,
    fetch_openai_compatible_models,
    filter_chat_models,
)
from seatbox.voice_engine import LocalVoiceEngine, VoiceEngineConfig, match_instant_voice_command, probe_voice_capabilities


def test_keyring_passes_secret_on_stdin_not_argv(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/secret-tool" if name == "secret-tool" else None)
    captured = {}

    def _fake_run(cmd, input=None, capture_output=True, timeout=5.0, check=False):
        captured["cmd"] = list(cmd)
        captured["input"] = input
        return SimpleNamespace(returncode=0, stdout=b"super-secret-value\n")

    assert set_secret("openai", "work", "super-secret-value", runner=_fake_run).ok is True
    assert "super-secret-value" not in " ".join(captured["cmd"])
    assert captured["input"] == b"super-secret-value"

    res = get_secret("openai", "work", runner=_fake_run)
    assert res.ok is True and res.value == "super-secret-value"
    assert delete_secret("openai", "work", runner=_fake_run).ok is True


def test_profile_store_permissions_isolation_and_model_filtering(tmp_path: Path):
    store = ProfileStore(tmp_path / "profiles.json")
    prof = store.upsert(ProviderProfile(name="codex-work", provider="codex", kind="cli", account="work"))
    assert prof.cli_home and "work" in prof.cli_home
    assert prof.account_env() == {"CODEX_HOME": prof.cli_home}
    mode = stat.S_IMODE(os.stat(store.path).st_mode)
    assert mode == 0o600

    names = {p["name"] for p in detect_available_providers()}
    assert {"codex", "claude", "agy", "opencode", "cursor", "grok", "kiro", "pi", "ollama", "groq", "openrouter"} <= names

    filtered = filter_chat_models([
        "gpt-4.1",
        "text-embedding-3-large",
        "whisper-1",
        "omni-moderation-latest",
        "llama-3.3-70b-versatile",
        "gpt-4.1",
    ])
    assert filtered == ["gpt-4.1", "llama-3.3-70b-versatile"]

    # Successful refresh + error preserving previous list
    def _ok_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "qwen2.5-vl-7b"}, {"id": "bge-small-en"}]})

    ok_res = fetch_openai_compatible_models(
        "http://127.0.0.1:11434/v1",
        previous=["old-m"],
        client=httpx.Client(transport=httpx.MockTransport(_ok_handler)),
    )
    assert ok_res["ok"] is True and ok_res["models"] == ["qwen2.5-vl-7b"]

    def _err_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="down")

    err_res = fetch_openai_compatible_models(
        "http://127.0.0.1:11434/v1",
        previous=["old-m"],
        client=httpx.Client(transport=httpx.MockTransport(_err_handler)),
    )
    assert err_res["ok"] is False and err_res["models"] == ["old-m"]


def test_anthropic_native_translation():
    assert _is_anthropic_url("https://api.anthropic.com/v1/messages") is True
    assert _is_anthropic_url("https://api.openai.com/v1/chat/completions") is False
    url, hdrs, body = _openai_to_anthropic_request(
        "https://api.anthropic.com/v1/chat/completions",
        {"Authorization": "Bearer sk-ant-test"},
        {
            "model": "claude-sonnet-4-20250514",
            "reasoning_effort": "none",
            "max_tokens": 2000,
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": [{"type": "text", "text": "Click OK"}]},
            ],
        },
    )
    assert url.endswith("/v1/messages")
    assert hdrs["x-api-key"] == "sk-ant-test"
    assert body["system"] == "Be brief."
    assert body["max_tokens"] == 512  # capped on effort='none'
    conv = _anthropic_to_openai_response(
        "claude-sonnet-4-20250514",
        {"model": "claude-sonnet-4-20250514", "content": [{"type": "text", "text": '{"steps":[]}'}], "usage": {"input_tokens": 10, "output_tokens": 5}},
    )
    assert conv["choices"][0]["message"]["content"] == '{"steps":[]}'
    assert conv["usage"]["total_tokens"] == 15


def test_voice_engine_instant_multilingual_and_echo_gate():
    assert match_instant_voice_command("Stop right now") == "stop"
    assert match_instant_voice_command("توقف") == "stop"
    assert match_instant_voice_command("往下滑") == "scroll_down"
    assert match_instant_voice_command("ferme l'onglet") == "close_tab"
    assert match_instant_voice_command("open libreoffice calc") is None

    eng = LocalVoiceEngine(VoiceEngineConfig(echo_gate_db=-38.0))
    eng.mark_tts_speaking(5.0)
    assert eng.is_echo_gated(-32.0) is True
    assert eng.is_echo_gated(-20.0) is False  # loud human barge-in passes
    caps = probe_voice_capabilities(whisper_url="http://127.0.0.1:1")
    assert caps["backend"] in ("faster_whisper_local", "none")


def test_grounder_profiles_and_benchmark_helpers(tmp_path: Path):
    prof = resolve_grounder_paths(profile="dive-vision-0.8b")
    assert prof["tier"] == "dive-vision-0.8b"
    assert "dive-vision-0.8b" in prof["model"]

    assert parse_grounder_point('{"found": true, "point": [500, 250]}', profile="qwen3vl-2b") == (0.5, 0.25)
    assert parse_grounder_point('{"found": false}', profile="qwen3vl-2b") is None
    assert parse_grounder_point("(0.25, 0.75)", profile="showui-2b") == (0.25, 0.75)

    from bench_screenspot import parse_dive_ril_point

    assert parse_dive_ril_point("click!187,57") == (0.187, 0.057)
    assert parse_dive_ril_point("«annotate!500,250»") == (0.5, 0.25)
    assert parse_dive_ril_point("504,102") == (0.504, 0.102)
    assert parse_dive_ril_point("«428,209»") == (0.428, 0.209)
    assert parse_dive_ril_point("do not click!100,200 here") is None
    assert parse_dive_ril_point("notclick!100,200") is None
    assert parse_dive_ril_point("«504,102") is None
    assert parse_dive_ril_point("504,102»") is None
    assert parse_dive_ril_point('open!"https://www.youtube.com"') is None
    assert parse_dive_ril_point("9999,10") is None
    assert parse_dive_ril_point("noop!") is None

    from bench_screenspot import compute_refine_crop_rect

    # Clamped crop centered near top-left edge keeps requested fraction dimensions.
    assert compute_refine_crop_rect((0.05, 0.05), 1000, 800, 0.35) == (0, 0, 350, 280)
    # Centered interior crop spans exact [x0, y0, cw, ch].
    assert compute_refine_crop_rect((0.5, 0.5), 1000, 800, 0.35) == (325, 260, 350, 280)
    # Clamped near bottom-right corner never exceeds image bounds.
    assert compute_refine_crop_rect((0.99, 0.99), 1000, 800, 0.35) == (650, 520, 350, 280)

    bbox = normalize_bbox([400, 200, 600, 300], 1000, 1000)
    hit, l2 = evaluate_point_in_bbox((0.5, 0.25), bbox)
    assert hit is True and l2 == 0.0
    summary = summarize_results([GroundingSampleResult(0, "Save", True, [0.5, 0.25], 0.0, 25.0)], profile="dive-vision-0.8b", endpoint="http://127.0.0.1:11480")
    assert summary["hit_accuracy"] == 1.0

    vj, vb = score_plan_json('{"steps":[{"kind":"type_text","text":"hi"},{"kind":"click","target":"OK"}],"done":true}')
    assert vj is True and vb is True
    md = render_markdown([ProviderBenchRow(provider="codex", model="m1", effort="low", installed=True, cold_turn_ms=1200, warm_turn_p50_ms=400, runs=3, valid_json_rate=1.0, valid_batch_rate=1.0)], meta={"timestamp": "2027-01-01T00:00:00Z", "warm_runs": 2, "effort": "low"})
    assert "| codex |" in md

    assert step_to_pyautogui({"kind": "click", "target": "@xy:500,500"}, width=1000, height=800) == "pyautogui.click(500, 400)"
    assert step_to_pyautogui({"kind": "hotkey", "keys": "ctrl+shift+e"}) == "pyautogui.hotkey('ctrl', 'shift', 'e')"
    mem = AppMemoryStore(tmp_path / "m.sqlite3")
    mem.put_verified(app_class="calc", kind="shortcut", key="export pdf", value="Ctrl+Shift+E")
    agent = OSWorldSeatboxAgent(
        planner_fn=lambda p, o: '{"steps":[{"kind":"click","target":"@xy:100,200"}],"done":false}',
        width=1000,
        height=1000,
        memory_store=mem,
    )
    _, actions = agent.predict("export pdf", {"app_class": "calc", "window_title": "Calc"})
    assert actions == ["pyautogui.click(100, 200)"]
