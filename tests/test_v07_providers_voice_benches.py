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


def test_probe_model_connections_distinguishes_grounder_and_ollama(monkeypatch):
    from seatbox.desktop_app import probe_model_connections

    def _run_case(grounder_up: bool, ollama_up: bool):
        def _fake_tcp(url: str, timeout_s: float = 0.2) -> bool:
            if ":11480" in url:
                return grounder_up
            if ":11434" in url:
                return ollama_up
            return False

        monkeypatch.setattr("seatbox.desktop_app._tcp_reachable", _fake_tcp)
        opts = probe_model_connections(env={}, grounder_url="http://127.0.0.1:11480", ollama_url="http://127.0.0.1:11434")
        return next(o for o in opts if o.id == "local_model")

    ollama_only = _run_case(False, True)
    assert ollama_only.ready is False
    assert ollama_only.grounder_reachable is False
    assert ollama_only.ollama_reachable is True
    assert "Local vision endpoint reachable" not in ollama_only.status_label
    assert "ollama" in ollama_only.status_label.lower()
    assert "grounder" in ollama_only.status_label.lower()

    grounder_only = _run_case(True, False)
    assert grounder_only.ready is True
    assert grounder_only.grounder_reachable is True
    assert grounder_only.ollama_reachable is False
    assert "grounder" in grounder_only.status_label.lower()

    both_up = _run_case(True, True)
    assert both_up.ready is True
    assert both_up.grounder_reachable is True
    assert both_up.ollama_reachable is True
    assert both_up.status_label != ollama_only.status_label
    assert both_up.status_label != grounder_only.status_label

    both_down = _run_case(False, False)
    assert both_down.ready is False
    assert both_down.grounder_reachable is False
    assert both_down.ollama_reachable is False
    assert both_down.status_label == "No local model server running"


def test_match_instant_voice_command_avoids_ordinary_speech_false_positives():
    # Ordinary speech containing short directional/filler words must NOT fire
    for phrase in (
        "write it down",
        "shut it down",
        "down the hall",
        "look it up",
        "clean up",
        "up next",
        "hold on a second",
        "please hold on",
        "freeze the top row",
        "don't stop",
        "bus stop",
        "para el informe",
        "prices go down",
        "sales go up",
    ):
        assert match_instant_voice_command(phrase) is None, f"unexpected match for {phrase!r}"

    # Exact whole commands and explicit action-verb commands still match
    assert match_instant_voice_command("down") == "scroll_down"
    assert match_instant_voice_command("up") == "scroll_up"
    assert match_instant_voice_command("hold on") == "stop"
    assert match_instant_voice_command("freeze") == "stop"
    assert match_instant_voice_command("para") == "stop"
    assert match_instant_voice_command("scroll down") == "scroll_down"
    assert match_instant_voice_command("scroll down a bit") == "scroll_down"
    assert match_instant_voice_command("page down") == "scroll_down"
    assert match_instant_voice_command("go down") == "scroll_down"
    assert match_instant_voice_command("please scroll down") == "scroll_down"
    assert match_instant_voice_command("scroll up") == "scroll_up"
    assert match_instant_voice_command("page up") == "scroll_up"
    assert match_instant_voice_command("go up") == "scroll_up"
    assert match_instant_voice_command("Stop right now") == "stop"
    assert match_instant_voice_command("cancel") == "stop"
    assert match_instant_voice_command("close tab") == "close_tab"


def test_voice_engine_speak_requires_piper_model_and_passes_raw_flags(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("SEATBOX_PIPER_MODEL", raising=False)
    monkeypatch.setattr("seatbox.voice_engine.shutil.which", lambda name: f"/usr/bin/{name}" if name in ("piper", "pw-play") else None)

    calls: list[tuple[list[str], bytes | None]] = []

    def _fake_run(cmd, input=None, capture_output=True, timeout=10.0, check=False):
        calls.append((list(cmd), input))
        if Path(cmd[0]).name == "piper":
            return SimpleNamespace(returncode=0, stdout=b"\x00\x01\x02\x03")
        return SimpleNamespace(returncode=0, stdout=b"")

    monkeypatch.setattr("seatbox.voice_engine.subprocess.run", _fake_run)

    # Missing model -> explicit actionable error, no subprocess calls, no echo gate
    eng_missing = LocalVoiceEngine(VoiceEngineConfig(enable_tts=True))
    res_missing = eng_missing.speak("hello")
    assert res_missing["ok"] is False
    assert res_missing["error"] == "piper_model_missing"
    assert calls == []
    assert eng_missing.is_echo_gated(-32.0) is False

    # Non-onnx path -> explicit error
    bad_file = tmp_path / "voice.txt"
    bad_file.write_text("not onnx", encoding="utf-8")
    eng_bad = LocalVoiceEngine(VoiceEngineConfig(enable_tts=True, model_path=str(bad_file)))
    res_bad = eng_bad.speak("hello")
    assert res_bad["ok"] is False
    assert res_bad["error"] == "piper_model_missing"
    assert calls == []

    # Valid .onnx with sidecar .onnx.json specifying 16000 Hz
    model_file = tmp_path / "en_US-lessac-low.onnx"
    model_file.write_bytes(b"FAKE_ONNX")
    Path(f"{model_file}.json").write_text('{"audio": {"sample_rate": 16000}}', encoding="utf-8")
    eng_ok = LocalVoiceEngine(VoiceEngineConfig(enable_tts=True, model_path=str(model_file)))
    res_ok = eng_ok.speak("ready")
    assert res_ok["ok"] is True
    assert res_ok["sample_rate"] == 16000
    assert calls[0][0] == ["/usr/bin/piper", "-m", str(model_file), "--output-raw"]
    assert calls[1][0] == ["/usr/bin/pw-play", "--raw", "--rate", "16000", "--channels", "1", "--format", "s16", "-"]
    assert calls[1][1] == b"\x00\x01\x02\x03"

    # Env var SEATBOX_PIPER_MODEL without sidecar JSON defaults to 22050 Hz
    calls.clear()
    model_env = tmp_path / "en_US-default.onnx"
    model_env.write_bytes(b"FAKE_ONNX")
    monkeypatch.setenv("SEATBOX_PIPER_MODEL", str(model_env))
    eng_env = LocalVoiceEngine(VoiceEngineConfig(enable_tts=True))
    res_env = eng_env.speak("done")
    assert res_env["ok"] is True
    assert res_env["sample_rate"] == 22050
    assert calls[0][0] == ["/usr/bin/piper", "-m", str(model_env), "--output-raw"]
    assert calls[1][0] == ["/usr/bin/pw-play", "--raw", "--rate", "22050", "--channels", "1", "--format", "s16", "-"]
