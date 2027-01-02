"""Regression tests for Batch 1 security, runtime, CLI, and hardening fixes."""
from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from seatbox import __version__
from seatbox.confirm_ui import _zenity_confirm
from seatbox.doctor import _probe_model_readiness
from seatbox.live_session import GeminiLiveAdapter, LiveOmniConfig, _is_gemini_api_host, normalize_openai_chat_url
from seatbox.model_manager import remove_pack
from seatbox.policy import SecurityPolicy
from seatbox.voice_engine import LocalVoiceEngine, VoiceEngineConfig

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_version_is_0_7_0() -> None:
    assert __version__ == "0.7.0"


def test_gemini_api_host_exact_match() -> None:
    assert _is_gemini_api_host("wss://generativelanguage.googleapis.com/ws/foo") is True
    assert _is_gemini_api_host("wss://GENERATIVELANGUAGE.GOOGLEAPIS.COM/ws/foo") is True
    assert _is_gemini_api_host("wss://generativelanguage.googleapis.com.evil.example/ws") is False
    assert _is_gemini_api_host("wss://evil-generativelanguage.googleapis.com/ws") is False

    adapter = GeminiLiveAdapter()
    cfg = LiveOmniConfig(
        protocol="gemini_live",
        url="wss://generativelanguage.googleapis.com.evil.example/ws",
        api_key="TEST_SECRET_VALUE",
    )
    spec = adapter.build_connect_spec(cfg)
    assert "key=" not in spec.url


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("http://127.0.0.1:11481", "http://127.0.0.1:11481/v1/chat/completions"),
        ("http://127.0.0.1:11481/v1", "http://127.0.0.1:11481/v1/chat/completions"),
        ("http://127.0.0.1:11481/V1/", "http://127.0.0.1:11481/V1/chat/completions"),
        ("http://127.0.0.1:11481/v1/v1", "http://127.0.0.1:11481/v1/chat/completions"),
        ("http://127.0.0.1:11481/v1/chat/completions", "http://127.0.0.1:11481/v1/chat/completions"),
        ("http://127.0.0.1:11481/v1/v1/chat/completions", "http://127.0.0.1:11481/v1/chat/completions"),
        (
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        ),
        (
            "https://example.test/v1?api-version=2025-01-01",
            "https://example.test/v1/chat/completions?api-version=2025-01-01",
        ),
    ],
)
def test_normalize_openai_chat_url(raw: str, expected: str) -> None:
    assert normalize_openai_chat_url(raw) == expected


def test_remove_pack_blocks_traversal_and_unknown_profiles(tmp_path: Path) -> None:
    outside = tmp_path / "keep_me"
    outside.mkdir()
    models = tmp_path / "models"
    models.mkdir()
    for bad in ("../keep_me", "dive-vision-0.8b/sub", "a\\b", "..", ".removed", ""):
        res = remove_pack(bad, models_dir=models)
        assert res["ok"] is False
    assert outside.exists()


def test_doctor_reads_available_key_from_warm_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("SEATBOX_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    info = _probe_model_readiness(
        {"reachable": False},
        {"codex": {"available": True}, "claude": {"available": False}},
    )
    assert info["local_cli_providers"] == ["codex"]
    assert info["any_model_ready"] is True


def test_voice_engine_speak_pipes_audio_to_player(tmp_path: Path) -> None:
    model = tmp_path / "voice.onnx"
    model.write_bytes(b"fake-onnx")
    eng = LocalVoiceEngine(VoiceEngineConfig(enable_tts=True, model_path=str(model)))
    calls: list[tuple[list[str], bytes | None]] = []

    def fake_run(cmd: list[str], **kwargs):
        calls.append((cmd, kwargs.get("input")))
        if "piper" in cmd[0]:
            return SimpleNamespace(returncode=0, stdout=b"PCM_AUDIO")
        return SimpleNamespace(returncode=0, stdout=b"")

    with (
        patch("seatbox.voice_engine.shutil.which", side_effect=lambda name: f"/usr/bin/{name}" if name in ("piper", "pw-play") else None),
        patch("seatbox.voice_engine.subprocess.run", side_effect=fake_run),
    ):
        res = eng.speak("hello")
    assert res["ok"] is True
    assert res["player"] == "pw-play"
    assert len(calls) == 2
    assert calls[1][0][0] == "/usr/bin/pw-play"
    assert calls[1][1] == b"PCM_AUDIO"


def test_voice_engine_transcribe_file_awaits_http_ptt(tmp_path: Path) -> None:
    wav = tmp_path / "sample.wav"
    wav.write_bytes(b"RIFF0000WAVE")
    eng = LocalVoiceEngine(VoiceEngineConfig())

    async def fake_transcribe(_data: bytes) -> dict:
        return {"ok": True, "text": "scroll down"}

    fake_ptt = MagicMock()
    fake_ptt.is_available.return_value = True
    fake_ptt.transcribe_wav.side_effect = fake_transcribe

    with (
        patch("seatbox.voice_engine.importlib.util.find_spec", return_value=None),
        patch("seatbox.voice_engine.LocalWhisperPTT", return_value=fake_ptt),
    ):
        res = eng.transcribe_file(wav)
    assert res["ok"] is True
    assert res["backend"] == "whisper_http"
    assert res["text"] == "scroll down"


def test_policy_blocks_seatbox_and_dotfile_uploads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home = tmp_path / "home"
    cfg = fake_home / ".config" / "seatbox"
    cfg.mkdir(parents=True)
    secret_cfg = cfg / "profiles.json"
    secret_cfg.write_text("{}", encoding="utf-8")
    netrc = fake_home / ".netrc"
    netrc.write_text("machine example.test", encoding="utf-8")
    dotenv = fake_home / ".env"
    dotenv.write_text("FOO=bar", encoding="utf-8")

    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: fake_home))
    pol = SecurityPolicy()
    for p in (secret_cfg, netrc, dotenv):
        ok, reason = pol.check_upload_file(str(p))
        assert ok is False, f"expected blocked for {p}, got {reason}"


def test_zenity_confirm_passes_no_markup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-1")
    captured: list[str] = []

    async def fake_exec(*args: str, **_kwargs):
        captured.extend(args)
        proc = MagicMock()
        proc.wait = AsyncMock(return_value=1)
        return proc

    with (
        patch("seatbox.confirm_ui.shutil.which", return_value="/usr/bin/zenity"),
        patch("seatbox.confirm_ui.asyncio.create_subprocess_exec", side_effect=fake_exec),
    ):
        ok = asyncio.run(_zenity_confirm("Title", "<b>untrusted</b>"))
    assert ok is False
    assert "--no-markup" in captured


def test_install_script_syntax_and_prefix_guard() -> None:
    script = REPO_ROOT / "scripts" / "install-linux.sh"
    assert shutil.which("bash"), "bash is required on Linux"
    assert subprocess.run(["bash", "-n", str(script)], check=False).returncode == 0
    bad = subprocess.run(["bash", str(script), "--prefix"], capture_output=True, text=True, check=False)
    assert bad.returncode == 2


def test_live_default_prompt_has_no_arena_triggers(monkeypatch) -> None:
    from seatbox.live_session import LIVE_SYSTEM_PROMPT, LiveOmniConfig, resolve_live_system_prompt
    from seatbox.prompt_profiles_arena import ARENA_SYSTEM_PROMPT

    monkeypatch.delenv("SEATBOX_PROMPT_PROFILE", raising=False)
    for token in (
        "watch_and_track",
        "solve_schedule_grid",
        "match_silhouettes",
        "match_color_row",
        "bridge_gaps",
        "sort_topview",
        "watch_cue_bars",
        "Arrival notes",
        "Top view",
    ):
        assert token not in LIVE_SYSTEM_PROMPT

    assert resolve_live_system_prompt(LiveOmniConfig()) == LIVE_SYSTEM_PROMPT
    assert resolve_live_system_prompt(LiveOmniConfig(prompt_profile="realtime-bench")) == ARENA_SYSTEM_PROMPT
    monkeypatch.setenv("SEATBOX_PROMPT_PROFILE", "arena")
    assert resolve_live_system_prompt(LiveOmniConfig()) == ARENA_SYSTEM_PROMPT


def test_live_general_tool_declarations_expose_domain_agnostic_realtime_tools() -> None:
    from seatbox.live_protocols import (
        _GENERAL_REALTIME_TOOL_NAMES,
        _translate_realtime_tool_call,
    )
    from seatbox.live_session import GeminiLiveAdapter, LiveOmniConfig, live_tool_declarations

    decls = live_tool_declarations(profile="realtime", include_arena=False)
    names = {d["name"] for d in decls}
    assert _GENERAL_REALTIME_TOOL_NAMES <= names
    blob = str(decls)
    for forbidden in (
        "watch_and_track",
        "solve_schedule_grid",
        "match_silhouettes",
        "match_color_row",
        "bridge_gaps",
        "sort_topview",
        "watch_cue_bars",
        "Arrival notes",
        "Top view",
        "Show everything",
    ):
        assert forbidden not in blob

    # Gemini setup marks general real-time tools NON_BLOCKING and hides Arena solver names
    cfg = LiveOmniConfig(protocol="gemini_live", model="gemini-4-live")
    assert cfg.is_arena_profile is False
    msgs = GeminiLiveAdapter().build_setup_messages("goal", "sys", cfg)
    fn_decls = msgs[0]["setup"]["tools"][0]["functionDeclarations"]
    fn_map = {d["name"]: d for d in fn_decls}
    for tname in _GENERAL_REALTIME_TOOL_NAMES:
        assert tname in fn_map
        assert fn_map[tname].get("behavior") == "NON_BLOCKING"

    # Translation preserves optional start_target click and timeout_ms -> track_timeout_ms
    t_name, t_args = _translate_realtime_tool_call(
        "track_object",
        {"start_target": "Start", "follow_cursor": True, "click_after": True, "repeat": 5, "timeout_ms": 60000},
    )
    assert t_name == "act"
    assert t_args["replace"] is True
    assert t_args["steps"] == [
        {"kind": "click", "target": "Start"},
        {
            "kind": "track_object",
            "target": "auto",
            "follow_cursor": True,
            "click_after": True,
            "repeat": 5,
            "track_timeout_ms": 60000,
        },
    ]


def test_doctor_probe_audio_detects_faster_whisper(monkeypatch) -> None:
    import importlib.util

    from seatbox import doctor

    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: object() if name == "faster_whisper" else orig_find_spec(name, package),
    )
    monkeypatch.setattr(doctor.shutil, "which", lambda tool: "/usr/bin/pw-record" if tool == "pw-record" else None)
    info = doctor._probe_audio(timeout_s=0.05)
    assert info["faster_whisper_installed"] is True
    assert info["ptt_ready"] is True


def test_normalize_pointing_url_handles_gemini_openai_base() -> None:
    from seatbox.pointing import normalize_pointing_url

    assert (
        normalize_pointing_url("https://generativelanguage.googleapis.com/v1beta/openai")
        == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    )
    assert (
        normalize_pointing_url("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")
        == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    )


def test_parse_steps_list_realtime_defaults() -> None:
    from seatbox.planner_parsing import _parse_steps_list

    steps = _parse_steps_list(
        [
            {"kind": "rhythm_lanes", "keys": "a,s,d,f"},
            {"kind": "audio_trigger", "keys": "space"},
            {"kind": "audio_trigger", "keys": "space", "sample_notes": 0, "repeat": 2},
            {"kind": "track_object"},
            {"kind": "track_object", "target": "ball"},
            {"kind": "select_by_speech"},
            {"kind": "watch_cue_bars"},
            {"kind": "speech_loop", "keys": "enter"},
        ],
        None,
    )
    assert steps[0].repeat == 500
    assert steps[1].repeat == 20 and steps[1].sample_notes == -1
    assert steps[2].repeat == 2 and steps[2].sample_notes == 0
    assert steps[3].repeat == 10
    assert steps[4].repeat == 1
    assert steps[5].repeat == 10
    assert steps[6].repeat == 60
    assert steps[7].repeat == 10


def test_chunk_planner_reflects_on_empty_desktop_plan() -> None:
    import asyncio
    from types import SimpleNamespace

    from seatbox.chunk_planner import ChunkPlanner

    class FakeClient:
        width = 1280
        height = 800

    planner = ChunkPlanner(FakeClient(), planner_url="http://127.0.0.1:9999", planner_model="m", profile="desktop")
    seen_hints: list[str] = []

    async def fake_plan_chunk(*_args, **kwargs):
        seen_hints.append(str(kwargs.get("reflection_hint") or ""))
        if len(seen_hints) == 1:
            return {"steps": [], "done": False}, "", "chunk_planner", 0, 0, False
        return {"steps": [], "done": True}, "", "chunk_planner", 0, 0, False

    planner._plan_chunk_with_llm = fake_plan_chunk  # type: ignore[method-assign]
    planner.actor = SimpleNamespace(
        _active_goal="",
        run_chunk=lambda _steps: asyncio.sleep(0),
        takeover=SimpleNamespace(reset=lambda: None),
    )
    res = asyncio.run(planner.execute("Fill form", mode="live", max_rounds=3))
    assert res.ok
    assert res.reflection_triggers == 1
    assert seen_hints[0] == ""
    assert "empty 'steps'" in seen_hints[1]


def test_p0_mcp_review_prompt_strips_approval_token():
    from seatbox.mcp_server import _sanitize_mcp_review_prompt
    from seatbox.safety_guard import SafetyVerdict

    v = SafetyVerdict(
        safe=False,
        risk_level="review",
        matched_term="submit",
        source="target",
        reason="destructive",
        action_type="click",
        target_label="Submit",
        approval_token="skv_apv_secret123",
    )
    local = v.to_review_prompt()
    assert local["approval_token"] == "skv_apv_secret123"
    remote = v.to_review_prompt(include_token=False)
    assert "approval_token" not in remote and remote["approval_required"] is True
    sanitized = _sanitize_mcp_review_prompt(local)
    assert "approval_token" not in sanitized and sanitized["approval_required"] is True


def test_p0_seat_env_strips_host_secrets(monkeypatch, tmp_path):
    from seatbox.seat import _build_seat_env

    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-secret")
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/ssh-agent.sock")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secret")
    monkeypatch.setenv("MY_CUSTOM_PASSWORD", "hunter2")
    env = _build_seat_env(tmp_path)
    for leaked in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY", "SSH_AUTH_SOCK", "GITHUB_TOKEN", "MY_CUSTOM_PASSWORD"):
        assert leaked not in env
    assert env["XDG_RUNTIME_DIR"] == str(tmp_path)
    assert env["WLR_BACKENDS"] == "headless"


def test_p1_prompt_registry_auto_does_not_leak_realtime_bench():
    from seatbox.prompt_registry import select_domain_addenda

    auto_names = [n for n, _ in select_domain_addenda(goal="Play piano keyboard shuffle falling notes", profile="auto", realtime=True)]
    assert "realtime_bench" not in auto_names
    explicit_names = [n for n, _ in select_domain_addenda(goal="Play round", profile="realtime-bench")]
    assert "realtime_bench" in explicit_names


def test_p1_chunk_planner_max_rounds_returns_not_ok():
    from types import SimpleNamespace

    from seatbox.chunk_planner import ChunkPlanner

    class FakeClient:
        width = 1280
        height = 800

    planner = ChunkPlanner(FakeClient(), planner_url="http://127.0.0.1:9999", planner_model="m", profile="desktop")

    async def fake_plan_chunk(*_args, **_kwargs):
        return {"steps": [], "done": False}, "", "chunk_planner", 0, 0, False

    planner._plan_chunk_with_llm = fake_plan_chunk  # type: ignore[method-assign]
    planner.actor = SimpleNamespace(
        _active_goal="",
        run_chunk=lambda _steps: asyncio.sleep(0),
        takeover=SimpleNamespace(reset=lambda: None),
    )
    res = asyncio.run(planner.execute("Never finishes", mode="live", max_rounds=2))
    assert res.ok is False
    assert res.status == "max_rounds"
    assert "max_rounds=2" in res.error
