"""Targeted unit tests killing surviving mutants from Round 1 mutation analysis (P0013).

Each test exercises the public or direct helper contract for one surviving mutant:
  M001  seatbox/live_classifiers.py:185  small frame guard in _looks_like_schedule_grid
  M002  seatbox/privacy_mask.py:157      default bounds_valid=True in extract_protected_rects
  M006  seatbox/live_classifiers.py:64   early-return guards in _resize_jpeg_if_needed
  M007  seatbox/privacy_mask.py:111      hidden OR unmapped skip in extract_window_privacy_rects
  M008  seatbox/retry_utils.py:48        delta-seconds return in parse_retry_after
  M010  seatbox/grounder_server.py:205   idle elapsed subtraction in reap_idle_grounder
  M011  seatbox/live_classifiers.py:55   im.width > max_width check in _encode_rgb_to_jpeg
  M013  seatbox/retry_utils.py:158       non-param 400 guard with hint override in strip_optional_param_on_400
  M014  seatbox/safety_guard.py:232      empty-app guard in needs_command_review
  M015  seatbox/grounder_server.py:203   reaped=False when no activity timestamp
  M016  seatbox/live_classifiers.py:60   JPEG bytes return in _encode_rgb_to_jpeg
  M018  seatbox/retry_utils.py:55        HTTP-date subtraction in parse_retry_after
  M019  seatbox/safety_guard.py:395      env -S expansion counter increment in detect_destructive_shell
  M020  seatbox/grounder_server.py:137   equivalent mutant (x, y assigned atomically); fallback regex covered
  M021  seatbox/live_classifiers.py:88   non-empty jpeg guard in _crop_jpeg_to_region
  M024  seatbox/safety_guard.py:397      token splice concatenation during env -S expansion
"""
from __future__ import annotations

import email.utils
import io
import shlex
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from seatbox import grounder_server, live_classifiers
from seatbox.grounder_server import parse_grounder_point, reap_idle_grounder
from seatbox.live_classifiers import (
    _crop_jpeg_to_region,
    _encode_rgb_to_jpeg,
    _looks_like_schedule_grid,
    _resize_jpeg_if_needed,
)
from seatbox.privacy_mask import extract_protected_rects, extract_window_privacy_rects
from seatbox.retry_utils import parse_retry_after, strip_optional_param_on_400
from seatbox.safety_guard import detect_destructive_shell, needs_command_review


def _make_jpeg(width: int, height: int, color: tuple[int, int, int] = (80, 120, 160)) -> bytes:
    image_mod = pytest.importorskip("PIL.Image")
    buf = io.BytesIO()
    image_mod.new("RGB", (width, height), color).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _jpeg_size(jpeg_bytes: bytes) -> tuple[int, int]:
    image_mod = pytest.importorskip("PIL.Image")
    with image_mod.open(io.BytesIO(jpeg_bytes)) as im:
        return im.size


# --- seatbox/live_classifiers.py (M001, M006, M011, M016, M021) ---


def test_m001_schedule_grid_rejects_small_frames() -> None:
    pytest.importorskip("numpy")
    assert _looks_like_schedule_grid(_make_jpeg(100, 100)) is False
    assert _looks_like_schedule_grid(_make_jpeg(400, 150)) is False
    assert _looks_like_schedule_grid(_make_jpeg(250, 300)) is False


def test_m006_resize_jpeg_early_returns(monkeypatch: pytest.MonkeyPatch) -> None:
    wide_jpeg = _make_jpeg(200, 100)
    assert _resize_jpeg_if_needed(b"", max_width=100, quality=80) == b""
    assert _resize_jpeg_if_needed(wide_jpeg, max_width=0, quality=80) == wide_jpeg
    assert _resize_jpeg_if_needed(wide_jpeg, max_width=-10, quality=80) == wide_jpeg
    monkeypatch.setattr(live_classifiers, "Image", None)
    assert _resize_jpeg_if_needed(wide_jpeg, max_width=100, quality=80) == wide_jpeg


def test_m011_m016_encode_rgb_to_jpeg_resizes_only_when_wider() -> None:
    np = pytest.importorskip("numpy")
    wide_rgb = np.full((100, 200, 3), 128, dtype=np.uint8)
    encoded_wide = _encode_rgb_to_jpeg(wide_rgb, max_width=100, quality=85)
    assert isinstance(encoded_wide, bytes) and encoded_wide.startswith(b"\xff\xd8")
    assert _jpeg_size(encoded_wide) == (100, 50)

    narrow_rgb = np.full((50, 100, 3), 128, dtype=np.uint8)
    encoded_narrow = _encode_rgb_to_jpeg(narrow_rgb, max_width=200, quality=85)
    assert isinstance(encoded_narrow, bytes) and encoded_narrow.startswith(b"\xff\xd8")
    assert _jpeg_size(encoded_narrow) == (100, 50)


def test_m021_crop_jpeg_to_region_crops_valid_jpeg() -> None:
    src = _make_jpeg(200, 100)
    cropped = _crop_jpeg_to_region(src, (20, 10, 80, 40), src_size=(200, 100), quality=85)
    assert isinstance(cropped, bytes) and cropped.startswith(b"\xff\xd8")
    assert _jpeg_size(cropped) == (80, 40)
    assert _crop_jpeg_to_region(b"", (0, 0, 10, 10), src_size=(200, 100), quality=85) is None


# --- seatbox/privacy_mask.py (M002, M007) ---


def test_m002_extract_protected_rects_defaults_bounds_valid_true() -> None:
    node_without_flag = SimpleNamespace(
        role="password text",
        states=[],
        name="Password",
        bounds=(10, 20, 120, 32),
    )
    node_invalid_bounds = SimpleNamespace(
        role="password text",
        states=[],
        name="Password",
        bounds=(10, 20, 120, 32),
        bounds_valid=False,
    )
    assert extract_protected_rects(ax_nodes=[node_without_flag]) == [(10, 20, 120, 32)]
    assert extract_protected_rects(ax_nodes=[node_invalid_bounds]) == []


def test_m007_extract_window_privacy_rects_skips_hidden_or_unmapped() -> None:
    hidden_only = {
        "class": "keepassxc",
        "title": "Vault",
        "hidden": True,
        "mapped": True,
        "at": [0, 0],
        "size": [100, 100],
    }
    unmapped_only = {
        "class": "keepassxc",
        "title": "Vault",
        "hidden": False,
        "mapped": False,
        "at": [0, 0],
        "size": [100, 100],
    }
    visible = {
        "class": "keepassxc",
        "title": "Vault",
        "hidden": False,
        "mapped": True,
        "at": [5, 10],
        "size": [200, 150],
    }
    assert extract_window_privacy_rects([hidden_only]) == []
    assert extract_window_privacy_rects([unmapped_only]) == []
    assert extract_window_privacy_rects([visible]) == [(5, 10, 200, 150)]


# --- seatbox/retry_utils.py (M008, M013, M018) ---


def test_m008_parse_retry_after_delta_seconds() -> None:
    assert parse_retry_after("5.5") == pytest.approx(5.5)
    assert parse_retry_after("0") == pytest.approx(0.0)
    assert parse_retry_after("-1") is None
    assert parse_retry_after("nan") is None


def test_m018_parse_retry_after_http_date() -> None:
    future_hdr = email.utils.format_datetime(
        datetime.now(timezone.utc) + timedelta(seconds=60),
        usegmt=True,
    )
    secs = parse_retry_after(future_hdr)
    assert secs is not None and 45.0 <= secs <= 75.0

    past_hdr = email.utils.format_datetime(
        datetime.now(timezone.utc) - timedelta(seconds=60),
        usegmt=True,
    )
    assert parse_retry_after(past_hdr) == pytest.approx(0.0)


def test_m013_strip_optional_param_non_param_400_guard() -> None:
    # Matches both _NON_PARAM_400_RE and _GENERIC_PARAM_ERROR_RE without naming reasoning_effort/response_format.
    payload_a: dict[str, object] = {"reasoning_effort": "high", "response_format": {"type": "json_object"}}
    caps_a: dict[str, bool] = {}
    assert strip_optional_param_on_400(payload_a, caps_a, "unsupported parameter due to invalid image format") is None
    assert "reasoning_effort" in payload_a and "response_format" in payload_a
    assert caps_a == {}

    # Matches _NON_PARAM_400_RE AND explicitly names reasoning_effort: must still strip.
    payload_b: dict[str, object] = {"reasoning_effort": "high", "response_format": {"type": "json_object"}}
    caps_b: dict[str, bool] = {}
    assert strip_optional_param_on_400(payload_b, caps_b, "invalid image error mentioning reasoning_effort") == "reasoning_effort"
    assert "reasoning_effort" not in payload_b
    assert caps_b.get("reasoning_effort") is False


# --- seatbox/grounder_server.py (M010, M015, M020) ---


def test_m015_reap_idle_grounder_no_activity_timestamp(
    tmp_path: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    port = 19481
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.delitem(grounder_server._IDLE_LOCK_STATE, port, raising=False)
    res = reap_idle_grounder(port=port, idle_ttl_s=300.0)
    assert res == {"ok": True, "reaped": False, "reason": "no_activity_timestamp"}


def test_m010_reap_idle_grounder_subtracts_activity_timestamp(
    tmp_path: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    port = 19482
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.delitem(grounder_server._IDLE_LOCK_STATE, port, raising=False)
    activity_file = grounder_server.default_activity_file(port)
    activity_file.parent.mkdir(parents=True, exist_ok=True)
    activity_file.write_text("1000.0\n", encoding="utf-8")

    res = reap_idle_grounder(port=port, idle_ttl_s=300.0, now=1012.0)
    assert res["ok"] is True
    assert res["reaped"] is False
    assert res["idle_s"] == pytest.approx(12.0)


def test_m020_parse_grounder_point_regex_fallback() -> None:
    """Covers the regex fallback path; M020 (or -> and on `x is None or y is None`) is equivalent
    because x and y are only assigned atomically via `x, y = float(pt[0]), float(pt[1])`."""
    assert parse_grounder_point("(250, 500)") == (0.25, 0.5)
    assert parse_grounder_point('{"found": true, "point": ["bad", 500]} [400, 600]') == (0.4, 0.6)
    assert parse_grounder_point('{"found": true, "point": [200, 300]}') == (0.2, 0.3)


# --- seatbox/safety_guard.py (M014, M019, M024) ---


def test_m014_needs_command_review_empty_and_shell() -> None:
    assert needs_command_review(None) is False
    assert needs_command_review("") is False
    assert needs_command_review("   ") is False
    assert needs_command_review("bash") is True
    assert needs_command_review("/usr/bin/python3", "-c 'print(1)'") is True


def test_m019_detect_destructive_shell_env_split_depth_limit() -> None:
    cmd = "id"
    for _ in range(12):
        cmd = f"env -S {shlex.quote(cmd)}"
    assert detect_destructive_shell(cmd) == "env_split_string_depth_limit"


def test_m024_detect_destructive_shell_env_split_expands_tokens() -> None:
    assert detect_destructive_shell("env -S 'rm -rf /tmp/example'") == "rm -rf"
    assert detect_destructive_shell("env -S 'ls -la /tmp'") == ""
