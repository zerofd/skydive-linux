"""Environment readiness check (`seatbox doctor [--json]`) — Doctor v2 (T0044, REQ-12).

Probes all 9 capability groups without downloading binaries or packages:
  1. binary (`path`, `exists`, `source`, `cap_diff_supported`)
  2. wayland (`ok`, display dimensions, `scale`, `transform`, `outputs`, protocol flags)
  3. hyprland_ipc (`available`, `socket`, `event_socket_available`, `lua_dispatch`)
  4. isolated_seat (`available`, `sway_bin`, `dbus_daemon`, `dbus_run_session`, `dri_render_node`)
  5. browser_cdp (`available`, `chromium_bin`, `playwright`)
  6. atspi (`available`, `bus_connected`, `editable_text_binding`, `action_binding`)
  7. tracking (`backend`: `cv2` | `numpy` | `unavailable`, `cv2`, `numpy`, `pillow`)
  8. pointing (`endpoint`, `reachable` with 250 ms timeout, `ocr_fallback`)
  9. input_guard (`pointer_drift`, `focus_watch`, `event_socket`, `keyboard_signal`, `isolated_seat_recommended`)
"""
from __future__ import annotations

import importlib.util
import logging
import os
import shutil
import socket
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .input_guard import InputGuard
from .native_client import NativeWaylandClient, find_wl_binary
from .seat_apps import find_chromium_binary
from .tracking import tracking_backend

_log = logging.getLogger(__name__)

def _binary_supports_cap_diff(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        data = path.read_bytes()
        return b"CAP_DIFF" in data
    except OSError:
        return False


def _probe_atspi() -> dict[str, bool]:
    info = {
        "available": False,
        "bus_connected": False,
        "editable_text_binding": False,
        "action_binding": False,
    }
    try:
        import gi

        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi
    except (ImportError, ValueError):
        return info
    if Atspi is None:
        return info
    info["available"] = True
    info["editable_text_binding"] = hasattr(Atspi, "EditableText")
    info["action_binding"] = hasattr(Atspi, "Action")
    if not (os.environ.get("AT_SPI_BUS_ADDRESS") or os.environ.get("DBUS_SESSION_BUS_ADDRESS")):
        return info
    try:
        info["bus_connected"] = Atspi.get_desktop(0) is not None
    except (RuntimeError, OSError, ValueError) as exc:
        _log.debug("AT-SPI desktop probe failed: %s", exc)
    return info


def _probe_isolated_seat() -> dict[str, Any]:
    sway_bin = shutil.which("sway") or ""
    dbus_daemon = shutil.which("dbus-daemon") or ""
    dbus_run = shutil.which("dbus-run-session") or ""
    dri_node = "/dev/dri/renderD128"
    dri_ok = os.path.exists(dri_node)
    return {
        "available": bool(sway_bin and (dbus_daemon or dbus_run)),
        "sway_bin": sway_bin,
        "dbus_daemon": dbus_daemon,
        "dbus_run_session": dbus_run,
        "dri_render_node": dri_node if dri_ok else "",
        "gpu_render_available": dri_ok,
    }


def _probe_browser_cdp() -> dict[str, Any]:
    chrom = find_chromium_binary()
    pw = bool(importlib.util.find_spec("playwright"))
    return {
        "available": bool(chrom and pw),
        "chromium_bin": chrom,
        "playwright": pw,
    }


def _probe_tracking() -> dict[str, Any]:
    has_cv2 = bool(importlib.util.find_spec("cv2"))
    has_np = bool(importlib.util.find_spec("numpy"))
    has_pil = bool(importlib.util.find_spec("PIL"))
    return {
        "backend": tracking_backend(),
        "cv2": bool(has_cv2 and has_np),
        "numpy": bool(has_np and has_pil),
        "pillow": has_pil,
    }


def _probe_pointing(timeout_s: float = 0.25) -> dict[str, Any]:
    endpoint = (
        os.environ.get("SEATBOX_POINTING_URL")
        or os.environ.get("SEATBOX_GROUNDER_URL")
        or "http://127.0.0.1:11480"
    ).strip()
    reachable = False
    error = ""
    try:
        parsed = urlparse(endpoint if "://" in endpoint else f"http://{endpoint}")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        with socket.create_connection((host, port), timeout=timeout_s):
            reachable = True
    except OSError as exc:
        error = str(exc)
    tesseract = shutil.which("tesseract") or ""
    return {
        "endpoint": endpoint,
        "reachable": reachable,
        "ocr_fallback": bool(tesseract),
        "tesseract_bin": tesseract,
        "error": "" if reachable else error,
    }


def _collect_degraded(report: dict[str, Any]) -> list[str]:
    wl = report["wayland"]
    degraded: list[str] = []
    if not report["binary"]["exists"]:
        degraded.append("binary_missing_run_make_C_native")
    elif not report["binary"]["cap_diff_supported"]:
        degraded.append("binary_outdated_missing_cap_diff_rebuild_native")
    if not report["clipboard"]["wl_copy"] or not report["clipboard"]["wl_paste"]:
        degraded.append("clipboard_unavailable")
    if not report["atspi"]["bus_connected"]:
        degraded.append("atspi_bus_unavailable")
    if not report["hyprland_ipc"]["available"]:
        degraded.append("hyprland_ipc_unavailable")
    if not report["isolated_seat"]["available"]:
        degraded.append("isolated_seat_unavailable_install_sway_dbus")
    if not report["browser_cdp"]["available"]:
        degraded.append("browser_cdp_unavailable_install_chromium_playwright")
    if report["tracking"]["backend"] == "unavailable":
        degraded.append("tracking_unavailable_install_numpy_pillow")
    if not report["pointing"]["reachable"] and not report["pointing"]["ocr_fallback"]:
        degraded.append("pointing_unavailable_start_grounder_or_install_tesseract")
    if wl.get("scale", 1) != 1:
        degraded.append(f"non_unit_output_scale:{wl.get('scale')}")
    if wl.get("transform", 0) != 0:
        degraded.append(f"rotated_output_transform:{wl.get('transform')}")
    ig = report.get("input_guard") or {}
    if report["hyprland_ipc"]["available"] and not ig.get("keyboard_signal", False):
        degraded.append("keyboard_takeover_signal_unavailable_use_isolated_seat")
    return degraded


def _probe_warm_providers_safe() -> dict[str, Any]:
    try:
        from .warm_providers import probe_warm_providers

        return probe_warm_providers()
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        return {"error": str(exc)}


def _probe_control_socket() -> dict[str, Any]:
    try:
        from .control_socket import default_control_socket_path, hyprland_abort_bind_configured

        sock = default_control_socket_path()
        return {
            "path": str(sock),
            "listening": sock.exists(),
            "hypr_abort_bind": hyprland_abort_bind_configured(),
        }
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        return {"error": str(exc)}


def _probe_audio(timeout_s: float = 0.25) -> dict[str, Any]:
    whisper_url = (os.environ.get("SEATBOX_WHISPER_URL") or "http://127.0.0.1:8093").strip()
    whisper_reachable = False
    error = ""
    try:
        parsed = urlparse(whisper_url if "://" in whisper_url else f"http://{whisper_url}")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8093
        with socket.create_connection((host, port), timeout=timeout_s):
            whisper_reachable = True
    except OSError as exc:
        error = str(exc)
    pw_record = shutil.which("pw-record") or ""
    parec = shutil.which("parec") or ""
    faster_whisper = bool(importlib.util.find_spec("faster_whisper"))
    has_stt = bool(whisper_reachable or faster_whisper)
    return {
        "whisper_endpoint": whisper_url,
        "whisper_reachable": whisper_reachable,
        "faster_whisper_installed": faster_whisper,
        "mic_capture_tool": pw_record or parec,
        "ptt_ready": bool(has_stt and (pw_record or parec)),
        "error": "" if has_stt else error,
    }


def _probe_model_readiness(pointing_info: dict[str, Any], warm_providers: dict[str, Any]) -> dict[str, Any]:
    cli_ready = [
        name for name, st in (warm_providers or {}).items()
        if isinstance(st, dict) and (st.get("available") or st.get("installed"))
    ]
    has_api_key = bool(
        os.environ.get("SEATBOX_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("ANTHROPIC_API_KEY")
        or os.environ.get("GROQ_API_KEY")
        or os.environ.get("OPENROUTER_API_KEY")
    )
    return {
        "local_grounder_reachable": bool(pointing_info.get("reachable")),
        "local_cli_providers": cli_ready,
        "api_key_configured": has_api_key,
        "offline_demo_available": True,
        "any_model_ready": bool(cli_ready or has_api_key or pointing_info.get("reachable")),
    }


async def run_doctor() -> dict[str, Any]:
    wl_bin, wl_source = find_wl_binary()
    atspi_info = _probe_atspi()
    seat_info = _probe_isolated_seat()
    cdp_info = _probe_browser_cdp()
    track_info = _probe_tracking()
    pointing_info = _probe_pointing(timeout_s=0.25)
    audio_info = _probe_audio(timeout_s=0.25)
    warm_info = _probe_warm_providers_safe()
    model_info = _probe_model_readiness(pointing_info, warm_info)
    private_ready = bool(wl_bin.exists() and seat_info.get("available"))

    report: dict[str, Any] = {
        "binary": {
            "path": str(wl_bin),
            "exists": wl_bin.exists(),
            "source": wl_source,
            "cap_diff_supported": _binary_supports_cap_diff(wl_bin),
        },
        "wayland": {"ok": False},
        "hyprland_ipc": {"available": False},
        "isolated_seat": seat_info,
        "private_desktop": {
            "ready": private_ready,
            "requires": [] if private_ready else (
                (["binary"] if not wl_bin.exists() else [])
                + (["sway_and_dbus"] if not seat_info.get("available") else [])
            ),
        },
        "host_display": {
            "wayland_display": os.environ.get("WAYLAND_DISPLAY", ""),
            "ready": False,
        },
        "browser_cdp": cdp_info,
        "atspi": atspi_info,
        "tracking": track_info,
        "pointing": pointing_info,
        "audio": audio_info,
        "model": model_info,
        "clipboard": {
            "wl_copy": bool(shutil.which("wl-copy")),
            "wl_paste": bool(shutil.which("wl-paste")),
        },
        "optional": {
            "atspi": atspi_info["available"],
            "atspi_bus": atspi_info["bus_connected"],
            "tracking_backend": track_info["backend"],
            "tracking_cv2": track_info["cv2"],
            "pillow": track_info["pillow"],
        },
        "warm_providers": warm_info,
        "control_socket": _probe_control_socket(),
    }

    client = NativeWaylandClient(binary_path=wl_bin if wl_bin.exists() else None)
    report["hyprland_ipc"]["available"] = client.hypr.available
    if client.hypr.available:
        report["hyprland_ipc"]["socket"] = client.hypr.sock_path
        report["hyprland_ipc"]["event_socket_available"] = client.hypr.event_socket_available
        report["hyprland_ipc"]["lua_dispatch"] = client.hypr.lua_dispatch
    report["input_guard"] = InputGuard().capabilities(
        hypr_available=client.hypr.available,
        event_socket_available=client.hypr.event_socket_available,
        keyboard_signal=False,
    )

    if not wl_bin.exists():
        report["wayland"] = {"ok": False, "error": "binary_missing"}
    elif not os.environ.get("WAYLAND_DISPLAY"):
        report["wayland"] = {"ok": False, "error": "no_wayland_display"}
    else:
        try:
            report["wayland"] = await client.start()
        except (OSError, RuntimeError, ValueError) as exc:
            report["wayland"] = {"ok": False, "error": str(exc)}
        finally:
            await client.close()

    wl = report["wayland"]
    has_cap = bool(wl.get("ok") and wl.get("has_screencopy"))
    has_input = bool(wl.get("ok") and wl.get("has_pointer") and wl.get("has_keyboard"))
    report["host_display"]["ready"] = bool(has_cap and has_input)
    mode = "full_control" if (has_cap and has_input) else ("read_only" if has_cap else "unavailable")
    report["degraded"] = _collect_degraded(report)
    report["mode"] = mode
    report["private_ready"] = private_ready
    report["ok"] = mode == "full_control"
    if not report["ok"] and "error" not in report:
        report["error"] = str(wl.get("error") or f"mode_{mode}")
    return report
