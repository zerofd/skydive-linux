"""GPU-accelerated warm profile browser & GUI app launcher inside isolated seats (T0010)."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .policy import SecurityPolicy
from .seat import SeatHandle

_BLOCKED_CHROMIUM_EXTRA_FLAGS: frozenset[str] = frozenset({
    "--user-data-dir",
    "--remote-debugging-port",
    "--remote-debugging-address",
    "--remote-allow-origins",
    "--disable-web-security",
    "--no-sandbox",
})
_ALLOWED_CHROMIUM_URL_SCHEMES: frozenset[str] = frozenset({
    "http",
    "https",
    "file",
    "about",
    "data",
})


def _validate_chromium_url(url: str) -> str:
    """Validate Chromium startup URL to block CLI flag injection and disallowed schemes."""
    raw = "" if url is None else str(url)
    if any(ch in raw for ch in ("\x00", "\r", "\n")):
        raise ValueError(f"Invalid Chromium launch URL (control character rejected): {raw!r}")
    clean = raw.strip()
    if clean.startswith("-"):
        raise ValueError(f"Invalid Chromium launch URL (flag injection rejected): {raw!r}")
    if clean:
        scheme = urlparse(clean).scheme.lower()
        if scheme not in _ALLOWED_CHROMIUM_URL_SCHEMES:
            raise ValueError(f"Disallowed Chromium launch URL scheme: {scheme or 'none'!r}")
    return clean


def find_chromium_binary() -> str:
    """Resolve the configured executable or find a browser on PATH."""
    configured = os.environ.get("SEATBOX_CHROMIUM_BIN", "").strip()
    if configured:
        return shutil.which(configured) or ""
    for name in ("chromium", "chromium-browser", "google-chrome", "chrome"):
        executable = shutil.which(name)
        if executable:
            return executable
    return ""


def chromium_env_flags() -> list[str]:
    """Optional container/CI flags (opt-in via SEATBOX_CHROMIUM_NO_SANDBOX=1)."""
    if os.environ.get("SEATBOX_CHROMIUM_NO_SANDBOX", "").strip().lower() in ("1", "true", "yes"):
        return ["--no-sandbox", "--test-type", "--disable-infobars", "--disable-gpu", "--disable-dev-shm-usage"]
    return []


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_cdp_version(port: int, proc: subprocess.Popen[Any], timeout_s: float) -> dict[str, Any]:
    deadline = time.monotonic() + max(0.2, timeout_s)
    last_err = "timeout"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"chromium_exited_early:{proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=0.5) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = str(exc)
            time.sleep(0.08)
    raise RuntimeError(f"cdp_ready_timeout:{last_err}")


def _kill_proc_group(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=1.0)
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=0.5)


class SeatAppLauncher:
    """Launches allowlisted GUI apps & warm-profile headed Chromium strictly inside an isolated seat."""

    def __init__(self, policy: SecurityPolicy | None = None) -> None:
        self.policy = policy or SecurityPolicy()

    @staticmethod
    def chromium_gpu_flags(render_node: str | None) -> list[str]:
        """Return GPU acceleration flags when a DRM render node is present, else SwiftShader fallback."""
        if render_node and render_node.strip():
            # Use ANGLE/EGL (radeonsi/iris/nouveau) rather than --enable-features=Vulkan:
            # Vulkan ANGLE silently leaves accelerated 2D <canvas> blank on Chromium 159 +
            # headless Sway (getImageData returns [0,0,0,0]) and clobbers other --enable-features.
            return [
                "--use-gl=angle",
                "--use-angle=gl-egl",
                "--enable-gpu-rasterization",
                "--ignore-gpu-blocklist",
            ]
        return [
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
        ]

    def launch_app(
        self,
        seat: SeatHandle,
        argv: list[str],
        *,
        allowlist: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        if not seat.is_healthy():
            return {"ok": False, "status": "unavailable", "error": f"seat_not_ready:{seat.seat_id}"}
        ok, reason = self.policy.check_seat_app(argv, allowlist=allowlist)
        if not ok:
            return {"ok": False, "status": "blocked", "error": f"policy_denied:{reason}"}
        exe = argv[0]
        if not os.path.isabs(exe):
            resolved = shutil.which(exe)
            if not resolved:
                return {"ok": False, "status": "unavailable", "error": f"app_not_found:{exe}"}
            argv = [resolved, *argv[1:]]
        elif not os.path.exists(exe):
            return {"ok": False, "status": "unavailable", "error": f"app_not_found:{exe}"}

        proc = subprocess.Popen(
            argv,
            env=dict(seat.env),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        seat.track_process(proc)
        return {"ok": True, "status": "ready", "pid": proc.pid, "seat_id": seat.seat_id, "app": Path(argv[0]).name}

    def launch_chromium(
        self,
        seat: SeatHandle,
        *,
        profile_dir: str | Path | None = None,
        cdp_port: int = 0,
        url: str = "about:blank",
        startup_timeout_s: float = 10.0,
        extra_args: list[str] | None = None,
    ) -> dict[str, Any]:
        clean_url = _validate_chromium_url(url)
        if not seat.is_healthy():
            return {"ok": False, "status": "unavailable", "error": f"seat_not_ready:{seat.seat_id}"}

        chrome = find_chromium_binary()
        if not chrome:
            return {"ok": False, "status": "unavailable", "error": "chromium_not_found"}

        ok_app, reason_app = self.policy.check_seat_app([chrome])
        if not ok_app:
            return {"ok": False, "status": "blocked", "error": f"policy_denied:{reason_app}"}

        env_flags = chromium_env_flags()
        no_sandbox_allowed = "--no-sandbox" in env_flags
        for raw_arg in extra_args or ():
            flag = str(raw_arg or "").strip().split("=", 1)[0].lower()
            if flag in _BLOCKED_CHROMIUM_EXTRA_FLAGS:
                if flag == "--no-sandbox" and no_sandbox_allowed:
                    continue
                return {"ok": False, "status": "blocked", "error": f"policy_denied:disallowed_chromium_arg:{flag}"}

        prof = Path(profile_dir).expanduser() if profile_dir is not None else (seat.runtime_dir / "chromium-profile")
        ok_prof, reason_prof = self.policy.check_browser_profile_dir(prof)
        if not ok_prof:
            return {"ok": False, "status": "blocked", "error": f"policy_denied:{reason_prof}"}
        prof.mkdir(parents=True, exist_ok=True)

        port = int(cdp_port) if cdp_port and int(cdp_port) > 0 else _free_loopback_port()
        w = int(seat.output.get("w", 1280))
        h = int(seat.output.get("h", 720))
        wlr_renderer = seat.env.get("WLR_RENDERER", "").strip().lower()
        render_node = None if wlr_renderer == "pixman" else (seat.drm_render_node or seat.env.get("WLR_RENDER_DRM_DEVICE"))
        gpu_flags = [] if "--disable-gpu" in env_flags else self.chromium_gpu_flags(render_node)
        argv = [
            chrome,
            "--ozone-platform=wayland",
            "--force-renderer-accessibility",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-networking",
            "--disable-sync",
            *gpu_flags,
            *env_flags,
            f"--user-data-dir={prof}",
            f"--remote-debugging-port={port}",
            "--remote-debugging-address=127.0.0.1",
            f"--window-size={w},{h}",
            *(extra_args or []),
            "--",
            *([clean_url] if clean_url else []),
        ]
        proc = subprocess.Popen(
            argv,
            env=dict(seat.env),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        seat.track_process(proc)
        try:
            ver = _wait_cdp_version(port, proc, startup_timeout_s)
        except Exception as exc:
            _kill_proc_group(proc)
            return {"ok": False, "status": "unavailable", "error": f"chromium_start_failed:{exc}"}

        seat.cdp_port = port
        return {
            "ok": True,
            "status": "ready",
            "seat_id": seat.seat_id,
            "pid": proc.pid,
            "cdp_port": port,
            "cdp_url": f"http://127.0.0.1:{port}",
            "profile_dir": str(prof),
            "version": ver,
        }
