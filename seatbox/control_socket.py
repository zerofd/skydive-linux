"""Sub-1ms private Unix control socket for Hyprland instant-abort, pause/resume, and mid-flight steer (`seatbox` v0.6 Phase 6).

Closes Wayland's shared-desktop `keyboard_signal=false` blind spot by letting Hyprland global
keybinds (`bind = SUPER, Escape, exec, seatbox control abort`) immediately release all virtual
pointer/keyboard state, cancel active turns, and clear overlays without spawning a heavy Python
runtime or polling disk.
"""
from __future__ import annotations
import logging

import asyncio
import contextlib
import json
import os
import socket
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from .fast_actor import default_abort_file
from .timing import monotonic_ms

_log = logging.getLogger(__name__)

HYPR_BINDS_SNIPPET = """# Seatbox floating overlay rules & instant control binds (put in ~/.config/hypr/hyprland.conf)
bind = CTRL, Space, exec, seatbox control toggle-bar
bind = SUPER, Escape, exec, seatbox control abort
bind = SUPER SHIFT, P, exec, seatbox control toggle-pip
windowrulev2 = float, title:^(Seatbox Bar|Seatbox PiP Cockpit|Seatbox)$
windowrulev2 = pin, title:^(Seatbox Bar|Seatbox PiP Cockpit|Seatbox)$
windowrulev2 = center, title:^(Seatbox Bar|Seatbox)$
windowrulev2 = size 680 120, title:^(Seatbox Bar)$
"""


def default_control_socket_path() -> Path:
    runtime_dir = Path(os.environ.get("XDG_RUNTIME_DIR", f"/tmp/seatbox-run-{os.getuid()}"))
    return runtime_dir / "seatbox-control.sock"


def hyprland_abort_bind_configured(config_paths: list[Path] | None = None) -> bool:
    """Check whether any standard Hyprland config binds `seatbox control abort` (or `seatbox abort`)."""
    candidates = config_paths or [
        Path.home() / ".config" / "hypr" / "hyprland.conf",
        Path.home() / ".config" / "hypr" / "bindings.conf",
        Path.home() / ".config" / "hypr" / "keybinds.conf",
    ]
    for p in candidates:
        if not p.is_file():
            continue
        with contextlib.suppress(OSError):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if "seatbox control abort" in txt or "seatbox abort" in txt:
                return True
    return False


ControlHandler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]] | dict[str, Any]]


class ControlSocketServer:
    """Async private Unix domain socket server (`0600`) for instant Seatbox desktop control."""

    def __init__(
        self,
        *,
        socket_path: Path | None = None,
        on_abort: ControlHandler | None = None,
        on_pause: ControlHandler | None = None,
        on_resume: ControlHandler | None = None,
        on_steer: ControlHandler | None = None,
        on_toggle_bar: ControlHandler | None = None,
        on_toggle_pip: ControlHandler | None = None,
        on_status: ControlHandler | None = None,
    ) -> None:
        self.socket_path = socket_path or default_control_socket_path()
        self._handlers: dict[str, ControlHandler | None] = {
            "abort": on_abort,
            "pause": on_pause,
            "resume": on_resume,
            "steer": on_steer,
            "toggle-bar": on_toggle_bar,
            "toggle-pip": on_toggle_pip,
            "status": on_status,
        }
        self._server: asyncio.AbstractServer | None = None

    async def start(self) -> Path:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        if self.socket_path.exists():
            with contextlib.suppress(OSError):
                self.socket_path.unlink()
        self._server = await asyncio.start_unix_server(self._handle_client, path=str(self.socket_path))
        with contextlib.suppress(OSError):
            os.chmod(self.socket_path, 0o600)
        return self.socket_path

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await self._server.wait_closed()
            self._server = None
        if self.socket_path.exists():
            with contextlib.suppress(OSError):
                self.socket_path.unlink()

    async def _dispatch(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = monotonic_ms()
        action = str(req.get("action") or "").strip().lower()
        if action not in self._handlers:
            return {"ok": False, "error": f"unknown_action:{action}"}

        # Always touch abort file immediately on abort even if handler is slow or absent
        if action == "abort":
            af = default_abort_file()
            with contextlib.suppress(OSError):
                af.parent.mkdir(parents=True, exist_ok=True)
                af.write_text(f"{time.time():.6f}\n", encoding="utf-8")

        handler = self._handlers.get(action)
        if handler is None:
            return {
                "ok": True,
                "action": action,
                "handled": action == "abort",
                "latency_ms": round(monotonic_ms() - t0, 3),
            }
        try:
            res = handler(req)
            if asyncio.iscoroutine(res):
                res = await res
            payload: dict[str, Any] = dict(res) if isinstance(res, dict) else {"result": res}
            payload.setdefault("ok", True)
            payload["action"] = action
            payload["latency_ms"] = round(monotonic_ms() - t0, 3)
            return payload
        except Exception as exc:
            _log.debug("control socket handler failed for %s: %s", action, exc)
            return {
                "ok": False,
                "action": action,
                "error": f"{type(exc).__name__}:{exc}",
                "latency_ms": round(monotonic_ms() - t0, 3),
            }

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            line = await asyncio.wait_for(reader.readline(), timeout=2.0)
            if not line:
                return
            try:
                req = json.loads(line.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                req = {}
            resp = await self._dispatch(req if isinstance(req, dict) else {})
            writer.write((json.dumps(resp, separators=(",", ":")) + "\n").encode("utf-8"))
            await writer.drain()
        except (OSError, TimeoutError, ValueError, TypeError, RuntimeError) as exc:
            _log.debug("control socket client handler failed: %s", exc)
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()


def send_control_command(
    action: str,
    *,
    text: str = "",
    socket_path: Path | None = None,
    timeout_s: float = 1.0,
) -> dict[str, Any]:
    """Synchronously send a single-line control command (<2 ms typical)."""
    t0 = monotonic_ms()
    sock_path = socket_path or default_control_socket_path()
    act = str(action or "").strip().lower()

    # Fallback guarantee for `abort`: touch abort file even if no daemon socket is running
    if act == "abort":
        af = default_abort_file()
        with contextlib.suppress(OSError):
            af.parent.mkdir(parents=True, exist_ok=True)
            af.write_text(f"{time.time():.6f}\n", encoding="utf-8")

    if not sock_path.exists():
        if act == "abort":
            return {
                "ok": True,
                "action": "abort",
                "via": "abort_file_fallback",
                "latency_ms": round(monotonic_ms() - t0, 3),
            }
        return {
            "ok": False,
            "action": act,
            "error": f"control_socket_not_running:{sock_path}",
            "latency_ms": round(monotonic_ms() - t0, 3),
        }

    payload: dict[str, Any] = {"action": act}
    if text:
        payload["text"] = text
    raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout_s)
            s.connect(str(sock_path))
            s.sendall(raw)
            buf = bytearray()
            while len(buf) < 65536:
                chunk = s.recv(4096)
                if not chunk:
                    break
                buf.extend(chunk)
                if b"\n" in chunk:
                    break
        resp = json.loads(buf.decode("utf-8", errors="replace").strip() or "{}")
        if isinstance(resp, dict):
            resp["via"] = "control_socket"
            resp["client_latency_ms"] = round(monotonic_ms() - t0, 3)
            return resp
        return {"ok": False, "error": "invalid_control_response"}
    except (OSError, TimeoutError, ValueError) as exc:
        if act == "abort":
            return {
                "ok": True,
                "action": "abort",
                "via": "abort_file_fallback",
                "socket_error": str(exc),
                "latency_ms": round(monotonic_ms() - t0, 3),
            }
        return {"ok": False, "action": act, "error": str(exc)}
