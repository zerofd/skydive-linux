"""Direct Unix-socket client for Hyprland IPC (<0.2ms, no subprocess spawn)."""
from __future__ import annotations

import json
import os
import socket
from typing import Any


class HyprIPC:
    """Direct Unix-socket client for Hyprland IPC (no subprocess spawn)."""

    def __init__(self, env: dict[str, str] | None = None) -> None:
        src = env if env is not None else os.environ
        sig = src.get("HYPRLAND_INSTANCE_SIGNATURE", "")
        xdg = src.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
        self.sock_path = f"{xdg}/hypr/{sig}/.socket.sock" if sig else ""
        self.event_sock_path = f"{xdg}/hypr/{sig}/.socket2.sock" if sig else ""
        self._lua_dispatch: bool | None = None

    @property
    def available(self) -> bool:
        return bool(self.sock_path and os.path.exists(self.sock_path))

    @property
    def event_socket_available(self) -> bool:
        return bool(self.event_sock_path and os.path.exists(self.event_sock_path))

    @staticmethod
    def parse_event_line(line: str) -> tuple[str, str]:
        """Parse a Hyprland `.socket2.sock` event line (`event>>data`)."""
        if ">>" not in line:
            return line.strip(), ""
        name, data = line.split(">>", 1)
        return name.strip(), data.strip()

    def query(self, cmd: str) -> str:
        if not self.available or not self.sock_path:
            return ""
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            s.connect(self.sock_path)
            s.sendall(cmd.encode("utf-8"))
            chunks: list[bytes] = []
            while True:
                buf = s.recv(65536)
                if not buf:
                    break
                chunks.append(buf)
        return b"".join(chunks).decode("utf-8", errors="replace")

    def query_json(self, cmd: str) -> Any:
        raw = self.query(f"j/{cmd}")
        return json.loads(raw) if raw else None

    def cursor_pos(self) -> tuple[int, int] | None:
        raw = self.query("cursorpos").strip()
        if "," not in raw:
            return None
        try:
            a, b = raw.split(",", 1)
            return int(a.strip()), int(b.strip())
        except ValueError:
            return None

    def active_window(self) -> dict[str, Any]:
        return self.query_json("activewindow") or {}

    def clients(self) -> list[dict[str, Any]]:
        return self.query_json("clients") or []

    def monitors(self) -> list[dict[str, Any]]:
        return self.query_json("monitors") or []

    def active_monitor(self) -> dict[str, Any] | None:
        """Query live focused monitor (never cached across hotplug/rearrange — Freefall #748)."""
        mons = self.monitors()
        if not mons:
            return None
        return next((m for m in mons if m.get("focused")), None) or mons[0]

    def active_monitor_region(self) -> tuple[int, int, int, int] | None:
        """Return logical (x, y, w, h) of the active monitor for multi-monitor scoping (DeskDive #372)."""
        mon = self.active_monitor()
        if not mon:
            return None
        scale = float(mon.get("scale", 1.0) or 1.0)
        if scale <= 0:
            scale = 1.0
        w = int(round(int(mon.get("width", 0)) / scale))
        h = int(round(int(mon.get("height", 0)) / scale))
        if w <= 0 or h <= 0:
            return None
        return (int(mon.get("x", 0)), int(mon.get("y", 0)), w, h)

    def dispatch(self, dispatcher: str, arg: str = "") -> str:
        return self.query(f"dispatch {dispatcher} {arg}".strip())

    @property
    def lua_dispatch(self) -> bool:
        """Hyprland 0.56+ with a Lua config wraps socket dispatches in Lua."""
        if self._lua_dispatch is None:
            self._lua_dispatch = "hl.dispatch" in self.dispatch("__probe__")
        return self._lua_dispatch

    def dispatch_lua(self, expr: str) -> str:
        return self.query(f"dispatch {expr}".strip())

    def _focus_address(self, address: str) -> str:
        if self.lua_dispatch:
            return self.dispatch_lua(f"hl.dsp.focus({{ window = {json.dumps(f'address:{address}')} }})")
        return self.dispatch("focuswindow", f"address:{address}")

    def find_window(
        self,
        window: str | None = None,
        address: str | None = None,
        window_class: str | None = None,
        title: str | None = None,
    ) -> dict[str, Any] | None:
        clients = self.clients()
        if address:
            addr_l = address.lower()
            return next((c for c in clients if str(c.get("address", "")).lower() == addr_l), None)
        if window:
            wl = window.strip().lower()
            if wl.startswith("0x"):
                hit = next((c for c in clients if str(c.get("address", "")).lower() == wl), None)
                if hit:
                    return hit
            return (
                next((c for c in clients if wl in str(c.get("class") or "").lower()), None)
                or next((c for c in clients if wl in str(c.get("title") or "").lower()), None)
            )
        for c in clients:
            cls = str(c.get("class") or "")
            ttl = str(c.get("title") or "")
            if window_class and window_class.lower() in cls.lower():
                return c
            if title and title.lower() in ttl.lower():
                return c
        return None

    def focus_window(
        self,
        address: str | None = None,
        window_class: str | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        if address:
            out = self._focus_address(address)
            return {"ok": out.strip() == "ok", "reply": out.strip(), "address": address}
        win = self.find_window(window_class=window_class, title=title)
        if not win:
            return {"ok": False, "error": "window_not_found"}
        out = self._focus_address(str(win["address"]))
        return {
            "ok": out.strip() == "ok",
            "reply": out.strip(),
            "window": {"address": win["address"], "class": win.get("class") or "", "title": win.get("title") or ""},
        }

    def switch_workspace(self, workspace: str | int) -> dict[str, Any]:
        if self.lua_dispatch:
            ws = int(workspace) if str(workspace).lstrip("-").isdigit() else workspace
            out = self.dispatch_lua(f"hl.dsp.focus({{ workspace = {json.dumps(ws)} }})")
        else:
            out = self.dispatch("workspace", str(workspace))
        return {"ok": out.strip() == "ok", "reply": out.strip(), "workspace": str(workspace)}

    def launch(self, command: str) -> dict[str, Any]:
        """Launch a command via Hyprland `exec` (caller is responsible for command trust)."""
        if self.lua_dispatch:
            out = self.dispatch_lua(f"hl.dsp.exec_cmd({json.dumps(command)})")
        else:
            out = self.dispatch("exec", command)
        return {"ok": out.strip() == "ok", "reply": out.strip(), "command": command}

    def window_monitor(self, win: dict[str, Any]) -> dict[str, Any] | None:
        monitors = self.monitors()
        if not monitors:
            return None
        mon_id = win.get("monitor")
        ws_id = (win.get("workspace") or {}).get("id")
        return (
            next((m for m in monitors if m.get("id") == mon_id), None)
            or next((m for m in monitors if (m.get("activeWorkspace") or {}).get("id") == ws_id), None)
            or next((m for m in monitors if m.get("focused")), None)
            or monitors[0]
        )

    def is_window_visible(self, win: dict[str, Any]) -> tuple[bool, str]:
        ws = win.get("workspace") or {}
        ws_id = ws.get("id")
        ws_name = ws.get("name", "")
        for m in self.monitors():
            active = m.get("activeWorkspace") or {}
            special = m.get("specialWorkspace") or {}
            if ws_id is not None and active.get("id") == ws_id:
                return True, ""
            if ws_name and special.get("name") == ws_name:
                return True, ""
        return False, f"workspace_{ws_name or ws_id}_not_shown"

    def move_window_px(self, address: str, x: int, y: int) -> dict[str, Any]:
        if self.lua_dispatch:
            out = self.dispatch_lua(
                f"hl.dsp.window.move({{ x = {int(x)}, y = {int(y)}, window = {json.dumps(f'address:{address}')} }})"
            )
        else:
            out = self.dispatch("movewindowpixel", f"exact {int(x)} {int(y)},address:{address}")
        return {"ok": out.strip() == "ok", "reply": out.strip(), "x": int(x), "y": int(y)}

    def resize_window_px(self, address: str, w: int, h: int) -> dict[str, Any]:
        if self.lua_dispatch:
            out = self.dispatch_lua(
                f"hl.dsp.window.resize({{ x = {int(w)}, y = {int(h)}, window = {json.dumps(f'address:{address}')} }})"
            )
        else:
            out = self.dispatch("resizewindowpixel", f"exact {int(w)} {int(h)},address:{address}")
        return {"ok": out.strip() == "ok", "reply": out.strip(), "w": int(w), "h": int(h)}

    def fit_window(self, win: dict[str, Any], pad: int = 16) -> dict[str, Any]:
        addr = str(win.get("address") or "")
        if not addr:
            return {"ok": False, "error": "missing_address"}
        if not win.get("floating"):
            return {"ok": True, "moved": False, "reason": "tiled"}
        mon = self.window_monitor(win)
        if not mon:
            return {"ok": False, "error": "no_monitor"}
        res = mon.get("reserved") or [0, 0, 0, 0]
        left, top, right, bottom = [int(v) for v in res[:4]]
        mx, my = int(mon.get("x", 0)) + left, int(mon.get("y", 0)) + top
        mw = max(1, int(mon.get("width", 1920)) - left - right)
        mh = max(1, int(mon.get("height", 1080)) - top - bottom)
        wx, wy = [int(v) for v in win.get("at", [0, 0])]
        ww, wh = [int(v) for v in win.get("size", [800, 600])]
        nw = min(ww, max(100, mw - pad * 2))
        nh = min(wh, max(100, mh - pad * 2))
        nx = min(max(wx, mx + pad), mx + mw - nw - pad)
        ny = min(max(wy, my + pad), my + mh - nh - pad)
        resized = (nw, nh) != (ww, wh)
        moved = (nx, ny) != (wx, wy)
        if resized:
            self.resize_window_px(addr, nw, nh)
        if moved:
            self.move_window_px(addr, nx, ny)
        return {"ok": True, "moved": moved, "resized": resized, "at": [nx, ny], "size": [nw, nh]}

    def move_window_workspace(self, address: str, workspace: str | int, silent: bool = True) -> dict[str, Any]:
        ws = str(workspace)
        if self.lua_dispatch:
            follow = "false" if silent else "true"
            out = self.dispatch_lua(
                f"hl.dsp.window.move({{ workspace = {json.dumps(ws)}, window = {json.dumps(f'address:{address}')}, follow = {follow} }})"
            )
        else:
            disp = "movetoworkspacesilent" if silent else "movetoworkspace"
            out = self.dispatch(disp, f"{ws},address:{address}")
        return {"ok": out.strip() == "ok", "reply": out.strip(), "workspace": ws, "silent": silent}

    def send_shortcut(self, mods: str, key: str, address: str | None = None) -> dict[str, Any]:
        if self.lua_dispatch:
            target = f", window = {json.dumps(f'address:{address}')}" if address else ""
            out = self.dispatch_lua(
                f"hl.dsp.send_shortcut({{ mods = {json.dumps(mods)}, key = {json.dumps(key)}{target} }})"
            )
        else:
            tgt = f"address:{address}" if address else ""
            out = self.dispatch("sendshortcut", f"{mods},{key},{tgt}".rstrip(","))
        return {"ok": out.strip() == "ok", "reply": out.strip(), "mods": mods, "key": key, "address": address}

    def move_cursor_abs(self, x: int, y: int) -> dict[str, Any]:
        if self.lua_dispatch:
            out = self.dispatch_lua(f"hl.dsp.cursor.move({{ x = {int(x)}, y = {int(y)} }})")
        else:
            out = self.dispatch("movecursor", f"{int(x)} {int(y)}")
        return {"ok": out.strip() == "ok", "reply": out.strip(), "x": int(x), "y": int(y)}
