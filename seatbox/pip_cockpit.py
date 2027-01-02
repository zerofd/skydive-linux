"""Interactive Multi-Seat Headless PiP Cockpit with Click-to-Takeover & Baton Pass (`seatbox` v0.6 Phase 5).

Visual identity: Midnight Teal & Sand (ui-craft compliant, 60-30-10, 4pt/8pt grid, >=12px floor,
WCAG AA >=4.5:1 contrast, full hover/active/focus/disabled states).
"""
from __future__ import annotations
import logging

import asyncio
import contextlib
import json
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from .agenda import SteeringHub
from .fast_actor import default_abort_file
from .keymap import CHAR_TO_KEY, NAMED_KEYS
from .native_client import NativeWaylandClient

_log = logging.getLogger(__name__)

# Midnight Teal & Sand tokens (60% #0A1317, 30% #111E24/#192A32, 10% #3EC6B8 accent)
MIDNIGHT_TEAL_CSS = """
window.seatbox-cockpit {
  background-color: #0A1317;
  border: 1px solid #233742;
  border-radius: 12px;
  color: #EAF1F4;
}
window.seatbox-cockpit.human-hold {
  border: 2px solid #E88D4F;
}
box.cockpit-header {
  background-color: #111E24;
  border-bottom: 1px solid #233742;
  padding: 8px 12px;
}
label.cockpit-title {
  color: #EAF1F4;
  font-size: 14px;
  font-weight: 500;
}
label.cockpit-meta {
  color: #9EB4BF;
  font-size: 12px;
  font-weight: 400;
}
label.baton-banner {
  background-color: #261A12;
  color: #F7C6A1;
  border-bottom: 1px solid #E88D4F;
  padding: 8px 12px;
  font-size: 12px;
  font-weight: 500;
}
button.cockpit-btn {
  background-color: #192A32;
  color: #EAF1F4;
  border: 1px solid #2B4350;
  border-radius: 8px;
  padding: 8px 12px;
  font-size: 12px;
  font-weight: 500;
}
button.cockpit-btn:hover {
  background-color: #213742;
  border-color: #3EC6B8;
}
button.cockpit-btn:active {
  background-color: #142229;
}
button.cockpit-btn:focus {
  border: 2px solid #3EC6B8;
}
button.cockpit-btn:disabled {
  background-color: #111E24;
  color: #6B828E;
  border-color: #1D2E37;
}
button.seat-tab {
  background-color: transparent;
  color: #9EB4BF;
  border: 1px solid transparent;
  border-radius: 8px;
  padding: 4px 12px;
  font-size: 12px;
  font-weight: 500;
}
button.seat-tab:hover {
  background-color: #192A32;
  color: #EAF1F4;
}
button.seat-tab.active-tab {
  background-color: #192A32;
  color: #3EC6B8;
  border-color: #2B4350;
}
button.takeover-btn {
  background-color: #3EC6B8;
  color: #071316;
  border: 1px solid #3EC6B8;
  border-radius: 8px;
  padding: 8px 12px;
  font-size: 12px;
  font-weight: 500;
}
button.takeover-btn:hover {
  background-color: #54D4C7;
}
button.handback-btn {
  background-color: #E88D4F;
  color: #160D06;
  border: 1px solid #E88D4F;
  border-radius: 8px;
  padding: 8px 12px;
  font-size: 12px;
  font-weight: 500;
}
button.handback-btn:hover {
  background-color: #F2A168;
}
button.stop-btn {
  background-color: #2A1418;
  color: #F9C5C7;
  border: 1px solid #E56B6F;
  border-radius: 8px;
  padding: 8px 12px;
  font-size: 12px;
  font-weight: 500;
}
button.stop-btn:hover {
  background-color: #3B1B20;
}
entry.steer-entry {
  background-color: #192A32;
  color: #EAF1F4;
  border: 1px solid #2B4350;
  border-radius: 8px;
  padding: 8px 12px;
  font-size: 14px;
}
entry.steer-entry:focus {
  border: 2px solid #3EC6B8;
}
box.trace-drawer {
  background-color: #111E24;
  border-top: 1px solid #233742;
  padding: 8px 12px;
}
textview.trace-view, textview.trace-view text {
  background-color: #0A1317;
  color: #EAF1F4;
  font-family: monospace;
  font-size: 12px;
}
box.steer-footer {
  background-color: #111E24;
  border-top: 1px solid #233742;
  padding: 8px 12px;
}
""".strip()

_GTK_BUTTON_MAP: dict[int, int] = {
    1: 272,  # BTN_LEFT
    2: 274,  # BTN_MIDDLE
    3: 273,  # BTN_RIGHT
}

_MODIFIER_KEY_MASKS: dict[int, int] = {
    42: 1,   # KEY_LEFTSHIFT -> Shift
    54: 1,   # KEY_RIGHTSHIFT -> Shift
    29: 4,   # KEY_LEFTCTRL -> Ctrl
    97: 4,   # KEY_RIGHTCTRL -> Ctrl
    56: 8,   # KEY_LEFTALT -> Alt
    100: 8,  # KEY_RIGHTALT -> Alt
    125: 64, # KEY_LEFTMETA -> Super
    126: 64, # KEY_RIGHTMETA -> Super
}

_GTK_KEYVAL_NAME_MAP: dict[str, str] = {
    "return": "enter",
    "kp_enter": "enter",
    "backspace": "backspace",
    "tab": "tab",
    "escape": "escape",
    "space": "space",
    "left": "left",
    "right": "right",
    "up": "up",
    "down": "down",
    "delete": "delete",
    "home": "home",
    "end": "end",
    "page_up": "pageup",
    "page_down": "pagedown",
    "shift_l": "shift",
    "shift_r": "shift",
    "control_l": "ctrl",
    "control_r": "ctrl",
    "alt_l": "alt",
    "alt_r": "alt",
    "super_l": "super",
    "super_r": "super",
}


def normalize_wayland_scroll(
    direction: str,
    *,
    delta_x: float = 0.0,
    delta_y: float = 0.0,
    step: float = 3.0,
) -> tuple[float, float]:
    """Normalize scroll direction/deltas into Wayland wl_pointer axis sign (+dy = down, -dy = up)."""
    d = str(direction or "").strip().lower()
    if d == "up":
        return 0.0, -abs(float(step))
    if d == "down":
        return 0.0, abs(float(step))
    if d == "left":
        return -abs(float(step)), 0.0
    if d == "right":
        return abs(float(step)), 0.0
    if d == "smooth":
        return float(delta_x) * abs(float(step)), float(delta_y) * abs(float(step))
    return 0.0, 0.0


@dataclass
class TraceEntry:
    timestamp: float
    seat_id: str
    kind: str  # "plan" | "step" | "baton" | "steer" | "review" | "error"
    summary: str
    route: str = ""
    latency_ms: float = 0.0
    verified: bool = False
    cached_tokens: int = 0


@dataclass
class PipSeatState:
    seat_id: str
    wayland_display: str
    label: str = ""
    runtime_dir: str = ""
    width: int = 1920
    height: int = 1080
    human_hold: bool = False
    last_frame_hash: str = ""
    last_observation_id: str = ""
    drawn_frames: int = 0
    skipped_idle_frames: int = 0
    held_keys: set[int] = field(default_factory=set)
    held_buttons: set[int] = field(default_factory=set)
    baton: Any = None
    client: Any = None


def map_viewport_point(
    px: float,
    py: float,
    vp_w: float,
    vp_h: float,
    seat_w: int,
    seat_h: int,
) -> tuple[int, int]:
    """Map PiP viewport pixel coordinates linearly into seat logical coordinates."""
    if vp_w <= 0 or vp_h <= 0 or seat_w <= 0 or seat_h <= 0:
        return 0, 0
    nx = max(0.0, min(1.0, float(px) / float(vp_w)))
    ny = max(0.0, min(1.0, float(py) / float(vp_h)))
    sx = min(seat_w - 1, max(0, int(round(nx * (seat_w - 1)))))
    sy = min(seat_h - 1, max(0, int(round(ny * (seat_h - 1)))))
    return sx, sy


_GTK_MODIFIER_EVDEV: dict[str, int] = {
    "shift_l": 42,
    "shift_r": 54,
    "control_l": 29,
    "control_r": 97,
    "alt_l": 56,
    "alt_r": 100,
    "super_l": 125,
    "super_r": 126,
    "meta_l": 125,
    "meta_r": 126,
}


def gtk_key_to_evdev(key_name: str, unicode_char: str = "") -> int | None:
    """Translate a GDK keyval name or typed character into a Linux evdev keycode."""
    raw = str(key_name or "").strip().lower()
    if raw in _GTK_MODIFIER_EVDEV:
        return _GTK_MODIFIER_EVDEV[raw]
    norm = _GTK_KEYVAL_NAME_MAP.get(raw, raw)
    if norm in NAMED_KEYS:
        return NAMED_KEYS[norm]
    if unicode_char and len(unicode_char) == 1:
        ch = unicode_char.lower()
        if ch in CHAR_TO_KEY:
            return CHAR_TO_KEY[ch][0]
    if len(norm) == 1 and norm in CHAR_TO_KEY:
        return CHAR_TO_KEY[norm][0]
    return None


class PipCockpitController:
    """Headless-testable controller for Multi-Seat PiP streaming, click-in takeover, Baton Pass, and traces."""

    def __init__(
        self,
        seats: list[PipSeatState] | None = None,
        *,
        steering_hub: SteeringHub | None = None,
        max_traces: int = 200,
    ) -> None:
        self.seats: dict[str, PipSeatState] = {}
        self.active_seat_id: str = ""
        self.steering_hub = steering_hub or SteeringHub()
        self.max_traces = max(20, int(max_traces))
        self.traces: list[TraceEntry] = []
        for s in seats or []:
            self.add_seat(s)

    def add_seat(self, seat: PipSeatState) -> None:
        self.seats[seat.seat_id] = seat
        if not self.active_seat_id:
            self.active_seat_id = seat.seat_id

    def select_seat(self, seat_id: str) -> PipSeatState | None:
        if seat_id in self.seats:
            self.active_seat_id = seat_id
            return self.seats[seat_id]
        return None

    @property
    def active_seat(self) -> PipSeatState | None:
        return self.seats.get(self.active_seat_id)

    def record_trace(
        self,
        kind: str,
        summary: str,
        *,
        seat_id: str = "",
        route: str = "",
        latency_ms: float = 0.0,
        verified: bool = False,
        cached_tokens: int = 0,
    ) -> TraceEntry:
        entry = TraceEntry(
            timestamp=time.time(),
            seat_id=seat_id or self.active_seat_id or "host",
            kind=kind,
            summary=summary,
            route=route,
            latency_ms=round(float(latency_ms), 2),
            verified=bool(verified),
            cached_tokens=int(cached_tokens),
        )
        self.traces.append(entry)
        if len(self.traces) > self.max_traces:
            self.traces = self.traces[-self.max_traces :]
        return entry

    def export_trace_json(self) -> str:
        return json.dumps(
            [
                {
                    "timestamp": e.timestamp,
                    "seat_id": e.seat_id,
                    "kind": e.kind,
                    "summary": e.summary,
                    "route": e.route,
                    "latency_ms": e.latency_ms,
                    "verified": e.verified,
                    "cached_tokens": e.cached_tokens,
                }
                for e in self.traces
            ],
            indent=2,
        )

    def export_trace_markdown(self) -> str:
        lines = ["# Seatbox PiP Cockpit Trace", ""]
        for e in self.traces:
            status_tag = "verified" if e.verified else "unverified"
            lines.append(
                f"- `[{e.seat_id}]` **{e.kind}** ({e.route or 'local'}, {e.latency_ms:.0f} ms, {status_tag}): {e.summary}"
            )
        return "\n".join(lines)

    async def poll_seat_frame(
        self,
        seat_id: str | None = None,
        *,
        frame_id: int = 1,
        scale: float = 0.5,
        quality: int = 72,
    ) -> bytes | None:
        """Capture via `CAP_DIFF` when available; returns JPEG bytes ONLY when pixels changed."""
        seat = self.seats.get(seat_id or self.active_seat_id)
        if seat is None or seat.client is None:
            return None
        cap_diff = getattr(seat.client, "capture_diff", None)
        if callable(cap_diff) and seat.last_frame_hash:
            # Match NativeWaylandClient.capture_diff signature (no unsupported `scale=` kwarg)
            frame = await cap_diff(
                frame_id,
                1,
                quality=quality,
                overlay_cursor=True,
                prev_hash=seat.last_frame_hash,
            )
        else:
            frame = await seat.client.capture(
                frame_id,
                1,
                scale=scale,
                quality=quality,
                overlay_cursor=True,
            )
        if getattr(frame, "width", 0) > 0 and getattr(frame, "height", 0) > 0:
            # Prefer compositor logical size if exposed on client
            seat.width = int(getattr(seat.client, "width", 0) or frame.width)
            seat.height = int(getattr(seat.client, "height", 0) or frame.height)
        fhash = str(getattr(frame, "frame_hash", "") or "")
        jpeg = getattr(frame, "jpeg_bytes", b"") or b""
        if not jpeg or (fhash and fhash == seat.last_frame_hash):
            seat.skipped_idle_frames += 1
            return None
        seat.last_frame_hash = fhash
        seat.last_observation_id = f"pip_{seat.seat_id}_{frame_id}_{fhash[:8]}"
        seat.drawn_frames += 1
        return jpeg

    async def take_over(self, seat_id: str | None = None, *, reason: str = "approval") -> dict[str, Any]:
        seat = self.seats.get(seat_id or self.active_seat_id)
        if seat is None:
            return {"ok": False, "error": "seat_not_found"}
        res: dict[str, Any] = {"ok": True, "state": "HUMAN_HOLD", "seat_id": seat.seat_id}
        if seat.baton is not None:
            res = await seat.baton.request_human(reason, note="pip_cockpit_takeover")
        if res.get("ok"):
            seat.human_hold = True
            self.record_trace("baton", f"Human takeover active ({reason})", seat_id=seat.seat_id, verified=True)
        return res

    async def release_seat_inputs(self, seat_id: str | None = None) -> int:
        """Release all tracked held keys, modifiers, and buttons so no stuck modifiers remain."""
        seat = self.seats.get(seat_id or self.active_seat_id)
        if seat is None or seat.client is None:
            return 0
        released = 0
        mods_fn = getattr(seat.client, "modifiers", None)
        if callable(mods_fn) and any(k in _MODIFIER_KEY_MASKS for k in seat.held_keys):
            with contextlib.suppress(Exception):
                await mods_fn(0)
        for code in list(seat.held_keys):
            with contextlib.suppress(Exception):
                await seat.client.key(code, False)
            seat.held_keys.discard(code)
            released += 1
        for btn in list(seat.held_buttons):
            with contextlib.suppress(Exception):
                await seat.client.button(btn, False)
            seat.held_buttons.discard(btn)
            released += 1
        rel_all = getattr(seat.client, "release_all", None)
        if callable(rel_all):
            with contextlib.suppress(Exception):
                await rel_all()
        return released

    async def hand_back(
        self,
        seat_id: str | None = None,
        *,
        observation_id: str = "",
    ) -> dict[str, Any]:
        seat = self.seats.get(seat_id or self.active_seat_id)
        if seat is None:
            return {"ok": False, "error": "seat_not_found"}
        await self.release_seat_inputs(seat.seat_id)
        obs_id = observation_id or seat.last_observation_id
        if not obs_id and seat.client is not None:
            await self.poll_seat_frame(seat.seat_id, frame_id=seat.drawn_frames + 1)
            obs_id = seat.last_observation_id
        res: dict[str, Any] = {"ok": True, "state": "ACTIVE_AGENT", "observation_id": obs_id}
        if seat.baton is not None:
            res = seat.baton.resume_agent(obs_id)
        if res.get("ok"):
            seat.human_hold = False
            self.record_trace("baton", f"Handed back to agent (obs={obs_id})", seat_id=seat.seat_id, verified=True)
        return res

    async def forward_pointer_move(self, px: float, py: float, vp_w: float, vp_h: float) -> bool:
        seat = self.active_seat
        if seat is None or not seat.human_hold or seat.client is None:
            return False
        sx, sy = map_viewport_point(px, py, vp_w, vp_h, seat.width, seat.height)
        await seat.client.move_abs(sx, sy)
        return True

    async def forward_pointer_button(
        self,
        gtk_button: int,
        pressed: bool,
        px: float,
        py: float,
        vp_w: float,
        vp_h: float,
    ) -> bool:
        seat = self.active_seat
        if seat is None or not seat.human_hold or seat.client is None:
            return False
        btn_code = _GTK_BUTTON_MAP.get(int(gtk_button))
        if btn_code is None:
            return False
        sx, sy = map_viewport_point(px, py, vp_w, vp_h, seat.width, seat.height)
        await seat.client.move_abs(sx, sy)
        await seat.client.button(btn_code, bool(pressed))
        if pressed:
            seat.held_buttons.add(btn_code)
        else:
            seat.held_buttons.discard(btn_code)
        return True

    async def forward_scroll(self, dx: float, dy: float) -> bool:
        seat = self.active_seat
        if seat is None or not seat.human_hold or seat.client is None:
            return False
        await seat.client.scroll(float(dx), float(dy))
        return True

    async def forward_key(self, key_name: str, pressed: bool, unicode_char: str = "") -> bool:
        seat = self.active_seat
        if seat is None or not seat.human_hold or seat.client is None:
            return False
        code = gtk_key_to_evdev(key_name, unicode_char)
        if code is None:
            return False
        if pressed:
            seat.held_keys.add(code)
        else:
            seat.held_keys.discard(code)
        await seat.client.key(code, bool(pressed))
        # Always synchronize Wayland modifier mask on modifier press/release to avoid stuck Ctrl/Shift/Alt
        if code in _MODIFIER_KEY_MASKS:
            mods_fn = getattr(seat.client, "modifiers", None)
            if callable(mods_fn):
                mask = 0
                for k in seat.held_keys:
                    mask |= _MODIFIER_KEY_MASKS.get(k, 0)
                await mods_fn(mask)
        return True


def run_pip_cockpit(
    wayland_displays: str | list[str],
    *,
    width: int = 640,
    height: int = 440,
    fps: float = 30.0,
    on_steer: Any = None,
    on_abort: Any = None,
) -> None:
    """Launch the interactive GTK3 Multi-Seat PiP Cockpit with CAP_DIFF streaming & click-in takeover."""
    os.environ.setdefault("GDK_SCALE", "1")
    os.environ.setdefault("GDK_DPI_SCALE", "1")
    import gi

    gi.require_version("Gdk", "3.0")
    gi.require_version("GdkPixbuf", "2.0")
    gi.require_version("Gtk", "3.0")
    from gi.repository import Gdk, GdkPixbuf, GLib, Gtk

    displays = [wayland_displays] if isinstance(wayland_displays, str) else list(wayland_displays)
    displays = [d.strip() for d in displays if d and d.strip()]
    if not displays:
        raise ValueError("At least one WAYLAND_DISPLAY is required for PiP Cockpit")

    seats = [
        PipSeatState(seat_id=f"seat-{idx + 1}", wayland_display=disp, label=disp)
        for idx, disp in enumerate(displays)
    ]
    ctrl = PipCockpitController(seats=seats)
    loop = asyncio.new_event_loop()
    stop_ev = threading.Event()
    interval = max(0.016, 1.0 / max(1.0, float(fps)))

    provider = Gtk.CssProvider()
    provider.load_from_data(MIDNIGHT_TEAL_CSS.encode("utf-8"))
    Gtk.StyleContext.add_provider_for_screen(
        Gdk.Screen.get_default(), provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
    )

    win = Gtk.Window(title="Seatbox PiP Cockpit")
    win.get_style_context().add_class("seatbox-cockpit")
    win.set_default_size(width, height)
    win.set_keep_above(True)

    root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)

    # 1. Header bar: multi-seat tabs + Take Over / Hand Back + Trace + Stop
    header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
    header.get_style_context().add_class("cockpit-header")
    tabs_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=4)
    tab_buttons: dict[str, Gtk.Button] = {}

    status_lbl = Gtk.Label(label=f"Agent Active · {displays[0]}")
    status_lbl.get_style_context().add_class("cockpit-meta")
    status_lbl.set_hexpand(True)
    status_lbl.set_xalign(0.0)

    takeover_btn = Gtk.Button(label="Take Over")
    takeover_btn.get_style_context().add_class("takeover-btn")

    trace_btn = Gtk.Button(label="Trace")
    trace_btn.get_style_context().add_class("cockpit-btn")

    stop_btn = Gtk.Button(label="Stop Run")
    stop_btn.get_style_context().add_class("stop-btn")

    header.pack_start(tabs_box, False, False, 0)
    header.pack_start(status_lbl, True, True, 0)
    header.pack_start(takeover_btn, False, False, 0)
    header.pack_start(trace_btn, False, False, 0)
    header.pack_start(stop_btn, False, False, 0)

    # 2. Human-hold banner (hidden until Take Over)
    baton_banner = Gtk.Label(
        label="Human Control Active — clicks, scroll & keys route into this seat. Click Hand Back when done."
    )
    baton_banner.get_style_context().add_class("baton-banner")
    baton_banner.set_xalign(0.0)

    # 2b. Inline Review Pause confirm banner (hidden unless a risky action requests approval)
    confirm_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
    confirm_box.get_style_context().add_class("baton-banner")
    confirm_lbl = Gtk.Label(label="Review Pause")
    confirm_lbl.get_style_context().add_class("cockpit-title")
    confirm_lbl.set_hexpand(True)
    confirm_lbl.set_xalign(0.0)
    confirm_approve_btn = Gtk.Button(label="Approve Once")
    confirm_approve_btn.get_style_context().add_class("takeover-btn")
    confirm_deny_btn = Gtk.Button(label="Block")
    confirm_deny_btn.get_style_context().add_class("stop-btn")
    confirm_box.pack_start(confirm_lbl, True, True, 0)
    confirm_box.pack_start(confirm_approve_btn, False, False, 0)
    confirm_box.pack_start(confirm_deny_btn, False, False, 0)
    pending_confirm: dict[str, Any] = {"event": None, "result": False}

    def _resolve_confirm(allowed: bool) -> None:
        ev = pending_confirm.get("event")
        pending_confirm["result"] = bool(allowed)
        pending_confirm["event"] = None
        confirm_box.hide()
        if ev is not None:
            ev.set()

    confirm_approve_btn.connect("clicked", lambda _w: _resolve_confirm(True))
    confirm_deny_btn.connect("clicked", lambda _w: _resolve_confirm(False))

    async def _cockpit_approval_handler(verdict: Any) -> bool:
        ev = threading.Event()
        pending_confirm["result"] = False
        pending_confirm["event"] = ev
        term = getattr(verdict, "matched_term", "") or "flagged action"
        target = (getattr(verdict, "target_label", "") or getattr(verdict, "action_type", "") or "target")[:96]
        GLib.idle_add(lambda: (confirm_lbl.set_text(f"Review Pause: {term} on {target}"), confirm_box.show(), False)[2])
        while not ev.is_set() and not stop_ev.is_set():
            await asyncio.sleep(0.05)
        if not ev.is_set():
            GLib.idle_add(lambda: (confirm_box.hide(), False)[1])
            return False
        return bool(pending_confirm.get("result", False))

    from .confirm_ui import register_approval_handler

    register_approval_handler(_cockpit_approval_handler)

    # 3. Interactive viewport (EventBox -> Image)
    vp_w = width
    vp_h = max(220, height - 116)
    img = Gtk.Image()
    event_box = Gtk.EventBox()
    event_box.add(img)
    event_box.set_can_focus(True)
    event_box.add_events(
        Gdk.EventMask.POINTER_MOTION_MASK
        | Gdk.EventMask.BUTTON_PRESS_MASK
        | Gdk.EventMask.BUTTON_RELEASE_MASK
        | Gdk.EventMask.SCROLL_MASK
        | Gdk.EventMask.KEY_PRESS_MASK
        | Gdk.EventMask.KEY_RELEASE_MASK
    )

    # 4. Collapsible trace drawer
    trace_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
    trace_box.get_style_context().add_class("trace-drawer")
    trace_view = Gtk.TextView()
    trace_view.get_style_context().add_class("trace-view")
    trace_view.set_editable(False)
    trace_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
    trace_view.set_left_margin(12)
    trace_view.set_right_margin(12)
    trace_view.set_top_margin(8)
    trace_view.set_bottom_margin(8)
    trace_scroll = Gtk.ScrolledWindow()
    trace_scroll.set_min_content_height(96)
    trace_scroll.add(trace_view)
    trace_box.pack_start(trace_scroll, True, True, 0)

    # 5. Bottom steer footer (+ local PTT voice button)
    footer = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
    footer.get_style_context().add_class("steer-footer")
    mic_btn = Gtk.Button(label="Mic")
    mic_btn.get_style_context().add_class("cockpit-btn")
    steer_entry = Gtk.Entry()
    steer_entry.get_style_context().add_class("steer-entry")
    steer_entry.set_placeholder_text("Steer seat mid-flight (or 'after that, ...' / 'scratch that')")
    steer_entry.set_hexpand(True)
    agenda_lbl = Gtk.Label(label="0 queued")
    agenda_lbl.get_style_context().add_class("cockpit-meta")
    footer.pack_start(mic_btn, False, False, 0)
    footer.pack_start(steer_entry, True, True, 0)
    footer.pack_start(agenda_lbl, False, False, 0)

    def _on_mic_clicked(_w: Any) -> None:
        from .audience_filter import filter_utterance
        from .voice_engine import LocalVoiceEngine, probe_voice_capabilities

        caps = probe_voice_capabilities()
        if not caps.get("pw_record_bin"):
            ctrl.record_trace("voice", "pw-record unavailable; type steering command instead")
            _refresh_trace_ui()
            return
        mic_btn.set_sensitive(False)
        mic_btn.set_label("Listening...")

        def _capture_and_transcribe() -> None:
            import tempfile
            from pathlib import Path

            wav_path = ""
            try:
                fd, wav_path = tempfile.mkstemp(prefix="seatbox-ptt-", suffix=".wav")
                os.close(fd)
                proc = subprocess.Popen(
                    [caps["pw_record_bin"], "--rate", "16000", "--channels", "1", wav_path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                time.sleep(3.0)
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
                eng = LocalVoiceEngine()
                res = eng.transcribe_file(wav_path)
                txt = str(res.get("text") or "").strip()
                dec = filter_utterance(txt)
                if dec.allow:
                    seat = ctrl.active_seat
                    voice_txt = dec.cleaned_text

                    async def _submit_voice() -> None:
                        ev = await ctrl.steering_hub.submit(voice_txt)
                        ctrl.record_trace("voice", f"steer ({ev.kind}): {voice_txt}", seat_id=seat.seat_id if seat else "")
                        if callable(on_steer):
                            cb_res = on_steer(voice_txt, ev)
                            if asyncio.iscoroutine(cb_res):
                                await cb_res
                        GLib.idle_add(lambda: (steer_entry.set_text(voice_txt), _refresh_header_ui(), _refresh_trace_ui(), False)[3])

                    fut = asyncio.run_coroutine_threadsafe(_submit_voice(), loop)

                    def _on_voice_done(f: Any) -> None:
                        if f.cancelled():
                            return
                        exc = f.exception()
                        if exc is not None:
                            ctrl.record_trace("voice", f"submit failed: {exc}", seat_id=seat.seat_id if seat else "")
                            GLib.idle_add(_refresh_trace_ui)

                    fut.add_done_callback(_on_voice_done)
                else:
                    ctrl.record_trace("voice", f"dropped ({dec.reason}): {txt}")
                    GLib.idle_add(_refresh_trace_ui)
            except (OSError, subprocess.SubprocessError, RuntimeError, ValueError, TypeError, AttributeError, KeyError) as exc:
                ctrl.record_trace("voice", f"capture failed: {exc}")
                GLib.idle_add(_refresh_trace_ui)
            finally:
                if wav_path:
                    Path(wav_path).unlink(missing_ok=True)
                GLib.idle_add(lambda: (mic_btn.set_label("Mic"), mic_btn.set_sensitive(True), False)[2])

        threading.Thread(target=_capture_and_transcribe, daemon=True).start()

    mic_btn.connect("clicked", _on_mic_clicked)

    root.pack_start(header, False, False, 0)
    root.pack_start(baton_banner, False, False, 0)
    root.pack_start(confirm_box, False, False, 0)
    root.pack_start(event_box, True, True, 0)
    root.pack_start(trace_box, False, False, 0)
    root.pack_start(footer, False, False, 0)
    win.add(root)

    def _refresh_trace_ui() -> bool:
        buf = trace_view.get_buffer()
        lines = [f"[{e.kind}] ({e.seat_id}) {e.summary}" for e in ctrl.traces[-40:]]
        buf.set_text("\n".join(lines))
        return False

    def _refresh_header_ui() -> bool:
        seat = ctrl.active_seat
        for sid, btn in tab_buttons.items():
            ctx = btn.get_style_context()
            if seat is not None and sid == seat.seat_id:
                ctx.add_class("active-tab")
            else:
                ctx.remove_class("active-tab")
        if seat is not None and seat.human_hold:
            win.get_style_context().add_class("human-hold")
            takeover_btn.set_label("Hand Back")
            takeover_btn.get_style_context().remove_class("takeover-btn")
            takeover_btn.get_style_context().add_class("handback-btn")
            baton_banner.show()
            status_lbl.set_text(f"Human Hold · {seat.wayland_display}")
        elif seat is not None:
            win.get_style_context().remove_class("human-hold")
            takeover_btn.set_label("Take Over")
            takeover_btn.get_style_context().remove_class("handback-btn")
            takeover_btn.get_style_context().add_class("takeover-btn")
            baton_banner.hide()
            status_lbl.set_text(
                f"Agent Active · {seat.wayland_display} · {seat.drawn_frames} frames ({seat.skipped_idle_frames} idle)"
            )
        st = ctrl.steering_hub.agenda.status()
        agenda_lbl.set_text(f"{st['paused_count']} paused · {st['queued_count']} queued")
        return False

    for s in seats:
        btn = Gtk.Button(label=s.seat_id)
        btn.get_style_context().add_class("seat-tab")

        def _make_select(sid: str) -> Any:
            def _cb(_w: Any) -> None:
                ctrl.select_seat(sid)
                _refresh_header_ui()

            return _cb

        btn.connect("clicked", _make_select(s.seat_id))
        tabs_box.pack_start(btn, False, False, 0)
        tab_buttons[s.seat_id] = btn

    def _update_pixbuf(jpeg_bytes: bytes) -> bool:
        try:
            alloc = event_box.get_allocation()
            tw = max(200, int(alloc.width or vp_w))
            th = max(140, int(alloc.height or vp_h))
            loader = GdkPixbuf.PixbufLoader.new_with_type("jpeg")
            loader.write(jpeg_bytes)
            loader.close()
            pb = loader.get_pixbuf()
            if pb is not None:
                scaled = pb.scale_simple(tw, th, GdkPixbuf.InterpType.BILINEAR)
                if scaled is not None:
                    img.set_from_pixbuf(scaled)
        except (GLib.Error, OSError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            _log.debug("PiP frame decode failed: %s", exc)
        _refresh_header_ui()
        return False

    def _on_toggle_takeover(_w: Any) -> None:
        seat = ctrl.active_seat
        if seat is None:
            return

        async def _flip() -> None:
            if seat.human_hold:
                await ctrl.hand_back(seat.seat_id)
            else:
                await ctrl.take_over(seat.seat_id)
            GLib.idle_add(_refresh_header_ui)
            GLib.idle_add(_refresh_trace_ui)

        asyncio.run_coroutine_threadsafe(_flip(), loop)
        if not seat.human_hold:
            event_box.grab_focus()

    def _on_toggle_trace(_w: Any) -> None:
        if trace_box.get_visible():
            trace_box.hide()
        else:
            _refresh_trace_ui()
            trace_box.show_all()

    def _on_stop(_w: Any) -> None:
        p = default_abort_file()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"{time.time():.6f}\n", encoding="utf-8")
        if callable(on_abort):
            with contextlib.suppress(Exception):
                on_abort()
        asyncio.run_coroutine_threadsafe(ctrl.steering_hub.stop_all(), loop)
        ctrl.record_trace("steer", "Abort signal sent")
        _refresh_header_ui()
        _refresh_trace_ui()

    def _on_steer_activate(_w: Any) -> None:
        txt = steer_entry.get_text().strip()
        if not txt:
            return
        steer_entry.set_text("")

        async def _submit() -> None:
            ev = await ctrl.steering_hub.submit(txt)
            ctrl.record_trace("steer", f"{ev.kind}: {ev.detail}")
            if callable(on_steer):
                res = on_steer(txt, ev)
                if asyncio.iscoroutine(res):
                    await res
            GLib.idle_add(_refresh_header_ui)
            GLib.idle_add(_refresh_trace_ui)

        asyncio.run_coroutine_threadsafe(_submit(), loop)

    def _vp_dims() -> tuple[float, float]:
        alloc = event_box.get_allocation()
        return float(max(1, alloc.width)), float(max(1, alloc.height))

    def _on_motion(_w: Any, ev: Any) -> bool:
        vw, vh = _vp_dims()
        asyncio.run_coroutine_threadsafe(ctrl.forward_pointer_move(ev.x, ev.y, vw, vh), loop)
        return False

    def _on_btn_press(_w: Any, ev: Any) -> bool:
        event_box.grab_focus()
        vw, vh = _vp_dims()
        asyncio.run_coroutine_threadsafe(ctrl.forward_pointer_button(ev.button, True, ev.x, ev.y, vw, vh), loop)
        return False

    def _on_btn_release(_w: Any, ev: Any) -> bool:
        vw, vh = _vp_dims()
        asyncio.run_coroutine_threadsafe(ctrl.forward_pointer_button(ev.button, False, ev.x, ev.y, vw, vh), loop)
        return False

    def _on_scroll(_w: Any, ev: Any) -> bool:
        if ev.direction == Gdk.ScrollDirection.SMOOTH:
            ok_d, ddx, ddy = ev.get_scroll_deltas()
            dx, dy = normalize_wayland_scroll("smooth", delta_x=ddx, delta_y=ddy) if ok_d else (0.0, 0.0)
        else:
            dir_map = {
                Gdk.ScrollDirection.UP: "up",
                Gdk.ScrollDirection.DOWN: "down",
                Gdk.ScrollDirection.LEFT: "left",
                Gdk.ScrollDirection.RIGHT: "right",
            }
            dx, dy = normalize_wayland_scroll(dir_map.get(ev.direction, ""))
        if dx or dy:
            asyncio.run_coroutine_threadsafe(ctrl.forward_scroll(dx, dy), loop)
        return False

    def _on_key_press(_w: Any, ev: Any) -> bool:
        name = Gdk.keyval_name(ev.keyval) or ""
        uni = chr(Gdk.keyval_to_unicode(ev.keyval)) if Gdk.keyval_to_unicode(ev.keyval) else ""
        asyncio.run_coroutine_threadsafe(ctrl.forward_key(name, True, uni), loop)
        return False

    def _on_key_release(_w: Any, ev: Any) -> bool:
        name = Gdk.keyval_name(ev.keyval) or ""
        uni = chr(Gdk.keyval_to_unicode(ev.keyval)) if Gdk.keyval_to_unicode(ev.keyval) else ""
        asyncio.run_coroutine_threadsafe(ctrl.forward_key(name, False, uni), loop)
        return False

    takeover_btn.connect("clicked", _on_toggle_takeover)
    trace_btn.connect("clicked", _on_toggle_trace)
    stop_btn.connect("clicked", _on_stop)
    steer_entry.connect("activate", _on_steer_activate)
    event_box.connect("motion-notify-event", _on_motion)
    event_box.connect("button-press-event", _on_btn_press)
    event_box.connect("button-release-event", _on_btn_release)
    event_box.connect("scroll-event", _on_scroll)
    event_box.connect("key-press-event", _on_key_press)
    event_box.connect("key-release-event", _on_key_release)

    def _stream_thread() -> None:
        asyncio.set_event_loop(loop)

        async def _run() -> None:
            for s in seats:
                env = dict(os.environ)
                env["WAYLAND_DISPLAY"] = s.wayland_display
                env.pop("HYPRLAND_INSTANCE_SIGNATURE", None)
                c = NativeWaylandClient(env=env)
                try:
                    await c.start()
                    s.client = c
                except (OSError, RuntimeError, TimeoutError, ValueError, KeyError) as exc:
                    ctrl.record_trace("error", f"Failed to connect {s.wayland_display}: {exc}", seat_id=s.seat_id)
            fid = 1
            try:
                while not stop_ev.is_set():
                    t0 = time.monotonic()
                    jpeg = await ctrl.poll_seat_frame(frame_id=fid, scale=0.5, quality=72)
                    fid += 1
                    if jpeg:
                        GLib.idle_add(_update_pixbuf, jpeg)
                    rem = interval - (time.monotonic() - t0)
                    if rem > 0:
                        await asyncio.sleep(rem)
            finally:
                for s in seats:
                    if s.client is not None:
                        with contextlib.suppress(Exception):
                            await ctrl.release_seat_inputs(s.seat_id)
                        with contextlib.suppress(Exception):
                            await s.client.close()

        try:
            loop.run_until_complete(_run())
        finally:
            loop.close()

    t = threading.Thread(target=_stream_thread, daemon=True)
    t.start()

    def _on_destroy(*_args: Any) -> None:
        stop_ev.set()
        _resolve_confirm(False)
        register_approval_handler(None)
        Gtk.main_quit()

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        stop_ev.set()
        GLib.idle_add(Gtk.main_quit)

    with contextlib.suppress(ValueError, OSError):
        signal.signal(signal.SIGTERM, _on_sigterm)
        signal.signal(signal.SIGINT, _on_sigterm)

    win.connect("destroy", _on_destroy)
    win.show_all()
    baton_banner.hide()
    confirm_box.hide()
    trace_box.hide()
    _refresh_header_ui()
    Gtk.main()
