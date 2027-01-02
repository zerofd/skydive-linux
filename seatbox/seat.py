"""Isolated Headed Seat Manager (T0009, F1 Candidate A: Private Headless Sway).

Provisions a private Wayland display, private D-Bus session bus, private AT-SPI2
bus + registry, and private wl-clipboard with zero global os.environ mutation and
zero impact on the host desktop.
"""
from __future__ import annotations

import contextlib
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .fs_safety import atomic_write_text

VALID_TRANSFORMS: frozenset[str] = frozenset({
    "normal",
    "90",
    "180",
    "270",
    "flipped",
    "flipped-90",
    "flipped-180",
    "flipped-270",
})
_SEAT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
MIN_SEAT_WIDTH = 320
MAX_SEAT_WIDTH = 7680
MIN_SEAT_HEIGHT = 240
MAX_SEAT_HEIGHT = 4320
MIN_SEAT_SCALE = 0.25
MAX_SEAT_SCALE = 4.0

_ATSPI_CONF_CANDIDATES = (
    "/usr/share/defaults/at-spi2/accessibility.conf",
    "/usr/share/dbus-1/accessibility.conf",
)
_ATSPI_REG_CANDIDATES = (
    "/usr/lib/at-spi2-registryd",
    "/usr/libexec/at-spi2-registryd",
    "/usr/lib/at-spi2-core/at-spi2-registryd",
)
DEFAULT_DRM_RENDER_NODE = "/dev/dri/renderD128"


def detect_drm_render_node(preferred: str | None = None, *, use_gpu: bool = True) -> str | None:
    """Return a readable+writable DRM render node path when GPU is enabled, else None."""
    if not use_gpu:
        return None
    candidate = preferred if preferred is not None else (os.environ.get("SEATBOX_DRM_RENDER_NODE", "").strip() or DEFAULT_DRM_RENDER_NODE)
    if not candidate:
        return None
    try:
        if os.path.exists(candidate) and os.access(candidate, os.R_OK | os.W_OK):
            return candidate
    except (OSError, ValueError):
        return None
    return None


def _first_existing(paths: tuple[str, ...]) -> str:
    for p in paths:
        if p and os.path.exists(p):
            return p
    return ""


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="ignore")
        rparen = stat_text.rfind(")")
        if rparen >= 0:
            fields = stat_text[rparen + 2 :].split()
            if fields and fields[0] == "Z":
                return False
    except OSError:
        pass
    return True


def _reap_processes(procs: list[subprocess.Popen[Any]], wait_s: float = 1.0, *, leader_first: bool = False) -> None:
    for p in reversed(procs):
        if p.poll() is None:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                if leader_first:
                    # Signal main process first (e.g. Chromium browser process) so child storage/network services flush cleanly.
                    p.terminate()
                else:
                    os.killpg(p.pid, signal.SIGTERM)
    deadline = time.monotonic() + max(0.1, wait_s)
    for p in reversed(procs):
        rem = max(0.0, deadline - time.monotonic())
        with contextlib.suppress(subprocess.TimeoutExpired):
            p.wait(timeout=rem)
    for p in reversed(procs):
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(p.pid, signal.SIGKILL)
        if p.poll() is None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(timeout=0.5)


@dataclass
class SeatConfig:
    width: int = 1920
    height: int = 1080
    scale: float = 1.0
    transform: str = "normal"
    startup_timeout_s: float = 5.0
    enable_atspi: bool = True
    sway_bin: str | None = None
    seat_id: str | None = None
    use_gpu: bool = True
    drm_render_node: str | None = None


def validate_seat_config(cfg: SeatConfig) -> tuple[bool, str]:
    """Validate SeatConfig fields before interpolating into sway.cfg or filesystem paths."""
    if isinstance(cfg.width, bool) or not isinstance(cfg.width, int) or not (MIN_SEAT_WIDTH <= cfg.width <= MAX_SEAT_WIDTH):
        return False, f"invalid_width:{cfg.width}"
    if isinstance(cfg.height, bool) or not isinstance(cfg.height, int) or not (MIN_SEAT_HEIGHT <= cfg.height <= MAX_SEAT_HEIGHT):
        return False, f"invalid_height:{cfg.height}"
    if isinstance(cfg.scale, bool) or not isinstance(cfg.scale, (int, float)):
        return False, f"invalid_scale:{cfg.scale}"
    sc = float(cfg.scale)
    if not math.isfinite(sc) or not (MIN_SEAT_SCALE <= sc <= MAX_SEAT_SCALE):
        return False, f"invalid_scale:{cfg.scale}"
    if not isinstance(cfg.transform, str) or cfg.transform not in VALID_TRANSFORMS:
        return False, f"invalid_transform:{cfg.transform!r}"
    if cfg.seat_id is not None:
        if not isinstance(cfg.seat_id, str) or not _SEAT_ID_RE.match(cfg.seat_id) or cfg.seat_id.lower() == "host":
            return False, f"invalid_seat_id:{cfg.seat_id!r}"
    if not isinstance(cfg.use_gpu, bool):
        return False, f"invalid_use_gpu:{cfg.use_gpu!r}"
    if cfg.drm_render_node is not None and not isinstance(cfg.drm_render_node, str):
        return False, f"invalid_drm_render_node:{cfg.drm_render_node!r}"
    return True, ""


@dataclass
class SeatHandle:
    seat_id: str
    backend: str
    wayland_display: str
    dbus_address: str
    atspi_address: str
    swaysock: str
    runtime_dir: Path
    owner_lock: Path
    env: dict[str, str]
    output: dict[str, Any]
    boot_ms: float
    status: str = "ready"
    cdp_port: int | None = None
    drm_render_node: str | None = None
    _procs: list[subprocess.Popen[Any]] = field(default_factory=list, repr=False)
    _app_procs: list[subprocess.Popen[Any]] = field(default_factory=list, repr=False)
    _pids: list[int] = field(default_factory=list, repr=False)
    _sway_proc: subprocess.Popen[Any] | None = field(default=None, repr=False)

    def track_process(self, proc: subprocess.Popen[Any]) -> None:
        self._app_procs.append(proc)
        self._pids.append(proc.pid)

    def tracked_pids(self) -> list[int]:
        return list(self._pids)

    def any_alive(self) -> bool:
        return any(_pid_alive(pid) for pid in self._pids)

    def is_healthy(self) -> bool:
        if self.status != "ready":
            return False
        if self._sway_proc is not None and self._sway_proc.poll() is not None:
            return False
        sock = self.runtime_dir / self.wayland_display
        return sock.exists()

    def to_dict(self) -> dict[str, Any]:
        return {
            "seat_id": self.seat_id,
            "backend": self.backend,
            "wayland_display": self.wayland_display,
            "dbus_address": self.dbus_address,
            "atspi_address": self.atspi_address,
            "output": dict(self.output),
            "cdp_port": self.cdp_port,
            "drm_render_node": self.drm_render_node,
            "owner_lock": str(self.owner_lock),
            "boot_ms": self.boot_ms,
            "status": self.status if self.is_healthy() else "stopped",
        }


_SEAT_ENV_EXACT = frozenset({
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TERM",
    "COLORTERM",
    "LANG",
    "LANGUAGE",
    "TZ",
    "TMPDIR",
    "TEMP",
    "TMP",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "GTK_THEME",
    "NO_COLOR",
    "WLR_RENDERER",
    "LIBGL_ALWAYS_SOFTWARE",
    "VK_ICD_FILENAMES",
    "VK_DRIVER_FILES",
    "PYTHONNOUSERSITE",
    "PYTHONUNBUFFERED",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "XDG_DATA_DIRS",
    "XDG_CONFIG_DIRS",
    "QT_QPA_PLATFORM",
    "QT_SCALE_FACTOR",
    "QT_AUTO_SCREEN_SCALE_FACTOR",
    "GDK_SCALE",
    "GDK_DPI_SCALE",
})
_SEAT_ENV_PREFIXES = ("LC_", "FONTCONFIG_", "MESA_", "GLX_")
_SEAT_ENV_DENY_EXACT = frozenset({
    "GDK_PIXBUF_MODULE_FILE",
    "GDK_PIXBUF_MODULEDIR",
    "EGL_DRIVER",
    "MESA_LOADER_DRIVER_OVERRIDE",
    "MESA_EXTENSION_OVERRIDE",
    "GLX_VENDOR_LIBRARY_NAME",
    "GLX_DRIVER_NAME",
})
_SEAT_ENV_SECRET_MARKERS = ("API_KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL", "AUTH_SOCK", "PRIVATE_KEY")


def _build_seat_env(runtime_dir: Path, *, render_node: str | None = None) -> dict[str, str]:
    """Build a minimal isolated seat environment without leaking host secrets or session buses."""
    env: dict[str, str] = {}
    for key, val in os.environ.items():
        if key in _SEAT_ENV_DENY_EXACT:
            continue
        upper = key.upper()
        if any(marker in upper for marker in _SEAT_ENV_SECRET_MARKERS):
            continue
        if key in _SEAT_ENV_EXACT or key.startswith(_SEAT_ENV_PREFIXES):
            env[key] = val
    env["XDG_RUNTIME_DIR"] = str(runtime_dir)
    env["WLR_BACKENDS"] = "headless"
    env["WLR_LIBINPUT_NO_DEVICES"] = "1"
    if render_node:
        env["WLR_RENDER_DRM_DEVICE"] = render_node
    env["XDG_SESSION_TYPE"] = "wayland"
    env["GDK_BACKEND"] = "wayland"
    env["QT_QPA_PLATFORM"] = "wayland"
    env["GTK_A11Y"] = "atspi"
    env["ACCESSIBILITY_ENABLED"] = "1"
    env["NO_AT_BRIDGE"] = "0"
    return env


def _wait_for_path(path: Path, timeout_s: float) -> bool:
    deadline = time.monotonic() + max(0.01, timeout_s)
    while time.monotonic() < deadline:
        if path.exists():
            return True
        time.sleep(0.015)
    return path.exists()


class SeatManager:
    """Lifecycle manager for isolated headed Sway seats (`create`, `attach`, `health`, `list`, `stop`)."""

    def __init__(self) -> None:
        self._seats: dict[str, SeatHandle] = {}
        self._spawned_pids: set[int] = set()

    def alive_spawned_pids(self) -> set[int]:
        """Return PIDs spawned by this manager that are still alive (prunes dead/zombie PIDs)."""
        alive = {pid for pid in self._spawned_pids if _pid_alive(pid)}
        self._spawned_pids = set(alive)
        return alive

    def create(self, config: SeatConfig | None = None) -> dict[str, Any]:
        cfg = config or SeatConfig()
        ok_cfg, cfg_err = validate_seat_config(cfg)
        if not ok_cfg:
            return {"ok": False, "status": "failed", "error": f"invalid_seat_config:{cfg_err}"}
        seat_id = cfg.seat_id or f"seat_{uuid.uuid4().hex[:8]}"
        if seat_id in self._seats:
            return {"ok": False, "status": "blocked", "error": f"seat_already_exists:{seat_id}"}

        sway_bin = cfg.sway_bin if cfg.sway_bin is not None else (shutil.which("sway") or "")
        if not sway_bin or not os.path.exists(sway_bin):
            return {"ok": False, "status": "unavailable", "error": f"seat_start_failed:sway_not_found:{sway_bin}"}

        t0 = time.perf_counter()
        runtime_dir = Path(tempfile.mkdtemp(prefix=f"seatbox-{seat_id}-"))
        os.chmod(runtime_dir, 0o700)
        render_node = detect_drm_render_node(cfg.drm_render_node, use_gpu=cfg.use_gpu)
        env = _build_seat_env(runtime_dir, render_node=render_node)
        procs: list[subprocess.Popen[Any]] = []
        pids: list[int] = []

        def _spawn(argv: list[str]) -> subprocess.Popen[Any]:
            p = subprocess.Popen(
                argv,
                env=dict(env),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            procs.append(p)
            pids.append(p.pid)
            return p

        try:
            deadline = time.monotonic() + max(0.01, float(cfg.startup_timeout_s))
            dbus_addr = ""
            atspi_addr = ""
            dbus_bin = shutil.which("dbus-daemon")
            if dbus_bin:
                bus_sock = runtime_dir / "bus"
                dbus_addr = f"unix:path={bus_sock}"
                _spawn([dbus_bin, "--session", "--nofork", f"--address={dbus_addr}"])
                rem = max(0.01, deadline - time.monotonic())
                if not _wait_for_path(bus_sock, min(2.0, rem)):
                    raise RuntimeError("private_dbus_timeout")
                env["DBUS_SESSION_BUS_ADDRESS"] = dbus_addr

                atspi_conf = _first_existing(_ATSPI_CONF_CANDIDATES)
                atspi_reg = _first_existing(_ATSPI_REG_CANDIDATES)
                if cfg.enable_atspi and atspi_conf:
                    atspi_sock = runtime_dir / "atspi.sock"
                    atspi_addr = f"unix:path={atspi_sock}"
                    _spawn([dbus_bin, f"--config-file={atspi_conf}", "--nofork", f"--address={atspi_addr}"])
                    rem = max(0.01, deadline - time.monotonic())
                    if not _wait_for_path(atspi_sock, min(2.0, rem)):
                        raise RuntimeError("private_atspi_timeout")
                    env["AT_SPI_BUS_ADDRESS"] = atspi_addr
                    if atspi_reg:
                        _spawn([atspi_reg])

            sway_cfg = runtime_dir / "sway.cfg"
            atomic_write_text(
                sway_cfg,
                f"output HEADLESS-1 resolution {int(cfg.width)}x{int(cfg.height)} "
                f"scale {cfg.scale} transform {cfg.transform}\n"
                "focus_follows_mouse yes\n"
                "default_border none\n",
                encoding="utf-8",
                mode=0o600,
            )
            sway_proc = _spawn([sway_bin, "-c", str(sway_cfg)])

            sock_path: Path | None = None
            while time.monotonic() < deadline:
                if sway_proc.poll() is not None:
                    raise RuntimeError(f"sway_exited_early:{sway_proc.returncode}")
                matches = [m for m in sorted(runtime_dir.glob("wayland-[0-9]*")) if not m.name.endswith(".lock")]
                if matches:
                    sock_path = matches[0]
                    break
                time.sleep(0.015)

            if sock_path is None:
                raise RuntimeError("sway_wayland_socket_timeout")

            wayland_display = sock_path.name
            env["WAYLAND_DISPLAY"] = wayland_display
            sway_socks = sorted(runtime_dir.glob("sway-ipc.*.sock"))
            swaysock = str(sway_socks[0]) if sway_socks else ""
            if swaysock:
                env["SWAYSOCK"] = swaysock

            owner_lock = runtime_dir / f"seatbox-owner-{wayland_display}.lock"
            boot_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            handle = SeatHandle(
                seat_id=seat_id,
                backend="sway_headless",
                wayland_display=wayland_display,
                dbus_address=dbus_addr,
                atspi_address=atspi_addr,
                swaysock=swaysock,
                runtime_dir=runtime_dir,
                owner_lock=owner_lock,
                env=env,
                output={"name": "HEADLESS-1", "w": int(cfg.width), "h": int(cfg.height), "scale": float(cfg.scale), "transform": cfg.transform},
                boot_ms=boot_ms,
                status="ready",
                drm_render_node=render_node,
                _procs=procs,
                _pids=pids,
                _sway_proc=sway_proc,
            )
            self._spawned_pids.update(pids)
            self._seats[seat_id] = handle
            return {"ok": True, "status": "ready", "seat": handle.to_dict(), "handle": handle}
        except Exception as exc:
            self._spawned_pids.update(pids)
            _reap_processes(procs, wait_s=1.0)
            shutil.rmtree(runtime_dir, ignore_errors=True)
            return {"ok": False, "status": "unavailable", "error": f"seat_start_failed:{exc}"}

    def attach(self, seat_id: str) -> SeatHandle | None:
        return self._seats.get(seat_id)

    def list(self) -> list[dict[str, Any]]:
        return [h.to_dict() for h in self._seats.values()]

    def health(self, seat_id: str) -> dict[str, Any]:
        h = self._seats.get(seat_id)
        if h is None:
            return {"ok": False, "status": "absent", "error": f"seat_not_found:{seat_id}"}
        ok = h.is_healthy()
        return {"ok": ok, "status": "ready" if ok else "stopped", "seat": h.to_dict()}

    def stop(self, seat_id: str) -> dict[str, Any]:
        h = self._seats.pop(seat_id, None)
        if h is None:
            return {"ok": False, "status": "absent", "error": f"seat_not_found:{seat_id}"}
        h.status = "stopped"
        self._spawned_pids.update(h.tracked_pids())
        # Gracefully stop GUI apps FIRST (leader SIGTERM) while Wayland/D-Bus are alive so browsers flush profiles/cookies!
        if h._app_procs:
            _reap_processes(h._app_procs, wait_s=2.5, leader_first=True)
            h._app_procs.clear()
        _reap_processes(h._procs, wait_s=1.0)
        h._procs.clear()
        shutil.rmtree(h.runtime_dir, ignore_errors=True)
        return {"ok": True, "status": "stopped", "seat_id": seat_id, "orphans_alive": h.any_alive()}

    def stop_all(self) -> None:
        for sid in list(self._seats.keys()):
            self.stop(sid)
