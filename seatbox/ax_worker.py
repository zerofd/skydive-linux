"""Per-seat isolated AT-SPI2 accessibility worker (Task 8a).

Spawns a dedicated worker bound strictly to a seat's private `AT_SPI_BUS_ADDRESS` and
`DBUS_SESSION_BUS_ADDRESS`. Explicitly unsets host display/bus variables so an isolated
seat can NEVER fall back to reading or mutating the host desktop accessibility tree.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

_HOST_ENV_STRIP: tuple[str, ...] = (
    "DISPLAY",
    "WAYLAND_DISPLAY",
    "HYPRLAND_INSTANCE_SIGNATURE",
    "SWAYSOCK",
    "I3SOCK",
    "DBUS_SESSION_BUS_ADDRESS",
    "AT_SPI_BUS_ADDRESS",
)


def build_isolated_atspi_env(
    *,
    atspi_address: str,
    dbus_address: str = "",
    runtime_dir: str = "",
    wayland_display: str = "",
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Return a clean subprocess env bound strictly to the seat's private bus (no host fallback)."""
    clean_atspi = str(atspi_address or "").strip()
    if not clean_atspi:
        raise ValueError("isolated_atspi_requires_atspi_address")
    env = dict(os.environ if base_env is None else base_env)
    for key in _HOST_ENV_STRIP:
        env.pop(key, None)
    env["AT_SPI_BUS_ADDRESS"] = clean_atspi
    if dbus_address:
        env["DBUS_SESSION_BUS_ADDRESS"] = str(dbus_address).strip()
    if runtime_dir:
        env["XDG_RUNTIME_DIR"] = str(runtime_dir)
    if wayland_display:
        env["WAYLAND_DISPLAY"] = str(wayland_display)
    env["GTK_A11Y"] = "atspi"
    env["ACCESSIBILITY_ENABLED"] = "1"
    env["NO_AT_BRIDGE"] = "0"
    env["SEATBOX_AX_ISOLATED"] = "1"
    return env


@dataclass
class SeatAxWorker:
    """One isolated AT-SPI2 worker subprocess per seat — never falls back to host tree."""

    seat_id: str
    atspi_address: str
    dbus_address: str = ""
    runtime_dir: str = ""
    wayland_display: str = ""
    timeout_s: float = 4.0
    python_bin: str = sys.executable

    def _worker_env(self) -> dict[str, str]:
        return build_isolated_atspi_env(
            atspi_address=self.atspi_address,
            dbus_address=self.dbus_address,
            runtime_dir=self.runtime_dir,
            wayland_display=self.wayland_display,
        )

    def run_op(self, op: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute one AT-SPI operation inside an isolated subprocess bound to this seat."""
        if not str(self.atspi_address or "").strip():
            return {
                "ok": False,
                "status": "unavailable",
                "seat_id": self.seat_id,
                "isolated": True,
                "error": "isolated_seat_missing_atspi_address",
            }
        req = json.dumps({"op": op, "params": dict(params or {})})
        try:
            env = self._worker_env()
            proc = subprocess.run(
                [self.python_bin, "-m", "seatbox.ax_worker"],
                input=req.encode("utf-8"),
                capture_output=True,
                env=env,
                timeout=max(0.2, float(self.timeout_s)),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "status": "unavailable",
                "seat_id": self.seat_id,
                "isolated": True,
                "error": f"ax_worker_timeout:{op}",
            }
        except OSError as exc:
            return {
                "ok": False,
                "status": "unavailable",
                "seat_id": self.seat_id,
                "isolated": True,
                "error": f"ax_worker_spawn_failed:{exc}",
            }
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()[:300]
            return {
                "ok": False,
                "status": "unavailable",
                "seat_id": self.seat_id,
                "isolated": True,
                "error": err or f"ax_worker_exit_{proc.returncode}",
            }
        try:
            out = json.loads(proc.stdout.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return {
                "ok": False,
                "status": "failed",
                "seat_id": self.seat_id,
                "isolated": True,
                "error": f"ax_worker_bad_json:{exc}",
            }
        if isinstance(out, dict):
            out.setdefault("seat_id", self.seat_id)
            out.setdefault("isolated", True)
            return out
        return {
            "ok": False,
            "status": "failed",
            "seat_id": self.seat_id,
            "isolated": True,
            "error": "ax_worker_invalid_response",
        }

    def snapshot(self, *, app_filter: str | None = None, disable_diff: bool = True) -> dict[str, Any]:
        return self.run_op("snapshot", {"app_filter": app_filter, "disable_diff": disable_diff})


def _main() -> None:
    """Subprocess entrypoint reading a single JSON request from stdin and writing JSON to stdout."""
    # Fail closed if invoked as an isolated worker without AT_SPI_BUS_ADDRESS
    if os.environ.get("SEATBOX_AX_ISOLATED") == "1" and not os.environ.get("AT_SPI_BUS_ADDRESS"):
        sys.stdout.write(json.dumps({"ok": False, "status": "unavailable", "error": "missing_private_atspi_bus"}))
        return
    raw = sys.stdin.read()
    try:
        req = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as exc:
        sys.stdout.write(json.dumps({"ok": False, "status": "failed", "error": f"invalid_json:{exc}"}))
        return
    op = str(req.get("op") or "")
    raw_params = req.get("params")
    params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}
    from .ax_tree import AXTreeDiffer

    ax = AXTreeDiffer()
    if op == "snapshot":
        res = ax.snapshot_atspi(
            app_filter=params.get("app_filter"),
            disable_diff=bool(params.get("disable_diff", True)),
        )
        res["ok"] = res.get("mode") != "unavailable"
        sys.stdout.write(json.dumps(res))
        return
    if op == "ping":
        sys.stdout.write(
            json.dumps({
                "ok": True,
                "status": "ready",
                "atspi_bus": os.environ.get("AT_SPI_BUS_ADDRESS", ""),
                "dbus_bus": os.environ.get("DBUS_SESSION_BUS_ADDRESS", ""),
                "isolated": os.environ.get("SEATBOX_AX_ISOLATED") == "1",
            })
        )
        return
    sys.stdout.write(json.dumps({"ok": False, "status": "unsupported", "error": f"unknown_op:{op}"}))


if __name__ == "__main__":
    _main()
