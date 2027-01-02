"""Multi-seat session registry with per-seat locks, observations, and teardown (T0012)."""
from __future__ import annotations

import logging
import os
from typing import Any

from .runtime import SeatboxRuntime, build_runtime
from .seat import SeatConfig, SeatManager


class SessionRegistry:
    """Maps `seat_id -> SeatboxRuntime` with `'host'` as the backward-compatible default."""

    def __init__(
        self,
        default_runtime: SeatboxRuntime,
        *,
        seat_manager: SeatManager | None = None,
    ) -> None:
        self.default_runtime = default_runtime
        self.seat_manager = seat_manager or SeatManager()
        self._runtimes: dict[str, SeatboxRuntime] = {"host": default_runtime}
        self._last_hashes: dict[str, str] = {"host": ""}
        # Distinct runtime handle binding `(runtime_dir, wayland_display)` per seat so two seats
        # sharing the same socket basename (e.g. `wayland-1`) in different dirs never collide.
        self._seat_bindings: dict[str, tuple[str, str]] = {}

    def get(
        self,
        seat_id: str | None = None,
        *,
        allow_host_default: bool = True,
        expected_runtime_dir: str | None = None,
        expected_wayland_display: str | None = None,
    ) -> SeatboxRuntime:
        raw = (seat_id or "").strip()
        if not raw:
            if not allow_host_default:
                raise KeyError("seat_binding_required:missing_seat_id")
            key = "host"
        else:
            key = raw
        rt = self._runtimes.get(key)
        if rt is None:
            raise KeyError(f"seat_not_found:{key}")
        if key != "host":
            binding = self._seat_bindings.get(key)
            seat = getattr(rt, "seat", None)
            if seat is not None and not seat.is_healthy():
                raise KeyError(f"seat_expired:{key}")
            if expected_runtime_dir is not None and binding is not None and binding[0] != str(expected_runtime_dir):
                raise KeyError(f"seat_binding_mismatch:{key}:runtime_dir")
            if expected_wayland_display is not None and binding is not None and binding[1] != str(expected_wayland_display):
                raise KeyError(f"seat_binding_mismatch:{key}:wayland_display")
        return rt

    def seat_binding(self, seat_id: str) -> tuple[str, str] | None:
        return self._seat_bindings.get((seat_id or "").strip())

    def get_last_hash(self, seat_id: str | None = None) -> str:
        key = (seat_id or "").strip() or "host"
        return self._last_hashes.get(key, "")

    def set_last_hash(self, seat_id: str | None, value: str) -> None:
        key = (seat_id or "").strip() or "host"
        self._last_hashes[key] = value

    async def create_seat(self, config: SeatConfig | None = None) -> dict[str, Any]:
        res = self.seat_manager.create(config)
        if not res.get("ok"):
            return res
        handle = res["handle"]
        seat_id = handle.seat_id
        rt = build_runtime(seat=handle)
        try:
            rt.acquire_owner(f"mcp-{os.getpid()}-{seat_id}")
            await rt.client.start()
            await rt.sync_cursor()
        except Exception as exc:
            rt.release_owner()
            self.seat_manager.stop(seat_id)
            return {"ok": False, "status": "unavailable", "error": f"seat_runtime_start_failed:{exc}"}
        self._runtimes[seat_id] = rt
        self._last_hashes[seat_id] = ""
        self._seat_bindings[seat_id] = (str(handle.runtime_dir), str(handle.wayland_display))
        return {"ok": True, "status": "ready", "seat": handle.to_dict()}

    def list_seats(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [
            {
                "seat_id": "host",
                "backend": "host_session",
                "status": "ready",
                "owner_lock": str(self.default_runtime.owner.lock_path),
            }
        ]
        out.extend(self.seat_manager.list())
        return out

    async def close_seat(self, seat_id: str) -> dict[str, Any]:
        key = (seat_id or "").strip()
        if not key or key == "host":
            return {"ok": False, "status": "blocked", "error": "cannot_close_host_seat"}
        rt = self._runtimes.pop(key, None)
        self._last_hashes.pop(key, None)
        self._seat_bindings.pop(key, None)
        if rt is None:
            return {"ok": False, "status": "absent", "error": f"seat_not_found:{key}"}
        try:
            await rt.executor.release_all()
        except Exception as exc:
            logging.getLogger(__name__).warning("Could not release inputs for seat %s (%s)", key, type(exc).__name__)
        try:
            await rt.client.close()
        finally:
            rt.release_owner()
            stopped = self.seat_manager.stop(key)
        return stopped

    async def close_all_isolated(self) -> None:
        for sid in [k for k in list(self._runtimes.keys()) if k != "host"]:
            await self.close_seat(sid)
