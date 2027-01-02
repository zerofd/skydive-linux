"""Multi-Agent Swarm Seat Hub with Resource Caps, Idle TTL, and Crash Reaping (T0039).

Bounds concurrent isolated Sway seats on a single host:
  - Enforces `max_seats` (default 2 on <=16 GB hosts)
  - Enforces `/proc/meminfo` `MemAvailable >= min_free_mb` before spawning Sway
  - Reaps crashed (SIGKILLed) or idle-expired seats automatically, freeing locks and temp dirs
  - Supports immediate `status='busy'` rejection or fair FIFO wait (`wait_timeout_s > 0`)
"""
from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .seat import SeatConfig, SeatHandle, SeatManager


def read_meminfo_mb(meminfo_path: str | Path = "/proc/meminfo") -> tuple[float, float]:
    """Return (mem_total_mb, mem_available_mb) parsed from Linux /proc/meminfo."""
    total_kb = 0.0
    avail_kb = 0.0
    try:
        for line in Path(meminfo_path).read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                total_kb = float(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = float(line.split()[1])
    except (OSError, ValueError, IndexError):
        return 0.0, 0.0
    return total_kb / 1024.0, avail_kb / 1024.0


def read_mem_available_mb(meminfo_path: str | Path = "/proc/meminfo") -> float:
    _, avail = read_meminfo_mb(meminfo_path)
    return avail


def default_max_seats(meminfo_path: str | Path = "/proc/meminfo") -> int:
    """Scale default concurrent Sway seats with host RAM (1 on <=8 GB, 2 on <=16 GB, 4 on <=32 GB, 6 on >32 GB)."""
    total_mb, _ = read_meminfo_mb(meminfo_path)
    if total_mb <= 0:
        return 2
    if total_mb <= 8_192.0:
        return 1
    if total_mb <= 16_384.0:
        return 2
    if total_mb <= 32_768.0:
        return 4
    return 6


@dataclass
class HubSeatEntry:
    seat_id: str
    owner_id: str
    handle: SeatHandle
    created_mono_s: float = field(default_factory=time.monotonic)
    last_active_mono_s: float = field(default_factory=time.monotonic)

    def to_dict(self) -> dict[str, Any]:
        now = time.monotonic()
        return {
            **self.handle.to_dict(),
            "owner_id": self.owner_id,
            "age_s": round(max(0.0, now - self.created_mono_s), 2),
            "idle_s": round(max(0.0, now - self.last_active_mono_s), 2),
        }


class SwarmSeatHub:
    """Bounded multi-agent seat pool with memory headroom checks, FIFO wait, and crash/idle reaper."""

    def __init__(
        self,
        *,
        seat_manager: SeatManager | None = None,
        max_seats: int | None = None,
        idle_ttl_s: float = 300.0,
        min_free_mb: float = 768.0,
        reap_interval_s: float = 0.25,
        mem_provider: Callable[[], float] | None = None,
    ) -> None:
        self.seat_manager = seat_manager or SeatManager()
        self.max_seats = max(1, int(max_seats if max_seats is not None else default_max_seats()))
        self.idle_ttl_s = max(0.05, float(idle_ttl_s))
        self.min_free_mb = max(0.0, float(min_free_mb))
        self.reap_interval_s = max(0.05, float(reap_interval_s))
        self._mem_provider: Callable[[], float] = mem_provider or read_mem_available_mb

        self._entries: dict[str, HubSeatEntry] = {}
        self._lock = asyncio.Lock()
        self._slot_freed = asyncio.Condition(self._lock)
        self._reaper_task: asyncio.Task[None] | None = None
        self._reaped_log: list[dict[str, Any]] = []

    def _reap_locked(self) -> list[dict[str, Any]]:
        """Must be called while holding `self._lock`. Reclaims crashed and idle-expired seats."""
        now = time.monotonic()
        reaped: list[dict[str, Any]] = []
        for sid, entry in list(self._entries.items()):
            reason = ""
            if not entry.handle.is_healthy():
                reason = "crashed"
            elif (now - entry.last_active_mono_s) >= self.idle_ttl_s:
                reason = "idle_ttl"
            if not reason:
                continue
            self._entries.pop(sid, None)
            self.seat_manager.stop(sid)
            rec = {"seat_id": sid, "owner_id": entry.owner_id, "reason": reason}
            reaped.append(rec)
            self._reaped_log.append(rec)
        return reaped

    async def reap_once(self) -> list[dict[str, Any]]:
        async with self._lock:
            reaped = self._reap_locked()
            if reaped:
                self._slot_freed.notify_all()
            return reaped

    async def start_reaper(self) -> None:
        if self._reaper_task is not None and not self._reaper_task.done():
            return

        async def _loop() -> None:
            while True:
                await asyncio.sleep(self.reap_interval_s)
                with contextlib.suppress(Exception):
                    await self.reap_once()

        self._reaper_task = asyncio.create_task(_loop())

    async def stop_reaper(self) -> None:
        if self._reaper_task is not None:
            self._reaper_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reaper_task
            self._reaper_task = None

    async def acquire_seat(
        self,
        owner_id: str,
        *,
        config: SeatConfig | None = None,
        wait_timeout_s: float = 0.0,
    ) -> dict[str, Any]:
        """Acquire a bounded isolated seat; enforces memory headroom and max_seats with optional FIFO wait."""
        deadline = time.monotonic() + max(0.0, float(wait_timeout_s))
        async with self._lock:
            while True:
                self._reap_locked()
                avail_mb = float(self._mem_provider())
                if self.min_free_mb > 0 and avail_mb < self.min_free_mb:
                    return {
                        "ok": False,
                        "status": "unavailable",
                        "error": "insufficient_memory",
                        "mem_available_mb": round(avail_mb, 1),
                        "min_free_mb": self.min_free_mb,
                    }

                if len(self._entries) < self.max_seats:
                    res = self.seat_manager.create(config)
                    if not res.get("ok"):
                        return {
                            "ok": False,
                            "status": str(res.get("status") or "unavailable"),
                            "error": str(res.get("error") or "seat_create_failed"),
                        }
                    handle: SeatHandle = res["handle"]
                    entry = HubSeatEntry(seat_id=handle.seat_id, owner_id=owner_id or "anon", handle=handle)
                    self._entries[handle.seat_id] = entry
                    return {
                        "ok": True,
                        "status": "ready",
                        "seat_id": handle.seat_id,
                        "seat": entry.to_dict(),
                        "handle": handle,
                        "active_seats": len(self._entries),
                        "max_seats": self.max_seats,
                    }

                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return {
                        "ok": False,
                        "status": "busy",
                        "error": "seat_pool_full",
                        "active_seats": len(self._entries),
                        "max_seats": self.max_seats,
                    }
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._slot_freed.wait(), timeout=min(rem, self.reap_interval_s))

    async def release_seat(self, seat_id: str) -> dict[str, Any]:
        async with self._lock:
            entry = self._entries.pop(seat_id, None)
            if entry is None:
                return {"ok": False, "status": "absent", "error": f"seat_not_found:{seat_id}"}
            res = self.seat_manager.stop(seat_id)
            self._slot_freed.notify_all()
            return {
                "ok": bool(res.get("ok", True)),
                "status": "stopped",
                "seat_id": seat_id,
                "active_seats": len(self._entries),
                "max_seats": self.max_seats,
            }

    async def touch(self, seat_id: str) -> bool:
        async with self._lock:
            entry = self._entries.get(seat_id)
            if entry is None:
                return False
            entry.last_active_mono_s = time.monotonic()
            return True

    def get_handle(self, seat_id: str) -> SeatHandle | None:
        entry = self._entries.get(seat_id)
        return entry.handle if entry is not None else None

    async def list_seats(self) -> dict[str, Any]:
        async with self._lock:
            self._reap_locked()
            return {
                "ok": True,
                "max_seats": self.max_seats,
                "active_seats": len(self._entries),
                "min_free_mb": self.min_free_mb,
                "mem_available_mb": round(float(self._mem_provider()), 1),
                "reaped_count": len(self._reaped_log),
                "seats": [e.to_dict() for e in self._entries.values()],
            }

    def alive_spawned_pids(self) -> set[int]:
        """Return seat/child PIDs spawned by this hub's SeatManager that are still alive."""
        return self.seat_manager.alive_spawned_pids()

    async def close_all(self) -> dict[str, Any]:
        await self.stop_reaper()
        async with self._lock:
            stopped = list(self._entries.keys())
            self._entries.clear()
            for sid in stopped:
                self.seat_manager.stop(sid)
            self._slot_freed.notify_all()
            return {"ok": True, "stopped": stopped}
