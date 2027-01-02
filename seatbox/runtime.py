"""Shared runtime bundle and cross-process desktop ownership lock."""
from __future__ import annotations

import asyncio
import contextlib
import fcntl
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .ax_tree import AXTreeDiffer
from .baton import BatonController
from .executor import DesktopExecutor, ExecutorSettings
from .input_guard import ClickPacing, InputGuard
from .native_client import NativeWaylandClient
from .policy import SecurityPolicy
from .timing import AVASTiming, FrameSubmissionFence, ObservationRegistry
from .vfs import TaskVFS


class DesktopSessionOwner:
    """Enforces one mutation owner per Wayland desktop across processes and coroutines."""

    def __init__(self, lock_path: str | Path | None = None, *, env: dict[str, str] | None = None) -> None:
        if lock_path is not None:
            self.lock_path = Path(lock_path)
        else:
            src = env if env is not None else os.environ
            xdg = src.get("XDG_RUNTIME_DIR", f"/tmp/seatbox-run-{os.getuid()}")
            disp = re.sub(r"[^A-Za-z0-9_.-]+", "_", src.get("WAYLAND_DISPLAY", "default"))
            self.lock_path = Path(xdg) / f"seatbox-owner-{disp}.lock"
        self._fd: int | None = None
        self.owner_id: str | None = None
        self._async_lock = asyncio.Lock()

    def try_acquire(self, owner_id: str) -> bool:
        if self._fd is not None:
            return self.owner_id == owner_id
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return False
        except OSError:
            os.close(fd)
            return False
        with contextlib.suppress(OSError):
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}:{owner_id}\n".encode())
        self._fd = fd
        self.owner_id = owner_id
        return True

    def release(self) -> None:
        if self._fd is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(self._fd)
            self._fd = None
            self.owner_id = None

    @property
    def held(self) -> bool:
        return self._fd is not None

    def __del__(self) -> None:
        self.release()


@dataclass
class SeatboxRuntime:
    client: NativeWaylandClient
    timing: AVASTiming
    fence: FrameSubmissionFence
    guard: InputGuard
    ax: AXTreeDiffer
    vfs: TaskVFS
    executor: DesktopExecutor
    observations: ObservationRegistry
    owner: DesktopSessionOwner = field(default_factory=DesktopSessionOwner)
    seat: Any = None
    baton: BatonController | None = None

    def __post_init__(self) -> None:
        if self.baton is None:
            self.baton = BatonController(self)

    async def sync_cursor(self) -> None:
        pos = self.client.hypr.cursor_pos() if self.client.hypr.available else None
        if pos:
            self.executor.cursor_x, self.executor.cursor_y = pos
            self.guard.mark_synthetic_cursor(*pos)
            self.executor._synced_cursor = True

    def acquire_owner(self, owner_id: str) -> None:
        if not self.owner.try_acquire(owner_id):
            raise RuntimeError(f"desktop_owner_busy: lock held at {self.owner.lock_path}")

    def release_owner(self) -> None:
        self.owner.release()

    def validate_observation(
        self,
        observation_id: str,
        max_age_ms: float | None = None,
        *,
        check_ax_revision: bool = False,
        require_title: bool = False,
    ) -> tuple[bool, str]:
        win = self.client.hypr.active_window() if self.client.hypr.available else None
        return self.observations.validate(
            observation_id,
            current_window=win,
            current_geometry=self.client.current_geometry(),
            max_age_ms=max_age_ms,
            current_ax_revision=getattr(self.ax, "revision", 0) if check_ax_revision else None,
            require_title=require_title,
        )

    def resume_after_takeover(self, observation_id: str) -> dict[str, Any]:
        """Validate a fresh observation and explicitly clear human-takeover lockout."""
        obs_ok, obs_err = self.validate_observation(observation_id)
        if not obs_ok:
            return {"ok": False, "status": "blocked", "error": obs_err}
        pos = self.client.hypr.cursor_pos() if self.client.hypr.available else None
        cur = pos if pos is not None else (self.executor.cursor_x, self.executor.cursor_y)
        active_addr = self.executor._active_window_addr()
        self.guard.resume_after_takeover(cur, observation_id, actual_window_addr=active_addr)
        self.executor.cursor_x, self.executor.cursor_y = cur
        self.executor._synced_cursor = True
        return {
            "ok": True,
            "status": "resumed",
            "observation_id": observation_id,
            "cursor": [cur[0], cur[1]],
            "takeover_active": self.guard.takeover_active,
        }


def build_runtime(
    exec_settings: ExecutorSettings | None = None,
    pacing: ClickPacing | None = None,
    lock_path: str | Path | None = None,
    policy: SecurityPolicy | None = None,
    seat: Any = None,
) -> SeatboxRuntime:
    seat_env = dict(seat.env) if (seat is not None and getattr(seat, "env", None)) else None
    effective_lock = lock_path if lock_path is not None else (getattr(seat, "owner_lock", None) if seat is not None else None)
    client = NativeWaylandClient(env=seat_env)
    timing = AVASTiming()
    fence = FrameSubmissionFence()
    guard = InputGuard()
    ax = AXTreeDiffer()
    vfs = TaskVFS()
    session_id = str(getattr(seat, "seat_id", "") or "") if seat is not None else ""
    observations = ObservationRegistry(fence=fence, session_id=session_id)
    owner = DesktopSessionOwner(lock_path=effective_lock, env=seat_env)
    def _advance_fence() -> None:
        fence.advance()

    client.on_geometry_change = _advance_fence
    client.on_restart = _advance_fence
    executor = DesktopExecutor(
        client=client,
        timing=timing,
        fence=fence,
        guard=guard,
        pacing=pacing or ClickPacing(),
        ax=ax,
        vfs=vfs,
        settings=exec_settings or ExecutorSettings(),
        policy=policy or SecurityPolicy(),
    )
    return SeatboxRuntime(
        client=client,
        timing=timing,
        fence=fence,
        guard=guard,
        ax=ax,
        vfs=vfs,
        executor=executor,
        observations=observations,
        owner=owner,
        seat=seat,
    )
