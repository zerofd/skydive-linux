"""Background frame ring buffer with hash-based change wakeups.

Maintains a rolling buffer of recent FrameMeta frames with hash-based change detection
so `latest()` returns in 0ms and `wait_for_change()` wakes up within ~8ms of a UI update.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import deque
from collections.abc import Callable

from .native_client import NativeWaylandClient
from .timing import FrameMeta, FrameSubmissionFence, monotonic_ms

_log = logging.getLogger(__name__)


class FrameRingBuffer:
    def __init__(
        self,
        client: NativeWaylandClient,
        fence: FrameSubmissionFence,
        cursor_getter: Callable[[], tuple[int, int]],
        target_fps: float = 20.0,
        scale: float = 0.6667,
        quality: int = 72,
        maxlen: int = 16,
    ) -> None:
        self.client = client
        self.fence = fence
        self.cursor_getter = cursor_getter
        self.target_fps = max(1.0, min(60.0, target_fps))
        self.scale = scale
        self.quality = quality
        self.frames: deque[FrameMeta] = deque(maxlen=maxlen)
        self._task: asyncio.Task | None = None
        self._changed = asyncio.Event()
        self._running = False

    def latest(
        self,
        *,
        scale: float | None = None,
        quality: int | None = None,
        max_age_ms: float | None = None,
        generation: int | None = None,
        geometry_seq: int | None = None,
    ) -> FrameMeta | None:
        if not self.frames:
            return None
        f = self.frames[-1]
        expected_gen = self.fence.generation if generation is None else generation
        if f.generation != expected_gen:
            return None
        cur_geom = getattr(self.client, "geometry_seq", None) if geometry_seq is None else geometry_seq
        if cur_geom is not None and int(f.geometry_seq) != int(cur_geom):
            return None
        if scale is not None and abs(float(f.req_scale) - float(scale)) > 1e-3:
            return None
        if quality is not None and int(f.req_quality) != int(quality):
            return None
        if max_age_ms is not None and (monotonic_ms() - f.capture_mono_ms) > max_age_ms:
            return None
        return f

    def clear(self) -> None:
        self.frames.clear()

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _loop(self) -> None:
        period = 1.0 / self.target_fps
        last_hash = ""
        while self._running:
            t0 = monotonic_ms()
            try:
                cx, cy = self.cursor_getter()
                f = await self.client.capture(
                    frame_id=self.fence.next_frame_id(),
                    generation=self.fence.generation,
                    scale=self.scale,
                    quality=self.quality,
                    cursor_x=cx,
                    cursor_y=cy,
                    overlay_cursor=False,
                )
                if f.generation != self.fence.generation:
                    self.fence.advance()
                    self.frames.clear()
                    continue
                self.frames.append(f)
                if f.frame_hash != last_hash:
                    last_hash = f.frame_hash
                    self._changed.set()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                _log.debug("frame ring capture retry after error: %s", exc)
                await asyncio.sleep(0.05)
            elapsed_s = (monotonic_ms() - t0) / 1000.0
            sleep_s = period - elapsed_s
            if sleep_s > 0.001:
                await asyncio.sleep(sleep_s)

    async def wait_for_change(self, since_hash: str, timeout_ms: float = 180.0) -> FrameMeta | None:
        cur = self.latest()
        if cur and cur.frame_hash != since_hash:
            return cur
        self._changed.clear()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._changed.wait(), timeout=timeout_ms / 1000.0)
        return self.latest()
