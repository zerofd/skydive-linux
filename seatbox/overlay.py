"""Async client for native C99 zwlr_layer_shell_v1 self-masking click-through overlay."""
from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shutil
from collections.abc import AsyncIterator
from pathlib import Path

logger = logging.getLogger(__name__)

# Must stay strictly above native/seatbox_overlay.c's 1000 ms bounded_roundtrip().
DEFAULT_ACK_TIMEOUT_S = 2.5


def resolve_overlay_binary() -> str | None:
    env_bin = os.environ.get("SEATBOX_OVERLAY_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    repo_bin = Path(__file__).resolve().parent.parent / "native" / "seatbox_overlay"
    if repo_bin.is_file():
        return str(repo_bin)
    return shutil.which("seatbox_overlay")


def _clean_text(text: str, max_len: int = 120) -> str:
    return " ".join(str(text).replace("\r", " ").replace("\n", " ").split())[:max_len]


class OverlayClient:
    """Drives `native/seatbox_overlay` over stdin/stdout with <1 ms self-masking (`HIDE`/`SHOW`)."""

    def __init__(
        self,
        binary: str | None = None,
        *,
        env: dict[str, str] | None = None,
        ack_timeout: float = DEFAULT_ACK_TIMEOUT_S,
    ) -> None:
        self.binary = binary or resolve_overlay_binary()
        self.env = dict(env) if env is not None else dict(os.environ)
        self.ack_timeout = max(0.05, float(ack_timeout))
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._mask_lock = asyncio.Lock()
        self._hidden = False
        self._explicit_hidden = False
        self._mask_depth: int = 0
        self.width = 1920
        self.height = 1080

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def start(self) -> bool:
        if self.running:
            return True
        if not self.binary or not Path(self.binary).is_file():
            return False
        self._proc = await asyncio.create_subprocess_exec(
            self.binary,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env=self.env,
        )
        assert self._proc.stdout is not None
        try:
            line = await asyncio.wait_for(self._proc.stdout.readline(), timeout=3.0)
        except TimeoutError:
            await self.close()
            return False
        text = line.decode("utf-8", errors="ignore").strip()
        if not text.startswith("READY"):
            await self.close()
            return False
        parts = text.split()
        if len(parts) >= 3 and parts[1].isdigit() and parts[2].isdigit():
            self.width, self.height = int(parts[1]), int(parts[2])
        self._hidden = False
        self._explicit_hidden = False
        self._mask_depth = 0
        return True

    async def _reset_proc(self) -> None:
        """Kill and detach a desynced/dead overlay process without mutating visibility state."""
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        with contextlib.suppress(Exception):
            if proc.stdin is not None and not proc.stdin.is_closing():
                proc.stdin.close()
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(proc.wait(), timeout=0.5)

    async def _send(self, cmd: str, *, wait_ack: bool = False) -> bool:
        if not self.running or self._proc is None or self._proc.stdin is None:
            return False
        async with self._lock:
            proc = self._proc
            if proc is None or proc.returncode is not None or proc.stdin is None:
                return False
            try:
                proc.stdin.write((cmd + "\n").encode("utf-8"))
                await proc.stdin.drain()
            except OSError as exc:
                logger.warning("seatbox overlay write failed for %r (%s); resetting process", cmd, exc)
                await self._reset_proc()
                return False
            if wait_ack:
                if proc.stdout is None:
                    logger.warning("seatbox overlay missing stdout for %r ACK; resetting process", cmd)
                    await self._reset_proc()
                    return False
                try:
                    line = await asyncio.wait_for(proc.stdout.readline(), timeout=self.ack_timeout)
                except TimeoutError:
                    logger.warning(
                        "seatbox overlay ACK timeout (%.2fs) for %r; resetting process",
                        self.ack_timeout,
                        cmd,
                    )
                    await self._reset_proc()
                    return False
                except OSError as exc:
                    logger.warning("seatbox overlay ACK read failed for %r (%s); resetting process", cmd, exc)
                    await self._reset_proc()
                    return False
                if not line:
                    logger.warning("seatbox overlay EOF waiting for %r ACK; resetting process", cmd)
                    await self._reset_proc()
                    return False
                text = line.decode("utf-8", errors="replace").strip()
                verb = cmd.split(maxsplit=1)[0] if cmd.strip() else ""
                expected_ok = f"OK {verb}" if verb else "OK"
                matched = text == expected_ok or (
                    verb not in ("HIDE", "SHOW") and (text == "OK" or text.startswith("OK "))
                )
                if not matched:
                    logger.warning(
                        "seatbox overlay unexpected ACK %r for %r (expected %r); resetting process",
                        text,
                        cmd,
                        expected_ok,
                    )
                    await self._reset_proc()
                    return False
            return True

    async def cursor(self, x: float, y: float) -> None:
        await self._send(f"CURSOR {int(round(x))} {int(round(y))}")

    async def box(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        color: str = "cyan",
        label: str = "",
    ) -> None:
        col = color if color in ("cyan", "red", "green", "amber") else "cyan"
        lbl = _clean_text(label, 64)
        await self._send(f"BOX {int(round(x1))} {int(round(y1))} {int(round(x2))} {int(round(y2))} {col} {lbl}")

    async def clear_boxes(self) -> None:
        await self._send("CLEAR_BOXES")

    async def card(self, x: float, y: float, w: float, h: float, text: str) -> None:
        await self._send(f"CARD {int(round(x))} {int(round(y))} {int(round(w))} {int(round(h))} {_clean_text(text, 140)}")

    async def clear_cards(self) -> None:
        await self._send("CLEAR_CARDS")

    async def arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        color: str = "white",
        label: str = "",
    ) -> None:
        col = color if color in ("cyan", "red", "green", "amber", "white") else "white"
        lbl = _clean_text(label, 64)
        await self._send(
            f"ARROW {int(round(x1))} {int(round(y1))} {int(round(x2))} {int(round(y2))} {col} {lbl}"
        )

    async def clear_arrows(self) -> None:
        await self._send("CLEAR_ARROWS")

    async def path(
        self,
        points: list[tuple[float, float]],
        *,
        color: str = "cyan",
        width: float = 3.0,
    ) -> None:
        """Draw a smooth freehand annotation polyline (max 64 points)."""
        if len(points) < 2:
            return
        col = color if color in ("cyan", "red", "green", "amber", "white") else "cyan"
        w = max(1.0, min(18.0, float(width)))
        coords = " ".join(f"{int(round(x))} {int(round(y))}" for x, y in points[:64])
        await self._send(f"PATH {col} {w:.1f} {coords}")

    async def clear_paths(self) -> None:
        await self._send("CLEAR_PATHS")

    async def ring(
        self,
        x: float,
        y: float,
        radius: float = 22.0,
        *,
        color: str = "cyan",
        label: str = "",
    ) -> None:
        """Draw a circular target focus ring with optional monospace label."""
        col = color if color in ("cyan", "red", "green", "amber", "white") else "cyan"
        rad = max(6.0, min(300.0, float(radius)))
        lbl = _clean_text(label, 48)
        await self._send(f"RING {int(round(x))} {int(round(y))} {int(round(rad))} {col} {lbl}")

    async def clear_rings(self) -> None:
        await self._send("CLEAR_RINGS")

    async def status(self, state: str, text: str) -> None:
        st = state if state in ("working", "review", "paused", "done", "error") else "working"
        await self._send(f"STATUS {st} {_clean_text(text, 96)}")

    async def hide(self) -> None:
        """Self-mask the overlay before screen capture so the VLM never sees its own annotations."""
        async with self._mask_lock:
            prev_explicit = self._explicit_hidden
            if not self._hidden:
                ok = await self._send("HIDE", wait_ack=True)
                if ok is not False:
                    self._hidden = True
                    self._explicit_hidden = True
                else:
                    self._explicit_hidden = prev_explicit
            else:
                self._explicit_hidden = True

    async def show(self) -> None:
        async with self._mask_lock:
            self._explicit_hidden = False
            if self._mask_depth == 0 and self._hidden:
                ok = await self._send("SHOW", wait_ack=True)
                if ok is not False:
                    self._hidden = False

    async def clear(self) -> None:
        await self._send("CLEAR")

    @contextlib.asynccontextmanager
    async def self_masked(self) -> AsyncIterator[None]:
        """Context manager guaranteeing the overlay is hidden during capture and restored after."""
        acquired = False
        async with self._mask_lock:
            if self.running:
                if self._mask_depth == 0 and not self._hidden:
                    ok = await self._send("HIDE", wait_ack=True)
                    if ok is not False:
                        self._hidden = True
                        self._mask_depth += 1
                        acquired = True
                else:
                    self._mask_depth += 1
                    acquired = True
        try:
            yield
        finally:
            if acquired:
                async with self._mask_lock:
                    self._mask_depth = max(0, self._mask_depth - 1)
                    if self._mask_depth == 0 and not self._explicit_hidden and self._hidden:
                        ok = await self._send("SHOW", wait_ack=True)
                        if ok is not False:
                            self._hidden = False

    async def close(self) -> None:
        proc = self._proc
        self._proc = None
        self._hidden = False
        self._explicit_hidden = False
        self._mask_depth = 0
        if proc is None:
            return
        with contextlib.suppress(Exception):
            if proc.stdin is not None and not proc.stdin.is_closing():
                proc.stdin.write(b"QUIT\n")
                await proc.stdin.drain()
                proc.stdin.close()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), timeout=1.0)
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(Exception):
                await proc.wait()
