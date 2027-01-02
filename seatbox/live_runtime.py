"""Concurrent motor controller with <50 ms barge-in and strict input-release barrier."""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import inspect
import logging
import subprocess
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .fast_actor import ActorRunResult, ActorStep
from .timing import monotonic_ms

__all__ = ["InterruptReceipt", "LiveMotorController"]

_log = logging.getLogger(__name__)
_RELEASE_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    TimeoutError,
    RuntimeError,
    ValueError,
    TypeError,
    AttributeError,
)
_CLIENT_START_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    TimeoutError,
    RuntimeError,
    ValueError,
    TypeError,
    AttributeError,
    subprocess.SubprocessError,
)

_CLIENT_START_LOCKS: weakref.WeakKeyDictionary[Any, tuple[asyncio.AbstractEventLoop, asyncio.Lock]] = (
    weakref.WeakKeyDictionary()
)


def _client_needs_start(client: Any) -> bool:
    if client is None or not hasattr(client, "proc"):
        return False
    proc = getattr(client, "proc", None)
    return proc is None or getattr(proc, "returncode", None) is not None


def _get_client_start_lock(client: Any) -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    try:
        entry = _CLIENT_START_LOCKS.get(client)
        if entry is not None and entry[0] is loop:
            return entry[1]
        lock = asyncio.Lock()
        _CLIENT_START_LOCKS[client] = (loop, lock)
        return lock
    except TypeError:
        entry = getattr(client, "_seatbox_client_start_lock", None)
        if isinstance(entry, tuple) and len(entry) == 2 and entry[0] is loop:
            return entry[1]
        lock = asyncio.Lock()
        with contextlib.suppress(AttributeError, TypeError):
            client._seatbox_client_start_lock = (loop, lock)
        return lock


async def _ensure_client_ready(client: Any) -> bool:
    """Idempotently restart a terminated Wayland client helper, serialized per client."""
    if not _client_needs_start(client):
        return False
    start_fn = getattr(client, "start", None)
    if not callable(start_fn):
        return False
    lock = _get_client_start_lock(client)
    async with lock:
        if not _client_needs_start(client):
            return False
        res = start_fn()
        if inspect.isawaitable(res):
            await res
        return True


@dataclass(frozen=True)
class InterruptReceipt:
    """Outcome of interrupting the active motor job (or confirming idle state)."""

    interrupted: bool
    job_id: str | None
    reason: str
    latency_ms: float
    released: bool


@dataclass
class _JobCancelState:
    """Per-job cancellation flags shared by the motor task, controller, and orphan cleanup."""

    cancelled: bool = False
    hard_cancelled: bool = False


class LiveMotorController:
    """Manages a single background FastActor motor task with serialized <50 ms barge-in.

    Concurrency invariants:
    - All state transitions (`submit`, `interrupt`, `close`) are serialized through
      `_transition_lock` so at most one motor task executes at any instant.
    - On `submit(steps, replace=True)`, any running task is cooperatively aborted (and
      escalated to cancellation if needed), and its `finally:` release plus shielded
      `client.release_all()` safety barrier MUST complete before the replacement task
      is spawned, guaranteeing release-before-next-press and zero overlapping motor tasks.
    - On `submit(steps, replace=False)`, callers wait outside `_transition_lock` for the
      active job to finish (or `close()` to trigger) before spawning sequentially, so
      urgent `interrupt()`, `replace=True` barge-ins, and `close()` are never blocked.
    """

    def __init__(
        self,
        actor: Any,
        *,
        on_complete: Callable[[str, ActorRunResult | None], Any] | None = None,
        release_timeout_s: float = 0.25,
        cooperative_grace_s: float | None = None,
    ) -> None:
        self.actor = actor
        self._on_complete = on_complete
        self._release_timeout_s = max(0.01, float(release_timeout_s))
        if cooperative_grace_s is None:
            self._cooperative_grace_s = min(0.02, self._release_timeout_s * 0.25)
        else:
            self._cooperative_grace_s = max(0.0, min(float(cooperative_grace_s), self._release_timeout_s))
        self._transition_lock = asyncio.Lock()
        self._closed_event = asyncio.Event()
        self._job_seq: int = 0
        self._active_task: asyncio.Task[ActorRunResult | None] | None = None
        self._active_job_id: str | None = None
        self._active_started_mono_ms: float | None = None
        self._active_step_kinds: list[str] = []
        self._active_abort_sent: bool = False
        self._active_cancelling: bool = False
        self._active_cancel_state: _JobCancelState | None = None
        self._cancelling_job_id: str | None = None
        self._release_pending: bool = False
        self._release_task: asyncio.Task[bool | None] | None = None
        self._interrupt_counted_for_job: str | None = None
        self._last_result: ActorRunResult | None = None
        self._last_error: str | None = None
        self._interrupt_count: int = 0
        self._completed_count: int = 0
        self._closed: bool = False
        self._background_tasks: set[asyncio.Task[Any]] = set()

    def _prepare_steps(
        self,
        steps: list[ActorStep],
        region: tuple[int, int, int, int] | None,
    ) -> list[ActorStep]:
        prepared: list[ActorStep] = []
        for step in steps:
            if region is not None and getattr(step, "region", None) is None and dataclasses.is_dataclass(step):
                prepared.append(dataclasses.replace(step, region=region))
            else:
                prepared.append(step)
        return prepared

    def _clear_active_if(self, task: asyncio.Task[Any]) -> None:
        if self._active_task is task:
            self._active_task = None
            self._active_job_id = None
            self._active_started_mono_ms = None
            self._active_step_kinds = []
            self._active_abort_sent = False
            self._active_cancelling = False
            self._active_cancel_state = None

    def _consume_done_task(self, task: asyncio.Task[Any]) -> None:
        if not task.done() or task.cancelled():
            return
        with contextlib.suppress(BaseException):
            task.exception()

    def _reap_done_task_locked(self) -> None:
        task = self._active_task
        if task is not None and task.done():
            self._consume_done_task(task)
            self._clear_active_if(task)

    def _track_background_task(self, task: asyncio.Task[Any]) -> None:
        self._background_tasks.add(task)

        def _done(t: asyncio.Task[Any]) -> None:
            self._background_tasks.discard(t)
            self._consume_done_task(t)

        task.add_done_callback(_done)

    def _record_interrupt_once(self, job_id: str | None) -> None:
        if job_id is None:
            return
        if self._interrupt_counted_for_job != job_id:
            self._interrupt_counted_for_job = job_id
            self._interrupt_count += 1

    async def _safe_release_all(self) -> bool | None:
        """Invoke client.release_all() safety barrier when available.

        Returns True on success (or when native client already terminated its helper),
        False on failure/timeout/unsuccessful return value, or None when the client
        exposes no release_all() method.
        """
        client = getattr(self.actor, "client", None)
        if client is None:
            return None
        release_fn = getattr(client, "release_all", None)
        if not callable(release_fn):
            return None
        if hasattr(client, "proc"):
            proc = getattr(client, "proc", None)
            if proc is None or getattr(proc, "returncode", None) is not None:
                # NativeWaylandClient already aborted/exited seatbox_wl; Wayland compositor dropped virtual inputs.
                return True
        try:
            res = release_fn()
            if inspect.isawaitable(res):
                res = await asyncio.wait_for(res, timeout=self._release_timeout_s)
        except _RELEASE_ERRORS as exc:
            _log.warning("LiveMotorController release_all() safety barrier failed: %s", exc)
            return False
        if res is False or (isinstance(res, dict) and res.get("ok") is False):
            _log.warning("LiveMotorController release_all() reported failure: %r", res)
            return False
        return True

    async def _run_release_barrier_locked(self) -> bool | None:
        """Run `_safe_release_all()` inside a shielded tracked task so outer cancel never aborts RELEASE_ALL."""
        rel_task = self._release_task
        if rel_task is None:
            rel_task = asyncio.create_task(self._safe_release_all(), name="seatbox-release-all")
            self._release_task = rel_task
            self._track_background_task(rel_task)
        rel_status = await asyncio.shield(rel_task)
        if self._release_task is rel_task:
            self._release_task = None
        return rel_status

    async def _finish_pending_release_locked(self, *, count_interrupt: bool = True) -> bool | None:
        """Complete an unfinished release_all() barrier when `_active_task` is already done/None."""
        job_id = self._cancelling_job_id
        try:
            rel_status = await self._run_release_barrier_locked()
        except asyncio.CancelledError:
            self._schedule_orphan_cleanup(None, job_id)
            raise
        if rel_status is not False:
            self._release_pending = False
            if job_id is not None and self._cancelling_job_id == job_id:
                self._cancelling_job_id = None
                if count_interrupt:
                    self._record_interrupt_once(job_id)
        return rel_status

    async def _ensure_client_ready_locked(self) -> None:
        """Restart a terminated NativeWaylandClient helper when controller is still open."""
        if self._closed:
            return
        await _ensure_client_ready(getattr(self.actor, "client", None))

    def _cancel_task_once(
        self,
        task: asyncio.Task[Any],
        cancel_state: _JobCancelState | None,
    ) -> None:
        """Send at most one hard `task.cancel()` so a task's `finally:` release can never be aborted."""
        if task.done():
            return
        if cancel_state is not None:
            if cancel_state.hard_cancelled:
                return
            cancel_state.hard_cancelled = True
        elif self._active_task is task and self._active_cancelling:
            return
        if self._active_task is task:
            self._active_cancelling = True
        task.cancel()

    def _schedule_orphan_cleanup(
        self,
        task: asyncio.Task[Any] | None,
        job_id: str | None,
        cancel_state: _JobCancelState | None = None,
    ) -> None:
        """Ensure a cancelled motor task finishes unwinding and releases inputs even if caller was cancelled."""

        async def _cleanup() -> None:
            if task is not None and not task.done():
                t_start = monotonic_ms()
                already_hard = (cancel_state.hard_cancelled if cancel_state is not None else self._active_cancelling)
                if not already_hard and self._cooperative_grace_s > 0.0:
                    done, _ = await asyncio.wait({task}, timeout=self._cooperative_grace_s)
                else:
                    done = set()
                if task not in done and not task.done():
                    self._cancel_task_once(task, cancel_state)
                    elapsed_s = max(0.0, (monotonic_ms() - t_start) / 1000.0)
                    rem = max(0.005, self._release_timeout_s - elapsed_s)
                    done, _ = await asyncio.wait({task}, timeout=rem)
                    if task in done:
                        self._consume_done_task(task)
                    else:
                        self._track_background_task(task)
                else:
                    self._consume_done_task(task)
            elif task is not None:
                self._consume_done_task(task)

            async with self._transition_lock:
                # Skip if a later submit()/interrupt()/close() already completed the release barrier.
                if not self._release_pending:
                    return
                if job_id is not None and self._cancelling_job_id != job_id:
                    return
                if self._active_task not in (None, task):
                    return
                task_unwound = task is None or task.done()
                rel_status = await self._run_release_barrier_locked()
                if task_unwound:
                    if task is not None:
                        self._clear_active_if(task)
                    if rel_status is not False:
                        self._release_pending = False
                        if self._cancelling_job_id == job_id:
                            self._cancelling_job_id = None
                self._record_interrupt_once(job_id)

        cleanup_task = asyncio.create_task(_cleanup(), name=f"seatbox-orphan-cleanup-{job_id or 'pending'}")
        self._track_background_task(cleanup_task)

    async def _invoke_on_complete(self, job_id: str, result: ActorRunResult | None) -> None:
        cb = self._on_complete
        if cb is None:
            return
        try:
            maybe_coro = cb(job_id, result)
            if inspect.isawaitable(maybe_coro):
                await maybe_coro
        except Exception as exc:
            _log.warning("LiveMotorController on_complete callback failed for %s: %s", job_id, exc)

    async def _run_job(
        self,
        job_id: str,
        steps: list[ActorStep],
        cancel_state: _JobCancelState,
    ) -> ActorRunResult | None:
        result: ActorRunResult | None = None
        error_msg: str | None = None
        cancelled = False
        try:
            if cancel_state.cancelled:
                cancelled = True
                return None
            result = await self.actor.run_chunk(steps)
            return result
        except asyncio.CancelledError:
            cancelled = True
            raise
        except Exception as exc:
            if cancel_state.cancelled or self._cancelling_job_id == job_id:
                cancelled = True
                return None
            error_msg = f"{type(exc).__name__}: {exc}"
            _log.warning("LiveMotorController job %s raised %s", job_id, error_msg)
            return None
        finally:
            was_cancelled = cancelled or cancel_state.cancelled or (self._cancelling_job_id == job_id)
            is_current = self._active_job_id == job_id
            if is_current:
                self._active_task = None
                self._active_job_id = None
                self._active_started_mono_ms = None
                self._active_step_kinds = []
                self._active_abort_sent = False
                self._active_cancelling = False
                self._active_cancel_state = None
                if not was_cancelled:
                    if error_msg is not None:
                        self._last_error = error_msg
                    else:
                        self._last_result = result
                        self._last_error = None
                        self._completed_count += 1
            if not was_cancelled and is_current and self._on_complete is not None:
                cb_task = asyncio.create_task(
                    self._invoke_on_complete(job_id, result),
                    name=f"seatbox-on-complete-{job_id}",
                )
                self._track_background_task(cb_task)

    def _spawn_job_locked(self, steps: list[ActorStep]) -> str:
        self._job_seq += 1
        job_id = f"motor-{self._job_seq}"
        cancel_state = _JobCancelState()
        self._active_job_id = job_id
        self._active_started_mono_ms = monotonic_ms()
        self._active_step_kinds = [str(getattr(s, "kind", "")) for s in steps]
        self._active_abort_sent = False
        self._active_cancelling = False
        self._active_cancel_state = cancel_state
        task = asyncio.create_task(
            self._run_job(job_id, steps, cancel_state),
            name=f"seatbox-{job_id}",
        )
        self._active_task = task
        self._track_background_task(task)
        return job_id

    async def _cancel_and_release_locked(self, *, reason: str) -> InterruptReceipt:
        t0 = monotonic_ms()
        task = self._active_task
        job_id = self._active_job_id
        cancel_state = self._active_cancel_state
        if task is None or task.done():
            self._reap_done_task_locked()
            rel_status: bool | None = True
            if self._release_pending or self._cancelling_job_id is not None:
                rel_status = await self._finish_pending_release_locked(count_interrupt=True)
            return InterruptReceipt(
                interrupted=False,
                job_id=None,
                reason=reason,
                latency_ms=round(monotonic_ms() - t0, 3),
                released=(rel_status is not False),
            )

        self._cancelling_job_id = job_id
        self._release_pending = True
        if cancel_state is not None:
            cancel_state.cancelled = True

        abort_called = self._active_abort_sent
        if not self._active_abort_sent:
            self._active_abort_sent = True
            abort_fn = getattr(self.actor, "abort", None)
            if callable(abort_fn):
                try:
                    abort_fn()
                    abort_called = True
                except Exception as exc:
                    _log.debug("actor.abort() failed in LiveMotorController._cancel_and_release_locked: %s", exc)
                    abort_called = False

        t_wait_start = monotonic_ms()
        task_unwound = task.done()
        already_hard = cancel_state.hard_cancelled if cancel_state is not None else self._active_cancelling
        if not task_unwound and not already_hard and abort_called and self._cooperative_grace_s > 0.0:
            try:
                done, _pending = await asyncio.wait({task}, timeout=self._cooperative_grace_s)
            except asyncio.CancelledError:
                self._schedule_orphan_cleanup(task, job_id, cancel_state)
                raise
            task_unwound = task in done

        if not task_unwound:
            self._cancel_task_once(task, cancel_state)
            elapsed_s = max(0.0, (monotonic_ms() - t_wait_start) / 1000.0)
            rem_timeout = max(0.005, self._release_timeout_s - elapsed_s)
            try:
                # Use asyncio.wait (not wait_for) so timeout/caller-cancel NEVER sends a second
                # cancel() that could abort the motor task's finally: input release mid-flight.
                done, _pending = await asyncio.wait({task}, timeout=rem_timeout)
            except asyncio.CancelledError:
                self._schedule_orphan_cleanup(task, job_id, cancel_state)
                raise
            task_unwound = task in done

        if task_unwound:
            self._consume_done_task(task)
        else:
            # Keep strong reference and preserve self._active_task so no concurrent motor job can spawn.
            self._track_background_task(task)

        try:
            rel_status = await self._run_release_barrier_locked()
        except asyncio.CancelledError:
            self._schedule_orphan_cleanup(task, job_id, cancel_state)
            raise

        released = task_unwound and (rel_status is not False)
        if task_unwound:
            self._clear_active_if(task)
            if rel_status is not False:
                self._release_pending = False
                if self._cancelling_job_id == job_id:
                    self._cancelling_job_id = None
        self._record_interrupt_once(job_id)

        return InterruptReceipt(
            interrupted=True,
            job_id=job_id,
            reason=reason,
            latency_ms=round(monotonic_ms() - t0, 3),
            released=released,
        )

    async def submit(
        self,
        steps: list[ActorStep],
        *,
        replace: bool = True,
        region: tuple[int, int, int, int] | None = None,
        reason: str = "replace",
    ) -> str:
        """Submit a motor chunk for concurrent background execution and return its job_id.

        - `replace=True` (default): cancels any active job, awaits its input-release barrier,
          spawns the new job in a background task, and returns immediately without waiting
          for the new job to finish.
        - `replace=False`: waits for any active job to finish (outside `_transition_lock` so
          urgent `interrupt()` / `replace=True` barge-ins / `close()` are never starved), then
          spawns the new job and returns its job_id.
        """
        prepared = self._prepare_steps(steps, region)
        while True:
            if self._closed:
                raise RuntimeError("LiveMotorController is closed")
            async with self._transition_lock:
                if self._closed:
                    raise RuntimeError("LiveMotorController is closed")
                if replace:
                    if self._active_task is not None and not self._active_task.done():
                        receipt = await self._cancel_and_release_locked(reason=reason)
                        if not receipt.released or (self._active_task is not None and not self._active_task.done()):
                            raise RuntimeError(
                                f"Previous motor job {receipt.job_id} failed to unwind/release cleanly"
                            )
                    else:
                        self._reap_done_task_locked()
                        if self._release_pending or self._cancelling_job_id is not None:
                            rel_status = await self._finish_pending_release_locked(count_interrupt=True)
                            if rel_status is False:
                                raise RuntimeError("Pending motor input release barrier failed")
                    await self._ensure_client_ready_locked()
                    if self._closed:
                        raise RuntimeError("LiveMotorController is closed")
                    return self._spawn_job_locked(prepared)

                active = self._active_task
                if active is None or active.done():
                    self._reap_done_task_locked()
                    if self._release_pending or self._cancelling_job_id is not None:
                        rel_status = await self._finish_pending_release_locked(count_interrupt=True)
                        if rel_status is False:
                            raise RuntimeError("Pending motor input release barrier failed")
                    await self._ensure_client_ready_locked()
                    if self._closed:
                        raise RuntimeError("LiveMotorController is closed")
                    return self._spawn_job_locked(prepared)

            # Yield lock while waiting so replace=True / interrupt() / close() are never starved.
            closed_waiter = asyncio.create_task(self._closed_event.wait(), name="seatbox-closed-waiter")
            try:
                await asyncio.wait({active, closed_waiter}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                if not closed_waiter.done():
                    closed_waiter.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await closed_waiter
                else:
                    self._consume_done_task(closed_waiter)
            if self._closed:
                raise RuntimeError("LiveMotorController is closed")

    async def interrupt(self, reason: str = "interrupt") -> InterruptReceipt:
        """Cancel any active motor job, await its release barrier, and return an InterruptReceipt."""
        async with self._transition_lock:
            receipt = await self._cancel_and_release_locked(reason=reason)
            if not self._closed:
                try:
                    await self._ensure_client_ready_locked()
                except _CLIENT_START_ERRORS as exc:
                    _log.warning("LiveMotorController client recovery after interrupt failed: %s", exc)
            return receipt

    async def wait_current(self, timeout: float | None = None) -> ActorRunResult | None:
        """Await completion of the currently active motor task (if any)."""
        task = self._active_task
        if task is None:
            return None
        done, _pending = await asyncio.wait({task}, timeout=timeout)
        if not done:
            raise TimeoutError(f"LiveMotorController.wait_current timed out after {timeout}s")
        if task.cancelled():
            return None
        exc = task.exception()
        if exc is not None:
            return None
        return task.result()

    async def close(self, reason: str = "close") -> InterruptReceipt:
        """Interrupt any active job, mark controller closed, and reject future submit() calls."""
        self._closed = True
        self._closed_event.set()
        async with self._transition_lock:
            return await self._cancel_and_release_locked(reason=reason)

    def active_state(self) -> dict[str, Any]:
        """Return a snapshot of current controller execution state and counters."""
        running = self._active_task is not None and not self._active_task.done()
        return {
            "running": running,
            "job_id": self._active_job_id if running else None,
            "started_mono_ms": self._active_started_mono_ms if running else None,
            "step_kinds": list(self._active_step_kinds) if running else [],
            "last_result": self._last_result,
            "last_error": self._last_error,
            "interrupt_count": self._interrupt_count,
            "completed_count": self._completed_count,
            "closed": self._closed,
        }
