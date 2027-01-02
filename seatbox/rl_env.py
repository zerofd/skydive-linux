"""Run desktop tasks in isolated Sway seats and verify the resulting application state."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .adapters.browser_cdp import BrowserCdpAdapter, _CDP_ERRORS
from .native_client import NativeWaylandClient
from .policy import SecurityPolicy
from .router import ActionContext, ActionRouter
from .seat import SeatConfig, SeatHandle, SeatManager
from .seat_apps import SeatAppLauncher
from .timing import FrameSubmissionFence, monotonic_ms

_log = logging.getLogger(__name__)

FAILURE_TAXONOMY: tuple[str, ...] = (
    "oracle_mismatch",
    "locator_miss",
    "timeout",
    "policy_blocked",
    "crash",
    "unverified",
)


@dataclass
class RLObservation:
    task_id: str
    step_index: int
    instruction: str
    seat_id: str
    workspace_dir: str
    width: int
    height: int
    frame_hash: str = ""
    cdp_url: str = ""
    app_url: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class RLStepResult:
    observation: RLObservation
    reward: float
    done: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class RLVerifyResult:
    task_id: str
    passed: bool
    reward: float
    oracle_detail: str
    failure_category: str = ""
    checked_artifacts: dict[str, Any] = field(default_factory=dict)


@dataclass
class RLTaskSpec:
    task_id: str
    category: str
    title: str
    instruction: str
    setup_fn: Callable[[dict[str, Any]], dict[str, Any]]
    verify_fn: Callable[[dict[str, Any]], RLVerifyResult]
    max_steps: int = 12
    needs_browser: bool = False
    needs_gtk: bool = False
    needs_office: bool = False
    reference_actions: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class SeatboxRLEnv:
    """Verifiable Linux computer-use RL environment with real Sway isolation & out-of-band oracles."""

    def __init__(
        self,
        tasks: dict[str, RLTaskSpec] | None = None,
        *,
        seat_width: int = 1280,
        seat_height: int = 720,
        capture_on_step: bool = False,
    ) -> None:
        if tasks is None:
            from .rl_tasks import build_default_task_catalog
            tasks = build_default_task_catalog()
        self.tasks: dict[str, RLTaskSpec] = dict(tasks)
        self.seat_width = int(seat_width)
        self.seat_height = int(seat_height)
        self.capture_on_step = bool(capture_on_step)

        self._seat_mgr = SeatManager()
        self._seat: SeatHandle | None = None
        self._wl_client: NativeWaylandClient | None = None
        self._fence = FrameSubmissionFence()
        self._cdp: BrowserCdpAdapter | None = None
        self._cdp_url: str = ""
        self._chrome_proc_started: bool = False
        self._chrome_profile: Path | None = None

        self._current_task: RLTaskSpec | None = None
        self._episode_ctx: dict[str, Any] = {}
        self._workspace: Path | None = None
        self._step_index: int = 0
        self._done: bool = False
        self._last_error_category: str = ""
        self._step_overheads_ms: list[float] = []
        self._episode_procs: list[subprocess.Popen[Any]] = []
        self._episode_cleanups: list[Callable[[], None]] = []

    @property
    def step_overheads_ms(self) -> list[float]:
        return list(self._step_overheads_ms)

    async def _ensure_seat(self, *, enable_atspi: bool = True) -> SeatHandle:
        if self._seat is not None and self._seat.is_healthy():
            return self._seat
        sid = f"rlenv-{os.getpid()}-{int(time.time() * 1000) % 100000}"
        res = self._seat_mgr.create(
            SeatConfig(seat_id=sid, width=self.seat_width, height=self.seat_height, enable_atspi=enable_atspi)
        )
        if not res.get("ok"):
            raise RuntimeError(f"Failed to create headless Sway seat: {res}")
        seat = self._seat_mgr.attach(sid)
        assert seat is not None
        self._seat = seat
        self._wl_client = NativeWaylandClient(env=seat.env)
        await self._wl_client.start()
        return seat

    async def _ensure_browser(self, seat: SeatHandle, url: str) -> str:
        if self._cdp_url and self._cdp is not None:
            return self._cdp_url
        self._chrome_profile = Path(tempfile.mkdtemp(prefix="seatbox-rl-chrome-"))
        launched = SeatAppLauncher().launch_chromium(seat, profile_dir=self._chrome_profile, url=url)
        if not launched.get("ok"):
            raise RuntimeError(f"Failed to launch Chromium in RL seat: {launched}")
        self._cdp_url = str(launched["cdp_url"])
        self._chrome_proc_started = True
        return self._cdp_url

    def _cleanup_episode(self) -> None:
        for p in self._episode_procs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
        self._episode_procs.clear()
        for fn in self._episode_cleanups:
            try:
                fn()
            except Exception as exc:
                _log.warning("Episode cleanup failed (%s)", type(exc).__name__)
        self._episode_cleanups.clear()
        if self._workspace is not None and self._workspace.exists():
            shutil.rmtree(self._workspace, ignore_errors=True)
        self._workspace = None

    async def reset(self, task_id: str) -> RLObservation:
        if task_id not in self.tasks:
            raise KeyError(f"Unknown RL task_id: {task_id!r}")
        self._cleanup_episode()

        task = self.tasks[task_id]
        self._current_task = task
        self._step_index = 0
        self._done = False
        self._last_error_category = ""

        seat = await self._ensure_seat(enable_atspi=True)
        ws = Path(tempfile.mkdtemp(prefix=f"seatbox-rl-{task_id.lower()}-"))
        self._workspace = ws

        ep_ctx: dict[str, Any] = {
            "task_id": task_id,
            "workspace": ws,
            "seat": seat,
            "seat_env": dict(seat.env),
            "procs": self._episode_procs,
            "cleanups": self._episode_cleanups,
        }
        setup_out = task.setup_fn(ep_ctx) or {}
        ep_ctx.update(setup_out)

        if task.needs_browser:
            app_url = str(ep_ctx.get("app_url") or "about:blank")
            cdp_url = await self._ensure_browser(seat, app_url)
            pol = SecurityPolicy(
                allowed_domains=("127.0.0.1", "localhost"),
                allowed_upload_dirs=(ws,),
            )
            if self._cdp is None:
                self._cdp = BrowserCdpAdapter(
                    policy=pol,
                    allowed_upload_roots=(ws,),
                )
            else:
                self._cdp.policy = pol
                self._cdp.allowed_upload_roots = (ws,)
            router = ActionRouter([self._cdp])
            await asyncio.wait_for(
                router.execute({"type": "navigate", "url": app_url}, ActionContext(seat_id=seat.seat_id, cdp_url=cdp_url)),
                timeout=12.0,
            )
            ep_ctx["cdp_url"] = cdp_url
            ep_ctx["browser_router"] = router

        self._episode_ctx = ep_ctx

        fhash = ""
        if self.capture_on_step and self._wl_client is not None:
            fm = await self._wl_client.capture(self._fence.next_frame_id(), self._fence.generation, scale=0.5, quality=65, overlay_cursor=False)
            fhash = fm.frame_hash

        return RLObservation(
            task_id=task.task_id,
            step_index=0,
            instruction=task.instruction,
            seat_id=seat.seat_id,
            workspace_dir=str(ws),
            width=self.seat_width,
            height=self.seat_height,
            frame_hash=fhash,
            cdp_url=self._cdp_url if task.needs_browser else "",
            app_url=str(ep_ctx.get("app_url") or ""),
            extra=dict(ep_ctx.get("obs_extra") or {}),
        )

    def _classify_error(self, res: dict[str, Any]) -> str:
        st = str(res.get("status") or "").lower()
        err = str(res.get("error") or "").lower()
        if st == "blocked" or "policy_denied" in err:
            return "policy_blocked"
        if st in ("absent", "ambiguous"):
            return "locator_miss"
        if "timeout" in err or st == "timeout":
            return "timeout"
        if st == "unverified":
            return "unverified"
        return "crash"

    async def _dispatch_action(self, action: dict[str, Any]) -> tuple[dict[str, Any], float]:
        """Execute one real action against the active Linux environment; returns (result, action_ms)."""
        atype = str(action.get("type") or "").strip().lower()
        ws = self._workspace
        assert ws is not None and self._seat is not None

        t_act0 = monotonic_ms()
        if atype == "finish":
            return {"ok": True, "status": "finished", "route": "env"}, monotonic_ms() - t_act0

        if atype == "noop":
            return {"ok": True, "status": "ok", "route": "env"}, monotonic_ms() - t_act0

        if atype == "wl_ping":
            assert self._wl_client is not None
            info = await self._wl_client.ping()
            return {"ok": bool(info.get("ok")), "status": "verified", "route": "wayland_native", "info": info}, monotonic_ms() - t_act0

        if atype in ("click", "move"):
            assert self._wl_client is not None
            x, y = int(action.get("x", 0)), int(action.get("y", 0))
            await self._wl_client.move_abs(x, y)
            if atype == "click":
                await self._wl_client.button("left", True)
                await self._wl_client.button("left", False)
            return {"ok": True, "status": "executed_unverified", "route": "wayland_pixel"}, monotonic_ms() - t_act0

        if atype == "shell":
            cmd = str(action.get("command") or "")
            if not cmd:
                return {"ok": False, "status": "failed", "error": "empty_shell_command"}, monotonic_ms() - t_act0
            proc = await asyncio.to_thread(
                subprocess.run,
                ["/bin/sh", "-c", cmd],
                cwd=str(ws),
                env=dict(self._seat.env),
                capture_output=True,
                text=True,
                timeout=float(action.get("timeout_s", 15.0)),
            )
            return {
                "ok": proc.returncode == 0,
                "status": "verified" if proc.returncode == 0 else "failed",
                "route": "terminal_shell",
                "returncode": proc.returncode,
                "stdout": proc.stdout[:1000],
                "stderr": proc.stderr[:500],
            }, monotonic_ms() - t_act0

        if atype == "sqlite_exec":
            db_rel = str(action.get("db") or "")
            sql = str(action.get("sql") or "")
            db_path = (ws / db_rel).resolve()
            if not db_path.is_relative_to(ws.resolve()):
                return {"ok": False, "status": "blocked", "error": "policy_denied:path_escape"}, monotonic_ms() - t_act0
            con = sqlite3.connect(str(db_path))
            try:
                con.executescript(sql)
                con.commit()
            finally:
                con.close()
            return {"ok": True, "status": "verified", "route": "sqlite"}, monotonic_ms() - t_act0

        if atype == "office_convert":
            src_rel = str(action.get("input") or "")
            fmt = str(action.get("to") or "ods").strip().lower()
            src_path = (ws / src_rel).resolve()
            if not src_path.is_relative_to(ws.resolve()):
                return {"ok": False, "status": "blocked", "error": "policy_denied:path_escape"}, monotonic_ms() - t_act0
            if not src_path.is_file():
                return {"ok": False, "status": "absent", "error": f"missing_office_input:{src_rel}"}, monotonic_ms() - t_act0
            lo_prof = ws / ".lo_profile"
            lo_bin = shutil.which("soffice") or shutil.which("libreoffice")
            if not lo_bin:
                return {"ok": False, "status": "unsupported", "error": "libreoffice_not_installed"}, monotonic_ms() - t_act0
            proc = await asyncio.to_thread(
                subprocess.run,
                [
                    lo_bin,
                    f"-env:UserInstallation=file://{lo_prof}",
                    "--headless",
                    "--norestore",
                    "--convert-to",
                    fmt,
                    "--outdir",
                    str(ws),
                    str(src_path),
                ],
                cwd=str(ws),
                env=dict(self._seat.env),
                capture_output=True,
                text=True,
                timeout=30.0,
            )
            out_file = ws / f"{src_path.stem}.{fmt}"
            ok = proc.returncode == 0 and out_file.exists()
            return {
                "ok": ok,
                "status": "verified" if ok else "failed",
                "route": "libreoffice",
                "output_file": str(out_file) if out_file.exists() else "",
                "stderr": proc.stderr[:300],
            }, monotonic_ms() - t_act0

        if atype == "gtk_batch":
            # Executes real AT-SPI2 semantic actions against the live GTK4 app inside the Sway seat's D-Bus session
            actions_list = action.get("actions") or []
            if not isinstance(actions_list, list):
                return {"ok": False, "status": "failed", "error": "gtk_batch requires actions list"}, monotonic_ms() - t_act0
            ready_label = str(action.get("ready_label") or "")
            drv = ws / f"_gtk_step_{self._step_index}.py"
            drv.write_text(
                f"""import asyncio, json, time
from seatbox.adapters.atspi_adapter import AtspiSemanticAdapter
from seatbox.ax_tree import AXTreeDiffer
from seatbox.router import ActionContext, ActionRouter

async def run():
    ax = AXTreeDiffer()
    ready = {ready_label!r}
    if ready:
        dl = time.monotonic() + 8.0
        while time.monotonic() < dl:
            if ready in ax.snapshot_atspi(disable_diff=True).get("text", ""):
                break
            time.sleep(0.05)
    router = ActionRouter([AtspiSemanticAdapter(ax)])
    ctx = ActionContext(seat_id="rl-gtk")
    results = []
    for cmd in {actions_list!r}:
        r = await router.execute(cmd, ctx)
        results.append(r)
        if not r.get("ok"):
            print(json.dumps({{"ok": False, "status": r.get("status", "failed"), "error": r.get("error", ""), "results": results}}))
            return
    print(json.dumps({{"ok": True, "status": "verified", "route": "atspi", "results": results}}))

asyncio.run(run())
""",
                encoding="utf-8",
            )
            proc = await asyncio.to_thread(
                subprocess.run,
                [os.environ.get("PYTHON", "python3"), str(drv)],
                env={**self._seat.env, "PYTHONPATH": str(Path(__file__).resolve().parent.parent)},
                capture_output=True,
                text=True,
                timeout=30.0,
            )
            drv.unlink(missing_ok=True)
            if proc.returncode != 0 or not proc.stdout.strip():
                return {"ok": False, "status": "crash", "error": proc.stderr[-400:]}, monotonic_ms() - t_act0
            return json.loads(proc.stdout.strip().splitlines()[-1]), monotonic_ms() - t_act0

        # Browser CDP semantic action routed through ActionRouter
        if self._cdp is not None and atype in ("navigate", "set_value", "activate", "select_option", "ensure_checked", "set_input_files", "wait_until", "read_dom"):
            if atype == "read_dom":
                sel = str(action.get("selector") or "")
                save_to = str(action.get("save_to") or "")
                page, err = await self._cdp._pick_page(self._cdp_url)
                if page is None:
                    return {"ok": False, "status": "absent", "error": err}, monotonic_ms() - t_act0
                if action.get("shadow_host"):
                    txt = (await page.evaluate(
                        f"document.querySelector({action['shadow_host']!r}).shadowRoot.querySelector({sel!r}).textContent"
                    ) or "").strip()
                else:
                    txt = (await page.locator(sel).inner_text()).strip()
                if save_to:
                    target_p = (ws / save_to).resolve()
                    if not target_p.is_relative_to(ws.resolve()):
                        return {"ok": False, "status": "blocked", "error": "policy_denied:path_escape"}, monotonic_ms() - t_act0
                    target_p.write_text(txt + "\n", encoding="utf-8")
                return {"ok": True, "status": "verified", "route": "browser_cdp", "text": txt}, monotonic_ms() - t_act0

            browser_cmd = dict(action)
            if atype == "set_input_files":
                browser_cmd["files"] = [str((ws / f).resolve()) if not Path(f).is_absolute() else f for f in browser_cmd.get("files", [])]
            if atype == "navigate" and str(browser_cmd.get("url", "")).startswith("/"):
                browser_cmd["url"] = str(self._episode_ctx.get("base_url") or "") + str(browser_cmd["url"])
            router: ActionRouter = self._episode_ctx["browser_router"]
            res = await router.execute(browser_cmd, ActionContext(seat_id=self._seat.seat_id, cdp_url=self._cdp_url))
            if action.get("wait_ms"):
                await asyncio.sleep(float(action["wait_ms"]) / 1000.0)
            return res, monotonic_ms() - t_act0

        return {"ok": False, "status": "unsupported", "error": f"unsupported_action:{atype}"}, monotonic_ms() - t_act0

    async def step(self, action: dict[str, Any]) -> RLStepResult:
        if self._current_task is None or self._seat is None or self._workspace is None:
            raise RuntimeError("Call reset(task_id) before step(action)")
        if self._done:
            raise RuntimeError("Episode already done; call reset(task_id)")

        t_total0 = monotonic_ms()
        self._step_index += 1

        res, action_ms = await self._dispatch_action(action)
        if not res.get("ok"):
            self._last_error_category = self._classify_error(res)

        fhash = ""
        if self.capture_on_step and self._wl_client is not None:
            fm = await self._wl_client.capture(self._fence.next_frame_id(), self._fence.generation, scale=0.5, quality=65, overlay_cursor=False)
            fhash = fm.frame_hash

        atype = str(action.get("type") or "").strip().lower()
        truncated = self._step_index >= self._current_task.max_steps and atype != "finish"
        done = atype == "finish" or truncated
        self._done = done

        total_ms = monotonic_ms() - t_total0
        env_overhead_ms = max(0.0, total_ms - action_ms)
        self._step_overheads_ms.append(env_overhead_ms)

        obs = RLObservation(
            task_id=self._current_task.task_id,
            step_index=self._step_index,
            instruction=self._current_task.instruction,
            seat_id=self._seat.seat_id,
            workspace_dir=str(self._workspace),
            width=self.seat_width,
            height=self.seat_height,
            frame_hash=fhash,
            cdp_url=self._cdp_url if self._current_task.needs_browser else "",
            app_url=str(self._episode_ctx.get("app_url") or ""),
            extra={"last_action_route": res.get("route", "")},
        )
        return RLStepResult(
            observation=obs,
            reward=0.0,  # sparse out-of-band reward delivered strictly by verify()
            done=done,
            truncated=truncated,
            info={
                "ok": bool(res.get("ok")),
                "status": str(res.get("status") or ""),
                "route": str(res.get("route") or ""),
                "error": str(res.get("error") or ""),
                "env_step_ms": round(env_overhead_ms, 3),
                "action_ms": round(action_ms, 2),
                "total_step_ms": round(total_ms, 2),
            },
        )

    async def verify(self) -> RLVerifyResult:
        """Runs the task's deterministic out-of-band verifier (never trusts agent self-claims)."""
        if self._current_task is None:
            raise RuntimeError("Call reset(task_id) before verify()")
        vr = self._current_task.verify_fn(self._episode_ctx)
        if not vr.passed and not vr.failure_category:
            vr.failure_category = self._last_error_category or "oracle_mismatch"
        return vr

    def alive_spawned_pids(self) -> set[int]:
        """Return seat/child PIDs spawned by this environment that are still alive."""
        return self._seat_mgr.alive_spawned_pids()

    async def close(self) -> None:
        self._cleanup_episode()
        if self._cdp is not None:
            try:
                await asyncio.wait_for(self._cdp.close(), timeout=5.0)
            except _CDP_ERRORS as exc:
                _log.warning("Browser connection cleanup failed (%s)", type(exc).__name__)
            self._cdp = None
        self._cdp_url = ""
        try:
            if self._wl_client is not None:
                await self._wl_client.close()
        finally:
            self._wl_client = None
            self._seat_mgr.stop_all()
            self._seat = None
            if self._chrome_profile is not None and self._chrome_profile.exists():
                shutil.rmtree(self._chrome_profile, ignore_errors=True)
            self._chrome_profile = None
