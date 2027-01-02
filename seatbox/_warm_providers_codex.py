"""Persistent warm JSON-RPC 2.0 client for `codex app-server --listen stdio://`."""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from . import __version__ as _SEATBOX_VERSION
from ._warm_providers_common import (
    _COMPACTION_SYSTEM_PROMPT,
    BaseWarmClient,
    DeltaCallback,
    TurnDelta,
    WarmTurnRequest,
    WarmTurnResult,
    _emit_delta,
    _env_context_window_override,
    resolve_provider_binary,
)
from .timing import monotonic_ms


def _build_codex_isolated_config(config_resp: dict[str, Any], skills_resp: dict[str, Any]) -> dict[str, Any]:
    """Build explicit override map disabling every user MCP server and skill for a Codex thread."""
    cfg_root_raw = config_resp.get("config")
    cfg_root: dict[str, Any] = cfg_root_raw if isinstance(cfg_root_raw, dict) else {}
    raw_servers_val = cfg_root.get("mcp_servers")
    raw_servers: dict[str, Any] = raw_servers_val if isinstance(raw_servers_val, dict) else {}
    disabled_mcp = {str(k): {"enabled": False} for k in raw_servers}

    skill_rules: list[dict[str, Any]] = []
    data_raw = skills_resp.get("data")
    data: list[Any] = data_raw if isinstance(data_raw, list) else []
    for grp in data:
        if not isinstance(grp, dict):
            continue
        for sk in grp.get("skills") or []:
            if isinstance(sk, dict) and sk.get("path"):
                skill_rules.append({"path": str(sk["path"]), "enabled": False})

    return {
        "notify": [],
        "mcp_servers": disabled_mcp,
        "skills.config": skill_rules,
        "skills.include_instructions": False,
        "skills.bundled.enabled": False,
        "cloud.skills.enabled": False,
        "features.apps": False,
        "features.plugins": False,
        "features.hooks": False,
    }


def _build_codex_server_rejection(req_id: Any, method: str) -> dict[str, Any]:
    """Immediately decline any server-initiated tool/approval request from Codex app-server."""
    low = method.lower()
    if "approval" in low or "permission" in low:
        return {"jsonrpc": "2.0", "id": req_id, "result": {"decision": "decline"}}
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"seatbox_declined:{method}"},
    }


class WarmCodexClient(BaseWarmClient):
    """Persistent warm JSON-RPC 2.0 client for `codex app-server --listen stdio://`."""

    def __init__(
        self,
        *,
        executable: str | None = None,
        isolated: bool = True,
        prefer_ultrafast: bool | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.provider = "codex"
        self.executable = executable or resolve_provider_binary("codex") or ""
        self.isolated = isolated
        self.prefer_ultrafast = (
            prefer_ultrafast
            if prefer_ultrafast is not None
            else os.environ.get("SEATBOX_CODEX_ULTRAFAST", "").strip() == "1"
        )
        self.env = dict(env) if env is not None else dict(os.environ)

        self._tempdir: tempfile.TemporaryDirectory[str] | None = None
        self._cwd: Path | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._write_lock = asyncio.Lock()
        self._next_id = 1
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._active_thread_id: str | None = None
        self._active_model: str = ""
        self._standby: dict[str, str] | None = None

        # Active turn event routing (turn-ID fenced so interrupted turn chunks never bleed)
        self._turns: dict[str, dict[str, Any]] = {}  # thread_id -> turn state

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def connect(self, timeout_s: float = 12.0) -> None:
        if self.is_alive():
            return
        if not self.executable:
            raise FileNotFoundError("CLI 'codex' not found in PATH")
        self._tempdir = tempfile.TemporaryDirectory(prefix="seatbox-codex-")
        self._cwd = Path(self._tempdir.name)
        args = (
            [
                "app-server", "--listen", "stdio://",
                "-c", "notify=[]",
                "--disable", "plugins",
                "--disable", "apps",
                "--disable", "hooks",
                "-c", "skills.bundled.enabled=false",
                "-c", "cloud.skills.enabled=false",
                "-c", "skills.include_instructions=false",
            ]
            if self.isolated
            else ["app-server", "--listen", "stdio://"]
        )
        try:
            await self._spawn_and_init(args, timeout_s=timeout_s)
        except Exception:
            if not self.isolated:
                raise
            # Graceful fallback for older codex CLIs without isolation flags
            await self.close()
            self._tempdir = tempfile.TemporaryDirectory(prefix="seatbox-codex-")
            self._cwd = Path(self._tempdir.name)
            self.isolated = False
            await self._spawn_and_init(["app-server", "--listen", "stdio://"], timeout_s=timeout_s)

    async def _spawn_and_init(self, args: list[str], *, timeout_s: float) -> None:
        assert self._cwd is not None
        self._proc = await asyncio.create_subprocess_exec(
            self.executable,
            *args,
            cwd=str(self._cwd),
            env=self.env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        self._reader_task = asyncio.create_task(self._reader_loop())
        await self._request(
            "initialize",
            {"clientInfo": {"name": "seatbox", "version": _SEATBOX_VERSION}},
            timeout_s=timeout_s,
        )

    async def _send_json(self, obj: dict[str, Any]) -> None:
        if not self.is_alive() or self._proc is None or self._proc.stdin is None:
            raise RuntimeError("Codex app-server is not running")
        raw = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
        async with self._write_lock:
            self._proc.stdin.write(raw)
            await self._proc.stdin.drain()

    async def _request(self, method: str, params: dict[str, Any], *, timeout_s: float = 20.0) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[req_id] = fut
        try:
            await self._send_json({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
            return await asyncio.wait_for(fut, timeout=timeout_s)
        except TimeoutError:
            self._pending.pop(req_id, None)
            raise TimeoutError(f"Codex app-server '{method}' timed out after {timeout_s}s") from None
        except Exception:
            self._pending.pop(req_id, None)
            raise

    @staticmethod
    def _matches_turn(expected: str | None, received: str | None) -> bool:
        if not expected:
            return True
        return bool(received and expected == received)

    async def _reader_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                line = await self._proc.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").strip()
                if not text.startswith("{"):
                    continue
                try:
                    msg = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue

                if "id" in msg and "method" in msg:
                    reply = _build_codex_server_rejection(msg["id"], str(msg.get("method") or ""))
                    with contextlib.suppress(Exception):
                        await self._send_json(reply)
                    continue

                if "id" in msg and isinstance(msg["id"], int):
                    fut = self._pending.pop(msg["id"], None)
                    if fut is not None and not fut.done():
                        if "error" in msg and msg["error"] is not None:
                            err = msg["error"]
                            emsg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                            fut.set_exception(RuntimeError(f"Codex error: {emsg}"))
                        else:
                            res = msg.get("result")
                            fut.set_result(res if isinstance(res, dict) else {})
                    continue

                method = str(msg.get("method") or "")
                params_raw = msg.get("params")
                params: dict[str, Any] = params_raw if isinstance(params_raw, dict) else {}
                tid = str(params.get("threadId") or "")
                tstate = self._turns.get(tid)
                if tstate is None:
                    continue

                if method == "turn/started":
                    turn_id = str((params.get("turn") or {}).get("id") or "")
                    if turn_id and not tstate["turn_id"]:
                        tstate["turn_id"] = turn_id
                elif method == "item/agentMessage/delta":
                    if not self._matches_turn(tstate["turn_id"], params.get("turnId")):
                        continue
                    delta = str(params.get("delta") or "")
                    if delta:
                        tstate["queue"].put_nowait(TurnDelta(kind="text", text=delta))
                elif method in ("item/reasoning/summaryTextDelta", "item/reasoning/textDelta"):
                    if not self._matches_turn(tstate["turn_id"], params.get("turnId")):
                        continue
                    delta = str(params.get("delta") or "")
                    if delta:
                        tstate["queue"].put_nowait(TurnDelta(kind="thought", text=delta))
                elif method == "item/completed":
                    if not self._matches_turn(tstate["turn_id"], params.get("turnId")):
                        continue
                    item = params.get("item") or {}
                    if isinstance(item, dict) and item.get("type") == "agentMessage" and item.get("text"):
                        tstate["fallback_text"] = str(item["text"])
                elif method == "thread/tokenUsage/updated":
                    usage = params.get("tokenUsage") or params.get("usage") or {}
                    if isinstance(usage, dict):
                        total = usage.get("total") or usage
                        if isinstance(total, dict):
                            used = int(total.get("totalTokens") or total.get("inputTokens") or 0)
                            if used > 0:
                                tstate["context_used_tokens"] = used
                        win = int(usage.get("modelContextWindow") or params.get("modelContextWindow") or 0)
                        if win > 0:
                            tstate["context_window_tokens"] = win
                elif method == "turn/completed":
                    turn = params.get("turn") or {}
                    if not self._matches_turn(tstate["turn_id"], turn.get("id")):
                        continue
                    self._turns.pop(tid, None)
                    tstate["queue"].put_nowait(None)
                    done_fut = tstate["done"]
                    if not done_fut.done():
                        err = turn.get("error")
                        err_msg = (
                            err.get("message", str(err)) if isinstance(err, dict) else (str(err) if err else "")
                        )
                        t_usage = turn.get("usage") or {}
                        used_toks = int(tstate.get("context_used_tokens") or 0)
                        win_toks = int(tstate.get("context_window_tokens") or 0)
                        if isinstance(t_usage, dict) and used_toks == 0:
                            used_toks = int(t_usage.get("totalTokens") or t_usage.get("inputTokens") or 0)
                        if isinstance(t_usage, dict) and win_toks == 0:
                            win_toks = int(t_usage.get("modelContextWindow") or 0)
                        done_fut.set_result({
                            "status": str(turn.get("status") or "completed"),
                            "error": err_msg,
                            "fallback_text": tstate["fallback_text"],
                            "context_used_tokens": used_toks,
                            "context_window_tokens": win_toks,
                        })
        finally:
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(RuntimeError("Codex app-server exited"))
            self._pending.clear()
            for tstate in list(self._turns.values()):
                tstate["queue"].put_nowait(None)
                if not tstate["done"].done():
                    tstate["done"].set_result({
                        "status": "failed",
                        "error": "Codex app-server exited before turn completed",
                        "fallback_text": tstate["fallback_text"],
                    })
            self._turns.clear()

    async def _create_thread(self, *, model: str, system_prompt: str) -> str:
        params: dict[str, Any] = {
            "cwd": str(self._cwd or tempfile.gettempdir()),
            "ephemeral": True,
            "approvalPolicy": "never",
            "sandbox": "read-only",
            "personality": "none",
            "baseInstructions": system_prompt or "Follow the user's instructions and return ONLY JSON.",
            "config": {"notify": [], "mcp_servers": {}},
        }
        if model and model != "default":
            params["model"] = model
        if self.isolated:
            with contextlib.suppress(Exception):
                cfg, skills = await asyncio.gather(
                    self._request("config/read", {"cwd": str(self._cwd)}, timeout_s=8.0),
                    self._request("skills/list", {"cwds": [str(self._cwd)], "forceReload": True}, timeout_s=8.0),
                )
                params["config"] = _build_codex_isolated_config(cfg, skills)
        resp = await self._request("thread/start", params, timeout_s=20.0)
        tid = str((resp.get("thread") or {}).get("id") or "")
        if not tid:
            raise RuntimeError("Codex thread/start returned no thread.id")
        return tid

    async def prewarm_standby(self, *, model: str = "", effort: str = "low", system_prompt: str = "") -> bool:
        if not self.is_alive():
            await self.connect()
        if (
            self._standby
            and self._standby["model"] == model
            and self._standby["system_prompt"] == system_prompt
        ):
            return True
        tid = await self._create_thread(model=model, system_prompt=system_prompt)
        self._standby = {"thread_id": tid, "model": model, "system_prompt": system_prompt}
        return True

    async def run_sidecar_prompt(
        self,
        prompt: str,
        *,
        system_prompt: str = _COMPACTION_SYSTEM_PROMPT,
        model: str = "",
        effort: str = "low",
        timeout_s: float = 20.0,
    ) -> str:
        if not self.is_alive():
            await self.connect()
        tid = await self._create_thread(model=model, system_prompt=system_prompt)
        res = await self._run_turn_on_thread(
            tid,
            WarmTurnRequest(prompt=prompt, system_prompt=system_prompt, model=model, effort=effort, timeout_s=timeout_s),
            warm_hit=False,
            on_delta=None,
        )
        return res.text

    async def _run_turn_on_thread(
        self,
        tid: str,
        req: WarmTurnRequest,
        *,
        warm_hit: bool,
        on_delta: DeltaCallback | None,
    ) -> WarmTurnResult:
        t0 = monotonic_ms()
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[TurnDelta | None] = asyncio.Queue()
        done_fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._turns[tid] = {"turn_id": None, "queue": q, "done": done_fut, "fallback_text": ""}

        inputs: list[dict[str, Any]] = [{"type": "text", "text": req.prompt}]
        for p in req.image_paths:
            if p and Path(p).is_file():
                inputs.append({"type": "localImage", "path": str(p)})

        params: dict[str, Any] = {
            "threadId": tid,
            "input": inputs,
            "effort": req.effort or "low",
        }
        if req.model and req.model != "default":
            params["model"] = req.model
        if req.codex_fast:
            params["serviceTier"] = "ultrafast" if self.prefer_ultrafast else "priority"

        text_parts: list[str] = []
        thought_parts: list[str] = []
        first_tok_ms = 0.0
        thought_start_ms = 0.0
        thought_end_ms = 0.0

        async def _consume() -> None:
            nonlocal first_tok_ms, thought_start_ms, thought_end_ms
            while True:
                item = await q.get()
                if item is None:
                    break
                now = monotonic_ms()
                if first_tok_ms == 0.0:
                    first_tok_ms = now - t0
                if item.kind == "thought":
                    if thought_start_ms == 0.0:
                        thought_start_ms = now
                    thought_end_ms = now
                    thought_parts.append(item.text)
                else:
                    text_parts.append(item.text)
                await _emit_delta(on_delta, item)

        consumer = asyncio.create_task(_consume())
        try:
            start_resp = await self._request("turn/start", params, timeout_s=min(20.0, req.timeout_s))
            turn_id = str((start_resp.get("turn") or {}).get("id") or "")
            if turn_id and tid in self._turns and not self._turns[tid]["turn_id"]:
                self._turns[tid]["turn_id"] = turn_id
            done = await asyncio.wait_for(done_fut, timeout=req.timeout_s)
            await consumer
            if done.get("error"):
                raise RuntimeError(f"Codex turn failed: {done['error']}")
            out = "".join(text_parts).strip() or str(done.get("fallback_text") or "").strip()
            thinking_ms = (thought_end_ms - thought_start_ms) if thought_start_ms > 0.0 else 0.0
            return WarmTurnResult(
                provider="codex",
                text=out,
                thought_text="".join(thought_parts),
                latency_ms=round(monotonic_ms() - t0, 2),
                first_token_ms=round(first_tok_ms, 2),
                thinking_ms=round(thinking_ms, 2),
                warm_session_hit=warm_hit,
                session_id=tid,
                context_used_tokens=int(done.get("context_used_tokens") or 0),
                context_window_tokens=int(done.get("context_window_tokens") or 0) or _env_context_window_override(),
            )
        finally:
            self._turns.pop(tid, None)
            if not consumer.done():
                q.put_nowait(None)
                consumer.cancel()

    async def send_turn(
        self,
        req: WarmTurnRequest,
        *,
        on_delta: DeltaCallback | None = None,
    ) -> WarmTurnResult:
        if not self.is_alive():
            await self.connect()
        warm_hit = False
        model_changed = bool(self._active_model and req.model and self._active_model != req.model)
        if req.new_session or model_changed or not self._active_thread_id:
            if (
                self._standby
                and self._standby["model"] == req.model
                and self._standby["system_prompt"] == req.system_prompt
            ):
                tid = self._standby["thread_id"]
                self._standby = None
                warm_hit = True
            else:
                tid = await self._create_thread(model=req.model, system_prompt=req.system_prompt)
            self._active_thread_id = tid
            self._active_model = req.model
        else:
            tid = self._active_thread_id
            warm_hit = True
        return await self._run_turn_on_thread(tid, req, warm_hit=warm_hit, on_delta=on_delta)

    async def cancel_active_turn(self) -> None:
        tid = self._active_thread_id
        self._active_thread_id = None
        if not tid:
            return
        tstate = self._turns.pop(tid, None)
        if tstate is not None:
            tstate["queue"].put_nowait(None)
            if not tstate["done"].done():
                tstate["done"].set_result({"status": "cancelled", "error": "", "fallback_text": ""})
            if tstate.get("turn_id"):
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(
                        self._send_json({
                            "jsonrpc": "2.0",
                            "id": self._next_id,
                            "method": "turn/interrupt",
                            "params": {"threadId": tid, "turnId": tstate["turn_id"]},
                        }),
                        timeout=0.25,
                    )
                    self._next_id += 1

    async def close(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, OSError):
                self._proc.terminate()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._proc.wait(), timeout=1.5)
            if self._proc.returncode is None:
                with contextlib.suppress(ProcessLookupError, OSError):
                    self._proc.kill()
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
        self._proc = None
        if self._tempdir is not None:
            with contextlib.suppress(OSError):
                self._tempdir.cleanup()
            self._tempdir = None
