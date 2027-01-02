"""Persistent warm JSON-RPC 2.0 ACP client for `agy acp` and `opencode acp`."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Literal

from . import __version__ as _SEATBOX_VERSION
from ._warm_providers_common import (
    _COMPACTION_SYSTEM_PROMPT,
    _SEATBOX_AGY_AGENT_MD,
    BaseWarmClient,
    DeltaCallback,
    TurnDelta,
    WarmTurnRequest,
    WarmTurnResult,
    _emit_delta,
    resolve_provider_binary,
)
from .timing import monotonic_ms


class WarmAcpClient(BaseWarmClient):
    """Persistent warm JSON-RPC 2.0 ACP client for `agy acp` and `opencode acp`."""

    def __init__(
        self,
        provider: Literal["agy", "opencode"],
        *,
        executable: str | None = None,
        isolated: bool = True,
        env: dict[str, str] | None = None,
    ) -> None:
        self.provider = provider
        self.executable = executable or resolve_provider_binary(provider) or ""
        self.isolated = isolated
        self.env = dict(env) if env is not None else dict(os.environ)

        self._tempdir: tempfile.TemporaryDirectory[str] | None = None
        self._cwd: Path | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._write_lock = asyncio.Lock()
        self._next_id = 1
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._session_queues: dict[str, asyncio.Queue[TurnDelta | None]] = {}
        self._active_session_id: str | None = None
        self._standby: dict[str, str] | None = None
        self._supports_sys_prompt_append = False
        self._inflight_prompt_id: int = 0

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    def _prepare_workspace(self) -> tuple[Path, list[str]]:
        if self.isolated and self.provider == "agy":
            self._tempdir = tempfile.TemporaryDirectory(prefix="seatbox-agy-")
            root = Path(self._tempdir.name)
            agents_dir = root / ".agents" / "agents"
            agents_dir.mkdir(parents=True, exist_ok=True)
            (agents_dir / "seatbox.md").write_text(_SEATBOX_AGY_AGENT_MD, encoding="utf-8")
            self._cwd = root
            return root, ["acp", "--agent", "seatbox"]
        self._tempdir = tempfile.TemporaryDirectory(prefix=f"seatbox-{self.provider}-")
        root = Path(self._tempdir.name)
        self._cwd = root
        return root, ["acp"]

    async def connect(self, timeout_s: float = 15.0) -> None:
        if self.is_alive():
            return
        if not self.executable:
            raise FileNotFoundError(f"CLI '{self.provider}' not found in PATH")
        cwd, args = self._prepare_workspace()
        self._proc = await asyncio.create_subprocess_exec(
            self.executable,
            *args,
            cwd=str(cwd),
            env=self.env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        self._reader_task = asyncio.create_task(self._reader_loop())
        init = await self._request(
            "initialize",
            {
                "protocolVersion": 1,
                "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}},
                "clientInfo": {"name": "seatbox", "title": "Seatbox", "version": _SEATBOX_VERSION},
            },
            timeout_s=timeout_s,
        )
        meta = (
            init.get("agentCapabilities", {})
            .get("_meta", {})
            .get("antigravity", {})
            .get("systemPrompt", {})
        )
        self._supports_sys_prompt_append = bool(isinstance(meta, dict) and meta.get("append"))
        if self.provider == "agy":
            with contextlib.suppress(Exception):
                await self._request("authenticate", {"methodId": "oauth-personal"}, timeout_s=timeout_s)

    async def _send_json(self, obj: dict[str, Any]) -> None:
        if not self.is_alive() or self._proc is None or self._proc.stdin is None:
            raise RuntimeError(f"ACP process '{self.provider}' is not running")
        raw = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
        async with self._write_lock:
            self._proc.stdin.write(raw)
            await self._proc.stdin.drain()

    async def _request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout_s: float = 20.0,
        track_prompt: bool = False,
    ) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[req_id] = fut
        if track_prompt:
            self._inflight_prompt_id = req_id
        try:
            await self._send_json({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
            return await asyncio.wait_for(fut, timeout=timeout_s)
        except TimeoutError:
            self._pending.pop(req_id, None)
            if track_prompt and self._active_session_id:
                with contextlib.suppress(Exception):
                    await self._send_json({
                        "jsonrpc": "2.0",
                        "method": "session/cancel",
                        "params": {"sessionId": self._active_session_id},
                    })
                self._inflight_prompt_id = 0
            raise TimeoutError(f"ACP {self.provider} '{method}' timed out after {timeout_s}s") from None
        except Exception:
            self._pending.pop(req_id, None)
            if track_prompt and self._inflight_prompt_id == req_id:
                self._inflight_prompt_id = 0
            raise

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

                # 1. Server -> client permission request: deny cleanly so CLI never touches disk/shell
                if "id" in msg and "method" in msg:
                    req_id = msg["id"]
                    method = str(msg.get("method") or "")
                    if method == "session/request_permission":
                        options = (msg.get("params") or {}).get("options") or []
                        reject_id = None
                        for opt in options:
                            if isinstance(opt, dict) and opt.get("kind") == "reject_once" and opt.get("optionId"):
                                reject_id = str(opt["optionId"])
                                break
                        outcome = (
                            {"outcome": "selected", "optionId": reject_id}
                            if reject_id
                            else {"outcome": "cancelled"}
                        )
                        with contextlib.suppress(Exception):
                            await self._send_json({"jsonrpc": "2.0", "id": req_id, "result": {"outcome": outcome}})
                    continue

                # 2. JSON-RPC response
                if "id" in msg and isinstance(msg["id"], int):
                    rid = msg["id"]
                    if rid == self._inflight_prompt_id:
                        self._inflight_prompt_id = 0
                    fut = self._pending.pop(rid, None)
                    if fut is not None and not fut.done():
                        if "error" in msg and msg["error"] is not None:
                            err = msg["error"]
                            emsg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                            fut.set_exception(RuntimeError(f"ACP {self.provider} error: {emsg}"))
                        else:
                            res = msg.get("result")
                            fut.set_result(res if isinstance(res, dict) else {})
                    continue

                # 3. Multiplexed `session/update` notification
                if msg.get("method") == "session/update":
                    params = msg.get("params") or {}
                    upd_raw = params.get("update")
                    upd: dict[str, Any] = upd_raw if isinstance(upd_raw, dict) else params
                    sid = str(params.get("sessionId") or upd.get("sessionId") or self._active_session_id or "")
                    kind = str(upd.get("sessionUpdate") or upd.get("type") or "")
                    content = upd.get("content") or {}
                    chunk = str(content.get("text") or "") if isinstance(content, dict) else ""
                    if sid and chunk and sid in self._session_queues:
                        if kind == "agent_thought_chunk":
                            self._session_queues[sid].put_nowait(TurnDelta(kind="thought", text=chunk))
                        elif kind == "agent_message_chunk":
                            self._session_queues[sid].put_nowait(TurnDelta(kind="text", text=chunk))
        finally:
            self._inflight_prompt_id = 0
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(RuntimeError(f"ACP {self.provider} exited"))
            self._pending.clear()
            for q in self._session_queues.values():
                q.put_nowait(None)

    async def _create_session(self, *, model: str, effort: str, system_prompt: str) -> str:
        params: dict[str, Any] = {
            "cwd": str(self._cwd or tempfile.gettempdir()),
            "mcpServers": [],
        }
        if self.provider == "agy" and self._supports_sys_prompt_append and system_prompt:
            params["_meta"] = {"antigravity": {"systemPrompt": {"append": system_prompt}}}
        sess = await self._request("session/new", params, timeout_s=20.0)
        sid = str(sess.get("sessionId") or "")
        if not sid:
            raise RuntimeError(f"ACP {self.provider} session/new returned no sessionId")
        if model and model != "default":
            with contextlib.suppress(Exception):
                await self._request("session/set_model", {"sessionId": sid, "modelId": model}, timeout_s=8.0)
        if effort:
            with contextlib.suppress(Exception):
                await self._request(
                    "session/set_config_option",
                    {"sessionId": sid, "configId": "reasoningEffort", "value": effort},
                    timeout_s=8.0,
                )
        return sid

    async def prewarm_standby(self, *, model: str = "", effort: str = "low", system_prompt: str = "") -> bool:
        if not self.is_alive():
            await self.connect()
        if (
            self._standby
            and self._standby["model"] == model
            and self._standby["effort"] == effort
            and self._standby["system_prompt"] == system_prompt
        ):
            return True
        sid = await self._create_session(model=model, effort=effort, system_prompt=system_prompt)
        self._standby = {
            "session_id": sid,
            "model": model,
            "effort": effort,
            "system_prompt": system_prompt,
        }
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
        sid = await self._create_session(model=model, effort=effort, system_prompt=system_prompt)
        q: asyncio.Queue[TurnDelta | None] = asyncio.Queue()
        self._session_queues[sid] = q
        full_prompt = (
            f"{system_prompt}\n\n{prompt}"
            if (system_prompt and not self._supports_sys_prompt_append)
            else prompt
        )
        chunks: list[str] = []

        async def _drain() -> None:
            while True:
                item = await q.get()
                if item is None:
                    break
                if item.kind == "text":
                    chunks.append(item.text)

        drain_task = asyncio.create_task(_drain())
        try:
            res = await self._request(
                "session/prompt",
                {"sessionId": sid, "prompt": [{"type": "text", "text": full_prompt}]},
                timeout_s=timeout_s,
                track_prompt=False,
            )
            q.put_nowait(None)
            await drain_task
            out = "".join(chunks).strip()
            if not out and isinstance(res.get("text"), str):
                out = res["text"].strip()
            return out
        finally:
            self._session_queues.pop(sid, None)
            if not drain_task.done():
                drain_task.cancel()

    async def send_turn(
        self,
        req: WarmTurnRequest,
        *,
        on_delta: DeltaCallback | None = None,
    ) -> WarmTurnResult:
        t0 = monotonic_ms()
        if not self.is_alive():
            await self.connect()

        warm_hit = False
        if req.new_session or not self._active_session_id:
            if (
                self._standby
                and self._standby["model"] == req.model
                and self._standby["effort"] == req.effort
                and self._standby["system_prompt"] == req.system_prompt
            ):
                sid = self._standby["session_id"]
                self._standby = None
                warm_hit = True
            else:
                sid = await self._create_session(
                    model=req.model, effort=req.effort, system_prompt=req.system_prompt
                )
            self._active_session_id = sid
            need_inline_sys = bool(req.system_prompt and not self._supports_sys_prompt_append)
        else:
            sid = self._active_session_id
            warm_hit = True
            need_inline_sys = False

        prompt_blocks: list[dict[str, Any]] = []
        body = f"{req.system_prompt}\n\n{req.prompt}" if need_inline_sys else req.prompt
        prompt_blocks.append({"type": "text", "text": body})
        for img_path in req.image_paths:
            if img_path and Path(img_path).is_file():
                try:
                    raw = Path(img_path).read_bytes()
                    prompt_blocks.append({
                        "type": "image",
                        "mimeType": "image/jpeg",
                        "data": base64.b64encode(raw).decode("ascii"),
                    })
                except OSError:
                    pass

        q: asyncio.Queue[TurnDelta | None] = asyncio.Queue()
        self._session_queues[sid] = q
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
            res = await self._request(
                "session/prompt",
                {"sessionId": sid, "prompt": prompt_blocks},
                timeout_s=req.timeout_s,
                track_prompt=True,
            )
            q.put_nowait(None)
            await consumer
            out = "".join(text_parts).strip()
            if not out and isinstance(res.get("text"), str):
                out = res["text"].strip()
            thinking_ms = (thought_end_ms - thought_start_ms) if thought_start_ms > 0.0 else 0.0
            return WarmTurnResult(
                provider=self.provider,
                text=out,
                thought_text="".join(thought_parts),
                latency_ms=round(monotonic_ms() - t0, 2),
                first_token_ms=round(first_tok_ms, 2),
                thinking_ms=round(thinking_ms, 2),
                warm_session_hit=warm_hit,
                session_id=sid,
            )
        finally:
            self._session_queues.pop(sid, None)
            if not consumer.done():
                consumer.cancel()

    async def cancel_active_turn(self) -> None:
        sid = self._active_session_id
        self._active_session_id = None
        self._inflight_prompt_id = 0
        if sid:
            q = self._session_queues.pop(sid, None)
            if q is not None:
                q.put_nowait(None)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    self._send_json({"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": sid}}),
                    timeout=0.25,
                )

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
