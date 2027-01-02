"""Persistent warm BYOS CLI provider pool with isolation, streaming deltas, and zero-stall pre-compaction.

Supports:
- `codex` (`codex app-server --listen stdio://`) with MCP/skill/hook isolation, Fast/Ultrafast tier,
  turn-ID event fencing, and instant `turn/interrupt`
- `agy` (`agy acp --agent seatbox`) with workspace agent isolation (`inheritCustomizations: false`,
  `inheritMcp: false`), session-ID multiplexed streaming, and standby session pre-warming
- `opencode` (`opencode acp`) with clean temp cwd and session-ID multiplexed streaming
- `claude` (`claude -p --input-format stream-json --output-format stream-json --strict-mcp-config`)

All warm clients share `WarmProviderPool`, which triggers non-blocking standby pre-warming and
sidecar compaction at turn 7 of 10 so turn-10 context rollover completes in ~0 ms with $0 spent on
short 1–6 turn tasks.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._warm_providers_acp import WarmAcpClient as WarmAcpClient
from ._warm_providers_codex import (
    WarmCodexClient as WarmCodexClient,
    _build_codex_isolated_config as _build_codex_isolated_config,
    _build_codex_server_rejection as _build_codex_server_rejection,
)
from ._warm_providers_common import (
    WARM_PROVIDER_ORDER,
    _COMPACTION_SYSTEM_PROMPT,
    _SEATBOX_AGY_AGENT_MD as _SEATBOX_AGY_AGENT_MD,
    BaseWarmClient,
    DeltaCallback,
    TurnDelta,
    WarmTurnRequest,
    WarmTurnResult,
    _emit_delta,
    _env_context_rollover_ratio,
    _env_context_window_override,
    probe_warm_providers as probe_warm_providers,
    resolve_provider_binary,
)
from .retry_utils import (
    clamp_rate_limit_cooldown,
    compute_rate_limit_wait,
    extract_rate_limit_retry_after as _extract_rate_limit_retry_after,
    get_shared_model_cooldowns,
    jittered_backoff as _jittered_backoff,
    parse_retry_after as _parse_retry_after,
)
from .timing import monotonic_ms

_log = logging.getLogger(__name__)

# Re-exported retry helpers kept for backwards compatibility.
__all__ = [
    "WARM_PROVIDER_ORDER",
    "BaseWarmClient",
    "DeltaCallback",
    "TurnDelta",
    "WarmAcpClient",
    "WarmClaudeClient",
    "WarmCodexClient",
    "WarmProviderPool",
    "WarmTurnRequest",
    "WarmTurnResult",
    "_COMPACTION_SYSTEM_PROMPT",
    "_SEATBOX_AGY_AGENT_MD",
    "_build_codex_isolated_config",
    "_build_codex_server_rejection",
    "_emit_delta",
    "_env_context_rollover_ratio",
    "_env_context_window_override",
    "_extract_rate_limit_retry_after",
    "_jittered_backoff",
    "_parse_retry_after",
    "get_warm_provider_pool",
    "probe_warm_providers",
    "resolve_provider_binary",
]


class WarmClaudeClient(BaseWarmClient):
    """Persistent warm NDJSON client for `claude -p --input-format stream-json --output-format stream-json`."""

    def __init__(
        self,
        *,
        executable: str | None = None,
        isolated: bool = True,
        env: dict[str, str] | None = None,
    ) -> None:
        self.provider = "claude"
        self.executable = executable or resolve_provider_binary("claude") or ""
        self.isolated = isolated
        self.env = dict(env) if env is not None else dict(os.environ)
        self._proc: asyncio.subprocess.Process | None = None
        self._write_lock = asyncio.Lock()
        self._turn_lock = asyncio.Lock()
        self._session_id: str = ""
        self._tempdir: tempfile.TemporaryDirectory[str] | None = None

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def connect(self, *, system_prompt: str = "", model: str = "") -> None:
        if self.is_alive():
            return
        if not self.executable:
            raise FileNotFoundError("CLI 'claude' not found in PATH")
        self._tempdir = tempfile.TemporaryDirectory(prefix="seatbox-claude-")
        cmd = [
            self.executable,
            "-p",
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--verbose",
        ]
        if self.isolated:
            empty_mcp = Path(self._tempdir.name) / "empty-mcp.json"
            empty_mcp.write_text('{"mcpServers":{}}', encoding="utf-8")
            cmd.extend(["--strict-mcp-config", "--mcp-config", str(empty_mcp)])
        if system_prompt:
            cmd.extend(["--system-prompt", system_prompt])
        if model and model != "default":
            cmd.extend(["--model", model])
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=self._tempdir.name,
            env=self.env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )

    async def send_turn(
        self,
        req: WarmTurnRequest,
        *,
        on_delta: DeltaCallback | None = None,
    ) -> WarmTurnResult:
        t0 = monotonic_ms()
        if req.new_session and self.is_alive():
            await self.close()
        warm_hit = self.is_alive()
        if not warm_hit:
            await self.connect(system_prompt=req.system_prompt, model=req.model)
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None

        content: list[dict[str, Any]] = []
        for p in req.image_paths:
            if p and Path(p).is_file():
                try:
                    content.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": base64.b64encode(Path(p).read_bytes()).decode("ascii"),
                        },
                    })
                except OSError:
                    pass
        content.append({"type": "text", "text": req.prompt})

        msg_payload = {"type": "user", "message": {"role": "user", "content": content}}
        text_parts: list[str] = []
        thought_parts: list[str] = []
        first_tok_ms = 0.0

        async with self._turn_lock:
            raw = (json.dumps(msg_payload, separators=(",", ":")) + "\n").encode("utf-8")
            async with self._write_lock:
                self._proc.stdin.write(raw)
                await self._proc.stdin.drain()

            deadline = time.monotonic() + req.timeout_s
            ctx_used = 0
            ctx_win = _env_context_window_override()
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"Claude stream-json timed out after {req.timeout_s}s")
                line = await asyncio.wait_for(self._proc.stdout.readline(), timeout=rem)
                if not line:
                    raise RuntimeError("Claude stream-json exited before result")
                txt = line.decode("utf-8", errors="replace").strip()
                if not txt.startswith("{"):
                    continue
                try:
                    ev = json.loads(txt)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue
                if ev.get("session_id"):
                    self._session_id = str(ev["session_id"])
                etype = str(ev.get("type") or "")
                if etype == "assistant":
                    blocks = (ev.get("message") or {}).get("content") or []
                    for blk in blocks:
                        if not isinstance(blk, dict):
                            continue
                        btype = blk.get("type")
                        if btype == "thinking" and blk.get("thinking"):
                            piece = str(blk["thinking"])
                            if first_tok_ms == 0.0:
                                first_tok_ms = monotonic_ms() - t0
                            thought_parts.append(piece)
                            await _emit_delta(on_delta, TurnDelta(kind="thought", text=piece))
                        elif btype == "text" and blk.get("text"):
                            piece = str(blk["text"])
                            if first_tok_ms == 0.0:
                                first_tok_ms = monotonic_ms() - t0
                            text_parts.append(piece)
                            await _emit_delta(on_delta, TurnDelta(kind="text", text=piece))
                elif etype == "result":
                    if ev.get("is_error"):
                        raise RuntimeError(f"Claude error: {ev.get('result')}")
                    if not text_parts and isinstance(ev.get("result"), str):
                        text_parts.append(ev["result"])
                    usage = ev.get("usage")
                    if isinstance(usage, dict):
                        ctx_used = int(
                            usage.get("input_tokens", 0)
                            + usage.get("cache_read_input_tokens", 0)
                            + usage.get("cache_creation_input_tokens", 0)
                            + usage.get("output_tokens", 0)
                        )
                    model_usage = ev.get("modelUsage")
                    if isinstance(model_usage, dict) and ctx_win == 0:
                        for info in model_usage.values():
                            if isinstance(info, dict) and int(info.get("contextWindow") or 0) > 0:
                                ctx_win = int(info["contextWindow"])
                                break
                    break

        return WarmTurnResult(
            provider="claude",
            text="".join(text_parts).strip(),
            thought_text="".join(thought_parts),
            latency_ms=round(monotonic_ms() - t0, 2),
            first_token_ms=round(first_tok_ms, 2),
            warm_session_hit=warm_hit,
            session_id=self._session_id,
            context_used_tokens=ctx_used,
            context_window_tokens=ctx_win,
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
        self._proc = None
        if self._tempdir is not None:
            with contextlib.suppress(OSError):
                self._tempdir.cleanup()
            self._tempdir = None


@dataclass
class _SessionCompactionState:
    turn_count: int = 0
    history_summaries: list[tuple[int, str]] = field(default_factory=list)
    watermark: int = 0
    compacted_summary: str = ""
    last_context_used: int = 0
    last_context_window: int = 0
    last_context_ratio: float = 0.0
    sidecar_task: asyncio.Task[None] | None = None
    prewarm_task: asyncio.Task[None] | None = None


class WarmProviderPool:
    """Manages persistent warm BYOS CLI clients with token- and turn-based zero-stall rollover."""

    def __init__(
        self,
        *,
        isolated: bool = True,
        rollover_every: int = 10,
        precompact_at: int = 7,
        context_rollover_ratio: float | None = None,
        client_factory: Callable[[str, bool], BaseWarmClient] | None = None,
        session_store: Any | None = None,
        profile_store: Any | None = None,
        profile_name: str = "",
        max_429_retries: int = 2,
    ) -> None:
        self.isolated = isolated
        self.rollover_every = max(3, int(rollover_every))
        self.precompact_at = max(2, min(self.rollover_every - 1, int(precompact_at)))
        self.context_rollover_ratio = (
            max(0.1, min(0.98, float(context_rollover_ratio)))
            if context_rollover_ratio is not None
            else _env_context_rollover_ratio(0.75)
        )
        self._client_factory = client_factory
        self.session_store = session_store
        self.profile_store = profile_store
        self.profile_name = str(profile_name or "").strip()
        self.max_429_retries = max(0, int(max_429_retries))
        self._model_cooldowns: dict[str, float] = get_shared_model_cooldowns()
        self._clients: dict[str, BaseWarmClient] = {}
        self._compaction: dict[str, _SessionCompactionState] = {}
        self._session_last_provider: dict[str, str] = {}
        self._lock = asyncio.Lock()

    def model_cooldown_remaining(self, model: str) -> float:
        """Return remaining 429 cooldown seconds for a model/provider key."""
        until = self._model_cooldowns.get(str(model or "").strip(), 0.0)
        return max(0.0, until - time.monotonic())

    def is_model_in_cooldown(self, model: str) -> bool:
        return self.model_cooldown_remaining(model) > 0.0

    def _resolve_profile_env(self, provider: str) -> dict[str, str] | None:
        if self.profile_store is None or not self.profile_name:
            return None
        try:
            profiles = self.profile_store.load()
            profile = profiles.get(self.profile_name)
            if profile is None or (profile.provider and profile.provider != provider):
                return None
            env = dict(os.environ)
            env.update(profile.account_env())
            return env
        except Exception as exc:
            _log.debug("ignored fallback error in warm_providers.compaction: %s", exc)
            return None

    def set_profile(self, profile_name: str) -> None:
        self.profile_name = str(profile_name or "").strip()

    def context_status(self, provider: str) -> dict[str, Any]:
        st = self._state(provider)
        return {
            "provider": provider,
            "turn_count": st.turn_count,
            "context_used_tokens": st.last_context_used,
            "context_window_tokens": st.last_context_window,
            "context_ratio": round(st.last_context_ratio, 4),
            "rollover_ratio": self.context_rollover_ratio,
        }

    def _make_client(self, provider: str, executable: str | None = None) -> BaseWarmClient:
        if self._client_factory is not None:
            return self._client_factory(provider, self.isolated)
        env = self._resolve_profile_env(provider)
        if provider == "codex":
            return WarmCodexClient(executable=executable, isolated=self.isolated, env=env)
        if provider in ("agy", "opencode"):
            return WarmAcpClient(provider, executable=executable, isolated=self.isolated, env=env)  # type: ignore[arg-type]
        if provider == "claude":
            return WarmClaudeClient(executable=executable, isolated=self.isolated, env=env)
        raise ValueError(f"Unsupported warm provider: {provider!r}")

    async def get_client(self, provider: str, *, executable: str | None = None) -> BaseWarmClient:
        async with self._lock:
            client = self._clients.get(provider)
            if client is None or not client.is_alive():
                if client is not None:
                    with contextlib.suppress(Exception):
                        await client.close()
                client = self._make_client(provider, executable=executable)
                self._clients[provider] = client
            return client

    def _state(self, provider: str) -> _SessionCompactionState:
        st = self._compaction.get(provider)
        if st is None:
            st = _SessionCompactionState()
            self._compaction[provider] = st
        return st

    def _spawn_precompaction(
        self,
        provider: str,
        client: BaseWarmClient,
        st: _SessionCompactionState,
        req: WarmTurnRequest,
    ) -> None:
        watermark = st.turn_count
        snapshot = list(st.history_summaries)

        async def _prewarm() -> None:
            with contextlib.suppress(Exception):
                await client.prewarm_standby(
                    model=req.model, effort=req.effort, system_prompt=req.system_prompt
                )

        async def _compact() -> None:
            lines = [f"Turn {idx}: {txt}" for idx, txt in snapshot]
            prompt = "Summarize these completed turns:\n" + "\n".join(lines)
            try:
                summary = await client.run_sidecar_prompt(
                    prompt,
                    system_prompt=_COMPACTION_SYSTEM_PROMPT,
                    model=req.model,
                    effort="low",
                    timeout_s=20.0,
                )
                if summary:
                    st.compacted_summary = summary
                    st.watermark = watermark
            except Exception as exc:
                _log.debug("ignored fallback error in warm_providers.prewarm: %s", exc)
                pass

        if st.prewarm_task is None or st.prewarm_task.done():
            st.prewarm_task = asyncio.create_task(_prewarm())
        if snapshot and (st.sidecar_task is None or st.sidecar_task.done()):
            st.sidecar_task = asyncio.create_task(_compact())

    async def send_turn(
        self,
        provider: str,
        req: WarmTurnRequest,
        *,
        executable: str | None = None,
        on_delta: DeltaCallback | None = None,
        turn_summary_hint: str = "",
        session_id: str | None = None,
        goal_hint: str = "",
    ) -> WarmTurnResult:
        client = await self.get_client(provider, executable=executable)
        st = self._state(provider)

        rollover_ms = 0.0
        compacted = False
        eff_req = req
        sid = (session_id or "").strip()

        # Cross-relaunch / cross-provider continuity handoff when SessionStore is attached.
        if sid and self.session_store is not None:
            prev_provider = self._session_last_provider.get(sid)
            if prev_provider is None:
                existing = self.session_store.get_session(sid)
                prev_provider = existing.active_provider if existing is not None else ""
            if prev_provider and prev_provider != provider:
                handoff = self.session_store.build_handoff_context(sid)
                if handoff:
                    eff_req = WarmTurnRequest(
                        prompt=f"{handoff}\n\n{eff_req.prompt}",
                        system_prompt=eff_req.system_prompt,
                        image_paths=list(eff_req.image_paths),
                        model=eff_req.model,
                        effort=eff_req.effort,
                        new_session=True,
                        codex_fast=eff_req.codex_fast,
                        timeout_s=eff_req.timeout_s,
                    )

        if eff_req.new_session:
            st.turn_count = 0
            st.history_summaries.clear()
            st.watermark = 0
            st.compacted_summary = ""
            st.last_context_used = 0
            st.last_context_window = 0
            st.last_context_ratio = 0.0
        elif st.turn_count >= self.rollover_every or st.last_context_ratio >= self.context_rollover_ratio:
            t_roll = monotonic_ms()
            # Zero-stall rollover: never wait on an unfinished sidecar compaction task.
            prefix_parts: list[str] = []
            if st.compacted_summary:
                prefix_parts.append(
                    f"[Pre-compacted memory (turns 1..{st.watermark})]:\n{st.compacted_summary}"
                )
                compacted = True
            delta_turns = [
                f"Turn {idx}: {txt}"
                for idx, txt in st.history_summaries
                if idx > st.watermark
            ]
            if delta_turns:
                prefix_parts.append("[Recent delta turns]:\n" + "\n".join(delta_turns))
            rolled_prompt = (
                "\n\n".join(prefix_parts) + "\n\n" + eff_req.prompt if prefix_parts else eff_req.prompt
            )
            eff_req = WarmTurnRequest(
                prompt=rolled_prompt,
                system_prompt=eff_req.system_prompt,
                image_paths=list(eff_req.image_paths),
                model=eff_req.model,
                effort=eff_req.effort,
                new_session=True,
                codex_fast=eff_req.codex_fast,
                timeout_s=eff_req.timeout_s,
            )
            st.turn_count = 0
            st.history_summaries.clear()
            st.watermark = 0
            st.compacted_summary = ""
            st.last_context_used = 0
            st.last_context_window = 0
            st.last_context_ratio = 0.0
            rollover_ms = round(monotonic_ms() - t_roll, 3)

        cooldown_key = (eff_req.model or provider).strip()
        cd_rem = self.model_cooldown_remaining(cooldown_key)
        if cd_rem > 0.0:
            await asyncio.sleep(min(cd_rem, 5.0))
        result: WarmTurnResult | None = None
        for retry_idx in range(self.max_429_retries + 1):
            try:
                result = await client.send_turn(eff_req, on_delta=on_delta)
                break
            except Exception as exc:
                is_rl, parsed_ra = _extract_rate_limit_retry_after(exc)
                if not is_rl:
                    raise
                self._model_cooldowns[cooldown_key] = time.monotonic() + clamp_rate_limit_cooldown(parsed_ra)
                if retry_idx >= self.max_429_retries:
                    raise
                await asyncio.sleep(compute_rate_limit_wait(parsed_ra, retry_idx, base_s=1.0))
        assert result is not None
        result.rollover_ms = rollover_ms
        result.compacted = compacted

        if result.context_window_tokens <= 0:
            env_win = _env_context_window_override()
            if env_win > 0:
                result.context_window_tokens = env_win
        if result.context_used_tokens > 0:
            st.last_context_used = result.context_used_tokens
        if result.context_window_tokens > 0:
            st.last_context_window = result.context_window_tokens
        st.last_context_ratio = result.context_ratio

        st.turn_count += 1
        summary_entry = (turn_summary_hint or result.text[:180]).replace("\n", " ").strip()
        if summary_entry:
            st.history_summaries.append((st.turn_count, summary_entry[:220]))

        if sid and self.session_store is not None:
            self._session_last_provider[sid] = provider
            with contextlib.suppress(Exception):
                self.session_store.append_turn(
                    sid,
                    role="assistant",
                    provider=provider,
                    model=req.model,
                    goal=goal_hint or req.prompt[:200],
                    text=result.text,
                    receipt_status="ok",
                    verified=False,
                )

        if (
            st.turn_count == self.precompact_at
            or st.last_context_ratio >= max(0.55, self.context_rollover_ratio - 0.15)
        ):
            self._spawn_precompaction(provider, client, st, req)

        return result

    async def cancel_active(self, provider: str | None = None) -> None:
        targets = [self._clients[provider]] if (provider and provider in self._clients) else list(self._clients.values())
        for c in targets:
            with contextlib.suppress(Exception):
                await c.cancel_active_turn()

    async def close_all(self) -> None:
        for st in self._compaction.values():
            for t in (st.sidecar_task, st.prewarm_task):
                if t is not None and not t.done():
                    t.cancel()
        self._compaction.clear()
        for c in list(self._clients.values()):
            with contextlib.suppress(Exception):
                await c.close()
        self._clients.clear()


_DEFAULT_POOL: WarmProviderPool | None = None


def get_warm_provider_pool(*, isolated: bool = True) -> WarmProviderPool:
    global _DEFAULT_POOL
    if _DEFAULT_POOL is None or _DEFAULT_POOL.isolated != isolated:
        _DEFAULT_POOL = WarmProviderPool(isolated=isolated)
    return _DEFAULT_POOL
