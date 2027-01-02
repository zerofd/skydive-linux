"""Shared types, constants, probing, and base client for persistent warm BYOS CLI providers."""
from __future__ import annotations

import asyncio
import os
import shutil
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

WARM_PROVIDER_ORDER: tuple[str, ...] = ("codex", "agy", "opencode", "claude")

_SEATBOX_AGY_AGENT_MD = """---
name: seatbox
description: Seatbox-Linux isolated desktop planner
mainAgent: true
subagent: false
inheritCustomizations: false
inheritMcp: false
---

# Instructions
Follow the desktop planner instructions provided by Seatbox-Linux. Return ONLY the requested JSON object. Do not invoke shell, file, or MCP tools.
"""

_COMPACTION_SYSTEM_PROMPT = (
    "Distill the prior desktop automation turns into <=6 concise factual bullet points. "
    "Preserve exact values, form inputs, remembered rules, and completed steps. Plain text only."
)

DeltaCallback = Callable[["TurnDelta"], Awaitable[None] | None]


@dataclass(frozen=True, slots=True)
class TurnDelta:
    kind: Literal["thought", "text"]
    text: str


@dataclass
class WarmTurnRequest:
    prompt: str
    system_prompt: str = ""
    image_paths: list[str] = field(default_factory=list)
    model: str = ""
    effort: str = "low"
    new_session: bool = False
    codex_fast: bool = False
    timeout_s: float = 60.0


@dataclass
class WarmTurnResult:
    provider: str
    text: str
    thought_text: str = ""
    latency_ms: float = 0.0
    first_token_ms: float = 0.0
    thinking_ms: float = 0.0
    warm_session_hit: bool = False
    rollover_ms: float = 0.0
    compacted: bool = False
    session_id: str = ""
    context_used_tokens: int = 0
    context_window_tokens: int = 0

    @property
    def context_ratio(self) -> float:
        if self.context_window_tokens <= 0 or self.context_used_tokens <= 0:
            return 0.0
        return min(1.0, float(self.context_used_tokens) / float(self.context_window_tokens))


def _env_context_window_override() -> int:
    raw = os.environ.get("SEATBOX_CONTEXT_WINDOW", "").strip()
    if not raw:
        return 0
    try:
        val = int(raw)
        return val if val > 0 else 0
    except ValueError:
        return 0


def _env_context_rollover_ratio(default: float = 0.75) -> float:
    raw = os.environ.get("SEATBOX_CONTEXT_ROLLOVER_RATIO", "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return max(0.1, min(0.98, val))
    except ValueError:
        return default


def resolve_provider_binary(name: str) -> str | None:
    env_key = f"SEATBOX_{name.upper()}_BIN"
    override = os.environ.get(env_key, "").strip()
    if override and Path(override).is_file():
        return override
    return shutil.which(name)


def probe_warm_providers(order: tuple[str, ...] = WARM_PROVIDER_ORDER) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name in order:
        path = resolve_provider_binary(name)
        out[name] = {
            "available": bool(path),
            "path": path or "",
            "transport": (
                "codex_app_server" if name == "codex"
                else "acp" if name in ("agy", "opencode")
                else "claude_stream_json"
            ),
        }
    return out


async def _emit_delta(cb: DeltaCallback | None, delta: TurnDelta) -> None:
    if cb is None or not delta.text:
        return
    res = cb(delta)
    if asyncio.iscoroutine(res):
        await res


class BaseWarmClient(ABC):
    provider: str = ""

    @abstractmethod
    def is_alive(self) -> bool:
        """Return True while the underlying CLI process or session is healthy."""

    async def prewarm_standby(self, *, model: str = "", effort: str = "low", system_prompt: str = "") -> bool:
        return False

    async def run_sidecar_prompt(
        self,
        prompt: str,
        *,
        system_prompt: str = _COMPACTION_SYSTEM_PROMPT,
        model: str = "",
        effort: str = "low",
        timeout_s: float = 20.0,
    ) -> str:
        return ""

    @abstractmethod
    async def send_turn(
        self,
        req: WarmTurnRequest,
        *,
        on_delta: DeltaCallback | None = None,
    ) -> WarmTurnResult:
        """Send one turn request and return the completed assistant result."""

    async def cancel_active_turn(self) -> None:
        return None

    async def close(self) -> None:
        return None
