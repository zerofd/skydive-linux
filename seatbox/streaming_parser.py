"""Incremental parser for streamed JSON/NDJSON action commands.

Feeds raw LLM token chunks as they arrive over SSE and immediately emits:
- StreamUpdate(op="begin", ...) when a JSON command object starts
- StreamUpdate(op="delta", text_delta=...) while a `"type":"text"` command is still streaming
- StreamUpdate(op="ready", command={...}) as soon as a complete JSON command object closes
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


@dataclass
class StreamUpdate:
    op: str  # "begin" | "delta" | "ready" | "cancelled"
    command_id: int
    kind: str = ""
    command: dict[str, Any] | None = None
    text_delta: str = ""


_TEXT_TYPE_RE = re.compile(r'"type"\s*:\s*"text"')
_TEXT_FIELD_RE = re.compile(r'"text"\s*:\s*"')


class StreamingCommandParser:
    """Zero-copy-ish incremental JSON object extractor for token-streamed CUA commands.

    Supports both:
    - Line-delimited JSON objects (NDJSON)
    - Multiple JSON objects separated by whitespace/commas/fences
    - Live streaming `"text"` field extraction so typing begins before the closing `}`!
    """

    def __init__(self, enable_live_text_deltas: bool = False) -> None:
        self.enable_live_text_deltas = enable_live_text_deltas
        self._in_obj: bool = False
        self._depth: int = 0
        self._in_str: bool = False
        self._escape: bool = False
        self._saw_nested: bool = False
        self._obj_chars: list[str] = []
        self._next_cmd_id: int = 1
        self._cur_cmd_id: int = 0
        self._emitted_text_len: int = 0
        self._streaming_text_active: bool = False

    def reset(self) -> None:
        self._in_obj = False
        self._depth = 0
        self._in_str = False
        self._escape = False
        self._saw_nested = False
        self._obj_chars.clear()
        self._emitted_text_len = 0
        self._streaming_text_active = False

    def feed(self, chunk: str) -> list[StreamUpdate]:
        updates: list[StreamUpdate] = []
        if not chunk:
            return updates

        for ch in chunk:
            if not self._in_obj:
                if ch == "{":
                    self._in_obj = True
                    self._depth = 1
                    self._in_str = False
                    self._escape = False
                    self._saw_nested = False
                    self._obj_chars = ["{"]
                    self._cur_cmd_id = self._next_cmd_id
                    self._next_cmd_id += 1
                    self._emitted_text_len = 0
                    self._streaming_text_active = False
                    updates.append(StreamUpdate(op="begin", command_id=self._cur_cmd_id))
                continue

            self._obj_chars.append(ch)
            if self._in_str:
                if self._escape:
                    self._escape = False
                elif ch == "\\":
                    self._escape = True
                elif ch == '"':
                    self._in_str = False
            else:
                if ch == '"':
                    self._in_str = True
                elif ch == "{":
                    self._depth += 1
                    self._saw_nested = True
                elif ch == "}":
                    self._depth -= 1
                    if self._depth == 0:
                        raw = "".join(self._obj_chars)
                        self._in_obj = False
                        self._obj_chars.clear()
                        try:
                            cmd = json.loads(raw)
                        except json.JSONDecodeError:
                            updates.append(StreamUpdate(op="cancelled", command_id=self._cur_cmd_id))
                            continue
                        if isinstance(cmd, dict) and "type" in cmd:
                            # If we already streamed part of "text", mark remaining delta
                            if self._streaming_text_active and cmd.get("type") == "text":
                                full_txt = str(cmd.get("text", ""))
                                rem = full_txt[self._emitted_text_len:]
                                if rem:
                                    updates.append(
                                        StreamUpdate(
                                            op="delta",
                                            command_id=self._cur_cmd_id,
                                            kind="text",
                                            text_delta=rem,
                                        )
                                    )
                                cmd["_already_streamed"] = True
                            updates.append(
                                StreamUpdate(
                                    op="ready",
                                    command_id=self._cur_cmd_id,
                                    kind=str(cmd.get("type", "")),
                                    command=cmd,
                                )
                            )
                        else:
                            updates.append(StreamUpdate(op="cancelled", command_id=self._cur_cmd_id))
                        continue

        # Live text deltas only for flat top-level `"type":"text"` objects so
        # nested metadata like `{"meta":{"type":"text","text":"..."}}` cannot trigger typing.
        if self.enable_live_text_deltas and self._in_obj and self._depth == 1 and not self._saw_nested:
            partial = "".join(self._obj_chars)
            if _TEXT_TYPE_RE.search(partial):
                m = _TEXT_FIELD_RE.search(partial)
                if m:
                    tail = partial[m.end():]
                    decoded = _decode_partial_json_string(tail)
                    if len(decoded) > self._emitted_text_len:
                        delta = decoded[self._emitted_text_len:]
                        self._emitted_text_len = len(decoded)
                        self._streaming_text_active = True
                        updates.append(
                            StreamUpdate(
                                op="delta",
                                command_id=self._cur_cmd_id,
                                kind="text",
                                text_delta=delta,
                            )
                        )

        return updates


def _decode_partial_json_string(s: str) -> str:
    """Decode characters of an in-progress JSON string literal up to any incomplete escape or closing quote."""
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == '"':
            break
        if ch == "\\":
            if i + 1 >= n:
                break  # wait for next token to complete escape
            nxt = s[i + 1]
            if nxt == "n":
                out.append("\n")
                i += 2
            elif nxt == "t":
                out.append("\t")
                i += 2
            elif nxt == "r":
                out.append("\r")
                i += 2
            elif nxt in ('"', "\\", "/"):
                out.append(nxt)
                i += 2
            elif nxt == "u":
                if i + 6 <= n:
                    try:
                        out.append(chr(int(s[i + 2 : i + 6], 16)))
                        i += 6
                    except ValueError:
                        break
                else:
                    break
            else:
                out.append(nxt)
                i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


class StepsFirstActionParser:
    """Incremental versioned parser extracting individual step dicts inside `\"steps\": [{...}, {...}]`.

    Supports Task 6 guarded early execution:
    - Handles arbitrary byte splits, malformed suffixes, and duplicate chunk/step replay.
    - Assigns monotonic `seq_id` and deterministic deduplication keys per emitted step.
    - Classifies low-risk steps (`eligible_early_dispatch=True`) vs consequential/destructive steps
      (deferred until end-of-stream + policy approval).
    """

    SCHEMA_VERSION = "v0.6"
    _LOW_RISK_KINDS = frozenset({"click", "scroll", "wait_settle", "annotate", "hover", "move"})

    def __init__(self, *, dedupe: bool = True) -> None:
        self.dedupe = bool(dedupe)
        self._buf: str = ""
        self._array_started: bool = False
        self._array_ended: bool = False
        self._cancelled: bool = False
        self._scan_pos: int = 0
        self._in_str: bool = False
        self._escape: bool = False
        self._obj_depth: int = 0
        self._obj_start: int = -1
        self._seen_keys: set[str] = set()
        self.emitted_count: int = 0

    def reset(self) -> None:
        self._buf = ""
        self._array_started = False
        self._array_ended = False
        self._cancelled = False
        self._scan_pos = 0
        self._in_str = False
        self._escape = False
        self._obj_depth = 0
        self._obj_start = -1
        self._seen_keys.clear()
        self.emitted_count = 0

    def cancel(self) -> None:
        """Halt further step extraction immediately on divergence or user Stop."""
        self._cancelled = True

    @classmethod
    def is_eligible_early_dispatch(cls, step: dict[str, Any]) -> bool:
        """Allow early dispatch ONLY for independently complete, low-risk, non-destructive steps."""
        from .safety_guard import (
            DESTRUCTIVE_VERBS_RE,
            _detect_destructive_shell,
            _space_zero_width,
            strip_zero_width,
        )

        kind = str(step.get("kind") or step.get("action") or step.get("type") or "").strip().lower()
        if kind not in cls._LOW_RISK_KINDS:
            return False
        if bool(step.get("irreversible")) or bool(step.get("requires_approval")):
            return False
        label_blob = " ".join(
            str(step.get(k) or "")
            for k in ("target", "text", "label", "name", "keys")
        )
        if not label_blob:
            return True
        stripped = strip_zero_width(label_blob)
        candidates = (stripped,) if _space_zero_width(label_blob) == stripped else (stripped, _space_zero_width(label_blob))
        return not any(
            DESTRUCTIVE_VERBS_RE.search(c) or _detect_destructive_shell(c)
            for c in candidates
        )

    def feed_envelopes(self, chunk: str) -> list[dict[str, Any]]:
        """Feed a token chunk and return versioned step envelopes with seq_id & early-dispatch eligibility."""
        raw_steps = self.feed(chunk)
        out: list[dict[str, Any]] = []
        for idx_offset, step in enumerate(raw_steps):
            seq_id = self.emitted_count - len(raw_steps) + idx_offset + 1
            out.append({
                "schema_version": self.SCHEMA_VERSION,
                "seq_id": seq_id,
                "kind": str(step.get("kind") or step.get("action") or step.get("type") or ""),
                "step": step,
                "eligible_early_dispatch": self.is_eligible_early_dispatch(step),
            })
        return out

    def feed(self, chunk: str) -> list[dict[str, Any]]:
        if not chunk or self._array_ended or self._cancelled:
            return []
        self._buf += chunk
        ready: list[dict[str, Any]] = []

        if not self._array_started:
            m = re.search(r'"steps"\s*:\s*\[', self._buf)
            if not m:
                return []
            self._array_started = True
            self._scan_pos = m.end()

        n = len(self._buf)
        i = self._scan_pos
        while i < n:
            ch = self._buf[i]
            if self._in_str:
                if self._escape:
                    self._escape = False
                elif ch == "\\":
                    self._escape = True
                elif ch == '"':
                    self._in_str = False
                i += 1
                continue

            if ch == '"':
                self._in_str = True
            elif ch == "{":
                if self._obj_depth == 0:
                    self._obj_start = i
                self._obj_depth += 1
            elif ch == "}":
                if self._obj_depth > 0:
                    self._obj_depth -= 1
                    if self._obj_depth == 0 and self._obj_start >= 0:
                        raw = self._buf[self._obj_start : i + 1]
                        self._obj_start = -1
                        try:
                            step = json.loads(raw)
                        except json.JSONDecodeError:
                            step = None
                        if isinstance(step, dict) and ("kind" in step or "action" in step or "type" in step):
                            explicit_id = step.get("seq_id") or step.get("id")
                            dedup_key = f"id:{explicit_id}" if explicit_id is not None else ""
                            if self.dedupe and dedup_key and dedup_key in self._seen_keys:
                                i += 1
                                continue
                            if dedup_key:
                                self._seen_keys.add(dedup_key)
                            self.emitted_count += 1
                            ready.append(step)
            elif ch == "]" and self._obj_depth == 0:
                self._array_ended = True
                i += 1
                break
            i += 1

        self._scan_pos = i
        return ready


class GuardedStreamDispatcher:
    """Executes streamed steps with inline assertion checks, divergence hold, and 1-shot safe compensation."""

    def __init__(
        self,
        *,
        execute_fn: Any,
        assert_fn: Any | None = None,
        compensate_fn: Any | None = None,
    ) -> None:
        self.execute_fn = execute_fn
        self.assert_fn = assert_fn
        self.compensate_fn = compensate_fn
        self.compensations_used: int = 0
        self.max_compensations: int = 1

    async def run_stream(
        self,
        chunks: list[str],
        *,
        doc_revision: str = "rev-1",
        user_edit_intervened: bool = False,
    ) -> dict[str, Any]:
        """Consume streamed chunks, dispatching eligible low-risk steps early and holding on divergence."""
        parser = StepsFirstActionParser()
        completed: list[dict[str, Any]] = []
        deferred: list[dict[str, Any]] = []
        early_dispatched = 0

        async def _run_one(env: dict[str, Any], index: int) -> tuple[bool, dict[str, Any]]:
            step = env["step"]
            res = self.execute_fn(step)
            if hasattr(res, "__await__"):
                res = await res
            if not isinstance(res, dict) or not res.get("ok"):
                return False, {"index": index, "step": step, "result": res, "reason": "step_failed"}

            # Evaluate optional inline post-step assertions (`assert_focus`, `assert_text_visible`, etc.)
            for ak in ("assert_focus", "assert_text_visible", "assert_region_changed", "assert_url_changed"):
                if ak in step and self.assert_fn is not None:
                    ok_a = self.assert_fn(ak, step[ak], res)
                    if hasattr(ok_a, "__await__"):
                        ok_a = await ok_a
                    if not ok_a:
                        return False, {"index": index, "step": step, "result": res, "reason": f"divergence:{ak}"}
            return True, {"index": index, "step": step, "result": res}

        step_idx = 0
        for ch in chunks:
            envelopes = parser.feed_envelopes(ch)
            for env in envelopes:
                if env["eligible_early_dispatch"]:
                    ok_s, info = await _run_one(env, step_idx)
                    if not ok_s:
                        parser.cancel()
                        compensated = False
                        # At most ONE approved compensation on reversible step, same doc_revision, no user edit
                        if (
                            self.compensate_fn is not None
                            and self.compensations_used < self.max_compensations
                            and not user_edit_intervened
                            and bool(env["step"].get("reversible"))
                        ):
                            self.compensations_used += 1
                            comp_res = self.compensate_fn(env["step"], doc_revision)
                            if hasattr(comp_res, "__await__"):
                                comp_res = await comp_res
                            compensated = bool(comp_res)
                        return {
                            "ok": False,
                            "status": "diverged_hold",
                            "failed_index": step_idx,
                            "reason": info.get("reason", "divergence"),
                            "completed_steps": completed,
                            "cancelled_suffix": len(deferred),
                            "early_dispatched": early_dispatched,
                            "compensated": compensated,
                        }
                    early_dispatched += 1
                    completed.append(info)
                    step_idx += 1
                else:
                    deferred.append(env)

        # End of stream: run deferred (consequential/non-early) steps in order
        for env in deferred:
            ok_s, info = await _run_one(env, step_idx)
            if not ok_s:
                return {
                    "ok": False,
                    "status": "diverged_hold",
                    "failed_index": step_idx,
                    "reason": info.get("reason", "divergence"),
                    "completed_steps": completed,
                    "cancelled_suffix": len(deferred) - (step_idx - early_dispatched) - 1,
                    "early_dispatched": early_dispatched,
                    "compensated": False,
                }
            completed.append(info)
            step_idx += 1

        return {
            "ok": True,
            "status": "completed",
            "completed_steps": completed,
            "cancelled_suffix": 0,
            "early_dispatched": early_dispatched,
            "compensated": False,
        }

