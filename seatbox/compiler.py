"""Verified Trace Compiler: auto-distills verified TaskTraces into secret-free, 0-VLM Procedures (T0026)."""
from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .procedures import Procedure, ProcedureStep, ProcedureStore, validate_procedure
from .telemetry import TaskTrace

_COMPILABLE_ACTIONS: frozenset[str] = frozenset({
    "set_value",
    "activate",
    "ensure_checked",
    "wait_until",
    "select_option",
    "set_numeric",
    "navigate",
    "hotkey",
    "press",
    "grab_focus",
})

_PIXEL_ONLY_ACTIONS: frozenset[str] = frozenset({
    "move", "click", "double_click", "right_click", "middle_click",
    "drag", "scroll", "text", "paste", "text_append", "hold", "release",
})

_COORD_KEYS: frozenset[str] = frozenset({"x", "y", "from", "to", "from_x", "from_y", "to_x", "to_y"})
_SAFE_EXTRA_KEYS: frozenset[str] = frozenset({"selector", "role", "app", "exact", "keys", "key", "timeout_ms", "pattern"})
_SECRET_LEAK_RE = re.compile(r"(?:sk-[A-Za-z0-9]{10,}|Bearer\s+[A-Za-z0-9._-]{10,}|data:image/)")


class CompileError(ValueError):
    """Raised when a trace cannot be safely compiled into a verified, secret-free Procedure."""


def _slugify(text: str, fallback: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return clean or fallback


def _load_events(trace: TaskTrace | str | Path | Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(trace, TaskTrace):
        return list(trace.events)
    if isinstance(trace, (str, Path)):
        p = Path(trace)
        if not p.exists():
            raise CompileError(f"trace_file_not_found:{p}")
        out: list[dict[str, Any]] = []
        for raw_ln in p.read_text(encoding="utf-8").splitlines():
            ln = raw_ln.strip()
            if ln:
                out.append(json.loads(ln))
        return out
    return list(trace)


def _is_protected_step(cmd: dict[str, Any], res: dict[str, Any]) -> bool:
    status = str(res.get("status") or "").strip().lower()
    if status == "protected":
        return True
    raw_ev = res.get("evidence")
    ev: dict[str, Any] = raw_ev if isinstance(raw_ev, dict) else {}
    if ev.get("protected") is True:
        return True
    role = str(res.get("role") or cmd.get("role") or "").strip().lower()
    if role == "password text":
        return True
    if bool(cmd.get("allow_protected")):
        return True
    target_l = str(cmd.get("target") or cmd.get("name") or cmd.get("selector") or "").lower()
    if any(tok in target_l for tok in ("password", "passwd", "passcode", "secret_key")):
        return True
    return False


class TraceCompiler:
    """Compiles verified semantic TaskTrace records into clean parameterized Procedures."""

    def compile(
        self,
        trace: TaskTrace | str | Path | Iterable[dict[str, Any]],
        *,
        name: str,
        app_class: str,
        app_version: str,
        param_map: dict[str, str] | None = None,
        prerequisites: list[dict[str, Any]] | None = None,
        canary_literals: Iterable[str] = (),
    ) -> Procedure:
        events = _load_events(trace)
        action_events = [e for e in events if isinstance(e, dict) and str(e.get("kind") or "") == "action"]
        if not action_events:
            raise CompileError("no_action_events_in_trace")

        pmap = dict(param_map or {})
        used_param_keys: set[str] = set()
        steps: list[ProcedureStep] = []

        def _alloc_param_key(step_idx: int, cmd: dict[str, Any], default_prefix: str) -> str:
            target = str(cmd.get("target") or cmd.get("name") or "").strip()
            selector = str(cmd.get("selector") or "").strip()
            for lookup in (f"step_{step_idx}", target, selector, f"{default_prefix}_{step_idx}"):
                if lookup and lookup in pmap:
                    key = _slugify(pmap[lookup], f"{default_prefix}_{step_idx}")
                    used_param_keys.add(key)
                    return key
            base = _slugify(target or selector, f"{default_prefix}_{step_idx}")
            key = base
            suffix = 2
            while key in used_param_keys:
                key = f"{base}_{suffix}"
                suffix += 1
            used_param_keys.add(key)
            return key

        for idx, ev in enumerate(action_events):
            raw_data = ev.get("data")
            data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else {}
            raw_cmd = data.get("cmd")
            cmd: dict[str, Any] = raw_cmd if isinstance(raw_cmd, dict) else {}
            raw_res = data.get("result")
            res: dict[str, Any] = raw_res if isinstance(raw_res, dict) else {}

            # 1. Refuse protected/password fields unconditionally
            if _is_protected_step(cmd, res):
                raise CompileError(f"step_{idx}:protected_field_cannot_be_compiled")

            # 2. Refuse unverified or failed steps unconditionally
            status = str(res.get("status") or "").strip().lower()
            if not res.get("ok") or status != "verified":
                raise CompileError(f"step_{idx}:unverified_or_failed_step:status={status or 'missing'}")

            # 3. Refuse raw pixel-only or coordinate-bearing clicks/actions
            atype = str(cmd.get("type") or "").strip().lower()
            cmd_keys_l = {str(k).lower() for k in cmd}
            if atype in _PIXEL_ONLY_ACTIONS or (cmd_keys_l & _COORD_KEYS):
                raise CompileError(f"step_{idx}:raw_pixel_or_coordinate_step:{atype}")
            if atype not in _COMPILABLE_ACTIONS:
                raise CompileError(f"step_{idx}:unsupported_action_type:{atype}")

            target = str(cmd.get("target") or cmd.get("name") or "").strip()
            selector = str(cmd.get("selector") or "").strip()
            # Must have a semantic target/selector unless wait_until/hotkey/press/navigate
            if atype in ("set_value", "activate", "ensure_checked", "select_option", "set_numeric", "grab_focus") and not (target or selector):
                raise CompileError(f"step_{idx}:missing_semantic_target:{atype}")

            # 4. Extract strictly allowlisted non-literal extra metadata
            extra: dict[str, Any] = {}
            for k in _SAFE_EXTRA_KEYS:
                if k in cmd and cmd[k] is not None and cmd[k] != "":
                    extra[k] = cmd[k]

            predicate = str(cmd.get("predicate") or cmd.get("expect_predicate") or "").strip()
            param_key = ""
            if atype == "set_value":
                param_key = _alloc_param_key(idx, cmd, "value")
            elif atype == "set_numeric":
                param_key = _alloc_param_key(idx, cmd, "number")
            elif atype == "ensure_checked":
                param_key = _alloc_param_key(idx, cmd, "checked")
            elif atype == "select_option":
                param_key = _alloc_param_key(idx, cmd, "option")
            elif atype == "navigate":
                param_key = _alloc_param_key(idx, cmd, "url")
                target = ""  # URL comes strictly from parameter at replay time

            steps.append(
                ProcedureStep(
                    action_type=atype,
                    target=target,
                    param_key=param_key,
                    predicate=predicate,
                    extra=extra,
                )
            )

        proc = Procedure(
            name=name,
            app_class=app_class,
            app_version=app_version,
            steps=steps,
            prerequisites=list(prerequisites or []),
        )
        ok, verr = validate_procedure(proc)
        if not ok:
            raise CompileError(f"validation_failed:{verr}")

        # 5. Final secret & canary leak audit on serialized Procedure JSON
        serialized = json.dumps(asdict(proc), ensure_ascii=False)
        if _SECRET_LEAK_RE.search(serialized):
            raise CompileError("secret_pattern_detected_in_compiled_procedure")
        for canary in canary_literals:
            if canary and canary in serialized:
                raise CompileError(f"canary_literal_leaked_in_compiled_procedure:len={len(canary)}")

        return proc

    def compile_and_save(
        self,
        trace: TaskTrace | str | Path | Iterable[dict[str, Any]],
        store: ProcedureStore,
        *,
        name: str,
        app_class: str,
        app_version: str,
        param_map: dict[str, str] | None = None,
        prerequisites: list[dict[str, Any]] | None = None,
        canary_literals: Iterable[str] = (),
    ) -> Procedure:
        proc = self.compile(
            trace,
            name=name,
            app_class=app_class,
            app_version=app_version,
            param_map=param_map,
            prerequisites=prerequisites,
            canary_literals=canary_literals,
        )
        store.save(proc)
        return proc
