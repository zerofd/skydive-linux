"""Parameterized reusable desktop & browser procedures without screenshots, input values, or fixed coordinates (T0025)."""
from __future__ import annotations

import asyncio
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .contracts import CONTRACT_VERSION
from .executor import DesktopExecutor
from .fs_safety import atomic_write_text
from .input_guard import UserInputConflict
from .router import ActionContext, ActionRouter
from .safety_guard import is_safe_open_url
from .timing import monotonic_ms

_FORBIDDEN_COORD_KEYS = frozenset({"x", "y", "from", "to", "from_x", "from_y", "to_x", "to_y"})
_FORBIDDEN_IMAGE_KEYS = frozenset({"jpeg", "jpeg_b64", "image", "image_url", "screenshot", "pixels"})
_FORBIDDEN_LITERAL_KEYS = frozenset({"value", "text", "password", "secret", "api_key", "token", "authorization"})
_ALLOWED_STEP_ACTIONS = frozenset({
    "set_value",
    "activate",
    "ensure_checked",
    "wait_until",
    "press",
    "hotkey",
    "select_option",
    "set_numeric",
    "navigate",
    "grab_focus",
})


def default_procedures_path() -> Path:
    """Resolve default ProcedureStore JSON path (overridable via SEATBOX_PROCEDURES_PATH)."""
    env_p = os.environ.get("SEATBOX_PROCEDURES_PATH", "").strip()
    if env_p:
        return Path(env_p).expanduser()
    return Path.home() / ".config" / "seatbox" / "procedures.json"


@dataclass
class ProcedureStep:
    action_type: str
    target: str = ""
    param_key: str = ""
    predicate: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Procedure:
    name: str
    app_class: str
    app_version: str
    steps: list[ProcedureStep]
    prerequisites: list[dict[str, Any]] = field(default_factory=list)
    schema_version: str = "1"
    success_count: int = 0
    drift_invalidated: bool = False


def procedure_from_dict(raw: dict[str, Any]) -> Procedure:
    """Parse a Procedure dataclass from a JSON-compatible dictionary."""
    raw_steps = raw.get("steps")
    if not isinstance(raw_steps, list):
        raise ValueError("procedure 'steps' must be a list")
    steps: list[ProcedureStep] = []
    for s in raw_steps:
        if not isinstance(s, dict):
            raise ValueError("each procedure step must be a JSON object")
        steps.append(
            ProcedureStep(
                action_type=str(s.get("action_type") or ""),
                target=str(s.get("target") or ""),
                param_key=str(s.get("param_key") or ""),
                predicate=str(s.get("predicate") or ""),
                extra=dict(s.get("extra") or {}),
            )
        )
    return Procedure(
        name=str(raw.get("name") or ""),
        app_class=str(raw.get("app_class") or ""),
        app_version=str(raw.get("app_version") or ""),
        steps=steps,
        prerequisites=list(raw.get("prerequisites") or []),
        schema_version=str(raw.get("schema_version") or "1"),
        success_count=int(raw.get("success_count") or 0),
        drift_invalidated=bool(raw.get("drift_invalidated", False)),
    )


def validate_procedure(proc: Procedure) -> tuple[bool, str]:
    """Enforce no fixed coordinates, no screenshots, and no hardcoded input values."""
    if not proc.name or not proc.app_class or not proc.app_version:
        return False, "procedure requires name, app_class, and app_version"
    if not proc.steps:
        return False, "procedure requires at least one step"
    for idx, step in enumerate(proc.steps):
        atype = step.action_type.strip().lower()
        if atype not in _ALLOWED_STEP_ACTIONS:
            return False, f"step {idx}: unsupported procedure action {atype!r}"
        keys = {str(k).lower() for k in step.extra}
        if keys & _FORBIDDEN_COORD_KEYS:
            return False, f"step {idx}: fixed coordinates are forbidden in reusable procedures"
        if keys & _FORBIDDEN_IMAGE_KEYS:
            return False, f"step {idx}: screenshots/image data are forbidden in reusable procedures"
        if keys & _FORBIDDEN_LITERAL_KEYS:
            return False, f"step {idx}: literal input values are forbidden; use param_key"
        if atype in ("set_value", "set_numeric") and not step.param_key:
            return False, f"step {idx}: {atype} requires param_key"
        if atype == "select_option" and not step.param_key and "option" not in keys and "index" not in keys:
            return False, f"step {idx}: select_option requires param_key, option, or index"
        if atype == "navigate":
            if not step.param_key and not step.target and "url" not in keys:
                return False, f"step {idx}: navigate requires param_key or url"
            static_url = str(step.extra.get("url") or "").strip()
            if static_url and not is_safe_open_url(static_url):
                return False, f"step {idx}: navigate url is unsafe"
            target_url = str(step.target or "").strip()
            if target_url and not is_safe_open_url(target_url):
                return False, f"step {idx}: navigate target url is unsafe"
    return True, ""


class ProcedureStore:
    """Atomic JSON persistence for validated parameterized procedures."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_procedures_path()

    def _load_all(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}

    def save(self, proc: Procedure) -> None:
        ok, err = validate_procedure(proc)
        if not ok:
            raise ValueError(f"invalid procedure: {err}")
        data = self._load_all()
        data[proc.name] = asdict(proc)
        atomic_write_text(self.path, json.dumps(data, indent=2), encoding="utf-8", mode=0o600)

    def get(self, name: str) -> Procedure | None:
        raw = self._load_all().get(name)
        if not isinstance(raw, dict):
            return None
        return procedure_from_dict(raw)

    def delete(self, name: str) -> bool:
        data = self._load_all()
        if name not in data:
            return False
        data.pop(name, None)
        atomic_write_text(self.path, json.dumps(data, indent=2), encoding="utf-8", mode=0o600)
        return True

    def list_names(self) -> list[str]:
        return sorted(self._load_all().keys())

    def list_summaries(self) -> list[dict[str, Any]]:
        data = self._load_all()
        out: list[dict[str, Any]] = []
        for name in sorted(data.keys()):
            raw = data[name]
            if not isinstance(raw, dict):
                continue
            out.append({
                "name": str(raw.get("name", name)),
                "app_class": str(raw.get("app_class", "")),
                "app_version": str(raw.get("app_version", "")),
                "step_count": len(raw.get("steps") or []),
                "success_count": int(raw.get("success_count") or 0),
                "drift_invalidated": bool(raw.get("drift_invalidated", False)),
            })
        return out


def _receipt(
    proc_name: str,
    t0: float,
    *,
    ok: bool,
    status: str,
    fallback: bool,
    planner_calls: int = 0,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "contract_version": CONTRACT_VERSION,
        "ok": ok,
        "status": status,
        "procedure": proc_name,
        "planner_calls": int(planner_calls),
        "fallback_to_planner": fallback,
        "elapsed_ms": round(monotonic_ms() - t0, 2),
        **extra,
    }


def _build_step_command(step: ProcedureStep, params: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    atype = step.action_type.strip().lower()
    cmd: dict[str, Any] = {"type": atype, **step.extra}
    if step.target:
        if atype == "navigate":
            if not str(cmd.get("url") or "").strip():
                cmd["url"] = step.target
        else:
            cmd["target"] = step.target
    if step.predicate:
        key = "predicate" if atype == "wait_until" else "expect_predicate"
        cmd[key] = step.predicate
    if not step.param_key:
        return cmd, ""
    if step.param_key not in params:
        return None, f"missing_param:{step.param_key}"
    pval = params[step.param_key]
    if atype == "set_value":
        cmd["value"] = str(pval)
    elif atype == "set_numeric":
        cmd["value"] = float(pval)
    elif atype == "ensure_checked":
        cmd["checked"] = bool(pval)
    elif atype == "select_option":
        if isinstance(pval, int) and not isinstance(pval, bool):
            cmd["index"] = pval
        else:
            cmd["option"] = str(pval)
    elif atype == "navigate":
        cmd["url"] = str(pval)
    elif atype == "press":
        cmd["key"] = str(pval)
    elif atype == "wait_until":
        cmd["value"] = str(pval)
    else:
        cmd["target"] = str(pval)
    return cmd, ""


class ProcedureRunner:
    """Replays parameterized procedures through ActionRouter or DesktopExecutor with zero planner calls & drift guards."""

    def __init__(
        self,
        executor: DesktopExecutor | None = None,
        *,
        router: ActionRouter | None = None,
    ) -> None:
        if executor is None and router is None:
            raise ValueError("ProcedureRunner requires an executor and/or ActionRouter")
        self.executor = executor
        self.router = router

    async def _check_preconditions(
        self,
        proc: Procedure,
        current_app_class: str,
        current_app_version: str,
        ctx: ActionContext | None,
    ) -> str:
        if proc.drift_invalidated or current_app_class != proc.app_class or current_app_version != proc.app_version:
            proc.drift_invalidated = True
            return f"app_mismatch:{current_app_class}@{current_app_version}_vs_{proc.app_class}@{proc.app_version}"
        for pre in proc.prerequisites:
            pred = str(pre.get("predicate", "")).strip()
            if not pred:
                proc.drift_invalidated = True
                return "prerequisite_failed:empty_predicate"
            if pred in ("selector_visible", "url_matches", "text_present") and self.router is not None:
                w_cmd = {"type": "wait_until", "timeout_ms": int(pre.get("timeout_ms", 500)), **pre}
                w_res = await self.router.execute(w_cmd, ctx)
                if not w_res.get("ok"):
                    proc.drift_invalidated = True
                    return f"prerequisite_failed:{pred}"
            elif self.executor is not None:
                if not self.executor._eval_predicate(pred, pre):
                    proc.drift_invalidated = True
                    return f"prerequisite_failed:{pred}"
            else:
                proc.drift_invalidated = True
                return f"prerequisite_unsupported:{pred}"
        return ""

    async def _release_inputs(self) -> None:
        if self.executor is not None:
            await self.executor.release_all()

    async def run(
        self,
        proc: Procedure,
        *,
        params: dict[str, Any] | None = None,
        current_app_class: str,
        current_app_version: str,
        cancel_event: asyncio.Event | None = None,
        ctx: ActionContext | None = None,
    ) -> dict[str, Any]:
        t0 = monotonic_ms()
        ok, err = validate_procedure(proc)
        if not ok:
            return _receipt(proc.name, t0, ok=False, status="failed", fallback=True, error=err)
        if cancel_event is not None and cancel_event.is_set():
            await self._release_inputs()
            return _receipt(proc.name, t0, ok=False, status="interrupted", fallback=False, reason="cancelled_by_user")
        drift = await self._check_preconditions(proc, current_app_class, current_app_version, ctx)
        if drift:
            return _receipt(
                proc.name, t0, ok=False, status="blocked", fallback=True,
                drift_invalidated=True, drift_reason=drift,
            )

        results: list[dict[str, Any]] = []
        verified_steps = 0
        total_planner_calls = 0
        eff_ctx = ctx or ActionContext()

        for idx, step in enumerate(proc.steps):
            if cancel_event is not None and cancel_event.is_set():
                await self._release_inputs()
                return _receipt(
                    proc.name, t0, ok=False, status="interrupted", fallback=False,
                    planner_calls=total_planner_calls,
                    completed_prefix=idx, skipped_suffix=len(proc.steps) - idx,
                    rolled_back=False, results=results, reason="cancelled_by_user",
                )
            cmd, cmd_err = _build_step_command(step, params or {})
            if cmd is None:
                return _receipt(
                    proc.name, t0, ok=False, status="failed", fallback=True,
                    planner_calls=total_planner_calls, error=cmd_err,
                )
            try:
                if self.router is not None:
                    res = await self.router.execute(cmd, eff_ctx)
                    # If semantic router reports unsupported (e.g. press/hotkey) and executor exists, execute directly
                    if not res.get("ok") and res.get("status") == "unsupported" and self.executor is not None:
                        res = await self.executor.execute(cmd)
                else:
                    assert self.executor is not None
                    res = await self.executor.execute(cmd)
            except UserInputConflict as exc:
                return _receipt(
                    proc.name, t0, ok=False, status="interrupted", fallback=False,
                    planner_calls=total_planner_calls,
                    completed_prefix=idx, skipped_suffix=len(proc.steps) - idx,
                    rolled_back=False, reason=str(exc),
                )
            total_planner_calls += int(res.get("planner_calls", 0) or 0)
            results.append(res)
            if not res.get("ok"):
                st = str(res.get("status") or "failed")
                if st in ("absent", "ambiguous", "unverified", "unsupported"):
                    proc.drift_invalidated = True
                return _receipt(
                    proc.name, t0, ok=False, status=st, fallback=True,
                    planner_calls=total_planner_calls,
                    drift_invalidated=proc.drift_invalidated,
                    failed_step=idx, completed_prefix=idx, skipped_suffix=len(proc.steps) - idx - 1,
                    rolled_back=False, drift_reason=str(res.get("error") or st), results=results,
                )
            if res.get("status") == "verified":
                verified_steps += 1

        all_verified = verified_steps == len(proc.steps)
        if all_verified:
            proc.success_count += 1
        final_status = "verified" if all_verified else "completed_unverified"
        return _receipt(
            proc.name, t0, ok=True, status=final_status, fallback=not all_verified,
            planner_calls=total_planner_calls,
            drift_invalidated=False,
            verified=all_verified,
            steps_verified=verified_steps, total_steps=len(proc.steps), results=results,
        )
