"""Verification Predicate Library v2: deterministic, animation-immune predicates (T0029).

Supports:
  - Window predicates: `window_closed`, `window_focused`
  - AT-SPI2 AX predicates: `ax_node_present`, `ax_node_absent`, `ax_state_contains`,
    `ax_value_equals`, `ax_selected_equals`
  - Browser DOM/CDP predicates: `dom_selector_present` (`selector_visible`),
    `dom_selector_absent`, `dom_text_contains` (`text_present`), `dom_url_matches` (`url_matches`)
  - Read-only Filesystem predicates (path-validated, <=1 MB bounded read, no secret logging):
    `file_exists`, `file_exists_nonempty`, `file_contains`
  - Read-only Process & Clipboard predicates: `process_exited`, `clipboard_contains`
  - Composite boolean combinators (max nesting depth <= 3): `all_of`, `any_of`

None of these predicates inspect pixel hashes, so spinning loaders or CSS animations
changing the framebuffer every 16 ms NEVER falsely satisfy a semantic predicate.
"""
from __future__ import annotations

import inspect
import logging
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

MAX_PREDICATE_DEPTH = 3
MAX_FILE_READ_BYTES = 1_048_576  # 1 MiB bounded read

PREDICATE_ALIASES: dict[str, str] = {
    "selector_visible": "dom_selector_present",
    "text_present": "dom_text_contains",
    "url_matches": "dom_url_matches",
}

SUPPORTED_PREDICATES: frozenset[str] = frozenset({
    # v1 (100% backward compatible)
    "window_closed",
    "window_focused",
    "ax_node_present",
    "ax_node_absent",
    "ax_state_contains",
    "ax_value_equals",
    # v2 AX
    "ax_selected_equals",
    # v2 DOM / CDP
    "dom_selector_present",
    "dom_selector_absent",
    "dom_text_contains",
    "dom_url_matches",
    # v2 DOM aliases used by BrowserCdpAdapter / ProcedureRunner
    "selector_visible",
    "text_present",
    "url_matches",
    # v2 Filesystem (read-only)
    "file_exists",
    "file_exists_nonempty",
    "file_contains",
    # v2 Process & Clipboard (read-only)
    "process_exited",
    "clipboard_contains",
    # v2 Composite combinators
    "all_of",
    "any_of",
})

_DOM_PREDICATES: frozenset[str] = frozenset({
    "dom_selector_present",
    "dom_selector_absent",
    "dom_text_contains",
    "dom_url_matches",
})


def normalize_predicate_name(name: str) -> str:
    clean = (name or "").strip().lower()
    return PREDICATE_ALIASES.get(clean, clean)


def _validate_readonly_path(raw_path: Any, allowed_roots: tuple[Path, ...] | None = None) -> tuple[bool, Path | None, str]:
    if not isinstance(raw_path, str) or not raw_path.strip():
        return False, None, "file predicate requires non-empty string 'path'"
    if "\x00" in raw_path:
        return False, None, "file predicate path contains NUL byte"
    # Reject obvious shell-injection attempts or relative traversal escapes
    p = Path(raw_path).expanduser()
    try:
        resolved = p.resolve(strict=False)
    except OSError as exc:
        return False, None, f"invalid_file_path:{exc}"
    if allowed_roots:
        ok_root = False
        for root in allowed_roots:
            try:
                resolved.relative_to(root.resolve(strict=False))
                ok_root = True
                break
            except ValueError:
                continue
        if not ok_root:
            return False, None, "file_path_outside_allowed_roots"
    return True, resolved, ""


def validate_predicate_spec(
    predicate: Any,
    spec: dict[str, Any] | None = None,
    *,
    depth: int = 0,
    max_depth: int = MAX_PREDICATE_DEPTH,
) -> tuple[bool, str]:
    """Strictly validate a predicate name + spec dict before execution (preflight)."""
    if not isinstance(predicate, str) or not predicate.strip():
        return False, "predicate must be a non-empty string"
    raw_name = predicate.strip().lower()
    if raw_name not in SUPPORTED_PREDICATES:
        return False, f"unknown_predicate:{raw_name}"
    pred = normalize_predicate_name(raw_name)
    data = spec if isinstance(spec, dict) else {}

    if pred in ("all_of", "any_of"):
        if depth >= max_depth:
            return False, f"predicate_depth_exceeded:max={max_depth}"
        children = data.get("predicates")
        if not isinstance(children, list) or not children:
            return False, f"{pred} requires non-empty list 'predicates'"
        for idx, child in enumerate(children):
            if not isinstance(child, dict):
                return False, f"{pred}[{idx}] must be a predicate object"
            c_pred = child.get("predicate")
            ok, err = validate_predicate_spec(c_pred, child, depth=depth + 1, max_depth=max_depth)
            if not ok:
                return False, f"{pred}[{idx}]:{err}"
        return True, ""

    if pred in ("file_exists", "file_exists_nonempty", "file_contains"):
        ok_p, _, err_p = _validate_readonly_path(data.get("path"))
        if not ok_p:
            return False, err_p
        if pred == "file_contains":
            needle = data.get("text") if "text" in data else data.get("value")
            if not isinstance(needle, str) or not needle:
                return False, "file_contains requires non-empty string 'text' or 'value'"
        return True, ""

    if pred == "process_exited":
        pid = data.get("pid")
        if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
            return False, "process_exited requires positive integer 'pid'"
        return True, ""

    if pred == "clipboard_contains":
        needle = data.get("text") if "text" in data else data.get("value")
        if not isinstance(needle, str) or not needle:
            return False, "clipboard_contains requires non-empty string 'text' or 'value'"
        return True, ""

    if pred in ("dom_selector_present", "dom_selector_absent"):
        sel = data.get("selector") or data.get("target") or data.get("name")
        if not isinstance(sel, str) or not sel.strip():
            return False, f"{pred} requires non-empty 'selector' or 'target'"
        return True, ""

    if pred == "dom_text_contains":
        needle = data.get("text") if "text" in data else data.get("value")
        if not isinstance(needle, str) or not needle:
            return False, "dom_text_contains requires non-empty string 'text' or 'value'"
        return True, ""

    if pred == "dom_url_matches":
        pat = data.get("pattern") or data.get("value") or data.get("url")
        if not isinstance(pat, str) or not pat.strip():
            return False, "dom_url_matches requires non-empty 'pattern' or 'value'"
        try:
            re.compile(pat)
        except re.error as exc:
            return False, f"invalid_regex:{exc}"
        return True, ""

    return True, ""


@dataclass
class PredicateContext:
    """Read-only providers wired into predicate evaluation."""

    client: Any = None
    ax: Any = None
    find_ax_matches: Callable[..., list[Any]] | None = None
    dom_provider: Callable[[dict[str, Any]], Any] | None = None
    prev_window_addr: str = ""
    cdp_url: str | None = None
    allowed_file_roots: tuple[Path, ...] | None = None


def _eval_file_predicate(pred: str, spec: dict[str, Any], ctx: PredicateContext) -> bool:
    ok_p, path, _ = _validate_readonly_path(spec.get("path"), ctx.allowed_file_roots)
    if not ok_p or path is None:
        return False
    try:
        if not path.is_file():
            return False
        st = path.stat()
        if pred == "file_exists":
            if bool(spec.get("nonempty", False)):
                return st.st_size > 0
            return True
        if pred == "file_exists_nonempty":
            return st.st_size > 0
        if pred == "file_contains":
            needle = str(spec.get("text") if "text" in spec else spec.get("value", ""))
            if not needle:
                return False
            # Bounded read <= 1 MB, never logs contents
            with path.open("rb") as fh:
                raw = fh.read(MAX_FILE_READ_BYTES)
            text = raw.decode("utf-8", errors="replace")
            return needle in text
    except OSError:
        return False
    return False


def _eval_process_exited(spec: dict[str, Any]) -> bool:
    pid = spec.get("pid")
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        # Check Linux /proc/<pid>/stat for zombie state ('Z') so reaped/unreaped children both work cleanly
        proc_stat = Path(f"/proc/{pid}/stat")
        if proc_stat.exists():
            txt = proc_stat.read_text(encoding="utf-8", errors="ignore")
            rparen = txt.rfind(")")
            if rparen != -1:
                fields = txt[rparen + 2 :].split()
                if fields and fields[0] == "Z":
                    return True
        return False
    except ProcessLookupError:
        return True
    except PermissionError:
        # Process still exists under another uid
        return False
    except OSError:
        return False


def _eval_ax_selected_equals(spec: dict[str, Any], ctx: PredicateContext) -> bool:
    if ctx.find_ax_matches is None:
        return False
    want = str(spec.get("value") if "value" in spec else spec.get("option", "")).strip()
    target = spec.get("target") or spec.get("name")
    app_filter = spec.get("app")
    element_id = spec.get("element_id")

    # Mode 1: target names the option directly (or want names the option) and check 'selected'/'checked' state
    matches = ctx.find_ax_matches(target=target or want, element_id=element_id, app_filter=app_filter)
    for node in matches:
        states = {str(s).lower() for s in getattr(node, "states", [])}
        node_val = str(getattr(node, "value", "") or "").strip()
        node_name = str(getattr(node, "name", "") or "").strip()
        if want:
            if node_val and node_val.lower() == want.lower():
                return True
            if ("selected" in states or "checked" in states) and node_name.lower() == want.lower():
                return True
        elif "selected" in states or "checked" in states:
            return True

    # Mode 2: container specified by target; check if any AX node matching `want` has state 'selected'
    if want and target and target.strip().lower() != want.lower():
        opt_matches = ctx.find_ax_matches(target=want, element_id=None, app_filter=app_filter)
        for node in opt_matches:
            states = {str(s).lower() for s in getattr(node, "states", [])}
            if "selected" in states or "checked" in states:
                return True
    return False


def _eval_dom_from_state(pred: str, spec: dict[str, Any], dom_state: Any) -> bool:
    if not isinstance(dom_state, dict) or dom_state.get("ok") is False:
        return False
    if pred in ("dom_selector_present", "dom_selector_absent"):
        sel = str(spec.get("selector") or spec.get("target") or spec.get("name") or "").strip()
        if not sel:
            return False
        selectors = dom_state.get("selectors")
        present: bool | None = None
        if isinstance(selectors, dict) and sel in selectors:
            present = bool(selectors[sel])
        elif isinstance(selectors, (list, set, tuple)):
            present = sel in selectors
        if present is None:
            # Match against BrowserCdpAdapter.snapshot_dom() elements list by id, name, or css #id
            elements = dom_state.get("elements")
            if isinstance(elements, list):
                sel_id = sel[1:] if sel.startswith("#") else ""
                sel_l = sel.lower()
                found = False
                for el in elements:
                    if not isinstance(el, dict):
                        continue
                    el_id = str(el.get("id") or "")
                    el_name = str(el.get("name") or "")
                    if (sel_id and el_id == sel_id) or (el_id and el_id == sel) or (el_name.lower() == sel_l):
                        found = True
                        break
                present = found
            else:
                present = False
        return present if pred == "dom_selector_present" else (not present)

    if pred == "dom_text_contains":
        needle = str(spec.get("text") if "text" in spec else spec.get("value", ""))
        if not needle:
            return False
        body_text = str(dom_state.get("text") or "")
        if needle in body_text:
            return True
        elements = dom_state.get("elements")
        if isinstance(elements, list):
            for el in elements:
                if isinstance(el, dict) and (
                    needle in str(el.get("name") or "") or needle in str(el.get("value") or "")
                ):
                    return True
        return False

    if pred == "dom_url_matches":
        pat = str(spec.get("pattern") or spec.get("value") or spec.get("url") or "")
        cur_url = str(dom_state.get("url") or "")
        if not pat or not cur_url:
            return False
        try:
            return re.search(pat, cur_url) is not None
        except re.error:
            return False

    return False


def _eval_sync_leaf(pred: str, spec: dict[str, Any], ctx: PredicateContext) -> bool:
    target = spec.get("target") or spec.get("name")
    app_filter = spec.get("app")

    if pred == "window_closed":
        hypr = getattr(ctx.client, "hypr", None)
        if hypr is None or not getattr(hypr, "available", False):
            return False
        if ctx.prev_window_addr:
            find_fn = getattr(hypr, "find_window", None)
            if callable(find_fn):
                return find_fn(address=ctx.prev_window_addr) is None
        win = hypr.active_window()
        return not win

    if pred == "window_focused":
        hypr = getattr(ctx.client, "hypr", None)
        win = hypr.active_window() if (hypr is not None and getattr(hypr, "available", False)) else {}
        if not win or not target:
            return False
        tl = str(target).lower()
        return tl in str(win.get("class") or "").lower() or tl in str(win.get("title") or "").lower()

    if pred == "ax_node_present":
        if ctx.find_ax_matches is None:
            return False
        matches = ctx.find_ax_matches(target=target, element_id=spec.get("element_id"), app_filter=app_filter)
        return len(matches) > 0

    if pred == "ax_node_absent":
        if ctx.find_ax_matches is None:
            return False
        matches = ctx.find_ax_matches(target=target, element_id=spec.get("element_id"), app_filter=app_filter)
        return len(matches) == 0

    if pred == "ax_state_contains":
        if ctx.find_ax_matches is None:
            return False
        want_state = str(spec.get("state") or "").strip().lower()
        matches = ctx.find_ax_matches(target=target, element_id=spec.get("element_id"), app_filter=app_filter)
        return len(matches) == 1 and want_state in matches[0].states

    if pred == "ax_value_equals":
        if ctx.ax is None:
            return False
        want_val = str(spec.get("value", ""))
        rb = ctx.ax.read_editable_value(
            app_filter=app_filter, target_name=target, element_id=spec.get("element_id"), require_focused=False,
        )
        return rb.status in ("ok", "empty") and not rb.truncated and rb.value == want_val

    if pred == "ax_selected_equals":
        return _eval_ax_selected_equals(spec, ctx)

    if pred in ("file_exists", "file_exists_nonempty", "file_contains"):
        return _eval_file_predicate(pred, spec, ctx)

    if pred == "process_exited":
        return _eval_process_exited(spec)

    if pred in _DOM_PREDICATES:
        if callable(ctx.dom_provider):
            res = ctx.dom_provider(spec)
            if not inspect.isawaitable(res):
                return _eval_dom_from_state(pred, spec, res)
        return False

    return False


def evaluate_predicate_sync(
    predicate: str,
    spec: dict[str, Any],
    ctx: PredicateContext,
    *,
    depth: int = 0,
) -> bool:
    """Synchronous evaluation for non-async callers (composite depth strictly bounded <= MAX_PREDICATE_DEPTH)."""
    ok, _ = validate_predicate_spec(predicate, spec, depth=depth)
    if not ok:
        return False
    pred = normalize_predicate_name(predicate)
    if pred == "all_of":
        children = spec.get("predicates") or []
        return all(evaluate_predicate_sync(str(c.get("predicate", "")), c, ctx, depth=depth + 1) for c in children)
    if pred == "any_of":
        children = spec.get("predicates") or []
        return any(evaluate_predicate_sync(str(c.get("predicate", "")), c, ctx, depth=depth + 1) for c in children)
    return _eval_sync_leaf(pred, spec, ctx)


async def _fetch_dom_state_async(spec: dict[str, Any], ctx: PredicateContext) -> Any:
    if callable(ctx.dom_provider):
        res = ctx.dom_provider(spec)
        if inspect.isawaitable(res):
            return await res
        return res
    cdp_url = str(spec.get("cdp_url") or ctx.cdp_url or "").strip()
    if cdp_url:
        from .adapters.browser_cdp import BrowserCdpAdapter, _CDP_ERRORS
        adapter = BrowserCdpAdapter()
        try:
            snap = await adapter.snapshot_dom(cdp_url)
            return snap
        except _CDP_ERRORS as exc:
            logging.getLogger(__name__).debug("DOM predicate snapshot failed (%s)", type(exc).__name__)
            return {"ok": False}
        finally:
            await adapter.close()
    return None


async def evaluate_predicate(
    predicate: str,
    spec: dict[str, Any],
    ctx: PredicateContext,
    *,
    depth: int = 0,
) -> bool:
    """Full async evaluation supporting AX, Window, DOM/CDP, Filesystem, Process, Clipboard, and all_of/any_of."""
    ok, _ = validate_predicate_spec(predicate, spec, depth=depth)
    if not ok:
        return False
    pred = normalize_predicate_name(predicate)

    if pred == "all_of":
        children = spec.get("predicates") or []
        for c in children:
            if not await evaluate_predicate(str(c.get("predicate", "")), c, ctx, depth=depth + 1):
                return False
        return True

    if pred == "any_of":
        children = spec.get("predicates") or []
        for c in children:
            if await evaluate_predicate(str(c.get("predicate", "")), c, ctx, depth=depth + 1):
                return True
        return False

    if pred in _DOM_PREDICATES:
        dom_state = await _fetch_dom_state_async(spec, ctx)
        return _eval_dom_from_state(pred, spec, dom_state)

    if pred == "clipboard_contains":
        needle = str(spec.get("text") if "text" in spec else spec.get("value", ""))
        if not needle or ctx.client is None:
            return False
        clip_fn = getattr(ctx.client, "clipboard_get", None)
        if not callable(clip_fn):
            return False
        try:
            val = clip_fn()
            if inspect.isawaitable(val):
                val = await val
            return isinstance(val, str) and (needle in val)
        except (
            OSError,
            subprocess.SubprocessError,
            UnicodeDecodeError,
            RuntimeError,
            TimeoutError,
            ValueError,
            TypeError,
            AttributeError,
        ) as exc:
            logging.getLogger(__name__).debug("Clipboard predicate unavailable (%s)", type(exc).__name__)
            return False

    return _eval_sync_leaf(pred, spec, ctx)
