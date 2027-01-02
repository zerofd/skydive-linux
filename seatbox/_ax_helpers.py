"""AT-SPI2 role constants, dataclasses, and low-level PyGObject interface wrappers."""
from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

_log = logging.getLogger("seatbox.ax_tree")

PROTECTED_ROLES: frozenset[str] = frozenset({"password text"})
PROTECTED_STATES: frozenset[str] = frozenset({"protected", "secret"})
EDITABLE_ROLES: frozenset[str] = frozenset({"entry", "text", "spin button", "combo box", "password text"})
TOGGLE_ROLES: frozenset[str] = frozenset({"check box", "toggle button", "radio button", "check menu item", "switch"})
SELECTION_ROLES: frozenset[str] = frozenset({"combo box", "list", "list box", "menu", "tree", "page tab list"})
VALUE_ROLES: frozenset[str] = frozenset({"slider", "spin button", "scroll bar"})


@dataclass
class SemanticActionResult:
    """Result of a direct AT-SPI2 semantic mutation (EditableText, Action, Selection, Value, Component)."""

    status: str  # "verified" | "ok" | "protected" | "blocked" | "absent" | "ambiguous" | "unsupported" | "unavailable" | "failed"
    ok: bool = False
    route: str = ""
    role: str = ""
    name: str = ""
    match_count: int = 0
    error: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReadbackResult:
    """Exact untrimmed local readback for an editable accessibility control."""

    status: str  # "ok" | "empty" | "protected" | "inaccessible" | "truncated" | "absent" | "ambiguous" | "unavailable"
    value: str | None = None
    char_count: int = 0
    truncated: bool = False
    focused: bool = False
    editable: bool = False
    role: str = ""
    name: str = ""
    bounds: tuple[int, int, int, int] | None = None
    bounds_valid: bool = False
    match_count: int = 1
    error: str = ""


@dataclass
class AXNode:
    elem_id: int
    native_key: str
    role: str
    name: str
    value: str
    states: tuple[str, ...]
    bounds: tuple[int, int, int, int] | None  # x, y, w, h
    depth: int
    raw_value: str | None = None
    protected: bool = False
    bounds_valid: bool = True

    def center(self) -> tuple[int, int] | None:
        if not self.bounds or not self.bounds_valid:
            return None
        x, y, w, h = self.bounds
        if w <= 0 or h <= 0:
            return None
        return (x + w // 2, y + h // 2)

    def render_line(self) -> str:
        indent = "  " * min(self.depth, 8)
        parts = [f"[{self.elem_id}] {self.role}"]
        if self.name:
            parts.append(f'"{self.name[:80]}"')
        if self.protected:
            parts.append("val=<protected>")
        elif self.value and self.value != self.name:
            parts.append(f"val={self.value[:60]!r}")
        if self.states:
            parts.append(f"({','.join(self.states)})")
        if self.bounds:
            x, y, w, h = self.bounds
            parts.append(f"@{x},{y},{w}x{h}")
        return indent + " ".join(parts)

    def signature(self) -> tuple:
        return (self.role, self.name, "<protected>" if self.protected else self.value, self.states, self.bounds)


INTERESTING_ROLES = {
    "button", "push button", "toggle button", "check box", "radio button", "check menu item", "switch", "menu item",
    "menu", "menu bar", "text", "entry", "password text", "combo box",
    "link", "page tab", "page tab list", "list", "list box", "list item", "table cell", "tree", "tree item", "slider",
    "spin button", "heading", "label", "frame", "dialog", "alert",
    "document web", "tool bar", "scroll bar", "icon", "image",
}

ACTIONABLE_ROLES = {
    "button", "push button", "toggle button", "check box", "radio button", "check menu item", "switch",
    "menu item", "link", "page tab", "list item", "tree item", "combo box",
}

KEEP_STATES = {
    "focused", "selected", "checked", "expanded", "collapsed",
    "editable", "sensitive", "active", "pressed", "disabled",
    "protected", "secret", "showing", "visible",
}


def _is_protected(role: str, states: tuple[str, ...] | list[str]) -> bool:
    if role.lower() in PROTECTED_ROLES:
        return True
    return any(s.lower() in PROTECTED_STATES for s in states)


def _load_atspi() -> tuple[Any | None, str]:
    try:
        import gi

        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi
        return Atspi, ""
    except (ImportError, ValueError, RuntimeError, OSError) as exc:
        return None, str(exc)


def _iter_atspi_apps(desktop: Any, app_filter: str | None) -> Iterator[tuple[str, Any]]:
    n_apps = desktop.get_child_count()
    for i in range(n_apps):
        app = desktop.get_child_at_index(i)
        if not app:
            continue
        aname = (app.get_name() or "").strip()
        if app_filter and app_filter.lower() not in aname.lower():
            continue
        yield aname, app


def _extract_atspi_bounds(atspi_mod: Any, acc: Any, label: str = "") -> tuple[int, int, int, int] | None:
    try:
        ci = acc.get_component_iface()
        if ci:
            ext = ci.get_extents(atspi_mod.CoordType.SCREEN)
            if ext.width > 0 and ext.height > 0:
                return (int(ext.x), int(ext.y), int(ext.width), int(ext.height))
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _log.debug("AT-SPI component iface failed at %s: %s", label, exc)
    return None


def _read_atspi_text(atspi_mod: Any, text_iface: Any, max_chars: int = 65536) -> tuple[str, int, bool]:
    """Read exact untrimmed text using explicit Atspi.Text.get_text to avoid PyGObject dispatch bug."""
    nch = int(text_iface.get_character_count())
    if nch <= 0:
        return "", 0, False
    truncated = nch > max_chars
    limit = min(nch, max_chars)
    text_cls = getattr(atspi_mod, "Text", None)
    get_text_fn = getattr(text_cls, "get_text", None) if text_cls is not None else None
    raw = get_text_fn(text_iface, 0, limit) if callable(get_text_fn) else text_iface.get_text(0, limit)
    return ("" if raw is None else str(raw)), nch, truncated


def _set_atspi_editable_text(atspi_mod: Any, edit_iface: Any, value: str) -> bool:
    """Invoke explicit Atspi.EditableText.set_text_contents to avoid PyGObject dispatch quirks."""
    et_cls = getattr(atspi_mod, "EditableText", None)
    fn = getattr(et_cls, "set_text_contents", None) if et_cls is not None else None
    res = fn(edit_iface, value) if callable(fn) else edit_iface.set_text_contents(value)
    return bool(res)


def _do_atspi_default_action(atspi_mod: Any, action_iface: Any) -> bool:
    """Invoke explicit Atspi.Action.do_action preferring primary interactive actions over index 0."""
    act_cls = getattr(atspi_mod, "Action", None)
    n_fn = getattr(act_cls, "get_n_actions", None) if act_cls is not None else None
    n_actions = int(n_fn(action_iface) if callable(n_fn) else action_iface.get_n_actions())
    if n_actions <= 0:
        return False
    chosen_idx = 0
    if n_actions > 1:
        name_fn = None
        use_cls = False
        for attr in ("get_name", "get_action_name"):
            cand = getattr(act_cls, attr, None) if act_cls is not None else None
            if callable(cand):
                name_fn = cand
                use_cls = True
                break
            cand_inst = getattr(action_iface, attr, None)
            if callable(cand_inst):
                name_fn = cand_inst
                use_cls = False
                break
        if callable(name_fn):
            preferred = ("toggle", "click", "press", "activate", "open")
            names: list[str] = []
            for idx in range(min(n_actions, 16)):
                try:
                    raw_name = name_fn(action_iface, idx) if use_cls else name_fn(idx)
                    names.append(str(raw_name or "").strip().lower())
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    names.append("")
            for pref in preferred:
                if pref in names:
                    chosen_idx = names.index(pref)
                    break
    do_fn = getattr(act_cls, "do_action", None) if act_cls is not None else None
    res = do_fn(action_iface, chosen_idx) if callable(do_fn) else action_iface.do_action(chosen_idx)
    return bool(res)


def _select_atspi_child(atspi_mod: Any, sel_iface: Any, child_index: int) -> bool:
    """Invoke explicit Atspi.Selection.select_child to avoid PyGObject dispatch quirks."""
    sel_cls = getattr(atspi_mod, "Selection", None)
    fn = getattr(sel_cls, "select_child", None) if sel_cls is not None else None
    res = fn(sel_iface, int(child_index)) if callable(fn) else sel_iface.select_child(int(child_index))
    return bool(res)


def _is_atspi_child_selected(atspi_mod: Any, sel_iface: Any, child_index: int) -> bool:
    """Query explicit Atspi.Selection.is_child_selected."""
    sel_cls = getattr(atspi_mod, "Selection", None)
    fn = getattr(sel_cls, "is_child_selected", None) if sel_cls is not None else None
    res = fn(sel_iface, int(child_index)) if callable(fn) else sel_iface.is_child_selected(int(child_index))
    return bool(res)


def _get_atspi_value_bounds(atspi_mod: Any, val_iface: Any) -> tuple[float, float, float]:
    """Read (min, max, current) via explicit Atspi.Value interface methods."""
    val_cls = getattr(atspi_mod, "Value", None)
    min_fn = getattr(val_cls, "get_minimum_value", None) if val_cls is not None else None
    max_fn = getattr(val_cls, "get_maximum_value", None) if val_cls is not None else None
    cur_fn = getattr(val_cls, "get_current_value", None) if val_cls is not None else None
    min_v = float(min_fn(val_iface) if callable(min_fn) else val_iface.get_minimum_value())
    max_v = float(max_fn(val_iface) if callable(max_fn) else val_iface.get_maximum_value())
    cur_v = float(cur_fn(val_iface) if callable(cur_fn) else val_iface.get_current_value())
    return min_v, max_v, cur_v


def _set_atspi_current_value(atspi_mod: Any, val_iface: Any, value: float) -> bool:
    """Write numeric value via explicit Atspi.Value.set_current_value."""
    val_cls = getattr(atspi_mod, "Value", None)
    fn = getattr(val_cls, "set_current_value", None) if val_cls is not None else None
    res = fn(val_iface, float(value)) if callable(fn) else val_iface.set_current_value(float(value))
    return bool(res)


def _grab_atspi_focus(atspi_mod: Any, comp_iface: Any) -> bool:
    """Focus accessible control via explicit Atspi.Component.grab_focus."""
    comp_cls = getattr(atspi_mod, "Component", None)
    fn = getattr(comp_cls, "grab_focus", None) if comp_cls is not None else None
    res = fn(comp_iface) if callable(fn) else comp_iface.grab_focus()
    return bool(res)


def _clear_atspi_cache(acc: Any) -> None:
    """Invalidate libatspi client-side state cache so post-mutation readback fetches fresh D-Bus state."""
    for meth in ("clear_cache_single", "clear_cache"):
        fn = getattr(acc, meth, None)
        if callable(fn):
            try:
                fn()
                return
            except (AttributeError, RuntimeError, TypeError, ValueError):
                continue


def _read_states(acc: Any, *, fresh: bool = False) -> list[str]:
    if fresh:
        _clear_atspi_cache(acc)
    states_set = acc.get_state_set()
    return [st.value_nick.lower() for st in states_set.get_states()] if states_set else []


def _is_disabled(role: str, states: list[str]) -> bool:
    if "disabled" in states:
        return True
    if "sensitive" not in states and role in (
        "button", "push button", "toggle button", "check box", "radio button",
        "check menu item", "switch", "menu item", "slider", "spin button", "combo box",
    ):
        return True
    return False


def _detect_degenerate_origin(bounds_list: list[tuple[int, int, int, int] | None]) -> bool:
    """Detect Sway/GTK AT-SPI sessions where every control reports origin (0, 0)."""
    non_null = [b for b in bounds_list if b is not None and b[2] > 0 and b[3] > 0]
    if len(non_null) < 2:
        return False
    return all(b[0] == 0 and b[1] == 0 for b in non_null)


def _node_to_readback(node: AXNode, *, require_focused: bool) -> ReadbackResult:
    focused = "focused" in node.states
    editable = ("editable" in node.states) or (node.role.lower() in EDITABLE_ROLES)
    if node.protected:
        return ReadbackResult(
            status="protected", value=None, focused=focused, editable=editable,
            role=node.role, name=node.name, bounds=node.bounds, bounds_valid=node.bounds_valid,
        )
    if not editable:
        return ReadbackResult(
            status="inaccessible", value=None, focused=focused, editable=False,
            role=node.role, name=node.name, bounds=node.bounds, bounds_valid=node.bounds_valid,
            error="not_editable",
        )
    val = "" if node.raw_value is None else node.raw_value
    return ReadbackResult(
        status="empty" if val == "" else "ok",
        value=val,
        char_count=len(val),
        focused=focused,
        editable=True,
        role=node.role,
        name=node.name,
        bounds=node.bounds,
        bounds_valid=node.bounds_valid,
    )


def _read_editable_candidate(
    atspi_mod: Any,
    acc: Any,
    role: str,
    name: str,
    states: list[str],
    bounds: tuple[int, int, int, int] | None,
    max_chars: int,
) -> ReadbackResult:
    focused = "focused" in states
    if _is_protected(role, states):
        return ReadbackResult(
            status="protected", value=None, focused=focused, editable=True,
            role=role, name=name, bounds=bounds,
        )
    try:
        ti = acc.get_text_iface()
        if ti is None:
            return ReadbackResult(
                status="inaccessible", focused=focused, editable=True,
                role=role, name=name, bounds=bounds, error="no_text_interface",
            )
        val, nch, truncated = _read_atspi_text(atspi_mod, ti, max_chars=max_chars)
        st_label = "truncated" if truncated else ("empty" if nch == 0 else "ok")
        return ReadbackResult(
            status=st_label, value=val, char_count=nch, truncated=truncated,
            focused=focused, editable=True, role=role, name=name, bounds=bounds,
        )
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _log.debug("AT-SPI editable readback failed for %s: %s", name, exc)
        return ReadbackResult(
            status="inaccessible", focused=focused, editable=True,
            role=role, name=name, bounds=bounds, error=str(exc),
        )
