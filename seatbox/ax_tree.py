"""AT-SPI2 + Hyprland Accessibility Tree extractor with stable compact element IDs,
structural diffing, and exact untrimmed local text readback.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from ._ax_helpers import (
    ACTIONABLE_ROLES,
    EDITABLE_ROLES,
    INTERESTING_ROLES,
    KEEP_STATES,
    PROTECTED_ROLES as PROTECTED_ROLES,
    PROTECTED_STATES as PROTECTED_STATES,
    SELECTION_ROLES,
    TOGGLE_ROLES,
    VALUE_ROLES,
    AXNode,
    ReadbackResult,
    SemanticActionResult,
    _clear_atspi_cache as _clear_atspi_cache,
    _detect_degenerate_origin,
    _do_atspi_default_action,
    _extract_atspi_bounds,
    _get_atspi_value_bounds,
    _grab_atspi_focus,
    _is_atspi_child_selected,
    _is_disabled,
    _is_protected,
    _iter_atspi_apps,
    _load_atspi,
    _node_to_readback,
    _read_atspi_text,
    _read_editable_candidate,
    _read_states,
    _select_atspi_child,
    _set_atspi_current_value,
    _set_atspi_editable_text,
)

_log = logging.getLogger(__name__)


class AXTreeDiffer:
    """Maintains stable compact decimal IDs, structural diffs, and exact local readback."""

    def __init__(self, max_nodes: int = 500, max_depth: int = 16, max_children: int = 120) -> None:
        self.max_nodes = max_nodes
        self.max_depth = max_depth
        self.max_children = max_children
        self._native_to_id: dict[str, int] = {}
        self._id_to_node: dict[int, AXNode] = {}
        self._next_id: int = 1
        self._prev_snapshot: dict[int, AXNode] = {}
        self.revision: int = 0
        self._exact_reader: Callable[..., ReadbackResult] | None = None
        self._snapshot_provider: Callable[..., dict[str, Any]] | None = None
        self._editable_writer: Callable[..., SemanticActionResult] | None = None
        self._action_invoker: Callable[..., SemanticActionResult] | None = None
        self._desktop_provider: Callable[[], tuple[Any, Any]] | None = None

    def set_desktop_provider(self, provider: Callable[[], tuple[Any, Any]] | None) -> None:
        """Inject a mock (atspi_mod, desktop) provider for deterministic AT-SPI tree testing."""
        self._desktop_provider = provider

    def _get_atspi_desktop(self) -> tuple[Any | None, Any | None, str]:
        if self._desktop_provider is not None:
            mod, desk = self._desktop_provider()
            if mod is None or desk is None:
                return None, None, "atspi_desktop_unavailable"
            return mod, desk, ""
        atspi_mod, err = _load_atspi()
        if atspi_mod is None:
            return None, None, f"atspi_unavailable: {err}"
        desktop = atspi_mod.get_desktop(0)
        if not desktop:
            return None, None, "atspi_desktop_unavailable"
        return atspi_mod, desktop, ""

    def set_exact_reader(self, reader: Callable[..., ReadbackResult] | None) -> None:
        """Inject a local exact-readback function (used by fixtures and custom app adapters)."""
        self._exact_reader = reader

    def set_snapshot_provider(self, provider: Callable[..., dict[str, Any]] | None) -> None:
        """Inject a snapshot provider for headless fixtures and custom desktop adapters."""
        self._snapshot_provider = provider

    def set_editable_writer(self, writer: Callable[..., SemanticActionResult] | None) -> None:
        """Inject a direct EditableText writer for fixtures and custom app adapters."""
        self._editable_writer = writer

    def set_action_invoker(self, invoker: Callable[..., SemanticActionResult] | None) -> None:
        """Inject a direct Action.do_action invoker for fixtures and custom app adapters."""
        self._action_invoker = invoker

    def _alloc_id(self, native_key: str) -> int:
        if native_key in self._native_to_id:
            return self._native_to_id[native_key]
        eid = self._next_id
        self._next_id += 1
        self._native_to_id[native_key] = eid
        return eid

    def get_element(self, elem_id: int) -> AXNode | None:
        return self._id_to_node.get(elem_id)

    def all_nodes(self) -> list[AXNode]:
        return list(self._id_to_node.values())

    def reset(self) -> None:
        self._native_to_id.clear()
        self._id_to_node.clear()
        self._prev_snapshot.clear()
        self._next_id = 1
        self.revision = 0

    def ingest_nodes(self, raw_nodes: list[dict[str, Any]], disable_diff: bool = False, *, truncated: bool = False) -> dict[str, Any]:
        """Ingest raw node dicts, assign stable IDs, and return full render or structural diff."""
        was_truncated = truncated or len(raw_nodes) > self.max_nodes
        sliced = raw_nodes[: self.max_nodes]
        bounds_list = [tuple(r["bounds"]) if r.get("bounds") else None for r in sliced]
        degenerate_origins = _detect_degenerate_origin(bounds_list)
        current: dict[int, AXNode] = {}
        ordered: list[AXNode] = []

        for r, bnd in zip(sliced, bounds_list, strict=True):
            nk = str(r["native_key"])
            eid = self._alloc_id(nk)
            role = str(r.get("role", ""))
            states = tuple(sorted(str(s).lower() for s in r.get("states", ())))
            prot = bool(r.get("protected")) or _is_protected(role, states)
            raw_val_in = r.get("raw_value", r.get("value", ""))
            raw_val = None if prot else ("" if raw_val_in is None else str(raw_val_in))
            disp_val = "" if raw_val is None else raw_val.strip()
            b_valid = bool(bnd and bnd[2] > 0 and bnd[3] > 0 and not degenerate_origins)
            node = AXNode(
                elem_id=eid, native_key=nk, role=role,
                name=str(r.get("name", "")).strip(), value=disp_val,
                states=states, bounds=bnd, depth=int(r.get("depth", 0)),
                raw_value=raw_val, protected=prot, bounds_valid=b_valid,
            )
            current[eid] = node
            ordered.append(node)

        self._id_to_node = current
        self.revision += 1
        out = self._diff_or_full(current, ordered, disable_diff=disable_diff, bounds_valid=not degenerate_origins)
        out["truncated"] = was_truncated
        return out

    def _diff_or_full(
        self,
        current: dict[int, AXNode],
        ordered: list[AXNode],
        *,
        disable_diff: bool,
        bounds_valid: bool,
    ) -> dict[str, Any]:
        if disable_diff or not self._prev_snapshot:
            self._prev_snapshot = dict(current)
            return {
                "mode": "full", "revision": self.revision, "bounds_valid": bounds_valid,
                "count": len(ordered), "text": "\n".join(n.render_line() for n in ordered),
            }

        prev = self._prev_snapshot
        added = [n for eid, n in current.items() if eid not in prev]
        removed = [eid for eid in prev if eid not in current]
        changed = [n for eid, n in current.items() if eid in prev and prev[eid].signature() != n.signature()]
        self._prev_snapshot = dict(current)

        if not added and not removed and not changed:
            return {
                "mode": "diff", "revision": self.revision, "bounds_valid": bounds_valid,
                "unchanged": True, "count": len(ordered), "text": "(AX tree unchanged)",
            }

        lines: list[str] = []
        if added:
            lines.append("+ ADDED:")
            lines.extend("  " + n.render_line() for n in added)
        if changed:
            lines.append("~ CHANGED:")
            lines.extend("  " + n.render_line() for n in changed)
        if removed:
            lines.append("- REMOVED IDs: " + ",".join(str(x) for x in removed[:40]))
        return {
            "mode": "diff", "revision": self.revision, "bounds_valid": bounds_valid,
            "unchanged": False, "added": len(added), "changed": len(changed),
            "removed": len(removed), "count": len(ordered), "text": "\n".join(lines),
        }

    def read_from_snapshot(
        self,
        *,
        target_name: str | None = None,
        element_id: int | None = None,
        require_focused: bool = False,
    ) -> ReadbackResult:
        """Read exact untrimmed value from the latest ingested AX snapshot."""
        nodes = list(self._id_to_node.values())
        if element_id is not None:
            node = self._id_to_node.get(int(element_id))
            matches = [node] if node is not None else []
        elif target_name:
            tl = target_name.strip().lower()
            editable_nodes = [n for n in nodes if n.role.lower() in EDITABLE_ROLES or "editable" in n.states]
            matches = [n for n in editable_nodes if n.name.lower() == tl] or [n for n in editable_nodes if tl in n.name.lower()]
        else:
            matches = [n for n in nodes if "focused" in n.states and (n.role.lower() in EDITABLE_ROLES or "editable" in n.states)]

        if not matches:
            return ReadbackResult(status="absent", match_count=0, error="target_not_found")
        if len(matches) > 1:
            return ReadbackResult(status="ambiguous", match_count=len(matches), error="multiple_matching_targets")
        assert matches[0] is not None
        return _node_to_readback(matches[0], require_focused=require_focused)

    def read_editable_value(
        self,
        *,
        app_filter: str | None = None,
        target_name: str | None = None,
        element_id: int | None = None,
        require_focused: bool = True,
        max_chars: int = 65536,
    ) -> ReadbackResult:
        """Perform a fresh exact local readback of an editable field via AT-SPI2 (or injected reader)."""
        if self._exact_reader is not None:
            return self._exact_reader(
                app_filter=app_filter, target_name=target_name, element_id=element_id,
                require_focused=require_focused, max_chars=max_chars,
            )

        atspi_mod, desktop, derr = self._get_atspi_desktop()
        if atspi_mod is None or desktop is None:
            return ReadbackResult(status="unavailable", error=derr)

        target_native_key: str | None = None
        if element_id is not None:
            known = self._id_to_node.get(int(element_id))
            if known is None:
                return ReadbackResult(status="absent", match_count=0, error=f"element_id_not_found:{element_id}")
            target_native_key = known.native_key

        candidates: list[ReadbackResult] = []
        exact_candidates: list[ReadbackResult] = []
        all_bounds: list[tuple[int, int, int, int] | None] = []
        tl = target_name.strip().lower() if target_name else ""

        def walk(acc: Any, path: str, depth: int) -> None:
            if depth > self.max_depth or acc is None or len(candidates) >= 128:
                return
            try:
                role = (acc.get_role_name() or "").lower()
                name = (acc.get_name() or "").strip()
                native_key = f"{path}:{role}:{name[:32]}"
                states_set = acc.get_state_set()
                states = [st.value_nick.lower() for st in states_set.get_states()] if states_set else []
                bounds = _extract_atspi_bounds(atspi_mod, acc, name)
                if bounds:
                    all_bounds.append(bounds)
                editable = ("editable" in states) or (role in EDITABLE_ROLES)
                if target_native_key is not None:
                    if native_key == target_native_key:
                        if editable:
                            cand = _read_editable_candidate(atspi_mod, acc, role, name, states, bounds, max_chars)
                        else:
                            cand = ReadbackResult(
                                status="inaccessible", focused=("focused" in states), editable=False,
                                role=role, name=name, bounds=bounds, error="not_editable",
                            )
                        exact_candidates.append(cand)
                        candidates.append(cand)
                        return
                elif editable:
                    nl = name.lower()
                    if tl:
                        if nl == tl:
                            cand = _read_editable_candidate(atspi_mod, acc, role, name, states, bounds, max_chars)
                            exact_candidates.append(cand)
                            candidates.append(cand)
                        elif tl in nl:
                            candidates.append(_read_editable_candidate(atspi_mod, acc, role, name, states, bounds, max_chars))
                    elif "focused" in states or not require_focused:
                        candidates.append(_read_editable_candidate(atspi_mod, acc, role, name, states, bounds, max_chars))
                for idx in range(min(acc.get_child_count(), self.max_children)):
                    walk(acc.get_child_at_index(idx), f"{path}/{idx}", depth + 1)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _log.debug("AT-SPI editable walk failed at depth %d: %s", depth, exc)

        for aname, app in _iter_atspi_apps(desktop, app_filter):
            walk(app, f"app[{aname}]", 0)

        if exact_candidates:
            candidates = exact_candidates

        self.revision += 1
        if not candidates:
            return ReadbackResult(status="absent", match_count=0, error="no_matching_editable_node")
        if len(candidates) > 1:
            focused_only = [c for c in candidates if c.focused]
            if len(focused_only) == 1 and not target_name:
                candidates = focused_only
            else:
                return ReadbackResult(status="ambiguous", match_count=len(candidates), error="multiple_matching_editable_nodes")

        chosen = candidates[0]
        degenerate = _detect_degenerate_origin(all_bounds)
        chosen.bounds_valid = bool(chosen.bounds and chosen.bounds[2] > 0 and chosen.bounds[3] > 0 and not degenerate)
        return chosen

    def set_editable_text(
        self,
        *,
        value: str,
        app_filter: str | None = None,
        target_name: str | None = None,
        element_id: int | None = None,
        require_focused: bool = True,
    ) -> SemanticActionResult:
        """Directly replace editable field text via Atspi.EditableText.set_text_contents (zero clipboard/keys)."""
        if self._editable_writer is not None:
            return self._editable_writer(
                value=value, app_filter=app_filter, target_name=target_name,
                element_id=element_id, require_focused=require_focused,
            )
        if self._exact_reader is not None:
            return SemanticActionResult(
                status="unsupported", ok=False, error="no_editable_writer_for_custom_reader",
            )

        atspi_mod, desktop, derr = self._get_atspi_desktop()
        if atspi_mod is None or desktop is None:
            return SemanticActionResult(status="unavailable", ok=False, error=derr)

        target_native_key: str | None = None
        if element_id is not None:
            known = self._id_to_node.get(int(element_id))
            if known is None:
                return SemanticActionResult(status="absent", ok=False, error=f"element_id_not_found:{element_id}")
            target_native_key = known.native_key

        matches: list[tuple[Any, str, str, list[str]]] = []
        exact_matches: list[tuple[Any, str, str, list[str]]] = []
        tl = target_name.strip().lower() if target_name else ""

        def walk(acc: Any, path: str, depth: int) -> None:
            if depth > self.max_depth or acc is None or len(matches) >= 128:
                return
            try:
                role = (acc.get_role_name() or "").lower()
                name = (acc.get_name() or "").strip()
                native_key = f"{path}:{role}:{name[:32]}"
                states_set = acc.get_state_set()
                states = [st.value_nick.lower() for st in states_set.get_states()] if states_set else []
                editable = ("editable" in states) or (role in EDITABLE_ROLES)
                if target_native_key is not None:
                    if native_key == target_native_key:
                        entry = (acc, role, name, states)
                        exact_matches.append(entry)
                        matches.append(entry)
                        return
                elif editable:
                    nl = name.lower()
                    if tl:
                        if nl == tl:
                            entry = (acc, role, name, states)
                            exact_matches.append(entry)
                            matches.append(entry)
                        elif tl in nl:
                            matches.append((acc, role, name, states))
                    elif "focused" in states or not require_focused:
                        matches.append((acc, role, name, states))
                for idx in range(min(acc.get_child_count(), self.max_children)):
                    walk(acc.get_child_at_index(idx), f"{path}/{idx}", depth + 1)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _log.debug("AT-SPI editable write walk failed at depth %d: %s", depth, exc)

        for aname, app in _iter_atspi_apps(desktop, app_filter):
            walk(app, f"app[{aname}]", 0)

        if exact_matches:
            matches = exact_matches
        if not matches:
            return SemanticActionResult(status="absent", ok=False, match_count=0, error="no_matching_editable_node")
        if len(matches) > 1:
            focused_only = [m for m in matches if "focused" in m[3]]
            if len(focused_only) == 1 and not target_name:
                matches = focused_only
            else:
                return SemanticActionResult(
                    status="ambiguous", ok=False, match_count=len(matches), error="multiple_matching_editable_nodes",
                )

        acc, role, name, states = matches[0]
        if _is_protected(role, states):
            return SemanticActionResult(status="protected", ok=False, role=role, name=name, match_count=1, error="protected_field")
        if "disabled" in states:
            return SemanticActionResult(status="blocked", ok=False, role=role, name=name, match_count=1, error="target_disabled")
        editable = ("editable" in states) or (role in EDITABLE_ROLES)
        if not editable:
            return SemanticActionResult(status="unsupported", ok=False, role=role, name=name, match_count=1, error="not_editable")
        if require_focused and "focused" not in states:
            return SemanticActionResult(status="blocked", ok=False, role=role, name=name, match_count=1, error="target_not_focused")
        try:
            eti = acc.get_editable_text_iface()
            if eti is None:
                return SemanticActionResult(status="unsupported", ok=False, role=role, name=name, match_count=1, error="no_editable_text_interface")
            applied = _set_atspi_editable_text(atspi_mod, eti, value)
            if not applied:
                return SemanticActionResult(status="unsupported", ok=False, role=role, name=name, match_count=1, error="set_text_contents_returned_false")
            self.revision += 1
            return SemanticActionResult(
                status="ok", ok=True, route="atspi_editable_text", role=role, name=name, match_count=1,
            )
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            _log.debug("AT-SPI set_text_contents failed for %s: %s", name, exc)
            return SemanticActionResult(status="unsupported", ok=False, role=role, name=name, match_count=1, error=str(exc))

    def do_default_action(
        self,
        *,
        app_filter: str | None = None,
        target_name: str | None = None,
        element_id: int | None = None,
    ) -> SemanticActionResult:
        """Directly trigger an AT-SPI2 control's default action via Atspi.Action.do_action(iface, 0)."""
        if self._action_invoker is not None:
            return self._action_invoker(app_filter=app_filter, target_name=target_name, element_id=element_id)
        if self._snapshot_provider is not None:
            return SemanticActionResult(
                status="unsupported", ok=False, error="no_action_invoker_for_custom_provider",
            )

        atspi_mod, desktop, derr = self._get_atspi_desktop()
        if atspi_mod is None or desktop is None:
            return SemanticActionResult(status="unavailable", ok=False, error=derr)

        target_native_key: str | None = None
        if element_id is not None:
            known = self._id_to_node.get(int(element_id))
            if known is None:
                return SemanticActionResult(status="absent", ok=False, error=f"element_id_not_found:{element_id}")
            target_native_key = known.native_key

        tl = target_name.strip().lower() if target_name else ""
        if target_native_key is None and not tl:
            return SemanticActionResult(status="failed", ok=False, error="do_default_action requires target_name or element_id")

        matches: list[tuple[Any, str, str, list[str]]] = []
        exact_matches: list[tuple[Any, str, str, list[str]]] = []

        def walk(acc: Any, path: str, depth: int) -> None:
            if depth > self.max_depth or acc is None or len(matches) >= 128:
                return
            try:
                role = (acc.get_role_name() or "").lower()
                name = (acc.get_name() or "").strip()
                native_key = f"{path}:{role}:{name[:32]}"
                states_set = acc.get_state_set()
                states = [st.value_nick.lower() for st in states_set.get_states()] if states_set else []
                if target_native_key is not None:
                    if native_key == target_native_key:
                        entry = (acc, role, name, states)
                        exact_matches.append(entry)
                        matches.append(entry)
                        return
                elif role in INTERESTING_ROLES and name:
                    nl = name.lower()
                    if nl == tl:
                        entry = (acc, role, name, states)
                        exact_matches.append(entry)
                        matches.append(entry)
                    elif tl in nl:
                        matches.append((acc, role, name, states))
                for idx in range(min(acc.get_child_count(), self.max_children)):
                    walk(acc.get_child_at_index(idx), f"{path}/{idx}", depth + 1)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _log.debug("AT-SPI action walk failed at depth %d: %s", depth, exc)

        for aname, app in _iter_atspi_apps(desktop, app_filter):
            walk(app, f"app[{aname}]", 0)

        if exact_matches:
            matches = exact_matches
        if len(matches) > 1:
            actionable = [m for m in matches if m[1] in ACTIONABLE_ROLES]
            if actionable:
                matches = actionable
        if not matches:
            return SemanticActionResult(status="absent", ok=False, match_count=0, error=f"target_absent:{target_name or element_id}")
        if len(matches) > 1:
            return SemanticActionResult(
                status="ambiguous", ok=False, match_count=len(matches), error=f"target_ambiguous:{target_name}",
            )

        acc, role, name, states = matches[0]
        if "disabled" in states or ("sensitive" not in states and role in ("button", "push button", "toggle button", "check box", "menu item")):
            return SemanticActionResult(status="blocked", ok=False, role=role, name=name, match_count=1, error=f"target_disabled:{name}")
        try:
            ai = acc.get_action_iface()
            if ai is None:
                return SemanticActionResult(status="unsupported", ok=False, role=role, name=name, match_count=1, error="no_action_interface")
            if not _do_atspi_default_action(atspi_mod, ai):
                return SemanticActionResult(status="unsupported", ok=False, role=role, name=name, match_count=1, error="do_action_returned_false")
            self.revision += 1
            return SemanticActionResult(
                status="ok", ok=True, route="atspi_action", role=role, name=name, match_count=1,
            )
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            _log.debug("AT-SPI do_action failed for %s: %s", name, exc)
            return SemanticActionResult(status="unsupported", ok=False, role=role, name=name, match_count=1, error=str(exc))

    def _find_matching_nodes(
        self,
        desktop: Any,
        *,
        app_filter: str | None,
        target_name: str | None,
        element_id: int | None,
        preferred_roles: frozenset[str] | set[str],
    ) -> tuple[list[tuple[Any, str, str, list[str]]], SemanticActionResult | None]:
        target_native_key: str | None = None
        if element_id is not None:
            known = self._id_to_node.get(int(element_id))
            if known is None:
                return [], SemanticActionResult(status="absent", ok=False, error=f"element_id_not_found:{element_id}")
            target_native_key = known.native_key

        tl = target_name.strip().lower() if target_name else ""
        matches: list[tuple[Any, str, str, list[str]]] = []
        exact_matches: list[tuple[Any, str, str, list[str]]] = []

        def walk(acc: Any, path: str, depth: int) -> None:
            if depth > self.max_depth or acc is None or len(matches) >= 128:
                return
            try:
                role = (acc.get_role_name() or "").lower()
                name = (acc.get_name() or "").strip()
                native_key = f"{path}:{role}:{name[:32]}"
                states = _read_states(acc)
                if target_native_key is not None:
                    if native_key == target_native_key:
                        entry = (acc, role, name, states)
                        exact_matches.append(entry)
                        matches.append(entry)
                        return
                elif tl:
                    if role in INTERESTING_ROLES or role in preferred_roles:
                        nl = name.lower()
                        if nl == tl:
                            entry = (acc, role, name, states)
                            exact_matches.append(entry)
                            matches.append(entry)
                        elif tl in nl:
                            matches.append((acc, role, name, states))
                elif role in preferred_roles:
                    matches.append((acc, role, name, states))
                for idx in range(min(acc.get_child_count(), self.max_children)):
                    walk(acc.get_child_at_index(idx), f"{path}/{idx}", depth + 1)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _log.debug("AT-SPI semantic walk failed at depth %d: %s", depth, exc)

        for aname, app in _iter_atspi_apps(desktop, app_filter):
            walk(app, f"app[{aname}]", 0)

        if exact_matches:
            matches = exact_matches
        if len(matches) > 1 and preferred_roles:
            pref = [m for m in matches if m[1] in preferred_roles]
            if pref:
                matches = pref
        if not matches:
            return [], SemanticActionResult(status="absent", ok=False, match_count=0, error=f"target_absent:{target_name or element_id or 'control'}")
        if len(matches) > 1:
            return [], SemanticActionResult(status="ambiguous", ok=False, match_count=len(matches), error=f"target_ambiguous:{target_name or 'control'}")
        return matches, None

    def _resolve_control(
        self,
        *,
        app_filter: str | None,
        target_name: str | None,
        element_id: int | None,
        preferred_roles: frozenset[str] | set[str],
        block_protected: bool = True,
    ) -> tuple[Any, Any, str, str, list[str], SemanticActionResult | None]:
        """Resolve AT-SPI desktop and a single enabled (and optionally unprotected) control."""
        atspi_mod, desktop, derr = self._get_atspi_desktop()
        if atspi_mod is None or desktop is None:
            return None, None, "", "", [], SemanticActionResult(status="unavailable", ok=False, error=derr)
        matches, err_res = self._find_matching_nodes(
            desktop,
            app_filter=app_filter,
            target_name=target_name,
            element_id=element_id,
            preferred_roles=preferred_roles,
        )
        if err_res is not None:
            return None, None, "", "", [], err_res
        acc, role, name, states = matches[0]
        if block_protected and _is_protected(role, states):
            return None, None, role, name, states, SemanticActionResult(
                status="protected", ok=False, role=role, name=name, match_count=1, error="protected_field",
            )
        if _is_disabled(role, states):
            return None, None, role, name, states, SemanticActionResult(
                status="blocked", ok=False, role=role, name=name, match_count=1, error=f"target_disabled:{name}",
            )
        return atspi_mod, acc, role, name, states, None

    @staticmethod
    def _poll_until(check: Any, *, attempts: int = 5, delay_s: float = 0.03) -> bool:
        if check():
            return True
        import time
        for _ in range(attempts):
            time.sleep(delay_s)
            if check():
                return True
        return False

    def ensure_checked_state(
        self,
        *,
        checked: bool,
        app_filter: str | None = None,
        target_name: str | None = None,
        element_id: int | None = None,
    ) -> SemanticActionResult:
        """Directly set a checkbox/toggle to `checked` via AT-SPI Action and verify fresh state readback."""
        atspi_mod, acc, role, name, states, err_res = self._resolve_control(
            app_filter=app_filter, target_name=target_name, element_id=element_id, preferred_roles=TOGGLE_ROLES,
        )
        if err_res is not None:
            return err_res
        if role not in TOGGLE_ROLES and "checked" not in states:
            return SemanticActionResult(status="unsupported", ok=False, role=role, name=name, match_count=1, error=f"not_toggleable:{role}")

        cur_checked = "checked" in states
        if cur_checked == checked:
            return SemanticActionResult(
                status="verified", ok=True, route="atspi_action", role=role, name=name, match_count=1,
                evidence={"checked_state": cur_checked, "already_satisfied": True},
            )
        try:
            ai = acc.get_action_iface()
            if ai is None or not _do_atspi_default_action(atspi_mod, ai):
                return SemanticActionResult(status="unsupported", ok=False, role=role, name=name, match_count=1, error="toggle_action_unsupported")
            matched = self._poll_until(lambda: ("checked" in _read_states(acc, fresh=True)) == checked)
            now_checked = checked if matched else ("checked" in _read_states(acc, fresh=True))
            self.revision += 1
            if not matched:
                return SemanticActionResult(
                    status="failed", ok=False, route="atspi_action", role=role, name=name, match_count=1,
                    error=f"checked_readback_mismatch:expected={checked},got={now_checked}",
                    evidence={"checked_state": now_checked},
                )
            return SemanticActionResult(
                status="verified", ok=True, route="atspi_action", role=role, name=name, match_count=1,
                evidence={"checked_state": now_checked, "already_satisfied": False},
            )
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            return SemanticActionResult(status="unsupported", ok=False, role=role, name=name, match_count=1, error=str(exc))

    def select_option(
        self,
        *,
        option: str | None = None,
        index: int | None = None,
        app_filter: str | None = None,
        target_name: str | None = None,
        element_id: int | None = None,
    ) -> SemanticActionResult:
        """Directly select a child option via AT-SPI Selection.select_child and verify selected readback."""
        if option is None and index is None:
            atspi_mod, desktop, derr = self._get_atspi_desktop()
            if atspi_mod is None or desktop is None:
                return SemanticActionResult(status="unavailable", ok=False, error=derr)
            return SemanticActionResult(status="failed", ok=False, error="select_option requires option or index")

        atspi_mod, acc, role, name, _states, err_res = self._resolve_control(
            app_filter=app_filter, target_name=target_name, element_id=element_id, preferred_roles=SELECTION_ROLES,
        )
        if err_res is not None:
            return err_res

        def _child_label(ch: Any) -> str:
            lbl = (ch.get_name() or "").strip()
            if lbl:
                return lbl
            parts: list[str] = []
            for ci in range(min(ch.get_child_count(), 16)):
                sub = ch.get_child_at_index(ci)
                if sub is not None:
                    sn = (sub.get_name() or "").strip()
                    if sn:
                        parts.append(sn)
            return " ".join(parts).strip()

        try:
            n_children = int(acc.get_child_count())
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            return SemanticActionResult(status="unsupported", ok=False, role=role, name=name, match_count=1, error=str(exc))

        chosen_idx: int | None = None
        chosen_label = ""
        if index is not None:
            if index < 0 or index >= n_children:
                return SemanticActionResult(
                    status="failed", ok=False, role=role, name=name, match_count=1,
                    error=f"option_index_out_of_range:{index}_not_in_[0,{n_children - 1}]",
                )
            chosen_idx = int(index)
            chosen_child = acc.get_child_at_index(chosen_idx)
            chosen_label = _child_label(chosen_child) if chosen_child is not None else ""
        else:
            want = (option or "").strip().lower()
            exact_hits: list[tuple[int, str]] = []
            sub_hits: list[tuple[int, str]] = []
            for idx in range(min(n_children, self.max_children)):
                ch = acc.get_child_at_index(idx)
                if ch is None:
                    continue
                clbl = _child_label(ch)
                cl = clbl.lower()
                if cl == want:
                    exact_hits.append((idx, clbl))
                elif want and want in cl:
                    sub_hits.append((idx, clbl))
            hits = exact_hits if exact_hits else sub_hits
            if not hits:
                return SemanticActionResult(status="absent", ok=False, role=role, name=name, match_count=0, error=f"option_absent:{option}")
            if len(hits) > 1:
                return SemanticActionResult(status="ambiguous", ok=False, role=role, name=name, match_count=len(hits), error=f"option_ambiguous:{option}")
            chosen_idx, chosen_label = hits[0]

        assert chosen_idx is not None
        chosen_child = acc.get_child_at_index(chosen_idx)
        if chosen_child is not None and _is_disabled((chosen_child.get_role_name() or "").lower(), _read_states(chosen_child)):
            return SemanticActionResult(status="blocked", ok=False, role=role, name=chosen_label or name, match_count=1, error=f"option_disabled:{chosen_label}")

        try:
            si = acc.get_selection_iface()
            if si is not None:
                ok_sel = _select_atspi_child(atspi_mod, si, chosen_idx)
                def _sel_now() -> bool:
                    if _is_atspi_child_selected(atspi_mod, si, chosen_idx):
                        return True
                    return chosen_child is not None and ("selected" in _read_states(chosen_child, fresh=True))

                is_sel = self._poll_until(_sel_now) if ok_sel else _sel_now()
                self.revision += 1
                if not ok_sel or not is_sel:
                    return SemanticActionResult(
                        status="failed", ok=False, route="atspi_selection", role=role, name=name, match_count=1,
                        error=f"selection_readback_mismatch:idx={chosen_idx}",
                        evidence={"selected_child": chosen_label, "selected_index": chosen_idx, "is_selected": is_sel},
                    )
                return SemanticActionResult(
                    status="verified", ok=True, route="atspi_selection", role=role, name=name, match_count=1,
                    evidence={"selected_child": chosen_label, "selected_index": chosen_idx, "is_selected": True},
                )
            if chosen_child is not None:
                ai = chosen_child.get_action_iface()
                if ai is not None and _do_atspi_default_action(atspi_mod, ai):
                    self.revision += 1
                    is_sel = "selected" in _read_states(chosen_child)
                    return SemanticActionResult(
                        status="verified" if is_sel else "completed_unverified",
                        ok=True, route="atspi_action", role=role, name=name, match_count=1,
                        evidence={"selected_child": chosen_label, "selected_index": chosen_idx, "is_selected": is_sel},
                    )
            return SemanticActionResult(status="unsupported", ok=False, role=role, name=name, match_count=1, error="no_selection_interface")
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            return SemanticActionResult(status="unsupported", ok=False, role=role, name=name, match_count=1, error=str(exc))

    def set_numeric_value(
        self,
        *,
        value: float,
        app_filter: str | None = None,
        target_name: str | None = None,
        element_id: int | None = None,
        tolerance: float = 1e-3,
    ) -> SemanticActionResult:
        """Directly set slider/spin numeric value via AT-SPI Value.set_current_value with range check & readback."""
        atspi_mod, acc, role, name, _states, err_res = self._resolve_control(
            app_filter=app_filter, target_name=target_name, element_id=element_id, preferred_roles=VALUE_ROLES,
        )
        if err_res is not None:
            return err_res

        try:
            vi = acc.get_value_iface()
            if vi is None:
                return SemanticActionResult(status="unsupported", ok=False, role=role, name=name, match_count=1, error="no_value_interface")
            min_v, max_v, prev_v = _get_atspi_value_bounds(atspi_mod, vi)
            target_f = float(value)
            if max_v > min_v and (target_f < min_v or target_f > max_v):
                return SemanticActionResult(
                    status="failed", ok=False, route="atspi_value", role=role, name=name, match_count=1,
                    error=f"value_out_of_range:{target_f}_not_in_[{min_v},{max_v}]",
                    evidence={"previous_value": prev_v, "min": min_v, "max": max_v, "requested": target_f},
                )
            ok_set = _set_atspi_current_value(atspi_mod, vi, target_f)
            _, _, now_v = _get_atspi_value_bounds(atspi_mod, vi)
            self.revision += 1
            eff_tol = max(float(tolerance), abs(max_v - min_v) * 1e-3 if max_v > min_v else float(tolerance))
            if not ok_set or abs(now_v - target_f) > eff_tol:
                return SemanticActionResult(
                    status="failed", ok=False, route="atspi_value", role=role, name=name, match_count=1,
                    error=f"numeric_readback_mismatch:expected={target_f},got={now_v}",
                    evidence={"numeric_value_match": False, "value": now_v, "min": min_v, "max": max_v},
                )
            return SemanticActionResult(
                status="verified", ok=True, route="atspi_value", role=role, name=name, match_count=1,
                evidence={"numeric_value_match": True, "value": now_v, "min": min_v, "max": max_v},
            )
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            return SemanticActionResult(status="unsupported", ok=False, role=role, name=name, match_count=1, error=str(exc))

    def grab_focus(
        self,
        *,
        app_filter: str | None = None,
        target_name: str | None = None,
        element_id: int | None = None,
    ) -> SemanticActionResult:
        """Directly focus an AT-SPI control via Component.grab_focus and verify focused state."""
        atspi_mod, acc, role, name, _states, err_res = self._resolve_control(
            app_filter=app_filter,
            target_name=target_name,
            element_id=element_id,
            preferred_roles=ACTIONABLE_ROLES | EDITABLE_ROLES,
            block_protected=False,
        )
        if err_res is not None:
            return err_res
        try:
            ci = acc.get_component_iface()
            if ci is None:
                return SemanticActionResult(status="unsupported", ok=False, role=role, name=name, match_count=1, error="no_component_interface")
            ok_focus = _grab_atspi_focus(atspi_mod, ci)
            focused = self._poll_until(lambda: "focused" in _read_states(acc, fresh=True)) if ok_focus else ("focused" in _read_states(acc, fresh=True))
            self.revision += 1
            if not ok_focus:
                return SemanticActionResult(status="failed", ok=False, route="atspi_component", role=role, name=name, match_count=1, error="grab_focus_returned_false")
            return SemanticActionResult(
                status="verified" if focused else "completed_unverified",
                ok=True, route="atspi_component", role=role, name=name, match_count=1,
                evidence={"focused": focused},
            )
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            return SemanticActionResult(status="unsupported", ok=False, role=role, name=name, match_count=1, error=str(exc))

    def snapshot_atspi(
        self,
        app_filter: str | None = None,
        disable_diff: bool = False,
        *,
        active_window_pid: int | None = None,
        active_app_hint: str | None = None,
        active_title_hint: str | None = None,
        max_chars: int | None = None,
    ) -> dict[str, Any]:
        """Extract active-window scoped AT-SPI2 tree with focus-neighborhood priority & wrapper compression (T0020)."""
        if self._snapshot_provider is not None:
            return self._snapshot_provider(app_filter=app_filter, disable_diff=disable_diff)

        t0 = time.perf_counter()
        atspi_mod, desktop, derr = self._get_atspi_desktop()
        if atspi_mod is None or desktop is None:
            return {
                "mode": "unavailable", "error": derr, "text": "",
                "total_seen": 0, "emitted": 0, "truncated": False,
                "scoped_app": "", "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        all_apps = list(_iter_atspi_apps(desktop, app_filter))
        if not all_apps:
            return {
                "mode": "empty", "count": 0, "text": "",
                "total_seen": 0, "emitted": 0, "truncated": False,
                "scoped_app": "", "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        def _app_pid(app_acc: Any) -> int:
            fn = getattr(app_acc, "get_process_id", None)
            if callable(fn):
                try:
                    return int(fn())
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    return -1
            return -1

        def _has_active_frame(app_acc: Any) -> bool:
            try:
                for idx in range(min(app_acc.get_child_count(), 16)):
                    ch = app_acc.get_child_at_index(idx)
                    if ch is None:
                        continue
                    st = _read_states(ch)
                    if "active" in st:
                        return True
                    if active_title_hint and active_title_hint.lower() in (ch.get_name() or "").lower():
                        return True
            except (AttributeError, RuntimeError, TypeError, ValueError):
                return False
            return False

        # Step 1: Resolve active-window scoped application(s) before falling back to full desktop scan
        scoped_apps: list[tuple[str, Any]] = []
        scoped_app = ""
        hint_l = (active_app_hint or "").strip().lower()

        if active_window_pid is not None:
            pid_hits = [(an, ap) for an, ap in all_apps if _app_pid(ap) == int(active_window_pid)]
            if pid_hits:
                scoped_apps = pid_hits
                scoped_app = pid_hits[0][0]
        if not scoped_apps and hint_l:
            hint_tokens = [tok for tok in hint_l.replace(".", " ").replace("-", " ").split() if len(tok) >= 2]
            name_hits = [
                (an, ap) for an, ap in all_apps
                if an and (
                    hint_l in an.lower()
                    or an.lower() in hint_l
                    or any(tok in an.lower() for tok in hint_tokens)
                )
            ]
            if name_hits:
                scoped_apps = name_hits
                scoped_app = name_hits[0][0]
        if not scoped_apps and active_window_pid is None and not hint_l and app_filter is None:
            active_hits = [(an, ap) for an, ap in all_apps if _has_active_frame(ap)]
            if active_hits:
                scoped_apps = active_hits
                scoped_app = active_hits[0][0]

        target_apps = scoped_apps if scoped_apps else all_apps

        # Step 2: Walk with wrapper compression, invisible/offscreen pruning & focus-neighborhood tracking
        _PRUNE_STATES = frozenset({"invisible", "hidden", "defunct", "offscreen"})
        _INTERACTIVE_ROLES = ACTIONABLE_ROLES | EDITABLE_ROLES | VALUE_ROLES | SELECTION_ROLES
        _LANDMARK_ROLES = frozenset({"frame", "dialog", "alert", "heading", "document web", "tool bar"})

        max_raw_depth = max(self.max_depth, 32)
        max_scan_nodes = max(self.max_nodes * 10, 5000)

        def _collect_from_apps(apps_to_walk: list[tuple[str, Any]]) -> tuple[list[dict[str, Any]], int, bool]:
            collected: list[dict[str, Any]] = []
            seen = 0
            truncated_walk = False

            def walk(
                acc: Any,
                path: str,
                raw_depth: int,
                logical_depth: int,
                parent_idx: int,
                parent_role: str,
                parent_name: str,
            ) -> None:
                nonlocal seen, truncated_walk
                if acc is None or raw_depth > max_raw_depth:
                    if raw_depth > max_raw_depth:
                        truncated_walk = True
                    return
                if seen >= max_scan_nodes:
                    truncated_walk = True
                    return
                seen += 1
                try:
                    role = (acc.get_role_name() or "").lower()
                    name = (acc.get_name() or "").strip()
                    raw_states = _read_states(acc)
                    is_focused = "focused" in raw_states
                    # Prune hidden/offscreen/defunct subtrees early without burning node budget
                    if not is_focused and any(s in _PRUNE_STATES for s in raw_states):
                        return

                    states = [s for s in raw_states if s in KEEP_STATES]
                    prot = _is_protected(role, states)
                    is_editable = ("editable" in raw_states) or (role in EDITABLE_ROLES)
                    is_interesting = (role in INTERESTING_ROLES) or is_focused or is_editable
                    # Drop redundant child label that duplicates its immediate interactive parent's name
                    if (
                        role == "label"
                        and not is_focused
                        and not is_editable
                        and name
                        and parent_name
                        and name.lower() == parent_name.lower()
                        and parent_role in ACTIONABLE_ROLES
                    ):
                        is_interesting = False

                    cur_parent_idx = parent_idx
                    next_logical_depth = logical_depth
                    if is_interesting:
                        bounds = _extract_atspi_bounds(atspi_mod, acc, path)
                        val = ""
                        if not prot and (is_editable or role in ("text", "label", "heading", "table cell")):
                            try:
                                ti = acc.get_text_iface()
                                if ti:
                                    val, _, _ = _read_atspi_text(atspi_mod, ti, max_chars=4096)
                            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                                _log.debug("AT-SPI text iface failed at %s: %s", path, exc)
                        if name or val or bounds or prot or is_focused:
                            doc_idx = len(collected)
                            unmapped_chrome = (
                                bounds is None
                                and not is_focused
                                and not is_editable
                                and not prot
                                and "visible" not in raw_states
                                and "showing" not in raw_states
                                and role not in ("frame", "dialog", "alert", "document web")
                            )
                            collected.append({
                                "doc_idx": doc_idx,
                                "parent_idx": parent_idx,
                                "focused": is_focused,
                                "interactive": (role in _INTERACTIVE_ROLES) or is_editable,
                                "landmark": role in _LANDMARK_ROLES,
                                "unmapped_chrome": unmapped_chrome,
                                "native_key": f"{path}:{role}:{name[:32]}",
                                "role": role,
                                "name": name,
                                "value": val,
                                "raw_value": None if prot else val,
                                "protected": prot,
                                "states": states,
                                "bounds": bounds,
                                "depth": logical_depth,
                            })
                            cur_parent_idx = doc_idx
                            next_logical_depth = logical_depth + 1

                    child_count = acc.get_child_count()
                    if child_count > self.max_children:
                        truncated_walk = True
                    n_iter = min(child_count, self.max_children)
                    indices: list[int] = list(range(n_iter))
                    # For top-level application frames, visit active/title-matched frame first
                    if raw_depth == 0 and n_iter > 1:
                        active_first: list[int] = []
                        rest: list[int] = []
                        for ci in indices:
                            ch = acc.get_child_at_index(ci)
                            if ch is None:
                                continue
                            cst = _read_states(ch)
                            cname = (ch.get_name() or "").lower()
                            if "active" in cst or (active_title_hint and active_title_hint.lower() in cname):
                                active_first.append(ci)
                            else:
                                rest.append(ci)
                        indices = active_first + rest

                    for idx in indices:
                        if seen >= max_scan_nodes:
                            truncated_walk = True
                            break
                        walk(
                            acc.get_child_at_index(idx),
                            f"{path}/{idx}",
                            raw_depth + 1,
                            next_logical_depth,
                            cur_parent_idx,
                            role if is_interesting else parent_role,
                            name if (is_interesting and name) else parent_name,
                        )
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    _log.debug("AT-SPI node walk failed at %s: %s", path, exc)

            for aname, app in apps_to_walk:
                walk(app, f"app[{aname}]", 0, 0, -1, "application", aname)
            return collected, seen, truncated_walk

        collected, total_seen, was_truncated = _collect_from_apps(target_apps)
        # If active-app scope yielded nothing (e.g. XWayland/SDL window), cleanly fall back to full desktop scan
        if scoped_apps and not collected and len(all_apps) > len(scoped_apps):
            scoped_app = ""
            collected, total_seen, was_truncated = _collect_from_apps(all_apps)

        # Step 3: Focus-neighborhood priority selection (focused -> ancestors/siblings -> interactive -> landmarks -> labels)
        focused_set = {c["doc_idx"] for c in collected if c["focused"]}
        neighborhood_set: set[int] = set()
        if focused_set:
            parent_of = {c["doc_idx"]: c["parent_idx"] for c in collected}
            focused_parents: set[int] = set()
            for fi in focused_set:
                p = parent_of.get(fi, -1)
                if p >= 0:
                    focused_parents.add(p)
                cur = p
                while cur >= 0:
                    neighborhood_set.add(cur)
                    cur = parent_of.get(cur, -1)
            for c in collected:
                if c["parent_idx"] in focused_parents or c["parent_idx"] in focused_set:
                    neighborhood_set.add(c["doc_idx"])

        def _tier(entry: dict[str, Any]) -> int:
            idx = entry["doc_idx"]
            if idx in focused_set:
                return 0
            if idx in neighborhood_set:
                return 1
            if entry.get("unmapped_chrome"):
                return 5
            if entry["interactive"]:
                return 2
            if entry["landmark"]:
                return 3
            return 4

        prioritized = sorted(collected, key=lambda c: (_tier(c), c["doc_idx"]))
        selected = prioritized
        if len(selected) > self.max_nodes:
            selected = selected[: self.max_nodes]
            was_truncated = True

        def _exact_line_len(c: dict[str, Any]) -> int:
            # Exact character length matching AXNode.render_line() (with 4-digit id headroom)
            parts = [f"[9999] {c['role']}"]
            if c["name"]:
                parts.append(f'"{c["name"][:80]}"')
            if c["protected"]:
                parts.append("val=<protected>")
            else:
                disp = c["value"].strip()
                if disp and disp != c["name"]:
                    parts.append(f"val={disp[:60]!r}")
            st_sorted = sorted(str(s).lower() for s in c["states"])
            if st_sorted:
                parts.append(f"({','.join(st_sorted)})")
            if c["bounds"]:
                bx, by, bw, bh = c["bounds"]
                parts.append(f"@{bx},{by},{bw}x{bh}")
            return min(int(c["depth"]), 8) * 2 + len(" ".join(parts))

        if max_chars is not None and max_chars > 0 and selected:
            budget_selected: list[dict[str, Any]] = []
            used_chars = 0
            for c in selected:
                line_len = _exact_line_len(c)
                sep = 1 if budget_selected else 0
                if budget_selected and used_chars + sep + line_len > max_chars:
                    was_truncated = True
                    continue
                budget_selected.append(c)
                used_chars += sep + line_len
            selected = budget_selected

        selected.sort(key=lambda c: c["doc_idx"])
        raw = [
            {
                "native_key": c["native_key"],
                "role": c["role"],
                "name": c["name"],
                "value": c["value"],
                "raw_value": c["raw_value"],
                "protected": c["protected"],
                "states": c["states"],
                "bounds": c["bounds"],
                "depth": c["depth"],
            }
            for c in selected
        ]

        out = self.ingest_nodes(raw, disable_diff=disable_diff, truncated=was_truncated)
        out["total_seen"] = total_seen
        out["emitted"] = int(out.get("count", len(raw)))
        out["scoped_app"] = scoped_app
        out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return out
