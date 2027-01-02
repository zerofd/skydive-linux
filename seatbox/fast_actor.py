"""Split-brain Fast Actor: executes multi-step chunks locally via KV-cached VLM + settle + safety + overlay."""
from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import httpx

from ._fast_actor_ops import (
    _RunContext,
    _scrub_actor_text as _scrub_actor_text,
    run_drag,
    run_drag_many,
    run_fill_cells,
    run_fill_many,
    run_select_option,
)
from ._fast_actor_tracking import run_track_object, run_watch_and_track
from .actor_types import (
    ActorRunResult,
    ActorStep,
    StepOutcome,
    _EARLY_EXIT_RE,
    _LAYOUT_SENSITIVE_CHARS,
    _PROTECTED_CHROME_RE,
    _is_non_us_xkb_layout,
    _resolve_xy_target,
    default_abort_file,
    is_non_visual_hotkey,
    normalize_date_input_value as normalize_date_input_value,
)
from .fast_ocr import FastOCR, get_fast_ocr
from .keymap import CHAR_TO_KEY, MOD_SHIFT, parse_key_spec
from .pointing import PointingResult, locate_target_zoom_refine, locate_targets_kv_cached
from .privacy_mask import PrivacyRedactionError, extract_window_privacy_rects, mask_jpeg_regions
from .reactive import KINDS as REACTIVE_KINDS
from .reactive import ReactiveControl
from .safety_guard import (
    ActionSafetyGuard,
    SafetyVerdict,
    is_shell_or_interpreter,
    is_terminal_app,
    is_valid_confidence,
    needs_command_review,
)
from .settle import SettleResult, wait_for_settle
from .takeover import PhysicalTakeoverGuard, TakeoverEvent as TakeoverEvent
from .timing import monotonic_ms

_log = logging.getLogger(__name__)
_GROUNDER_START_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
    TimeoutError,
    subprocess.SubprocessError,
    httpx.HTTPError,
)
_HYPR_QUERY_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    RuntimeError,
)
_CAPTURE_DIFF_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    TimeoutError,
    RuntimeError,
    ValueError,
    TypeError,
    AttributeError,
)
_OCR_PROBE_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    TimeoutError,
    RuntimeError,
    ValueError,
    TypeError,
    SyntaxError,
    ImportError,
    subprocess.SubprocessError,
)
try:
    from PIL import Image as _PILImage
except ImportError:
    pass
else:
    _OCR_PROBE_ERRORS = (*_OCR_PROBE_ERRORS, _PILImage.DecompressionBombError)
_GENERIC_CONFIRM_LABELS: frozenset[str] = frozenset({
    "ok",
    "okay",
    "confirm",
    "yes",
    "continue",
    "proceed",
    "accept",
    "done",
    "apply",
})


class FastActor:
    """Executes multi-step micro-plans locally without bouncing back to a slow planner per click.

    Combines:
    - Self-masked Wayland capture (hides overlay during CAP so VLM never sees its own annotations)
    - KV-cached multi-target RX 6600 VLM grounding (`~710 ms` first click -> `~205 ms` subsequent clicks)
    - Real-time ActionSafetyGuard Review Pause before destructive clicks
    - CAP_DIFF settle-triggered waits (no blind sleep calls)
    - Instant abort (via `abort()` or `$XDG_RUNTIME_DIR/seatbox-abort` hotkey file) and mid-flight `steer()`
    """

    def __init__(
        self,
        client: Any,
        *,
        overlay: Any = None,
        safety: ActionSafetyGuard | None = None,
        pointing_url: str | None = None,
        pointing_model: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        fast_ocr: FastOCR | None = None,
        use_fast_ocr: bool = True,
        abort_file: Path | None = None,
        display_size: tuple[int, int] | None = None,
        takeover_policy: str = "mouse_and_keyboard",
        verify_effects: bool = False,
        privacy_masking: bool = True,
        privacy_fail_closed: bool | None = None,
        protected_rects_fn: Any = None,
        scope_active_monitor: bool = True,
        guard_session_chrome: bool = True,
        audio_source: Any = None,
        classifier_fn: Any = None,
        auto_start_grounder: bool | None = None,
        grounder_idle_ttl_s: float = 300.0,
        include_review_token: bool = True,
    ) -> None:
        self.client = client
        self.audio_source = audio_source
        self.classifier_fn = classifier_fn
        self.overlay = overlay
        self.safety = safety or ActionSafetyGuard(review_mode="block")
        self.pointing_url = pointing_url
        self.pointing_model = pointing_model
        self._http_client = http_client
        self._use_fast_ocr = use_fast_ocr
        self._fast_ocr = fast_ocr
        self.abort_file = abort_file or default_abort_file()
        self.display_size = display_size or (
            int(getattr(client, "width", 1920) or 1920),
            int(getattr(client, "height", 1080) or 1080),
        )
        self.takeover = PhysicalTakeoverGuard(getattr(client, "hypr", None), policy=takeover_policy)
        self.verify_effects = bool(verify_effects)
        self.privacy_masking = bool(privacy_masking)
        self.privacy_fail_closed = True if privacy_fail_closed is None else bool(privacy_fail_closed)
        self._strict_no_provider = bool(privacy_fail_closed is True)
        self.include_review_token = bool(include_review_token)
        self.protected_rects_fn = protected_rects_fn
        self.scope_active_monitor = bool(scope_active_monitor)
        self.guard_session_chrome = bool(guard_session_chrome)
        self._active_goal: str = ""
        self._abort_event = asyncio.Event()
        self._steering_queue: asyncio.Queue[str] = asyncio.Queue()
        self._frame_seq = 1
        self._last_hash = ""
        self._cap_diff_primed_geom: int | None = None
        self._privacy_masked_total = 0
        self._ocr_fallback_errors = 0
        self._cached_name_box_pt: tuple[float, float] | None = None
        self.auto_start_grounder: bool = (
            bool(auto_start_grounder)
            if auto_start_grounder is not None
            else os.environ.get("SEATBOX_AUTO_GROUNDER", "1").strip() not in ("0", "false", "no", "off")
        )
        self.grounder_idle_ttl_s: float = float(grounder_idle_ttl_s)
        self._grounder_boot_attempted: bool = False

    def _next_frame_id(self) -> int:
        fid = self._frame_seq
        self._frame_seq += 1
        return fid

    def _uses_mock_transport(self, url: str) -> bool:
        if self._http_client is None:
            return False
        transport_for_url = getattr(self._http_client, "_transport_for_url", None)
        if callable(transport_for_url):
            try:
                return isinstance(transport_for_url(httpx.URL(url)), httpx.MockTransport)
            except (httpx.InvalidURL, TypeError, ValueError):
                pass
        return isinstance(getattr(self._http_client, "_transport", None), httpx.MockTransport)

    async def _ensure_local_grounder_if_needed(self) -> None:
        """Lazy-start local RX 6600 Vulkan grounder (:11480) on first visual miss with idle VRAM TTL."""
        from urllib.parse import urlsplit

        from .grounder_server import DEFAULT_PORT, ensure_grounder_running, touch_grounder_activity

        url = self.pointing_url or os.environ.get("SEATBOX_POINTING_URL", f"http://127.0.0.1:{DEFAULT_PORT}")
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower()
        port = parsed.port or DEFAULT_PORT
        if host not in ("127.0.0.1", "localhost"):
            return
        touch_grounder_activity(port)
        if not self.auto_start_grounder or self._grounder_boot_attempted or self._uses_mock_transport(url):
            return
        self._grounder_boot_attempted = True
        try:
            await asyncio.to_thread(
                ensure_grounder_running,
                host=host,
                port=port,
                idle_ttl_s=self.grounder_idle_ttl_s,
            )
        except _GROUNDER_START_ERRORS as exc:
            _log.debug("ensure_grounder_running failed in FastActor._ensure_local_grounder_if_needed: %s", exc)

    def abort(self) -> None:
        """Immediately abort the running micro-plan."""
        self._abort_event.set()

    def steer(self, message: str) -> None:
        """Inject a live mid-task steering instruction (redirects loop cleanly between steps)."""
        msg = str(message).strip()
        if msg:
            self._steering_queue.put_nowait(msg)

    def _check_external_abort(self) -> bool:
        if self._abort_event.is_set():
            return True
        if self.abort_file and self.abort_file.exists():
            self._abort_event.set()
            with contextlib.suppress(OSError):
                self.abort_file.unlink()
            return True
        return False

    def _pop_steering(self) -> str:
        try:
            return self._steering_queue.get_nowait()
        except asyncio.QueueEmpty:
            return ""

    def _resolve_effective_region(
        self,
        region: tuple[int, int, int, int] | None,
    ) -> tuple[int, int, int, int] | None:
        """Auto-scope to active monitor on multi-monitor Hyprland setups (DeskDive #372, Freefall #748)."""
        if region is not None or not self.scope_active_monitor:
            return region
        hypr = getattr(self.client, "hypr", None)
        if hypr is None or not getattr(hypr, "available", False):
            return None
        try:
            mons = hypr.monitors()
            if len(mons) > 1:
                return hypr.active_monitor_region()
        except _HYPR_QUERY_ERRORS as exc:
            _log.debug("ignored fallback error in FastActor._resolve_effective_region: %s", exc)
            return None
        return None

    def _apply_privacy_mask(
        self,
        jpeg_bytes: bytes,
        region: tuple[int, int, int, int] | None,
    ) -> bytes:
        """Auto-redact password managers, protected fields & non-allowlisted windows before OCR/VLM/MCP.

        Fail-closed when `privacy_fail_closed=True` or `SEATBOX_PRIVACY_ALLOWLIST`/`SEATBOX_PRIVACY_REQUIRED`
        is set: if window/field inspection fails or cannot verify safety (e.g. non-Hyprland Sway without
        `protected_rects_fn` or missing PIL), raises `PrivacyRedactionError` instead of leaking raw bytes.
        """
        if not self.privacy_masking or not jpeg_bytes:
            return jpeg_bytes
        explicit_strict = (
            self._strict_no_provider
            or bool(os.environ.get("SEATBOX_PRIVACY_ALLOWLIST", "").strip())
            or os.environ.get("SEATBOX_PRIVACY_REQUIRED", "").strip() in ("1", "true", "yes")
        )
        fail_on_error = self.privacy_fail_closed or explicit_strict
        rects: list[tuple[int, int, int, int]] = []
        hypr = getattr(self.client, "hypr", None)
        had_provider = False

        if hypr is not None and bool(getattr(hypr, "available", False)):
            had_provider = True
            try:
                mons = hypr.monitors()
                active_ws: set[int] = set()
                for m in mons:
                    ws_id = (m.get("activeWorkspace") or {}).get("id")
                    if ws_id is not None:
                        active_ws.add(int(ws_id))
                rects.extend(
                    extract_window_privacy_rects(
                        hypr.clients(),
                        active_workspace_ids=active_ws or None,
                    )
                )
            except _HYPR_QUERY_ERRORS as exc:
                if fail_on_error:
                    raise PrivacyRedactionError(f"hypr_privacy_scan_failed:{type(exc).__name__}") from exc
                _log.debug("hypr privacy scan failed in FastActor._apply_privacy_mask: %s", exc)
                return jpeg_bytes

        if callable(self.protected_rects_fn):
            had_provider = True
            try:
                extra_rects = self.protected_rects_fn()
                if extra_rects:
                    rects.extend(extra_rects)
            except Exception as exc:
                _log.debug("protected_rects_fn failed in FastActor._apply_privacy_mask: %s", exc)
                if fail_on_error:
                    raise PrivacyRedactionError(f"protected_rects_scan_failed:{type(exc).__name__}") from exc

        if not had_provider:
            if explicit_strict:
                raise PrivacyRedactionError("privacy_mask_required_but_no_window_or_field_scanner_available")
            return jpeg_bytes

        if not rects:
            return jpeg_bytes
        masked, count = mask_jpeg_regions(
            jpeg_bytes,
            rects,
            src_size=self.display_size,
            crop_bbox=region,
            fail_closed=fail_on_error,
        )
        self._privacy_masked_total += count
        return masked

    def _active_app_id(self) -> str:
        hypr = getattr(self.client, "hypr", None)
        if hypr is None or not bool(getattr(hypr, "available", False)):
            return ""
        try:
            win = hypr.active_window() or {}
            return str(win.get("class") or win.get("initialClass") or "").strip()
        except _HYPR_QUERY_ERRORS as exc:
            _log.debug("active_window query failed in FastActor._active_app_id: %s", exc)
            return ""

    def _review_prompt_for(self, verdict: SafetyVerdict | None) -> dict[str, Any] | None:
        if verdict is None:
            return None
        return verdict.to_review_prompt(include_token=self.include_review_token)

    def _redact_review_dict(self, rp: Any) -> Any:
        if self.include_review_token or not isinstance(rp, dict):
            return rp
        cleaned = {k: v for k, v in rp.items() if k != "approval_token"}
        cleaned["approval_required"] = True
        cleaned["token_redacted"] = True
        return cleaned

    async def _capture_masked(
        self,
        *,
        region: tuple[int, int, int, int] | None = None,
        quality: int = 80,
        scale: float = 0.6667,
    ) -> bytes:
        """Capture frame while guaranteeing overlay is self-masked (`HIDE` -> `CAP` -> `SHOW`) and private windows redacted."""
        eff_region = self._resolve_effective_region(region)
        ctx = self.overlay.self_masked() if self.overlay is not None else contextlib.nullcontext()
        async with ctx:
            if eff_region is not None:
                rx, ry, rw, rh = eff_region
                frame = await self.client.capture_region(
                    self._next_frame_id(), 1, rx, ry, rw, rh, quality=quality
                )
            else:
                frame = await self.client.capture(
                    self._next_frame_id(), 1, scale=scale, quality=quality, overlay_cursor=False
                )
            self._last_hash = getattr(frame, "frame_hash", "") or self._last_hash
            return self._apply_privacy_mask(frame.jpeg_bytes, eff_region)

    async def _prime_cap_diff_baseline(self) -> str:
        """Prime native CAP_DIFF baseline before a mutating action so the first full frame is never mistaken for an action effect."""
        if not hasattr(self.client, "capture_diff"):
            return self._last_hash
        cur_geom = getattr(self.client, "geometry_seq", None)
        if self._cap_diff_primed_geom is not None and self._cap_diff_primed_geom == cur_geom and self._last_hash:
            return self._last_hash
        ctx = self.overlay.self_masked() if self.overlay is not None else contextlib.nullcontext()
        async with ctx:
            f = await self.client.capture_diff(
                self._next_frame_id(),
                1,
                quality=60,
                prev_hash=self._last_hash,
            )
        fhash = str(getattr(f, "frame_hash", "") or "")
        if fhash:
            self._last_hash = fhash
        self._cap_diff_primed_geom = getattr(f, "geometry_seq", cur_geom)
        return self._last_hash

    async def _verify_post_action_effect(self, *, should_verify: bool) -> dict[str, Any]:
        """Use native 6ms CAP_DIFF to verify click/type/drag actually changed pixels.

        Matches the exact `NativeWaylandClient.capture_diff` signature (no invalid `scale` kwarg),
        requires a primed baseline / differing hash rather than treating a first unprimed full frame
        as a verified effect, and returns an explicit `unknown` receipt on capture error instead of
        silently swallowing exceptions.
        """
        if not should_verify or not hasattr(self.client, "capture_diff"):
            return {}
        await asyncio.sleep(0.025)
        ctx = self.overlay.self_masked() if self.overlay is not None else contextlib.nullcontext()
        prev_hash = self._last_hash
        prev_geom = self._cap_diff_primed_geom
        try:
            async with ctx:
                f = await self.client.capture_diff(
                    self._next_frame_id(),
                    1,
                    quality=60,
                    prev_hash=prev_hash,
                )
            diff_bytes = len(getattr(f, "jpeg_bytes", b"") or b"")
            fhash = str(getattr(f, "frame_hash", "") or "")
            f_geom = getattr(f, "geometry_seq", prev_geom)
            f_changed = bool(getattr(f, "changed", diff_bytes > 0))
            f_full = bool(getattr(f, "full_frame", False))
            # A first unprimed full frame or geometry reset cannot prove a post-action effect
            unprimed_full = (not prev_hash) and f_full
            geom_reset = (prev_geom is not None) and (f_geom is not None) and (f_geom != prev_geom)
            hash_changed = bool(prev_hash) and bool(fhash) and (fhash != prev_hash)
            changed = (
                not unprimed_full
                and not geom_reset
                and f_changed
                and (hash_changed or (not prev_hash and diff_bytes > 0) or (not fhash and diff_bytes > 0))
            )
            if fhash:
                self._last_hash = fhash
            self._cap_diff_primed_geom = f_geom
            info: dict[str, Any] = {
                "effect_verified": changed,
                "verification_status": "verified" if changed else "completed_unverified",
                "diff_bytes": diff_bytes,
            }
            if unprimed_full:
                info["post_action_warning"] = "unprimed_cap_diff_baseline"
                info["verification_status"] = "unknown"
            elif geom_reset:
                info["post_action_warning"] = "geometry_changed_rebaselined"
                info["verification_status"] = "unknown"
            elif not changed:
                info["post_action_warning"] = "no_visual_change_detected"
            return info
        except _CAPTURE_DIFF_ERRORS as exc:
            return {
                "effect_verified": False,
                "verification_status": "unknown",
                "post_action_warning": f"capture_diff_error:{type(exc).__name__}",
                "error": str(exc),
            }

    def _resolve_deictic_cursor(
        self,
        region: tuple[int, int, int, int] | None,
    ) -> PointingResult | None:
        """Resolve '@cursor' / 'here' / 'this' to the user's live Hyprland pointer position (DeskDive #160)."""
        hypr = getattr(self.client, "hypr", None)
        pos = hypr.cursor_pos() if (hypr is not None and getattr(hypr, "available", False)) else None
        if pos is None:
            return None
        cx, cy = int(pos[0]), int(pos[1])
        if region is not None:
            rx, ry, rw, rh = region
            nx = max(0.0, min(1000.0, (cx - rx) / max(1, rw) * 1000.0))
            ny = max(0.0, min(1000.0, (cy - ry) / max(1, rh) * 1000.0))
        else:
            dw, dh = self.display_size
            nx = max(0.0, min(1000.0, cx / max(1, dw) * 1000.0))
            ny = max(0.0, min(1000.0, cy / max(1, dh) * 1000.0))
        return PointingResult(
            status="found",
            point=(nx, ny),
            bbox=(max(0.0, nx - 14.0), max(0.0, ny - 14.0), min(1000.0, nx + 14.0), min(1000.0, ny + 14.0)),
            source="deictic_cursor",
            match_count=1,
            corroborated=True,
        )

    def _norm_to_screen(
        self,
        pt: tuple[float, float],
        region: tuple[int, int, int, int] | None,
    ) -> tuple[int, int]:
        if region is not None:
            rx, ry, rw, rh = region
            sx = int(round(rx + (pt[0] / 1000.0) * rw))
            sy = int(round(ry + (pt[1] / 1000.0) * rh))
            return max(rx, min(rx + rw - 1, sx)), max(ry, min(ry + rh - 1, sy))
        dw, dh = self.display_size
        sx = int(round((pt[0] / 1000.0) * dw))
        sy = int(round((pt[1] / 1000.0) * dh))
        return max(0, min(dw - 1, sx)), max(0, min(dh - 1, sy))

    def _bbox_to_screen(
        self,
        bbox: tuple[float, float, float, float] | None,
        region: tuple[int, int, int, int] | None,
    ) -> tuple[float, float, float, float] | None:
        if bbox is None:
            return None
        x1, y1 = self._norm_to_screen((bbox[0], bbox[1]), region)
        x2, y2 = self._norm_to_screen((bbox[2], bbox[3]), region)
        return (float(x1), float(y1), float(x2), float(y2))

    async def _locate_batch(
        self,
        jpeg: bytes,
        labels: list[str],
        http: httpx.AsyncClient,
        *,
        region: tuple[int, int, int, int] | None = None,
        zoom_refine: bool = False,
    ) -> tuple[list[PointingResult | None], int, int, int]:
        """Resolve a batch of labels via Deictic Cursor -> Tier-1 FastOCR -> Tier-2 KV-cached VLM (+ optional zoom-crop)."""
        ocr_hits = 0
        vlm_calls = 0
        kv_hits = 0
        results: list[PointingResult | None] = [None] * len(labels)

        # Tier-0: Deictic cursor pointing ("@cursor") and explicit canvas coordinates ("@xy:x,y")
        for i, lbl in enumerate(labels):
            low = lbl.strip().lower()
            if low == "@cursor":
                results[i] = self._resolve_deictic_cursor(region)
            elif low.startswith("@xy:"):
                results[i] = _resolve_xy_target(lbl)

        need_ocr_idx = [i for i, r in enumerate(results) if r is None]
        if need_ocr_idx and self._use_fast_ocr:
            ocr_inst = self._fast_ocr if self._fast_ocr is not None else get_fast_ocr()
            if ocr_inst.available:
                sub_labels = [labels[i] for i in need_ocr_idx]
                sub_res = ocr_inst.locate_targets(jpeg, sub_labels)
                for idx_orig, r in zip(need_ocr_idx, sub_res, strict=True):
                    if r is not None:
                        results[idx_orig] = r
                        ocr_hits += 1

        missing_indices = [i for i, r in enumerate(results) if r is None]
        if missing_indices:
            await self._ensure_local_grounder_if_needed()
            missing_labels = [labels[i] for i in missing_indices]
            vlm_res = await locate_targets_kv_cached(
                jpeg,
                missing_labels,
                url=self.pointing_url,
                model=self.pointing_model,
                client=http,
                should_stop=lambda: (
                    self._check_external_abort()
                    or (not self._steering_queue.empty())
                    or self.takeover.check().detected
                ),
            )
            vlm_calls += len(missing_labels)
            if len(missing_labels) > 1:
                kv_hits += len(missing_labels) - 1
            for i_orig, r_vlm in zip(missing_indices, vlm_res, strict=True):
                if zoom_refine and r_vlm is not None and r_vlm.status == "found":
                    r_vlm = await locate_target_zoom_refine(
                        jpeg,
                        labels[i_orig],
                        coarse=r_vlm,
                        url=self.pointing_url,
                        model=self.pointing_model,
                        client=http,
                    )
                    vlm_calls += 1
                results[i_orig] = r_vlm
        return results, ocr_hits, vlm_calls, kv_hits

    async def _press_chord(self, keys: str | list[str], hold_ms: float = 5.0) -> None:
        mods, main_code = parse_key_spec(keys)
        if not mods and main_code is None:
            return
        mod_mask = 0
        pressed_mods: list[int] = []
        try:
            for code, mask in mods:
                mod_mask |= mask
                pressed_mods.append(code)
                await self.client.key(code, True)
            if mod_mask:
                await self.client.modifiers(mod_mask)
            if main_code is not None and not (len(mods) == 1 and mods[0][0] == main_code):
                try:
                    await self.client.key(main_code, True)
                    await asyncio.sleep(max(0.001, hold_ms / 1000.0))
                finally:
                    await self.client.key(main_code, False)
            elif hold_ms > 0:
                await asyncio.sleep(hold_ms / 1000.0)
        finally:
            first_exc: BaseException | None = None
            if mod_mask:
                try:
                    await self.client.modifiers(0)
                except BaseException as exc:
                    first_exc = exc
            for code in reversed(pressed_mods):
                try:
                    await self.client.key(code, False)
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
            if first_exc is not None:
                raise first_exc

    async def _type_text(self, text: str, *, instant_paste: bool | None = None, char_delay_ms: float = 1.5) -> None:
        if not text:
            return
        all_mappable = all(ch in CHAR_TO_KEY for ch in text)
        # Non-US XKB layouts remap punctuation like '/' -> '#' (OpenSky #993); route via clipboard paste cleanly
        has_layout_risk = _is_non_us_xkb_layout() and any(ch in _LAYOUT_SENSITIVE_CHARS for ch in text)
        use_paste = (
            instant_paste
            if instant_paste is not None
            else ((not all_mappable) or has_layout_risk or len(text) >= 40)
        )
        if use_paste and hasattr(self.client, "clipboard_set"):
            prev_clip = self.client.clipboard_get() if hasattr(self.client, "clipboard_get") else None
            if self.client.clipboard_set(text):
                try:
                    await self._press_chord(["ctrl", "v"], hold_ms=6.0)
                    await asyncio.sleep(0.025)
                finally:
                    if prev_clip is not None and hasattr(self.client, "clipboard_get"):
                        if self.client.clipboard_get() == text:
                            self.client.clipboard_set(prev_clip)
                return
        for ch in text:
            mapping = CHAR_TO_KEY.get(ch)
            if not mapping:
                continue
            code, need_shift = mapping
            try:
                if need_shift:
                    await self.client.modifiers(MOD_SHIFT)
                try:
                    await self.client.key(code, True)
                finally:
                    await self.client.key(code, False)
            finally:
                if need_shift:
                    await self.client.modifiers(0)
            if char_delay_ms > 0:
                await asyncio.sleep(char_delay_ms / 1000.0)

    def _check_chrome_guard(
        self,
        label: str,
        res: PointingResult,
        jpeg: bytes | None = None,
    ) -> str:
        """Prevent accidental stray clicks on header/media/exit chrome controls unless explicitly requested."""
        if not self.guard_session_chrome or not self._active_goal:
            return ""
        goal_low = self._active_goal.lower()

        def _is_protected_text(txt: str, *, header: bool = True) -> str:
            # Session-ending controls can also appear in modal dialogs anywhere
            # on screen. A general request to finish work does not authorize exit.
            early = _EARLY_EXIT_RE.search(str(txt))
            if early:
                term = early.group().lower()
                if term not in goal_low or re.search(
                    r"\b(?:never|avoid|do not|don't|must not)\b[^.?!\n]{0,60}" + re.escape(term), goal_low,
                ):
                    return early.group()
            if not header:
                return ""
            m = _PROTECTED_CHROME_RE.search(str(txt or "").strip())
            if not m:
                return ""
            matched = m.group(1).strip()
            matched_low = matched.lower()
            # Never click a header audio toggle that is already on (clicking it mutes audio),
            # even if instructions mention "turn on sound". Only allow when clearly off/muted.
            if matched_low.startswith("sound"):
                if "off" in matched_low and any(k in goal_low for k in ("sound", "unmute", "audio")):
                    return ""
                if any(k in goal_low for k in ("mute", "silence", "turn off sound", "sound off")):
                    return ""
                return matched
            # Allow if the user goal explicitly asks for this control
            tok = matched_low.split()[0]
            if matched_low in goal_low or (tok in ("exit", "quit", "mute", "unmute", "records") and tok in goal_low):
                return ""
            return matched

        hit = _is_protected_text(label)
        if hit:
            return hit

        # Inspect just the neighborhood of a coordinate click, without sending
        # the crop to an external service. Media controls only apply in headers.
        if (
            jpeg
            and res.point is not None
            and str(label).strip().lower().startswith("@xy:")
            and self._use_fast_ocr
        ):
            try:
                import io as _io
                from PIL import Image as _Image  # type: ignore[import-not-found]

                with _Image.open(_io.BytesIO(jpeg)) as im:
                    w, h = im.size
                    px = int(round(res.point[0] * (w - 1) / 1000.0))
                    py = int(round(res.point[1] * (h - 1) / 1000.0))
                    crop = im.crop((max(0, px - 80), max(0, py - 24), min(w, px + 80), min(h, py + 24)))
                    # A solid patch cannot contain a text label. Avoid a
                    # blocking OCR subprocess on empty areas of a canvas.
                    ext = crop.getextrema()
                    is_solid = (
                        ext[0] == ext[1]
                        if isinstance(ext, tuple) and len(ext) == 2 and isinstance(ext[0], (int, float))
                        else all(isinstance(ch, tuple) and len(ch) == 2 and ch[0] == ch[1] for ch in ext)
                    )
                    if res.point[1] > 95.0 and is_solid:
                        return ""
                    ocr_inst = self._fast_ocr if self._fast_ocr is not None else get_fast_ocr()
                    if not ocr_inst.available:
                        return ""
                    buf = _io.BytesIO()
                    crop.save(buf, format="JPEG", quality=85)
                    snippet = ocr_inst.extract_text(buf.getvalue())
                    return _is_protected_text(snippet, header=res.point[1] <= 95.0)
            except _OCR_PROBE_ERRORS as exc:
                _log.debug("ignored fallback error in FastActor._check_chrome_guard: %s", exc)
                return ""
        return ""

    async def _execute_click(
        self,
        label: str,
        res: PointingResult,
        region: tuple[int, int, int, int] | None,
        *,
        tag: str = "",
        color: str = "cyan",
        offset: tuple[int, int] = (0, 0),
        button: str = "left",
        click_count: int = 1,
    ) -> tuple[bool, SafetyVerdict | None]:
        screen_box = self._bbox_to_screen(res.bbox, region)
        norm_lbl = label.strip().lower()
        is_coord_or_blank = (not norm_lbl) or norm_lbl.startswith("@xy:")
        needs_ocr_check = is_coord_or_blank or (norm_lbl in _GENERIC_CONFIRM_LABELS)
        inspect_label = label
        ocr_snippet = ""
        if (
            self.safety.review_mode != "off"
            and needs_ocr_check
            and self._use_fast_ocr
            and callable(getattr(self.client, "capture_region", None))
        ):
            try:
                assert res.point is not None
                px, py = self._norm_to_screen(res.point, region)
                dw, dh = self.display_size
                if screen_box is not None:
                    bx1, by1, bx2, by2 = screen_box
                    rx, ry = max(0, int(bx1)), max(0, int(by1))
                    rw, rh = max(1, min(dw - rx, int(bx2 - bx1))), max(1, min(dh - ry, int(by2 - by1)))
                else:
                    rx, ry = max(0, px - 80), max(0, py - 24)
                    rw, rh = min(160, max(1, dw - rx)), min(48, max(1, dh - ry))
                snap = await self.client.capture_region(self._next_frame_id(), 1, rx, ry, rw, rh, quality=85)
                raw_ocr = getattr(snap, "jpeg_bytes", b"") or b""
                if raw_ocr:
                    ocr_inst = self._fast_ocr if self._fast_ocr is not None else get_fast_ocr()
                    if ocr_inst.available:
                        ocr_txt = ocr_inst.extract_text(raw_ocr).strip()
                        if ocr_txt:
                            ocr_snippet = ocr_txt[:500]
                            if is_coord_or_blank:
                                inspect_label = ocr_snippet
            except _OCR_PROBE_ERRORS as exc:
                self._ocr_fallback_errors += 1
                _log.warning(
                    "coordinate safety OCR fallback failed (count=%d): %s",
                    self._ocr_fallback_errors,
                    _scrub_actor_text(str(exc)),
                )
        raw_conf = getattr(res, "confidence", None)
        if raw_conf is not None and not is_valid_confidence(raw_conf):
            _log.warning("rejecting pointing result with invalid confidence: %r", raw_conf)
        verdict = self.safety.inspect(
            target_label=inspect_label,
            ocr_text=ocr_snippet,
            action_type="click",
            confidence=raw_conf,
            context={"region": list(region) if region else None, "coord_label": label},
        )
        allowed, final_v = await self.safety.gate(
            verdict,
            overlay=self.overlay,
            bbox=screen_box,
            abort_event=self._abort_event,
        )
        if not allowed:
            return False, final_v

        assert res.point is not None
        sx, sy = self._norm_to_screen(res.point, region)
        dw, dh = self.display_size
        sx = max(0, min(dw - 1, sx + int(offset[0])))
        sy = max(0, min(dh - 1, sy + int(offset[1])))
        if self.overlay is not None:
            if screen_box is not None:
                await self.overlay.box(*screen_box, color=color, label=tag or label)
            await self.overlay.cursor(sx, sy)
        self.takeover.note_agent_move(sx, sy)
        await self.client.move_abs(sx, sy)
        await asyncio.sleep(0.002)
        btn = button if button in ("left", "right", "middle") else "left"
        for c_i in range(max(1, int(click_count))):
            try:
                await self.client.button(btn, True)
                await asyncio.sleep(0.002)
            finally:
                await self.client.button(btn, False)
            if c_i + 1 < click_count:
                await asyncio.sleep(0.04)
        return True, None

    async def run_chunk(self, steps: list[ActorStep]) -> ActorRunResult:
        """Execute a multi-step chunk locally; returns early on abort, steer, user takeover, safety block, or miss."""
        self._abort_event.clear()
        self._privacy_masked_total = 0
        self.takeover.reset()
        ctx = _RunContext(t_start=monotonic_ms())

        own_http = self._http_client is None
        http = self._http_client or httpx.AsyncClient(trust_env=False, timeout=30.0)
        try:
            for idx, step in enumerate(steps):
                if self._check_external_abort():
                    if self.overlay is not None:
                        await self.overlay.status("paused", "Aborted by user override")
                    return ctx.make_result(self, ok=False, status="aborted")

                tk_ev = self.takeover.check()
                if tk_ev.detected:
                    if self.overlay is not None:
                        await self.overlay.status("paused", "User took over — paused")
                    return ctx.make_takeover_result(self, tk_ev)

                steer_msg = self._pop_steering()
                if steer_msg:
                    if self.overlay is not None:
                        await self.overlay.status("paused", f"Steering: {steer_msg}")
                    return ctx.make_result(self, ok=True, status="steered", steering_message=steer_msg)

                ctx.idx = idx
                ctx.t_step = monotonic_ms()
                eff_region = self._resolve_effective_region(step.region)
                want_verify = self.verify_effects if step.verify_effect is None else bool(step.verify_effect)

                if step.kind in REACTIVE_KINDS:
                    reaction = await ReactiveControl(self, step, eff_region, http).run()
                    ctx.clicks += reaction.clicks
                    ctx.ocr_hits += reaction.metrics.get("ocr", 0)
                    ctx.vlm_calls += reaction.metrics.get("vlm", 0)
                    ctx.kv_hits += reaction.metrics.get("kv", 0)
                    ctx.outcomes.append(StepOutcome(
                        idx, step.kind, reaction.status, round(monotonic_ms() - ctx.t_step, 2), reaction.metrics,
                    ))
                    if reaction.status != "ok":
                        status = reaction.status
                        if status not in ("blocked_safety", "aborted", "steered", "user_takeover"):
                            status = "escalate_planner"
                        return ctx.make_result(
                            self,
                            ok=status == "steered",
                            status=status,
                            review_prompt=self._redact_review_dict(reaction.review),
                            takeover=reaction.takeover,
                            steering_message=reaction.steering,
                        )
                elif step.kind in ("click", "click_many"):
                    labels = step.targets if step.kind == "click_many" else [step.target]
                    if self.overlay is not None:
                        desc = f"Burst {len(labels)} clicks" if len(labels) > 1 else f"Click: {labels[0]}"
                        await self.overlay.status("working", desc)

                    # Pure deictic single click ("click here") skips screen capture completely (<1 ms!)
                    click_jpeg: bytes | None = None
                    if len(labels) == 1 and labels[0].strip().lower() == "@cursor":
                        deictic_hit = self._resolve_deictic_cursor(eff_region)
                        results = [deictic_hit]
                    else:
                        click_jpeg = await self._capture_masked(region=eff_region)
                        results, dh_ocr, dh_vlm, dh_kv = await self._locate_batch(
                            click_jpeg, labels, http, region=eff_region, zoom_refine=step.zoom_refine,
                        )
                        ctx.ocr_hits += dh_ocr
                        ctx.vlm_calls += dh_vlm
                        ctx.kv_hits += dh_kv

                    for lbl, res in zip(labels, results, strict=True):
                        if self._check_external_abort():
                            return ctx.make_result(self, ok=False, status="aborted")
                        tk_mid = self.takeover.check()
                        if tk_mid.detected:
                            if self.overlay is not None:
                                await self.overlay.status("paused", "User took over — paused")
                            return ctx.make_takeover_result(self, tk_mid)
                        steer_mid = self._pop_steering()
                        if steer_mid:
                            if self.overlay is not None:
                                await self.overlay.status("paused", f"Steering: {steer_mid}")
                            return ctx.make_result(self, ok=True, status="steered", steering_message=steer_mid)
                        if res is None or res.status != "found" or res.point is None:
                            ctx.outcomes.append(StepOutcome(
                                index=idx, kind=step.kind, status="not_found",
                                elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                                detail={"target": lbl, "reason": res.reason if res else "not_found"},
                            ))
                            return ctx.make_result(self, ok=False, status="escalate_planner")
                        guard_frame = click_jpeg
                        if self.guard_session_chrome and self._active_goal and self._use_fast_ocr and (
                            lbl.lower().startswith("@xy:") and len(labels) > 1
                        ):
                            guard_frame = await self._capture_masked(region=eff_region)
                        chrome_hit = await asyncio.to_thread(self._check_chrome_guard, lbl, res, guard_frame)
                        if self._check_external_abort():
                            return ctx.make_result(self, ok=False, status="aborted", include_meta=False)
                        if chrome_hit:
                            ctx.outcomes.append(StepOutcome(
                                index=idx, kind=step.kind, status="blocked_chrome",
                                elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                                detail={"target": lbl, "chrome_control": chrome_hit},
                            ))
                            return ctx.make_result(self, ok=False, status="escalate_planner")
                        ok_click, blocked_v = await self._execute_click(
                            lbl, res, eff_region,
                            offset=step.click_offset, button=step.button, click_count=step.click_count,
                        )
                        if not ok_click:
                            rp = self._review_prompt_for(blocked_v)
                            ctx.outcomes.append(StepOutcome(
                                index=idx, kind=step.kind, status="blocked_safety",
                                elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                                detail={
                                    "target": _scrub_actor_text(lbl),
                                    "matched_term": blocked_v.matched_term if blocked_v else "",
                                    "reason": _scrub_actor_text(blocked_v.reason if blocked_v else "blocked"),
                                    "review_prompt": rp,
                                },
                            ))
                            return ctx.make_result(self, ok=False, status="blocked_safety", review_prompt=rp)
                        ctx.clicks += 1
                        if len(labels) > 1 and step.click_delay_ms > 0:
                            await asyncio.sleep(step.click_delay_ms / 1000.0)

                    if step.wait_after:
                        ov_ctx = self.overlay.self_masked() if self.overlay is not None else contextlib.nullcontext()
                        async with ov_ctx:
                            await wait_for_settle(
                                self.client,
                                frame_id_fn=self._next_frame_id,
                                prev_hash=self._last_hash,
                                require_change=False,
                                stable_frames=2,
                                settle_timeout_ms=600.0,
                            )

                    verify_info = await self._verify_post_action_effect(should_verify=want_verify)
                    if verify_info.get("post_action_warning"):
                        ctx.effect_warnings.append({"step": idx, "kind": step.kind, "targets": labels, **verify_info})
                    ctx.outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                        detail={"targets": labels, "clicks": len(labels), **verify_info},
                    ))

                elif step.kind == "fill_many":
                    early = await run_fill_many(self, ctx, step, eff_region, want_verify, http)
                    if early is not None:
                        return early

                elif step.kind == "fill_cells":
                    early = await run_fill_cells(self, ctx, step, eff_region, want_verify, http)
                    if early is not None:
                        return early

                elif step.kind == "select_option":
                    early = await run_select_option(self, ctx, step, eff_region, want_verify, http)
                    if early is not None:
                        return early

                elif step.kind == "type_text":
                    active_app = self._active_app_id()
                    in_term = is_terminal_app(active_app)
                    from .safety_guard import _extract_shell_command

                    cmd_tok, cmd_args = _extract_shell_command(step.text)
                    cmd_review = in_term and (
                        is_shell_or_interpreter(cmd_tok) or needs_command_review(cmd_tok, cmd_args)
                    )
                    verdict = self.safety.inspect(
                        target_label=step.text,
                        ax_label=step.target,
                        action_type="type_text",
                        active_app=active_app,
                        context={
                            "region": list(eff_region) if eff_region else None,
                            "active_app": active_app,
                            "terminal_command_review": cmd_review or None,
                        },
                    )
                    allowed, final_v = await self.safety.gate(verdict, overlay=self.overlay, abort_event=self._abort_event)
                    if not allowed:
                        rp = self._review_prompt_for(final_v)
                        ctx.outcomes.append(StepOutcome(
                            index=idx, kind=step.kind, status="blocked_safety",
                            elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                            detail={"reason": _scrub_actor_text(final_v.reason), "review_prompt": rp},
                        ))
                        return ctx.make_result(self, ok=False, status="blocked_safety", review_prompt=rp)
                    if self.overlay is not None:
                        await self.overlay.status("working", f"Type: {_scrub_actor_text(step.text[:32])}")
                    await self._type_text(step.text, instant_paste=step.instant_paste)
                    verify_info = await self._verify_post_action_effect(should_verify=want_verify)
                    if verify_info.get("post_action_warning"):
                        ctx.effect_warnings.append({"step": idx, "kind": step.kind, "chars": len(step.text), **verify_info})
                    ctx.outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                        detail={"chars": len(step.text), **verify_info},
                    ))

                elif step.kind == "hotkey":
                    keys_label = step.target or (step.keys if isinstance(step.keys, str) else "+".join(step.keys))
                    verdict = self.safety.inspect(
                        target_label=keys_label,
                        action_type="key",
                        keys=step.keys,
                        context={"region": list(eff_region) if eff_region else None, "keys": step.keys},
                    )
                    allowed, final_v = await self.safety.gate(verdict, overlay=self.overlay, abort_event=self._abort_event)
                    if not allowed:
                        rp = self._review_prompt_for(final_v)
                        ctx.outcomes.append(StepOutcome(
                            index=idx, kind=step.kind, status="blocked_safety",
                            elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                            detail={"reason": _scrub_actor_text(final_v.reason), "review_prompt": rp},
                        ))
                        return ctx.make_result(self, ok=False, status="blocked_safety", review_prompt=rp)
                    non_vis = is_non_visual_hotkey(step.keys)
                    if want_verify and not non_vis and not self._last_hash:
                        await self._capture_masked(region=eff_region)
                    try:
                        await self._press_chord(step.keys)
                    except ValueError as exc:
                        ctx.outcomes.append(StepOutcome(
                            index=idx, kind=step.kind, status="invalid",
                            elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                            detail={"keys": step.keys, "reason": _scrub_actor_text(str(exc)[:100])},
                        ))
                        return ctx.make_result(self, ok=False, status="escalate_planner")
                    if non_vis:
                        verify_info = {"effect_verified": True, "verify_skipped": "non_visual_hotkey"}
                    else:
                        verify_info = await self._verify_post_action_effect(should_verify=want_verify)
                        if verify_info.get("post_action_warning"):
                            ctx.effect_warnings.append({"step": idx, "kind": step.kind, "keys": step.keys, **verify_info})
                    ctx.outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                        detail={"keys": step.keys, **verify_info},
                    ))

                elif step.kind == "drag":
                    early = await run_drag(self, ctx, step, eff_region, want_verify, http)
                    if early is not None:
                        return early

                elif step.kind == "drag_many":
                    early = await run_drag_many(self, ctx, step, eff_region, want_verify, http)
                    if early is not None:
                        return early

                elif step.kind == "watch_and_track" or (
                    step.kind == "track_object" and step.target.strip().lower() in ("@auto", "auto", "")
                ):
                    early = await run_watch_and_track(self, ctx, step, eff_region)
                    if early is not None:
                        return early

                elif step.kind == "track_object":
                    early = await run_track_object(self, ctx, step, eff_region, http)
                    if early is not None:
                        return early

                elif step.kind == "scroll":
                    if step.target:
                        jpeg = await self._capture_masked(region=eff_region)
                        results, dh_ocr, dh_vlm, dh_kv = await self._locate_batch(
                            jpeg, [step.target], http, region=eff_region, zoom_refine=step.zoom_refine,
                        )
                        ctx.ocr_hits += dh_ocr
                        ctx.vlm_calls += dh_vlm
                        ctx.kv_hits += dh_kv
                        res = results[0]
                        if res is not None and res.status == "found" and res.point is not None:
                            sx, sy = self._norm_to_screen(res.point, eff_region)
                            self.takeover.note_agent_move(sx, sy)
                            await self.client.move_abs(sx, sy)
                            if self.overlay is not None:
                                await self.overlay.cursor(sx, sy)
                    await self.client.scroll(step.scroll_dx, step.scroll_dy)
                    ctx.outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                        detail={"dx": step.scroll_dx, "dy": step.scroll_dy},
                    ))

                elif step.kind == "wait_settle":
                    if self.overlay is not None:
                        await self.overlay.status("working", "Waiting for UI settle (CAP_DIFF)")
                    ov_ctx = self.overlay.self_masked() if self.overlay is not None else contextlib.nullcontext()
                    async with ov_ctx:
                        sr: SettleResult = await wait_for_settle(
                            self.client,
                            frame_id_fn=self._next_frame_id,
                            prev_hash=self._last_hash,
                        )
                    if sr.saw_change and self.overlay is not None:
                        await self.overlay.clear_boxes()
                    ctx.outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                        detail={"settled": sr.settled, "polls": sr.polls, "diff_bytes": sr.diff_bytes_last},
                    ))

                elif step.kind == "annotate":
                    if self.overlay is not None and step.card_rect is not None:
                        await self.overlay.card(*step.card_rect, step.text)
                    ctx.outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                        detail={"text": step.text},
                    ))

                elif step.kind == "key":
                    verdict = self.safety.inspect(target_label=step.target, action_type="key")
                    allowed, final_v = await self.safety.gate(verdict, overlay=self.overlay, abort_event=self._abort_event)
                    if not allowed:
                        rp = self._review_prompt_for(final_v)
                        ctx.outcomes.append(StepOutcome(
                            index=idx, kind=step.kind, status="blocked_safety",
                            elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                            detail={"reason": _scrub_actor_text(final_v.reason), "review_prompt": rp},
                        ))
                        return ctx.make_result(self, ok=False, status="blocked_safety", review_prompt=rp)
                    try:
                        await self.client.key(step.key_code, True)
                        await asyncio.sleep(0.002)
                    finally:
                        await self.client.key(step.key_code, False)
                    ctx.outcomes.append(StepOutcome(
                        index=idx, kind=step.kind, status="ok",
                        elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                        detail={"key_code": step.key_code},
                    ))

            if self.overlay is not None:
                await self.overlay.status("done", f"Completed {len(steps)} steps ({ctx.clicks} clicks)")
            any_verified = any(
                bool(o.detail.get("effect_verified")) or o.verification_status == "verified"
                for o in ctx.outcomes
            )
            all_verified = bool(ctx.outcomes) and any_verified and not ctx.effect_warnings and all(
                o.detail.get("effect_verified") is not False and o.verification_status != "unknown"
                for o in ctx.outcomes
            )
            v_status = (
                "verified"
                if all_verified
                else (
                    "unknown"
                    if any(o.detail.get("verification_status") == "unknown" for o in ctx.outcomes)
                    else "completed_unverified"
                )
            )
            return ctx.make_result(
                self,
                ok=True,
                status="completed",
                verified=all_verified,
                verification_status=v_status,
            )
        finally:
            if own_http:
                await http.aclose()
