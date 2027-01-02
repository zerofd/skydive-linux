"""Visual-cue watching, hold-and-track, and servoing helpers for ReactiveControl."""
from __future__ import annotations

import asyncio
import math
import re
import time
from collections import deque
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .reactive import Reaction

from .keymap import MODIFIER_NAMES, parse_key_spec
from .reactive_bench import _box, _coords
from .speech_control import addressed_stop


def _normalize_key_specs(raw: Any) -> list[str | list[str]]:
    """Normalize string/list/tuple trigger_keys into a list of key-chord specs accepted by parse_key_spec."""
    if not raw:
        return []
    if isinstance(raw, str):
        if raw == " ":
            return [" "]
        return [raw.strip()] if raw.strip() else []
    if isinstance(raw, (list, tuple)):
        parts: list[str] = []
        for p in raw:
            if p is None:
                continue
            sp = str(p)
            if sp == " ":
                parts.append(" ")
            elif sp.strip():
                parts.append(sp.strip())
        if not parts:
            return []
        # Treat ['ctrl', 's'] / ('shift', 'a') as a single chord when leading tokens are modifiers
        if len(parts) >= 2 and all(p.lower() in MODIFIER_NAMES for p in parts[:-1]):
            chord = ["space" if p == " " else p for p in parts]
            return [chord]
        return [*parts]
    raise ValueError("invalid trigger_keys")



class VisualCue:
    """Edge-triggered ROI watcher. Rearm only after a quiet frame."""

    def __init__(
        self,
        box: Any,
        threshold: float = 0.06,
        color: Any = None,
        tolerance: int = 54,
        baseline_mode: str = "auto",
    ) -> None:
        self.box = _box(box)
        if not 0 < threshold <= 1:
            raise ValueError("invalid changed-pixel fraction")
        self.threshold = float(threshold)
        mode = str(baseline_mode or "auto").strip().lower()
        if mode not in ("auto", "diff", "color"):
            raise ValueError(f"invalid baseline_mode: {baseline_mode!r}")
        self.baseline_mode = mode
        self.color = _coords(color, 3) if color is not None else None
        if self.color and max(self.color) > 255:
            raise ValueError("invalid RGB")
        if self.baseline_mode == "color" and self.color is None:
            raise ValueError("color baseline_mode requires an RGB color")
        self.tolerance = max(1, min(120, int(tolerance)))
        self.prev = None
        self.baseline = None
        self.armed = True

    def update(self, rgb: Any) -> bool:
        import numpy as np

        h, w = rgb.shape[:2]
        x1, y1, x2, y2 = self.box
        left, top = int(x1 * w / 1000), int(y1 * h / 1000)
        roi = rgb[top:math.ceil(y2 * h / 1000), left:math.ceil(x2 * w / 1000)]
        if not roi.size:
            return False
        if self.color is not None:
            roi_i = roi.astype(np.int16)
            active = np.all(np.abs(roi_i - np.asarray(self.color, dtype=np.int16)) <= self.tolerance, axis=2)
            fraction = np.count_nonzero(active) / active.size
            if fraction < self.threshold * 0.5:
                self.armed = True
        elif self.baseline_mode == "diff":
            roi_i = roi.astype(np.int16)
            prev, self.prev = self.prev, roi_i
            if prev is None or prev.shape != roi_i.shape:
                return False
            active = np.max(np.abs(roi_i - prev), axis=2) >= self.tolerance
            fraction = np.count_nonzero(active) / active.size
            if fraction < self.threshold * 0.5:
                self.armed = True
        else:
            # Auto-calibrated background baseline with slow EMA strictly while quiet/untriggered
            roi_f = roi.astype(np.float32)
            if self.baseline is None or self.baseline.shape != roi_f.shape:
                self.baseline = roi_f
                return False
            active = np.max(np.abs(roi_f - self.baseline), axis=2) >= self.tolerance
            fraction = np.count_nonzero(active) / active.size
            if fraction < self.threshold * 0.5:
                self.armed = True
                self.baseline = 0.98 * self.baseline + 0.02 * roi_f
        if fraction >= self.threshold and self.armed:
            self.armed = False
            return True
        return False



class _ReactiveTrackingMixin:
    """Voice-switched tracking and visual-servoing loops mixed into ReactiveControl."""

    if TYPE_CHECKING:
        actor: Any
        step: Any
        region: Any
        source: Any
        result: Reaction
        start: float
        deadline: float

        def interrupted(self) -> bool: ...
        def speech(self) -> list[Any]: ...
        async def move(self, point: tuple[int, int]) -> None: ...
        def _encode_masked_jpeg(self, rgb: Any, quality: int = 85) -> bytes: ...
        def _needs_jpeg_for_target(self, label: str) -> bool: ...
        async def capture_rgb(self) -> tuple[Any, float, bool]: ...
        async def _capture_rgb_opt_jpeg(self, *, need_jpeg: bool) -> tuple[Any, float, bool, bytes]: ...
        def _norm_to_screen_f(self, pt: tuple[float, float]) -> tuple[float, float]: ...
        def _clamp_screen(self, x: float, y: float) -> tuple[int, int]: ...
        async def _try_reacquire(
            self,
            tracker: Any,
            frame_rgb: Any,
            *,
            reacquire_label: str = "",
        ) -> tuple[tuple[float, float], float] | None: ...
        async def target(self, jpeg: bytes, *, rgb: Any = None) -> Any: ...

    async def _hold_and_track_voice_switched(self, voice_targets: list[str]) -> None:
        """Continuously hold & track moving labeled elements, switching or releasing on live speech."""
        import numpy as np

        from .fast_ocr import get_fast_ocr

        targets = [t.strip() for t in voice_targets if str(t).strip()]
        release_terms = [
            t.strip().casefold()
            for t in (
                self.step.release_on
                or "show everything|let go|release|stop hiding|stop covering|unmask|all clear"
            ).split("|")
            if t.strip()
        ]
        orig_partial = getattr(self.source, "partial_interval_s", None)
        if isinstance(orig_partial, (int, float)) and orig_partial > 0.09:
            self.source.partial_interval_s = 0.09

        client = self.actor.client
        held = False
        active_label = ""
        cur_pt: tuple[float, float] | None = None
        card_rgb_ref: Any = None
        label_colors: dict[str, Any] = {}
        last_intent_onset = -1e9
        last_release_recv = -1e9
        vx_norm = 0.0
        last_pt_t = 0.0
        last_ocr_s = 0.0
        ocr_in_flight = False
        frames = lost = switches = reacquires = 0

        _NEG_OR_REL_RE = (
            "don't ", "do not ", "avoid ", "not ", "never ",
            "let go of ", "stop covering ", "stop hiding ", "unmask ", "release ",
        )

        def _parse_voice_intent(text: str) -> tuple[str, str]:
            low = text.casefold()
            # Find the latest mention among release phrases and target labels (supports full or leading keyword match)
            best_pos = -1
            best_kind = ""
            best_val = ""
            for r in release_terms:
                pos = low.rfind(r)
                if pos > best_pos:
                    best_pos, best_kind, best_val = pos, "release", r
            for tgt in targets:
                tl = tgt.casefold()
                cand_phrases = [tl]
                parts_w = tl.split()
                if parts_w:
                    first_w = parts_w[0]
                    last_w = parts_w[-1]
                    if len(first_w) >= 5 and first_w not in cand_phrases:
                        cand_phrases.append(first_w)
                    if len(last_w) >= 5 and last_w not in cand_phrases:
                        cand_phrases.append(last_w)
                for ph in cand_phrases:
                    pos = low.rfind(ph)
                    if pos > best_pos:
                        pre = low[max(0, pos - 28) : pos]
                        if any(neg in pre for neg in _NEG_OR_REL_RE):
                            continue
                        best_pos, best_kind, best_val = pos, "target", tgt
            # Also learn newly spoken target fields dynamically if omitted from initial voice_targets
            if best_kind != "target":
                _FILLER_TGT = {
                    "it", "that", "this", "them", "everything", "all", "both", "none",
                    "nothing", "screen", "camera", "view", "feed", "stream", "video", "audio",
                    "field", "card", "box", "one", "up", "now", "again",
                }
                for m_dyn in re.finditer(
                    r"\b(?:hide|cover|mask|redact|protect|block|blur)\s+(?:the\s+|my\s+|their\s+|that\s+|this\s+)?([a-z][a-z ]{2,22}?)(?=[.,!?;:]|\s+(?:now|please|again|and|or|then|too|for|from|on|in|quickly|fast)\b|$)",
                    low,
                ):
                    cand = re.sub(r"\s+", " ", m_dyn.group(1)).strip()
                    if not cand or cand in _FILLER_TGT or any(w in _FILLER_TGT for w in cand.split() if len(cand.split()) == 1):
                        continue
                    pos = m_dyn.start(1)
                    if pos > best_pos:
                        pre = low[max(0, pos - 28) : pos]
                        if any(neg in pre for neg in _NEG_OR_REL_RE):
                            continue
                        best_pos, best_kind, best_val = pos, "target", cand.capitalize()
            return best_kind, best_val

        def _find_card_by_color(rgb: Any, ref_col: Any, label_key: str) -> tuple[float, float] | None:
            """Locate a previously learned colored card anywhere in the playfield without OCR."""
            if ref_col is None:
                return None
            # Reject ambiguous matches if another cached label has nearly the same RGB color
            for ok, ocol in label_colors.items():
                if ok != label_key and ocol is not None and float(np.max(np.abs(ocol - ref_col))) < 35.0:
                    return None
            h, w = rgb.shape[:2]
            y0, y1 = int(h * 0.19), int(h * 0.88)
            x0, x1 = int(w * 0.04), int(w * 0.96)
            patch = rgb[y0:y1, x0:x1].astype(np.float32)
            match = np.max(np.abs(patch - ref_col[None, None, :]), axis=2) < 42.0
            # Find row band with the largest horizontal run of matching card color
            row_cnt = match.sum(axis=1)
            ys = np.nonzero(row_cnt >= 40)[0]
            if ys.size < 16:
                return None
            # Pick largest contiguous y-band (one card)
            best_y0 = best_y1 = int(ys[0])
            cur_y0 = cur_y1 = int(ys[0])
            for yv in ys[1:]:
                yv_i = int(yv)
                if yv_i - cur_y1 <= 12:
                    cur_y1 = yv_i
                else:
                    if (cur_y1 - cur_y0) > (best_y1 - best_y0):
                        best_y0, best_y1 = cur_y0, cur_y1
                    cur_y0 = cur_y1 = yv_i
            if (cur_y1 - cur_y0) > (best_y1 - best_y0):
                best_y0, best_y1 = cur_y0, cur_y1
            if (best_y1 - best_y0) < 16:
                return None
            col_cnt = match[best_y0 : best_y1 + 1].sum(axis=0)
            xs = np.nonzero(col_cnt >= max(8, (best_y1 - best_y0) // 3))[0]
            if xs.size < 45:
                return None
            cx_px = x0 + 0.5 * float(xs[0] + xs[-1])
            card_h = float(best_y1 - best_y0)
            cy_px = y0 + 0.5 * float(best_y0 + best_y1) + min(22.0, max(10.0, 0.14 * card_h))
            return (cx_px * 1000.0 / max(1, w - 1), min(980.0, cy_px * 1000.0 / max(1, h - 1)))

        def _measure_card_color(rgb: Any, nx: float, ny: float) -> Any:
            """Sample the bright chromatic header band of a labeled card (never dark background or white body)."""
            h, w = rgb.shape[:2]
            px = int(round(nx * (w - 1) / 1000.0))
            py = int(round(ny * (h - 1) / 1000.0))
            # Search upward from the white value body to hit the card's colored header stripe
            y0 = max(int(h * 0.19), py - 78)
            y1 = min(h - 2, py + 4)
            x0 = max(4, px - 65)
            x1 = min(w - 4, px + 65)
            if y1 <= y0 or x1 <= x0:
                return None
            patch = rgb[y0:y1, x0:x1].astype(np.float32)
            lum = patch.mean(axis=2)
            sat = patch.max(axis=2) - patch.min(axis=2)
            chrom = (lum > 115.0) & (sat > 22.0)
            if int(np.count_nonzero(chrom)) < 25:
                return None
            return np.median(patch[chrom], axis=0).astype(np.float32)

        def _track_card_around_mask(rgb: Any, pred_x: float, pred_y: float, ref_col: Any) -> tuple[float, float] | None:
            """Locate a colored card horizontally even when a cursor-attached mask occludes its center."""
            if ref_col is None:
                return None
            h, w = rgb.shape[:2]
            px = int(round(pred_x * (w - 1) / 1000.0))
            py = int(round(pred_y * (h - 1) / 1000.0))
            # Extend upward to capture the card header band even when pred_y sits on the white value body
            y0 = max(int(h * 0.19), py - 78)
            y1 = min(h - 2, py + 32)
            x0 = max(0, px - 260)
            x1 = min(w, px + 260)
            if y1 - y0 < 12 or x1 - x0 < 40:
                return None
            patch = rgb[y0:y1, x0:x1].astype(np.float32)
            dist = np.max(np.abs(patch - ref_col[None, None, :]), axis=2)
            match = dist < 42.0
            col_cnt = match.sum(axis=0)
            active_cols = col_cnt >= 6
            # Pick the longest contiguous horizontal run (bridging small mask gaps <=16px) so stray pixels never skew center
            runs: list[tuple[int, int]] = []
            st_i: int | None = None
            gap = 0
            for ci, v in enumerate(active_cols):
                if v:
                    if st_i is None:
                        st_i = ci
                    gap = 0
                elif st_i is not None:
                    gap += 1
                    # Bridge across a wide cursor-attached privacy mask (~240px) so the left/right card slivers
                    # stay fused into ONE full-width span instead of ping-ponging between edges.
                    if gap > 280:
                        runs.append((st_i, ci - gap))
                        st_i = None
                        gap = 0
            if st_i is not None:
                runs.append((st_i, len(active_cols) - gap - 1))
            if not runs:
                return None
            bx0, bx1 = max(runs, key=lambda r_pair: r_pair[1] - r_pair[0])
            if (bx1 - bx0) < 16:
                return None
            cx_px = x0 + 0.5 * float(bx0 + bx1)
            ys = np.nonzero(match[:, bx0 : bx1 + 1].sum(axis=1) >= 10)[0]
            if ys.size:
                card_h = float(ys[-1] - ys[0])
                cy_px = y0 + 0.5 * (float(ys[0]) + float(ys[-1])) + min(22.0, max(10.0, 0.14 * card_h))
            else:
                cy_px = float(py)
            return (cx_px * 1000.0 / max(1, w - 1), min(980.0, cy_px * 1000.0 / max(1, h - 1)))

        def _locate_label_field(rgb: Any, label: str) -> tuple[float, float] | None:
            ocr_inst = self.actor._fast_ocr
            if ocr_inst is None and getattr(self.actor, "_use_fast_ocr", False):
                ocr_inst = get_fast_ocr()
            if ocr_inst is None or not getattr(ocr_inst, "available", False):
                return None
            # Single pass on header-masked view (avoids top-title collision & halves CPU load!)
            h, w = rgb.shape[:2]
            y_cut = int(round(h * 0.19))
            masked = rgb.copy()
            masked[:y_cut, :, :] = 18
            jpeg2 = self._encode_masked_jpeg(masked, quality=85)
            # Card headers have a value line directly underneath; disable paragraph-wrap rejection here.
            res2 = ocr_inst.locate_targets(jpeg2, [label], require_isolated_single=False)
            hit2 = res2[0] if res2 else None
            if hit2 is not None and hit2.status == "found" and hit2.point is not None and hit2.point[1] > 190.0:
                nx, ny = hit2.point
                px = int(round(nx * (w - 1) / 1000.0))
                py = int(round(ny * (h - 1) / 1000.0))
                y_lo = min(h - 1, py + max(8, int(h * 0.015)))
                y_hi = min(h, py + max(48, int(h * 0.095)))
                x_lo = max(0, px - max(30, int(w * 0.045)))
                x_hi = min(w, px + max(30, int(w * 0.045)))
                if y_hi > y_lo and x_hi > x_lo:
                    sub_box = rgb[y_lo:y_hi, x_lo:x_hi]
                    bright = (sub_box[:, :, 0] > 235) & (sub_box[:, :, 1] > 235) & (sub_box[:, :, 2] > 235)
                    bys = np.nonzero(bright.sum(axis=1) >= max(12, sub_box.shape[1] // 3))[0]
                    if bys.size >= 8:
                        ny = min(980.0, (y_lo + 0.5 * (float(bys[0]) + float(bys[-1]))) * 1000.0 / max(1, h - 1))
                    elif float(np.mean(sub_box)) > 190.0:
                        ny = min(980.0, ny + 48.0)
                return (nx, ny)
            return None

        try:
            while time.monotonic() < self.deadline and not self.interrupted():
                for ev in self.speech():
                    kind, val = _parse_voice_intent(ev.text)
                    if kind == "release":
                        if ev.received < last_release_recv - 0.02:
                            continue
                        last_release_recv = max(last_release_recv, ev.received)
                        last_intent_onset = max(last_intent_onset, ev.onset)
                        if held:
                            await client.button("left", False)
                            held = False
                        active_label = ""
                        cur_pt = None
                        card_rgb_ref = None
                        vx_norm = 0.0
                        switches += 1
                    elif kind == "target" and val.casefold() != active_label.casefold():
                        if ev.onset < last_intent_onset - 0.05:
                            continue
                        last_intent_onset = max(last_intent_onset, ev.onset)
                        if held:
                            await client.button("left", False)
                            held = False
                        active_label = val
                        cur_pt = None
                        card_rgb_ref = None
                        vx_norm = 0.0
                        switches += 1

                frame_rgb, _, _ = await self.capture_rgb()
                frames += 1
                now = time.monotonic()

                if not active_label:
                    await asyncio.sleep(0.015)
                    continue

                if cur_pt is None:
                    lk = active_label.casefold()
                    pt: tuple[float, float] | None = None
                    if lk in label_colors:
                        pt = _find_card_by_color(frame_rgb, label_colors[lk], lk)
                        if pt is not None:
                            card_rgb_ref = label_colors[lk]
                    if pt is None:
                        if ocr_in_flight or (now - last_ocr_s) < 0.18:
                            await asyncio.sleep(0.015)
                            continue
                        ocr_in_flight = True
                        try:
                            pt = await asyncio.to_thread(_locate_label_field, frame_rgb, active_label)
                        finally:
                            ocr_in_flight = False
                            last_ocr_s = time.monotonic()
                        if pt is None:
                            await asyncio.sleep(0.015)
                            continue
                        card_rgb_ref = _measure_card_color(frame_rgb, pt[0], pt[1])
                        if card_rgb_ref is not None:
                            label_colors[lk] = card_rgb_ref
                    await asyncio.sleep(0.04)
                    frame2, _, _ = await self.capture_rgb()
                    now2 = time.monotonic()
                    pt2 = _track_card_around_mask(frame2, pt[0], pt[1], card_rgb_ref)
                    if pt2 is not None and (now2 - now) > 0.005:
                        dt0 = now2 - now
                        vx_norm = max(-450.0, min(450.0, (pt2[0] - pt[0]) / dt0))
                        cur_pt = (pt2[0], pt[1])
                    else:
                        cur_pt = pt
                        vx_norm = 0.0
                    last_pt_t = now2
                    lost = 0
                    await self.move(self.actor._norm_to_screen(cur_pt, self.region))
                    if not held and not self.interrupted():
                        await client.button("left", True)
                        held = True
                    continue

                dt = max(0.004, min(0.15, now - last_pt_t))
                pred_x = max(15.0, min(985.0, cur_pt[0] + vx_norm * dt))
                pred_y = cur_pt[1]
                tracked = _track_card_around_mask(frame_rgb, pred_x, pred_y, card_rgb_ref)
                if tracked is not None:
                    new_vx = (tracked[0] - cur_pt[0]) / dt
                    if abs(new_vx) <= 500.0:
                        vx_norm = 0.65 * new_vx + 0.35 * vx_norm
                    cur_pt = (tracked[0], 0.35 * tracked[1] + 0.65 * cur_pt[1])
                    last_pt_t = now
                    lost = 0
                    # Velocity lead cancels ~48ms capture+Wayland+canvas compositor lag on moving cards
                    lead_x = cur_pt[0] + (vx_norm * 0.048 if abs(vx_norm) > 35.0 else 0.0)
                    aim_pt = (max(15.0, min(985.0, lead_x)), cur_pt[1])
                    await self.move(self.actor._norm_to_screen(aim_pt, self.region))
                else:
                    lost += 1
                    # Try instant full-playfield color re-lock BEFORE coasting/releasing the mask!
                    lk = active_label.casefold()
                    col_relock = _find_card_by_color(frame_rgb, card_rgb_ref, lk) if card_rgb_ref is not None else None
                    if col_relock is not None:
                        new_vx = (col_relock[0] - cur_pt[0]) / dt
                        if abs(new_vx) <= 500.0:
                            vx_norm = 0.55 * new_vx + 0.45 * vx_norm
                        cur_pt = (col_relock[0], 0.35 * col_relock[1] + 0.65 * cur_pt[1])
                        last_pt_t = now
                        lost = 0
                        lead_x = cur_pt[0] + (vx_norm * 0.048 if abs(vx_norm) > 35.0 else 0.0)
                        await self.move(self.actor._norm_to_screen((max(15.0, min(985.0, lead_x)), cur_pt[1]), self.region))
                    elif lost <= 7 and abs(vx_norm) > 1.0:
                        cur_pt = (pred_x, pred_y)
                        last_pt_t = now
                        await self.move(self.actor._norm_to_screen(cur_pt, self.region))
                    elif not ocr_in_flight and (now - last_ocr_s) >= 0.22:
                        if held:
                            await client.button("left", False)
                            held = False
                            await asyncio.sleep(0.03)
                            frame_rgb, _, _ = await self.capture_rgb()
                            now = time.monotonic()
                        ocr_in_flight = True
                        try:
                            pt = await asyncio.to_thread(_locate_label_field, frame_rgb, active_label)
                        finally:
                            ocr_in_flight = False
                            last_ocr_s = time.monotonic()
                        if pt is not None:
                            new_col = _measure_card_color(frame_rgb, pt[0], pt[1])
                            if new_col is not None:
                                card_rgb_ref = new_col
                                label_colors[active_label.casefold()] = new_col
                            cur_pt = pt
                            last_pt_t = time.monotonic()
                            lost = 0
                            reacquires += 1
                            await self.move(self.actor._norm_to_screen(cur_pt, self.region))
                            if not self.interrupted():
                                await client.button("left", True)
                                held = True
                await asyncio.sleep(0.002)
        finally:
            if held:
                await client.button("left", False)
            if isinstance(orig_partial, (int, float)):
                self.source.partial_interval_s = orig_partial
            self.result.metrics.update(frames=frames, switches=switches, reacquires=reacquires)


    async def hold_and_track(self, *, reacquire_label: str | None = None) -> None:
        voice_targets = list(getattr(self.step, "voice_targets", ()) or ())
        if voice_targets and self.source is not None:
            await self._hold_and_track_voice_switched(voice_targets)
            return
        from .tracking import LocalMotionTracker

        label = str(self.step.reacquire_label if reacquire_label is None else (reacquire_label or ""))
        need_jpeg = self._needs_jpeg_for_target(self.step.target)
        init_rgb, _, used_raw, init_jpeg = await self._capture_rgb_opt_jpeg(need_jpeg=need_jpeg)
        hit = await self.target(init_jpeg, rgb=init_rgb)
        if not hit or self.interrupted() or time.monotonic() >= self.deadline:
            return
        min_track_score = 0.4
        tracker = LocalMotionTracker(
            init_rgb, *hit.point, radius=24, min_score=min_track_score, allow_in_place_handoff=False,
        )
        await self.move(self.actor._norm_to_screen(hit.point, self.region))
        if self.interrupted():
            return
        frames = lost = reacquires = 0
        client = self.actor.client
        try:
            await client.button("left", True)
            while time.monotonic() < self.deadline and not self.interrupted():
                release_terms = [t.strip().casefold() for t in (self.step.release_on or "").split("|") if t.strip()]
                events = self.speech()
                if any(
                    any(term in e.text.casefold() for term in release_terms)
                    or addressed_stop(e.text, self.step.addressee)
                    or (not release_terms and not e.partial and time.monotonic() - self.start >= 1.2 and e.text.strip())
                    for e in events
                ):
                    self.result.status = "interrupted"
                    break
                frame_rgb, _, _ = await self.capture_rgb()
                point, _, score = tracker.update(frame_rgb)
                frames += 1
                if score < min_track_score:
                    lost += 1
                    if lost >= 2:
                        reacquired = await self._try_reacquire(tracker, frame_rgb, reacquire_label=label)
                        if reacquired is not None:
                            point, score = reacquired
                            lost = 0
                            reacquires += 1
                            if self.interrupted() or time.monotonic() >= self.deadline:
                                break
                            await self.move(self.actor._norm_to_screen(point, self.region))
                        elif lost >= 5:
                            self.result.status = "lost"
                            break
                else:
                    lost = 0
                    if self.interrupted() or time.monotonic() >= self.deadline:
                        break
                    await self.move(self.actor._norm_to_screen(point, self.region))
                await asyncio.sleep(0.001)
        finally:
            await client.button("left", False)
            self.result.metrics.update(
                frames=frames,
                fps=round(frames / max(.001, time.monotonic() - self.start), 2),
                reacquires=reacquires,
                used_raw=used_raw,
            )


    async def servo_target(
        self,
        start_xy: tuple[float, float] | None = None,
        *,
        watch_box: Any = None,
        lead_ms: float | None = None,
        trigger_color: Any = None,
        trigger_keys: str | list[str] | tuple[str, ...] | None = None,
        track_timeout_ms: float | None = None,
        repeat: int | None = None,
        cooldown_ms: float | None = None,
        min_ratio: float | None = None,
        tolerance: int | None = None,
        reacquire_label: str | None = None,
        baseline_mode: str | None = None,
    ) -> None:
        from .tracking import LocalMotionTracker

        s = self.step
        eff_timeout_ms = float(track_timeout_ms if track_timeout_ms is not None else s.track_timeout_ms)
        if not math.isfinite(eff_timeout_ms):
            raise ValueError("track_timeout_ms must be finite")
        deadline = self.start + max(0.01, min(60.0, eff_timeout_ms / 1000.0))
        eff_watch_box = watch_box if watch_box is not None else s.watch_box
        raw_lead_ms = float(lead_ms if lead_ms is not None else s.lead_ms)
        if not math.isfinite(raw_lead_ms):
            raise ValueError("lead_ms must be finite")
        eff_lead_ms = max(0.0, min(1000.0, raw_lead_ms))
        eff_trigger_color = (
            trigger_color
            if trigger_color is not None
            else (s.trigger_color if s.trigger_color is not None else s.color)
        )
        raw_tkeys = trigger_keys if trigger_keys is not None else (s.trigger_keys if s.trigger_keys else s.keys)
        key_specs = _normalize_key_specs(raw_tkeys)
        for ks in key_specs:
            if parse_key_spec(ks)[1] is None:
                raise ValueError(f"invalid trigger key: {ks!r}")
        eff_repeat = max(1, min(256, int(repeat if repeat is not None else s.repeat)))
        raw_cooldown_ms = float(cooldown_ms if cooldown_ms is not None else s.cooldown_ms)
        if not math.isfinite(raw_cooldown_ms):
            raise ValueError("cooldown_ms must be finite")
        eff_cooldown_s = max(0.0, raw_cooldown_ms / 1000.0)
        eff_min_ratio = float(min_ratio if min_ratio is not None else (s.min_ratio if s.min_ratio is not None else 0.06))
        eff_tolerance = int(tolerance if tolerance is not None else (s.tolerance if s.tolerance is not None else 65))
        eff_label = str(reacquire_label if reacquire_label is not None else s.reacquire_label)
        eff_baseline_mode = str(baseline_mode if baseline_mode is not None else s.baseline_mode)

        cue: VisualCue | None = None
        if eff_watch_box is not None and key_specs:
            cue = VisualCue(
                eff_watch_box,
                threshold=eff_min_ratio,
                color=eff_trigger_color,
                tolerance=eff_tolerance,
                baseline_mode=eff_baseline_mode,
            )

        explicit_xy = start_xy if start_xy is not None else s.start_xy
        if explicit_xy is None and not s.target and s.points:
            explicit_xy = s.points[0]
        if explicit_xy is not None:
            start_pt: tuple[float, float] = _coords(explicit_xy, 2)  # type: ignore[assignment]
            init_rgb, init_ts, used_raw, _ = await self._capture_rgb_opt_jpeg(need_jpeg=False)
        elif s.target:
            need_jpeg = self._needs_jpeg_for_target(s.target)
            init_rgb, init_ts, used_raw, init_jpeg = await self._capture_rgb_opt_jpeg(need_jpeg=need_jpeg)
            hit = await self.target(init_jpeg, rgb=init_rgb)
            if not hit or self.interrupted() or time.monotonic() >= deadline:
                return
            start_pt = hit.point
        else:
            raise ValueError("servo_target requires target or start_xy")

        if self.interrupted() or time.monotonic() >= deadline:
            return

        min_track_score = 0.4
        tracker = LocalMotionTracker(
            init_rgb, *start_pt, radius=24, min_score=min_track_score, allow_in_place_handoff=False,
        )
        if cue is not None and eff_trigger_color is None:
            # Seed auto-baseline with initial quiet frame so first cue frame can fire immediately
            cue.update(init_rgb)

        prev_sx, prev_sy = self._norm_to_screen_f(start_pt)
        prev_ts = init_ts
        prev_now = time.monotonic()
        vel_t = 0.0
        vel_hist: deque[tuple[float, float, float]] = deque([(0.0, prev_sx, prev_sy)])
        vel_window_s = 0.045
        dup_grace_s = 0.05
        vx = vy = 0.0
        vel_samples = 0
        lead_s = eff_lead_ms / 1000.0
        frames = lost = reacquires = fired = 0
        last_fire = 0.0
        alpha = 0.45  # ~3-frame EMA smoothing factor

        await self.move(self._clamp_screen(prev_sx, prev_sy))

        try:
            while time.monotonic() < deadline and not self.interrupted():
                frame_rgb, frame_ts, _ = await self.capture_rgb()
                now = time.monotonic()
                frames += 1

                # Track target position & update EMA velocity
                point, _, score = tracker.update(frame_rgb)
                reacquired_jump = False
                if score < min_track_score:
                    lost += 1
                    if lost >= 2:
                        reacquired = await self._try_reacquire(tracker, frame_rgb, reacquire_label=eff_label)
                        if reacquired is not None:
                            point, score = reacquired
                            lost = 0
                            reacquires += 1
                            reacquired_jump = True
                        elif lost >= 5:
                            self.result.status = "lost"
                            break
                else:
                    lost = 0

                if score >= min_track_score:
                    cur_sx, cur_sy = self._norm_to_screen_f(point)
                    if reacquired_jump:
                        vx = vy = 0.0
                        vel_samples = 0
                        prev_sx, prev_sy = cur_sx, cur_sy
                        prev_ts, prev_now = frame_ts, now
                        vel_t = 0.0
                        vel_hist.clear()
                        vel_hist.append((0.0, cur_sx, cur_sy))
                    else:
                        raw_dt = frame_ts - prev_ts
                        wall_dt = now - prev_now
                        dt = raw_dt if 0.0 < raw_dt <= 0.5 else wall_dt
                        if dt > 0.5:
                            # Long pause: reset baseline without spiking velocity
                            vx = vy = 0.0
                            vel_samples = 0
                            prev_sx, prev_sy = cur_sx, cur_sy
                            prev_ts, prev_now = frame_ts, now
                            vel_t = 0.0
                            vel_hist.clear()
                            vel_hist.append((0.0, cur_sx, cur_sy))
                        elif dt >= 0.001:
                            is_dup = (
                                tracker.last_scene_motion == 0.0
                                and math.hypot(cur_sx - prev_sx, cur_sy - prev_sy) < 0.5
                            )
                            if not (is_dup and dt < dup_grace_s):
                                vel_t += dt
                                vel_hist.append((vel_t, cur_sx, cur_sy))
                                while len(vel_hist) > 2 and (vel_t - vel_hist[1][0]) >= vel_window_s:
                                    vel_hist.popleft()
                                base_t, base_x, base_y = vel_hist[0]
                                span = vel_t - base_t
                                if span >= 0.001:
                                    inst_vx = max(-6000.0, min(6000.0, (cur_sx - base_x) / span))
                                    inst_vy = max(-6000.0, min(6000.0, (cur_sy - base_y) / span))
                                    if vel_samples == 0:
                                        vx, vy = inst_vx, inst_vy
                                    else:
                                        vx = alpha * inst_vx + (1.0 - alpha) * vx
                                        vy = alpha * inst_vy + (1.0 - alpha) * vy
                                    vel_samples += 1
                                prev_sx, prev_sy = cur_sx, cur_sy
                                prev_ts, prev_now = frame_ts, now

                    aim_pt = self._clamp_screen(cur_sx + vx * lead_s, cur_sy + vy * lead_s)
                    if self.interrupted() or time.monotonic() >= deadline:
                        break
                    await self.move(aim_pt)

                # Check visual alignment cue and fire trigger_keys with <30ms latency
                if cue is not None and cue.update(frame_rgb):
                    if fired == 0 or (now - last_fire) >= eff_cooldown_s:
                        if self.interrupted() or time.monotonic() >= deadline:
                            break
                        last_fire = now
                        self.result.metrics["decision_ms"] = round((time.monotonic() - now) * 1000.0, 2)
                        for ks in key_specs:
                            await self.actor._press_chord(ks, hold_ms=4.0)
                        fired += 1
                        if fired >= eff_repeat:
                            break
                await asyncio.sleep(0.001)
            if cue is not None and fired == 0 and self.result.status == "ok":
                self.result.status = "timeout"
        finally:
            self.result.metrics.update(
                frames=frames,
                fps=round(frames / max(.001, time.monotonic() - self.start), 2),
                fired=fired,
                reacquires=reacquires,
                used_raw=used_raw,
                vx_px_s=round(vx, 2),
                vy_px_s=round(vy, 2),
                lead_ms=round(eff_lead_ms, 1),
            )

