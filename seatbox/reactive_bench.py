"""Specialized real-time benchmark controllers mixed into ReactiveControl."""
from __future__ import annotations

import asyncio
import io
import logging
import time
from collections import deque
from typing import TYPE_CHECKING, Any

from ._reactive_bench_layout import _ReactiveBenchLayoutMixin
from ._reactive_bench_solvers import _ReactiveBenchSolversMixin
from .keymap import parse_key_spec

if TYPE_CHECKING:
    from .reactive import Reaction


def _coords(value: Any, count: int) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise ValueError("invalid coordinate count")
    values = tuple(float(v) for v in value)
    if not all(0 <= v <= 1000 for v in values):
        raise ValueError("coordinates must be in 0..1000")
    return values



def _box(value: Any) -> tuple[float, ...]:
    x, y, right, bottom = _coords(value, 4)
    if right <= x or bottom <= y:
        raise ValueError("empty watch box")
    return x, y, right, bottom


_log = logging.getLogger(__name__)


class ReactiveBenchMixin(_ReactiveBenchLayoutMixin, _ReactiveBenchSolversMixin):
    """Arcade/benchmark real-time control loops composed onto ReactiveControl."""

    if TYPE_CHECKING:
        actor: Any
        step: Any
        region: Any
        result: Reaction
        start: float
        deadline: float

        def interrupted(self) -> bool: ...
        async def capture_rgb(self) -> tuple[Any, float, bool]: ...

    async def rhythm_lanes(self) -> None:
        """High-FPS multi-lane visual arrival & key-highlight echo controller.

        Works on any falling-note / keyboard rhythm interface:
        - Auto-calibrates keyboard bounds (x0..x1, strike_y) from low-saturation key pixels inside
          optional `watch_box` (or the lower half of the screen).
        - Maps `keys` (comma-separated white/main lane keys) and optional `black_keys`
          (comma-separated `boundary_idx:key`, e.g. `1:w,2:e,4:t,5:y,6:u,8:o,9:p`).
        - Triggers keys at <20ms latency when falling bright/chromatic notes reach `strike_y`.
        - Records partner key highlights when keys glow without falling notes above them, and
          replays the recorded sequence whenever wide horizontal echo bars cross `strike_y`.
        """
        import numpy as np

        step = self.step
        raw_keys = step.keys if isinstance(step.keys, str) else ",".join(str(k) for k in (step.keys or []))
        white_keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
        if not white_keys:
            raise ValueError("rhythm_lanes requires comma-separated keys")
        for k in white_keys:
            if parse_key_spec(k)[1] is None:
                raise ValueError(f"invalid lane key: {k!r}")

        black_specs: list[tuple[int, str]] = []
        raw_bk = str(getattr(step, "black_keys", "") or "").strip()
        if raw_bk:
            for item in raw_bk.split(","):
                item = item.strip()
                if not item or ":" not in item:
                    continue
                idx_s, k_s = item.split(":", 1)
                b_idx = int(idx_s.strip())
                k_clean = k_s.strip()
                if parse_key_spec(k_clean)[1] is None:
                    raise ValueError(f"invalid black key: {k_clean!r}")
                black_specs.append((b_idx, k_clean))

        def _calibrate_lanes(rgb: Any) -> tuple[int, int, int, int, list[dict[str, Any]]] | None:
            arr = rgb.astype(np.float32)
            h, w = arr.shape[:2]
            if step.watch_box is not None:
                bx0, by0, bx1, by1 = _box(step.watch_box)
                x0 = int(round(bx0 * (w - 1) / 1000.0))
                x1 = int(round(bx1 * (w - 1) / 1000.0))
                y0 = int(round(by0 * (h - 1) / 1000.0))
                y1 = int(round(by1 * (h - 1) / 1000.0))
            else:
                sat = arr.max(axis=2) - arr.min(axis=2)
                lum = arr.mean(axis=2)
                y_s0, y_s1 = int(h * 0.76), int(h * 0.95)
                # Detect bright neutral white-key columns (excludes darker side curtains/borders)
                strip = (sat[y_s0:y_s1, :] < 55) & (lum[y_s0:y_s1, :] > 175)
                cols = np.nonzero(strip.mean(axis=0) > 0.40)[0]
                if cols.size < max(80, int(w * 0.2)):
                    # Fallback for lower-luminance keyboards
                    strip = (sat[y_s0:y_s1, :] < 55) & (lum[y_s0:y_s1, :] > 85)
                    cols = np.nonzero(strip.mean(axis=0) > 0.45)[0]
                if cols.size < max(80, int(w * 0.2)):
                    return None
                x0, x1 = int(cols[0]), int(cols[-1])
                row_m = lum[:, x0:x1].mean(axis=1)
                ys0, ys1 = int(h * 0.58), int(h * 0.85)
                y0 = ys0 + int(np.argmax(np.diff(row_m[ys0:ys1]))) + 1
                y1 = min(h - 1, y0 + max(80, int(h * 0.23)))
            span_w = x1 - x0
            if span_w < len(white_keys) * 16 or y0 < 40:
                return None
            nw = len(white_keys)
            kw = span_w / float(nw)
            lanes: list[dict[str, Any]] = []
            for i, k in enumerate(white_keys):
                cx_rel = (i + 0.5) * kw
                cx = x0 + cx_rel
                lanes.append({
                    "key": k,
                    "is_black": False,
                    "cx_rel": cx_rel,
                    "kx0": max(x0, int(cx - kw * 0.22)),
                    "kx1": min(x1, int(cx + kw * 0.22)),
                    "ky0": min(y1 - 4, y0 + int((y1 - y0) * 0.65)),
                    "ky1": min(y1, y0 + int((y1 - y0) * 0.90)),
                })
            for b_idx, k in black_specs:
                if 1 <= b_idx < nw:
                    cx_rel = b_idx * kw
                    cx = x0 + cx_rel
                    lanes.append({
                        "key": k,
                        "is_black": True,
                        "cx_rel": cx_rel,
                        "kx0": max(x0, int(cx - kw * 0.14)),
                        "kx1": min(x1, int(cx + kw * 0.14)),
                        "ky0": y0 + int((y1 - y0) * 0.15),
                        "ky1": y0 + int((y1 - y0) * 0.48),
                    })
            return x0, x1, y0, y1, lanes

        cal = None
        cal_rgb = None
        frames = hits = echoed = 0
        # Wait up to 12s for keyboard to appear (e.g. after countdown)
        cal_deadline = min(self.deadline, self.start + 12.0)
        while time.monotonic() < cal_deadline and not self.interrupted():
            rgb, _, _ = await self.capture_rgb()
            frames += 1
            cal = _calibrate_lanes(rgb)
            if cal is not None:
                cal_rgb = rgb
                break
            await asyncio.sleep(0.04)
        if cal is None or cal_rgb is None:
            self.result.status = "timeout"
            return

        x0, x1, strike_y, kb_y1, lanes = cal
        n_lanes = len(lanes)
        kw = (x1 - x0) / float(len(white_keys))
        min_run_px = max(14, int(round(kw * 0.24)))
        strip_y0 = max(0, strike_y - 22)
        strip_y1 = max(strip_y0 + 4, strike_y - 6)
        base_strip = cal_rgb[strip_y0:strip_y1, x0:x1, :].astype(np.float32)
        key_base: list[Any] = [
            cal_rgb[ln["ky0"]:ln["ky1"], ln["kx0"]:ln["kx1"], :].astype(np.float32) for ln in lanes
        ]
        lane_armed = [True] * n_lanes
        lane_off_frames = [3] * n_lanes
        lane_last_fire = [0.0] * n_lanes
        part_armed = [True] * n_lanes
        part_off_frames = [3] * n_lanes
        key_lit_armed = [True] * n_lanes
        echo_armed = True
        echo_off_frames = 5
        echo_last_fire = 0.0
        echo_queue: deque[str] = deque(maxlen=64)
        echo_played_since_partner = False
        last_part_s = 0.0
        min_gap_s = max(0.13, min(0.22, float(step.cooldown_ms or 140.0) / 1000.0))
        echo_min_gap_s = max(0.21, min_gap_s)
        max_hits = max(1, min(1000, int(step.repeat or 500)))

        def _nearest_lane_idx(cx_rel: float) -> int:
            return min(range(n_lanes), key=lambda idx: abs(lanes[idx]["cx_rel"] - cx_rel))

        def _find_block_lanes(mask: Any, *, min_w: int | None = None) -> set[int]:
            thresh_w = min_run_px if min_w is None else min_w
            col_active = mask.mean(axis=0) > 0.42
            out: set[int] = set()
            st_i: int | None = None
            for ci, v in enumerate(col_active):
                if v and st_i is None:
                    st_i = ci
                elif not v and st_i is not None:
                    if ci - st_i >= thresh_w:
                        out.add(_nearest_lane_idx((st_i + ci) * 0.5))
                    st_i = None
            if st_i is not None and len(col_active) - st_i >= thresh_w:
                out.add(_nearest_lane_idx((st_i + len(col_active)) * 0.5))
            return out

        while time.monotonic() < self.deadline and not self.interrupted():
            rgb, _, _ = await self.capture_rgb()
            now = time.monotonic()
            frames += 1
            h_f, w_f = rgb.shape[:2]
            if strike_y >= h_f or x1 > w_f:
                await asyncio.sleep(0.01)
                continue

            # Ignore inter-round / results modals covering the keyboard (white keys darken sharply)
            kb_sample = rgb[min(h_f - 1, strike_y + 100):min(h_f, kb_y1), x0:x1]
            if kb_sample.size and float(np.mean(kb_sample)) < 95.0:
                echo_queue.clear()
                echo_played_since_partner = False
                for i in range(n_lanes):
                    lane_armed[i] = True
                    lane_off_frames[i] = 3
                    part_armed[i] = True
                    part_off_frames[i] = 3
                echo_armed = True
                echo_off_frames = 5
                await asyncio.sleep(0.02)
                continue

            strip = rgb[strip_y0:strip_y1, x0:x1, :].astype(np.float32)
            if base_strip is None or base_strip.shape != strip.shape:
                base_strip = strip.copy()
                for i, ln in enumerate(lanes):
                    key_base[i] = rgb[ln["ky0"]:ln["ky1"], ln["kx0"]:ln["kx1"], :].astype(np.float32)
                await asyncio.sleep(0.002)
                continue

            r_c, _g_c, b_c = strip[:, :, 0], strip[:, :, 1], strip[:, :, 2]
            sat_c = strip.max(axis=2) - strip.min(axis=2)
            diff_l = np.max(np.abs(strip - base_strip), axis=2)

            # Detect optional right-panel amber/gold status badge ("Listen" turn) without catching dark red curtains
            listen_active = False
            if w_f >= 640 and h_f >= 400:
                rp = rgb[int(h_f * 0.29):int(h_f * 0.36), int(w_f * 0.855):int(w_f * 0.955)]
                if rp.size:
                    r_rp = rp[:, :, 0].astype(np.int16)
                    g_rp = rp[:, :, 1].astype(np.int16)
                    b_rp = rp[:, :, 2].astype(np.int16)
                    gold_px = int(np.count_nonzero((r_rp > 180) & (g_rp > 140) & (b_rp < 130) & ((r_rp - b_rp) > 60)))
                    cyan_px = int(np.count_nonzero((b_rp > 170) & (g_rp > 160) & ((b_rp - r_rp) > 40)))
                    listen_active = gold_px >= 80 and gold_px > cyan_px * 2

            # 1. Detect horizontal echo bars spanning >=65% of keyboard width (modals already excluded above)
            line_pix = ((b_c > 102.0) & (r_c > 80.0) & (diff_l > 26.0)) | (diff_l > 42.0)
            row_cov = line_pix.mean(axis=1)
            max_cov = float(row_cov.max()) if row_cov.size else 0.0
            if max_cov >= 0.65:
                echo_off_frames = 0
                if echo_armed and echo_queue and not listen_active and (now - echo_last_fire) >= echo_min_gap_s:
                    echo_armed = False
                    echo_last_fire = now
                    ek = echo_queue.popleft()
                    echo_played_since_partner = True
                    # Prevent post-echo hit-burst/glow on the echoed key from triggering a duplicate cool-lane press
                    for li, ln in enumerate(lanes):
                        if ln["key"] == ek:
                            lane_armed[li] = False
                            lane_off_frames[li] = 0
                            lane_last_fire[li] = now
                    await self.actor._press_chord(ek, hold_ms=16.0)
                    hits += 1
                    echoed += 1
                    if hits >= max_hits:
                        break
                await asyncio.sleep(0.002)
                continue
            elif max_cov < 0.20:
                echo_off_frames += 1
                if echo_off_frames >= 5:
                    echo_armed = True

            # 2. Color-separated contiguous falling blocks:
            #    - Cool/blue/cyan/violet blocks -> player's own notes (press exact centroid lane)
            #    - Warm/amber/gold blocks -> partner demonstration notes (record into echo_queue, DO NOT press)
            #    Skip cool detection while an echo bar is entering OR right after an echo press (hit-burst glow).
            echo_glow_active = echo_last_fire > 0.0 and (now - echo_last_fire) < 0.34
            cool_mask = (b_c > 170.0) & ((b_c - r_c) > 10.0) & (sat_c > 42.0)
            warm_mask = (r_c > 185.0) & ((r_c - b_c) > 48.0)
            exit_run_px = max(6, min_run_px // 3)
            cool_lanes = set() if (max_cov >= 0.45 or listen_active or echo_glow_active) else _find_block_lanes(cool_mask)
            cool_occ = set() if (max_cov >= 0.45 or listen_active or echo_glow_active) else _find_block_lanes(cool_mask, min_w=exit_run_px)
            warm_lanes = _find_block_lanes(warm_mask)
            warm_occ = _find_block_lanes(warm_mask, min_w=exit_run_px)

            # Fallback for non-color-coded monochrome/neutral falling tiles ONLY when not in partner/Listen/echo mode
            if not cool_lanes and not warm_lanes and not warm_occ and not listen_active and not echo_glow_active and max_cov < 0.45:
                gen_mask = (diff_l > 48.0) & (sat_c > 48.0) & (strip.max(axis=2) > 170.0)
                cool_lanes = _find_block_lanes(gen_mask)
                cool_occ = _find_block_lanes(gen_mask, min_w=exit_run_px)

            for i in range(n_lanes):
                if i not in cool_occ:
                    lane_off_frames[i] += 1
                    if lane_off_frames[i] >= 3:
                        lane_armed[i] = True
                else:
                    lane_off_frames[i] = 0
                if i in cool_lanes and lane_armed[i] and (now - lane_last_fire[i]) >= min_gap_s:
                    lane_armed[i] = False
                    lane_off_frames[i] = 0
                    lane_last_fire[i] = now
                    await self.actor._press_chord(lanes[i]["key"], hold_ms=16.0)
                    hits += 1
                    if hits >= max_hits:
                        break
            if hits >= max_hits:
                break

            for i in range(n_lanes):
                if i not in warm_occ:
                    part_off_frames[i] += 1
                    if part_off_frames[i] >= 3:
                        part_armed[i] = True
                else:
                    part_off_frames[i] = 0
                if i in warm_lanes and part_armed[i]:
                    part_armed[i] = False
                    part_off_frames[i] = 0
                    if echo_played_since_partner or (echo_queue and last_part_s > 0.0 and (now - last_part_s) > 3.5):
                        echo_queue.clear()
                        echo_played_since_partner = False
                    echo_queue.append(lanes[i]["key"])
                    last_part_s = now

            if max_cov < 0.06 and not cool_lanes and not warm_lanes:
                base_strip = 0.985 * base_strip + 0.015 * strip

            # Secondary partner highlight observer (only if partner highlights keys directly without falling blocks)
            if not cool_lanes and not warm_lanes and max_cov < 0.10:
                lit_now: list[int] = []
                for i, ln in enumerate(lanes):
                    if now - lane_last_fire[i] < 0.35:
                        continue
                    kp = rgb[ln["ky0"]:ln["ky1"], ln["kx0"]:ln["kx1"], :].astype(np.float32)
                    if not kp.size or key_base[i] is None or key_base[i].shape != kp.shape:
                        continue
                    kdiff = float(np.mean(np.abs(kp - key_base[i])))
                    if kdiff < 12.0:
                        key_lit_armed[i] = True
                        key_base[i] = 0.98 * key_base[i] + 0.02 * kp
                    elif kdiff >= 28.0 and key_lit_armed[i]:
                        if (now - last_part_s) > 0.35 or last_part_s == 0.0:
                            lit_now.append(i)
                if 1 <= len(lit_now) <= 2:
                    for i in lit_now:
                        key_lit_armed[i] = False
                        if echo_played_since_partner or (echo_queue and last_part_s > 0.0 and (now - last_part_s) > 3.5):
                            echo_queue.clear()
                            echo_played_since_partner = False
                        echo_queue.append(lanes[i]["key"])
                        last_part_s = now

            await asyncio.sleep(0.002)

        self.result.metrics.update(frames=frames, fired=hits, echoed=echoed, lanes=n_lanes)
        if not hits and self.result.status == "ok":
            self.result.status = "timeout"


    async def watch_cue_bars(self) -> None:
        """60 FPS two-phase countdown cue-bar watcher with async fast-VLM action classification.

        Tracks thin horizontal progress bars (warning/amber phase -> active/cyan phase) in the
        upper cue-bar band (supporting 1 or 2 simultaneous bars and horizontal layout shifts):
        1. When a warm preparation bar appears, captures a 2-frame motion strip ~0.40s into the
           preparation window so the async fast-VLM classifier sees the full anticipation animation.
        2. Fires the classified key with <16ms precision the instant a new active/cyan bar appears
           (or as soon as the in-flight classifier completes if it finishes slightly after onset).
        """
        import numpy as np
        from PIL import Image

        step = self.step
        clf = getattr(self.actor, "classifier_fn", None)
        if clf is None:
            raise ValueError("watch_cue_bars requires a planner classifier_fn")
        valid_keys = [k.strip() for k in (str(step.keys or "1,2,3,4,5")).split(",") if k.strip()]
        for k in valid_keys:
            if parse_key_spec(k)[1] is None:
                raise ValueError(f"invalid cue key: {k!r}")
        valid_set = set(valid_keys)
        # Default tightly to the pure horizontal progress-bar row (excludes header text above!)
        wb = _box(step.watch_box) if step.watch_box is not None else (200.0, 246.0, 800.0, 268.0)
        max_hits = max(1, min(200, int(step.repeat or 60)))
        frames = hits = 0
        pending_tasks: set[asyncio.Task[Any]] = set()
        ready_queue: deque[dict[str, Any]] = deque(maxlen=8)

        def _find_h_runs(mask: Any, x_off: int, *, min_w: int = 8) -> list[tuple[int, int]]:
            col_any = np.any(mask, axis=0)
            runs: list[tuple[int, int]] = []
            st_i: int | None = None
            gap = 0
            for ci, v in enumerate(col_any):
                if v:
                    if st_i is None:
                        st_i = ci
                    gap = 0
                elif st_i is not None:
                    gap += 1
                    if gap > 10:
                        end = ci - gap
                        if end - st_i >= min_w:
                            runs.append((x_off + st_i, x_off + end))
                        st_i = None
                        gap = 0
            if st_i is not None:
                end = len(col_any) - gap
                if end - st_i >= min_w:
                    runs.append((x_off + st_i, x_off + end))
            return runs

        def _make_cue_jpeg(rgb_now: Any) -> bytes:
            # Crop tightly to the active animation stage (excludes top countdown bar, bottom filmstrip & buttons)
            # and apply contrast/brightness lift for low-contrast silhouettes.
            from PIL import ImageEnhance

            h_p, w_p = rgb_now.shape[:2]
            y_top = int(h_p * 0.265)
            y_bot = int(h_p * 0.725)
            x_left = int(w_p * 0.04)
            x_right = int(w_p * 0.96)
            im_b = Image.fromarray(rgb_now[y_top:y_bot, x_left:x_right], mode="RGB").resize((640, 224), Image.Resampling.BILINEAR)
            if float(np.asarray(im_b).mean()) < 105.0:
                im_b = ImageEnhance.Brightness(im_b).enhance(1.45)
                im_b = ImageEnhance.Contrast(im_b).enhance(1.30)
            buf = io.BytesIO()
            im_b.save(buf, format="JPEG", quality=86)
            raw_j = buf.getvalue()
            mask_fn = getattr(self.actor, "_apply_privacy_mask", None)
            return mask_fn(raw_j, self.region) if callable(mask_fn) else raw_j

        def _read_button_legend(rgb_now: Any) -> str:
            """Read bottom numbered button word labels left-to-right via local FastOCR (0 hardcoding)."""
            try:
                from PIL import ImageOps, ImageStat

                from .fast_ocr import get_fast_ocr

                ocr = getattr(self.actor, "_fast_ocr", None)
                if ocr is None and getattr(self.actor, "_use_fast_ocr", True):
                    ocr = get_fast_ocr()
                if ocr is None or not getattr(ocr, "available", False):
                    return ""
                h_p, w_p = rgb_now.shape[:2]
                sub = Image.fromarray(rgb_now[int(h_p * 0.895) : int(h_p * 0.96), :], mode="RGB").convert("L")
                if not sub.size[0] or not sub.size[1]:
                    return ""
                if float(ImageStat.Stat(sub).mean[0]) < 128.0:
                    sub = ImageOps.invert(sub)
                sw, sh = sub.size
                if max(sw, sh) < 320:
                    sc = 2
                    sw, sh = sw * sc, sh * sc
                    sub = sub.resize((sw, sh), Image.Resampling.BICUBIC)
                raw_words = ocr._scan_gray_bytes(sub.tobytes(), sw, sh)
                cand = [x for x in raw_words if len(x.word) >= 3 and x.word.isalpha()]
                if len(cand) >= 2:
                    hs = sorted(max(1, x.y2 - x.y1) for x in cand)
                    med_h = hs[len(hs) // 2]
                    cand = [x for x in cand if (x.y2 - x.y1) >= 0.65 * med_h]
                    cand.sort(key=lambda x: x.x1)
                if len(cand) >= 2:
                    pairs = [f"{valid_keys[i]}: {w.word.capitalize()}" for i, w in enumerate(cand[: len(valid_keys)])]
                    return ", ".join(pairs)
            except Exception as exc:
                _log.debug("ignored fallback error in reactive_bench:%d: %s", 2187, exc)
                return ""
            return ""

        cached_legend: str = ""
        last_legend_s: float = 0.0

        def _cue_signature(rgb_a: Any, rgb_b: Any) -> Any:
            """Extract an in-memory normalized motion/glyph patch signature (only for static-bg scenes)."""
            if rgb_a is None or rgb_b is None or rgb_a.shape != rgb_b.shape:
                return None
            h_p, w_p = rgb_b.shape[:2]
            ya, yb = int(h_p * 0.28), int(h_p * 0.72)
            xa, xb = int(w_p * 0.08), int(w_p * 0.92)
            diff = np.abs(rgb_b[ya:yb, xa:xb].astype(np.int16) - rgb_a[ya:yb, xa:xb].astype(np.int16)).max(axis=2)
            # Reject scrolling-camera backgrounds where >18% of pixels change globally
            if float(np.mean(diff > 28)) > 0.18:
                return None
            ys, xs = np.nonzero(diff > 32)
            if ys.size < 45:
                return None
            cy_c = int(np.median(ys))
            cx_c = int(np.median(xs))
            half = max(36, int(round(min(h_p, w_p) * 0.085)))
            y0c = max(0, cy_c - half)
            y1c = min(diff.shape[0], cy_c + half)
            x0c = max(0, cx_c - half)
            x1c = min(diff.shape[1], cx_c + half)
            if (y1c - y0c) < 20 or (x1c - x0c) < 20:
                return None
            crop = diff[y0c:y1c, x0c:x1c].astype(np.uint8)
            small = np.asarray(Image.fromarray(crop, mode="L").resize((20, 20), Image.Resampling.BILINEAR), dtype=np.float32)
            vec = small.reshape(-1)
            norm = float(np.linalg.norm(vec))
            return (vec / norm) if norm > 1e-4 else None

        cue_sig_cache: list[tuple[Any, str]] = []

        _GENERAL_ACTION_VISUAL_HINTS: dict[str, str] = {
            "jump": "character leaping/airborne high above ground or upward chevron",
            "leap": "character leaping/airborne high above ground or upward chevron",
            "hop": "character leaping/airborne high above ground or upward chevron",
            "crash": "falling object/pot mid-air or orange shatter starburst",
            "drop": "falling object/pot mid-air or orange shatter starburst",
            "fall": "falling object/pot mid-air or orange shatter starburst",
            "smash": "falling object/pot mid-air or orange shatter starburst",
            "break": "falling object/pot mid-air or orange shatter starburst",
            "meow": "white sound/speech burst lines near character head or mouth",
            "bark": "white sound/speech burst lines near character head or mouth",
            "talk": "white sound/speech burst lines near character head or mouth",
            "shout": "white sound/speech burst lines near character head or mouth",
            "call": "white sound/speech burst lines near character head or mouth",
            "bell": "bicycle/rider silhouette or concentric white ringing wave circles",
            "ring": "bicycle/rider silhouette or concentric white ringing wave circles",
            "bike": "bicycle/rider silhouette or concentric white ringing wave circles",
            "honk": "approaching vehicle/car silhouette",
            "splash": "flat blue-grey oval water puddle or splash on the ground",
            "water": "flat blue-grey oval water puddle or splash on the ground",
            "puddle": "flat blue-grey oval water puddle or splash on the ground",
            "step": "ground puddle or footstep marker",
        }

        prev_yes_set: set[str] = set()
        last_fired_at: dict[str, float] = {}

        async def _classify_cue(entry: dict[str, Any], rgb_a: Any, rgb_b: Any, exclude_keys: list[str]) -> None:
            nonlocal cached_legend, last_legend_s, prev_yes_set
            sig = _cue_signature(rgb_a, rgb_b) if not exclude_keys else None
            if sig is not None and cue_sig_cache:
                best_sim, best_key = max(((float(np.dot(sig, cs)), ck) for cs, ck in cue_sig_cache), default=(0.0, ""))
                if best_sim >= 0.88 and best_key in valid_set:
                    entry["key"] = best_key
                    entry["done"].set()
                    return
            now_l = time.monotonic()
            if not cached_legend or (now_l - last_legend_s) >= 2.5:
                leg = await asyncio.to_thread(_read_button_legend, rgb_b)
                if leg:
                    cached_legend = leg
                last_legend_s = now_l
            parsed_pairs: list[tuple[str, str]] = []
            if cached_legend:
                for chunk in cached_legend.split(","):
                    if ":" in chunk:
                        kp, wp = chunk.split(":", 1)
                        kp_c, wp_c = kp.strip().lower(), wp.strip().lower()
                        if kp_c in valid_set and wp_c:
                            parsed_pairs.append((kp_c, wp_c))
            if parsed_pairs:
                check_lines = []
                for kp_c, wp_c in parsed_pairs:
                    if kp_c in exclude_keys:
                        continue
                    hint = _GENERAL_ACTION_VISUAL_HINTS.get(wp_c, f"{wp_c} visual cue")
                    check_lines.append(f"{kp_c}. {hint}: ?")
                if not check_lines:
                    check_lines = [f"{kp_c}. {_GENERAL_ACTION_VISUAL_HINTS.get(wp_c, wp_c)}: ?" for kp_c, wp_c in parsed_pairs]
                prompt = (
                    "Ignore flat static background scenery, windows, and sky. "
                    "Multiple cues can appear together — answer YES or NO independently for EACH line:\n"
                    + "\n".join(check_lines)
                )
            else:
                excl = f" Ignore any already-queued action ({', '.join(exclude_keys)})." if exclude_keys else ""
                prompt = (
                    f"Button keys: {valid_keys}. "
                    f"Look for the active visual cue/anticipation indicator.{excl} "
                    f"Reply with ONLY the single matching button key ({', '.join(valid_keys)}) or 0 for none."
                )
            try:
                jpeg = await asyncio.to_thread(_make_cue_jpeg, rgb_b)
                ans = await clf(jpeg, prompt)
                ans_dict = ans if isinstance(ans, dict) else {}
                raw_keys = ans_dict.get("keys")
                chosen_k = ""
                if isinstance(raw_keys, list) and raw_keys:
                    cands = [str(x).strip().lower() for x in raw_keys if str(x).strip().lower() in valid_set]
                    entry["all_yes"] = cands
                    non_excl = [x for x in cands if x not in exclude_keys]
                    pool = non_excl or cands
                    # When multiple cues appear simultaneously, prefer newly-appearing ones (absent from prior frame),
                    # breaking ties by least-recently-fired so overlapping cues don't collapse onto the lowest key number.
                    fresh = [x for x in pool if x not in prev_yes_set]
                    rank_pool = fresh or pool
                    chosen_k = min(rank_pool, key=lambda x: last_fired_at.get(x, 0.0)) if rank_pool else ""
                    prev_yes_set = set(cands)
                if not chosen_k:
                    k = str(ans_dict.get("key") or "").strip().lower()
                    if k in valid_set:
                        chosen_k = k
                if chosen_k in valid_set:
                    entry["key"] = chosen_k
                    if sig is not None and len(cue_sig_cache) < 24:
                        cue_sig_cache.append((sig, chosen_k))
            except Exception as exc:
                _log.debug("ignored fallback error in reactive_bench:%d: %s", 2321, exc)
                pass
            finally:
                entry["done"].set()

        prev_warm_count = 0
        prev_cyan_count = 0
        prev_cyan_centers: list[float] = []
        last_warm_spawn_s = 0.0
        last_cyan_fire_s = 0.0
        last_cue_activity_s = time.monotonic()
        awaiting_fire: deque[tuple[float, dict[str, Any]]] = deque(maxlen=6)

        try:
            while time.monotonic() < self.deadline and not self.interrupted():
                rgb, _, _ = await self.capture_rgb()
                now = time.monotonic()
                frames += 1
                h, w = rgb.shape[:2]
                x0 = int(round(wb[0] * (w - 1) / 1000.0))
                y0 = int(round(wb[1] * (h - 1) / 1000.0))
                x1 = int(round(wb[2] * (w - 1) / 1000.0))
                y1 = int(round(wb[3] * (h - 1) / 1000.0))
                band = rgb[y0:y1, x0:x1]
                if not band.size:
                    await asyncio.sleep(0.01)
                    continue
                r_c = band[:, :, 0].astype(np.int16)
                g_c = band[:, :, 1].astype(np.int16)
                b_c = band[:, :, 2].astype(np.int16)
                warm = (r_c > 185) & (g_c > 145) & (b_c < 165) & ((r_c - b_c) > 45)
                cyan = (g_c > 180) & (b_c > 160) & (r_c < 175) & ((g_c - r_c) > 30)
                # Reject full-screen warm/amber or sepia transition overlays (e.g. countdown leader cards)
                if np.any(warm):
                    ya_bg = max(0, y0 - 40)
                    yb_bg = max(ya_bg + 1, y0 - 8)
                    bg_strip = rgb[ya_bg:yb_bg, x0:x1]
                    if bg_strip.size:
                        br_c = bg_strip[:, :, 0].astype(np.int16)
                        bg_c = bg_strip[:, :, 1].astype(np.int16)
                        bb_c = bg_strip[:, :, 2].astype(np.int16)
                        bg_warm = (br_c > 155) & (bg_c > 125) & (bb_c < 150) & ((br_c - bb_c) > 35)
                        pill_luma = float(np.median(0.299 * br_c + 0.587 * bg_c + 0.114 * bb_c))
                        pill_sepia = float(np.mean((br_c > 75) & (bg_c > 60) & ((br_c - bb_c) > 22)))
                        mid_sepia = float(np.mean((br_c > 85) & (bg_c > 70) & (bb_c < 120) & ((br_c - bb_c) > 25)))
                        if (
                            float(np.mean(bg_warm)) > 0.35
                            or (pill_sepia > 0.45 and pill_luma > 68.0)
                            or (mid_sepia > 0.30 and float(np.mean(br_c)) > 82.0)
                        ):
                            warm = np.zeros_like(warm, dtype=bool)
                warm_runs = _find_h_runs(warm, x0, min_w=10)
                cyan_runs = _find_h_runs(cyan, x0, min_w=16)
                warm_cnt = len(warm_runs)
                cyan_cnt = len(cyan_runs)

                # Spawn a new pre-cue entry whenever warm bar count increases (handles 0->1 and 1->2!)
                max_warm_w = max((rx1 - rx0 for rx0, rx1 in warm_runs), default=0)
                if warm_cnt > prev_warm_count and (now - last_warm_spawn_s) >= 0.25:
                    for _ in range(warm_cnt - prev_warm_count):
                        entry: dict[str, Any] = {
                            "started": now,
                            "rgb_start": rgb.copy(),
                            "peak_w": max_warm_w,
                            "launched": False,
                            "key": None,
                            "done": asyncio.Event(),
                        }
                        ready_queue.append(entry)
                    last_warm_spawn_s = now
                if warm_cnt > 0 and ready_queue:
                    ready_queue[-1]["peak_w"] = max(ready_queue[-1]["peak_w"], max_warm_w)

                # Launch async classification early (~0.06-0.10s into warm bar) so the result lands
                # BEFORE cyan onset even on fast L4/L5 lead times (0.80-0.95s) and avoids -np 1 queueing!
                for entry in list(ready_queue):
                    shrinking_fast = warm_cnt > 0 and entry["peak_w"] >= 60 and max_warm_w < entry["peak_w"] * 0.85
                    elapsed_w = now - entry["started"]
                    if not entry["launched"] and (elapsed_w >= 0.10 or shrinking_fast or (elapsed_w >= 0.06 and entry.get("rgb_start") is not None)):
                        if elapsed_w < 0.10 and not shrinking_fast:
                            # Check if clear scene motion is already visible between start and now
                            ha = entry["rgb_start"].shape[0]
                            diff_mean = float(np.mean(np.abs(rgb[int(ha*0.24):int(ha*0.72), ::4].astype(np.int16) - entry["rgb_start"][int(ha*0.24):int(ha*0.72), ::4].astype(np.int16))))
                            if diff_mean < 0.8:
                                continue
                        entry["launched"] = True
                        excl = [
                            e["key"]
                            for e in list(ready_queue) + [x[1] for x in awaiting_fire]
                            if e is not entry and e.get("key")
                        ]
                        t = asyncio.create_task(_classify_cue(entry, entry["rgb_start"], rgb.copy(), excl))
                        pending_tasks.add(t)
                        t.add_done_callback(pending_tasks.discard)
                        entry["rgb_start"] = None

                # Prune stale unconsumed warm entries older than 5s
                while ready_queue and (now - ready_queue[0]["started"]) > 5.0:
                    ready_queue.popleft()

                # Trigger exact active firing on any new CYAN bar (handles 0->1, 1->2, and simultaneous swap!)
                cyan_centers = [0.5 * (rx0 + rx1) for rx0, rx1 in cyan_runs]
                new_cyan_n = max(
                    cyan_cnt - prev_cyan_count,
                    sum(1 for cx in cyan_centers if all(abs(cx - px) > 70.0 for px in prev_cyan_centers))
                    if prev_cyan_centers
                    else cyan_cnt,
                )
                if new_cyan_n > 0 and (now - last_cyan_fire_s) >= 0.12:
                    for _ in range(new_cyan_n):
                        if ready_queue:
                            ent = ready_queue.popleft()
                            if not ent["launched"]:
                                ent["launched"] = True
                                excl = [
                                    e["key"]
                                    for e in list(ready_queue) + [x[1] for x in awaiting_fire]
                                    if e is not ent and e.get("key")
                                ]
                                t = asyncio.create_task(_classify_cue(ent, ent["rgb_start"], rgb.copy(), excl))
                                pending_tasks.add(t)
                                t.add_done_callback(pending_tasks.discard)
                                ent["rgb_start"] = None
                            awaiting_fire.append((now, ent))
                        else:
                            ent = {
                                "started": now,
                                "rgb_start": None,
                                "peak_w": 0,
                                "launched": True,
                                "key": None,
                                "done": asyncio.Event(),
                            }
                            excl = [
                                e["key"]
                                for e in list(ready_queue) + [x[1] for x in awaiting_fire]
                                if e is not ent and e.get("key")
                            ]
                            t = asyncio.create_task(_classify_cue(ent, rgb.copy(), rgb.copy(), excl))
                            pending_tasks.add(t)
                            t.add_done_callback(pending_tasks.discard)
                            awaiting_fire.append((now, ent))
                    last_cyan_fire_s = now
                    last_cue_activity_s = now
                elif warm_cnt == 0 and prev_warm_count > 0 and cyan_cnt == 0 and ready_queue:
                    # 1-phase shrinking warm bar finished without a cyan phase
                    ent = ready_queue.popleft()
                    if not ent["launched"] and ent.get("rgb_start") is not None:
                        ent["launched"] = True
                        t = asyncio.create_task(_classify_cue(ent, ent["rgb_start"], rgb.copy(), []))
                        pending_tasks.add(t)
                        t.add_done_callback(pending_tasks.discard)
                        ent["rgb_start"] = None
                    awaiting_fire.append((now, ent))
                prev_warm_count = warm_cnt
                prev_cyan_count = cyan_cnt
                prev_cyan_centers = cyan_centers

                # Fire any cyan-triggered entries whose classification is ready (within 1.25s active window)
                still_waiting: deque[tuple[float, dict[str, Any]]] = deque()
                while awaiting_fire:
                    onset_s, ent = awaiting_fire.popleft()
                    if ent["done"].is_set():
                        chosen = ent.get("key")
                        all_yes = ent.get("all_yes") or []
                        if (
                            chosen
                            and chosen == getattr(self, "_last_cue_key", "")
                            and (now - getattr(self, "_last_cue_key_s", 0.0)) < 0.90
                            and len(all_yes) > 1
                        ):
                            alt = next((k for k in all_yes if k != chosen and k in valid_set), None)
                            if alt:
                                chosen = alt
                        if chosen and chosen in valid_set and (now - onset_s) <= 1.25:
                            await self.actor._press_chord(chosen, hold_ms=16.0)
                            self._last_cue_key = chosen
                            self._last_cue_key_s = now
                            last_fired_at[chosen] = now
                            hits += 1
                            last_cue_activity_s = now
                            if hits >= max_hits:
                                break
                    elif (now - onset_s) <= 1.15:
                        still_waiting.append((onset_s, ent))
                awaiting_fire = still_waiting
                if hits >= max_hits:
                    break
                if (now - last_cue_activity_s) >= 22.0 and not ready_queue and not awaiting_fire:
                    self.result.status = "not_found"
                    break
                await asyncio.sleep(0.004)
        finally:
            for t in list(pending_tasks):
                if not t.done():
                    t.cancel()
            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)
            self.result.metrics.update(frames=frames, fired=hits)
        if not hits and self.result.status == "ok":
            self.result.status = "timeout"

