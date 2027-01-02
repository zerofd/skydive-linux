"""Continuous spatial and physics benchmark controllers for ReactiveBenchMixin."""
from __future__ import annotations

import asyncio
import io
import time
from collections import deque
from typing import TYPE_CHECKING, Any

from .keymap import parse_key_spec

if TYPE_CHECKING:
    from .reactive import Reaction


class _ReactiveBenchSolversMixin:
    """Bridge-building and top-view sorting benchmark controllers."""

    if TYPE_CHECKING:
        actor: Any
        step: Any
        region: Any
        source: Any
        result: Reaction
        deadline: float

        def interrupted(self) -> bool: ...
        def speech(self) -> list[Any]: ...
        async def delay(self, seconds: float) -> bool: ...
        async def move(self, point: tuple[int, int]) -> None: ...
        async def capture_rgb(self) -> tuple[Any, float, bool]: ...

    async def bridge_gaps(self) -> None:
        """60 FPS visual-servo bridge builder for scrolling platformers with open gaps.

        Detects solid bright cool-toned lower-playfield platform columns vs dark open gaps,
        traces upward from the lower body to find each bank's exact flat top lip (immune to
        previously drawn strokes, airborne objects, or steep arcs), and draws a single flat
        low-ink line (or gentle straight ramp when bank heights differ) across every unbridged
        gap that has both left and right banks visible.
        """
        import numpy as np

        step = self.step
        client = self.actor.client
        max_strokes = max(1, min(300, int(step.repeat or 200)))
        frames = drawn = 0
        last_draw_s = 0.0
        # Keep short per-gap cooldown so compositor renders each new bridge before re-checking
        recent_mid_xs: deque[tuple[float, float]] = deque(maxlen=16)
        last_gap_mid_x: float | None = None
        same_gap_attempts = 0
        last_erase_s = -10.0
        last_bridge_info: tuple[float, float, float, float] | None = None
        last_motion_rgb: Any = None
        last_progress_s = time.monotonic()
        stuck_repairs = 0

        async def _erase_behind_strokes(rgb: Any, gx0_norm: float) -> bool:
            """Reclaim spent ink by erasing old cyan strokes located safely behind the current gap."""
            h, w = rgb.shape[:2]
            x_limit = max(60, int(round((gx0_norm - 35.0) * (w - 1) / 1000.0)))
            y_lo, y_hi = int(h * 0.25), int(h * 0.80)
            sub = rgb[y_lo:y_hi, 12:x_limit]
            if not sub.size:
                return False
            st_m = (sub[:, :, 0] > 195) & (sub[:, :, 1] > 220) & (sub[:, :, 2] > 235)
            ys_s, xs_s = np.nonzero(st_m)
            if xs_s.size < 80:
                return False
            # Group stroke pixels into coarse horizontal sweeps along existing old strokes
            x_min_px = 12 + int(xs_s.min())
            x_max_px = 12 + int(xs_s.max())
            if x_max_px - x_min_px < 24:
                return False
            y_bins: list[float] = []
            for frac in (0.2, 0.5, 0.8):
                q_x = int(xs_s.min() + (xs_s.max() - xs_s.min()) * frac)
                band = ys_s[np.abs(xs_s - q_x) <= 25]
                if band.size:
                    y_bins.append(float(y_lo + np.median(band)))
            if not y_bins:
                return False
            y_start = y_bins[0] * 1000.0 / max(1, h - 1)
            y_end = y_bins[-1] * 1000.0 / max(1, h - 1)
            x0_n = max(12.0, float(x_min_px) * 1000.0 / max(1, w - 1))
            x1_n = min(max(20.0, gx0_norm - 30.0), float(x_max_px) * 1000.0 / max(1, w - 1))
            if x1_n - x0_n < 15.0:
                return False
            await self.actor._press_chord("e", hold_ms=14.0)
            await asyncio.sleep(0.05)
            try:
                for sweep_i in range(2):
                    ya = y_start + (y_end - y_start) * (0.0 if sweep_i == 0 else 1.0)
                    yb = y_end if sweep_i == 0 else y_start
                    p_a = self.actor._norm_to_screen((x0_n, ya), self.region)
                    p_b = self.actor._norm_to_screen((x1_n, yb), self.region)
                    await self.move(p_a)
                    await client.button("left", True)
                    try:
                        for k in range(1, 5):
                            if self.interrupted():
                                break
                            u = k / 4.0
                            await self.move((int(round(p_a[0] + (p_b[0] - p_a[0]) * u)), int(round(p_a[1] + (p_b[1] - p_a[1]) * u))))
                            await asyncio.sleep(0.025)
                    finally:
                        await client.button("left", False)
            finally:
                await asyncio.sleep(0.04)
                await self.actor._press_chord("e", hold_ms=14.0)
                await asyncio.sleep(0.05)
            return True

        def _detect_shield_bars(rgb: Any) -> list[tuple[float, float, float, float]]:
            """Detect thin horizontal glowing warm/orange warning bars (e.g. falling-hazard shields)."""
            import cv2

            h, w = rgb.shape[:2]
            if h < 120 or w < 200:
                return []
            r = rgb[:, :, 0].astype(np.int16)
            g = rgb[:, :, 1].astype(np.int16)
            b = rgb[:, :, 2].astype(np.int16)
            # Warm amber/orange dashed warning line (excludes darker sky and cool ice)
            warm = ((r > 190) & (g > 110) & ((r - b) > 75)).astype(np.uint8)
            warm[: int(h * 0.24), :] = 0
            warm[int(h * 0.68) :, :] = 0
            closed = cv2.morphologyEx(warm, cv2.MORPH_CLOSE, np.ones((3, 18), np.uint8))
            num, _lbl, stats, _cents = cv2.connectedComponentsWithStats(closed)
            bars: list[tuple[float, float, float, float]] = []
            min_w = max(75, int(round(w * 0.065)))
            for idx in range(1, num):
                x, y, cw, ch, _area = stats[idx]
                if cw < min_w or ch > 16:
                    continue
                sub_w = warm[y : y + ch, x : x + cw]
                raw_cnt = int(sub_w.sum())
                if raw_cnt < max(120, cw * 2):
                    continue
                # Reject fat orange object clusters (e.g. fish icons: h=21..30, raw/w=10..14, med_h=12..15, blobs=1..3)
                # Real horizontal dashed warning bars are thin (raw/w ~4, med_h ~5-6) with >=5 dashes
                if (raw_cnt / float(cw)) > 6.5:
                    continue
                col_sums = sub_w.sum(axis=0)
                act = col_sums[col_sums > 0]
                if act.size == 0 or float(np.median(act)) > 8.5:
                    continue
                n_raw, _rl, rs, _rc = cv2.connectedComponentsWithStats(sub_w)
                n_dashes = sum(1 for k in range(1, n_raw) if int(rs[k, cv2.CC_STAT_AREA]) >= 15)
                if n_dashes < 5:
                    continue
                cy = y + 0.5 * ch
                # Skip if a bright cyan stroke already spans this warning line
                sy0 = max(0, int(cy) - 14)
                sy1 = min(h, int(cy) + 15)
                patch = rgb[sy0:sy1, max(0, x) : min(w, x + cw)]
                if patch.size:
                    st_m = (patch[:, :, 0] > 195) & (patch[:, :, 1] > 220) & (patch[:, :, 2] > 235)
                    if float(st_m.any(axis=0).mean()) >= 0.55:
                        continue
                ov = max(12, int(round(w * 0.012)))
                x_s = max(10.0, float(x - ov)) * 1000.0 / max(1, w - 1)
                x_e = min(float(w - 10), float(x + cw + ov)) * 1000.0 / max(1, w - 1)
                y_n = float(max(20, cy)) * 1000.0 / max(1, h - 1)
                bars.append((x_s, y_n, x_e, y_n))
            return bars

        def _detect_unbridged_gaps(rgb: Any) -> list[tuple[float, float, float, float]]:
            h, w = rgb.shape[:2]
            if h < 120 or w < 200:
                return []
            r = rgb[:, :, 0].astype(np.int16)
            g = rgb[:, :, 1].astype(np.int16)
            b = rgb[:, :, 2].astype(np.int16)
            # Solid cool-cyan lower platform fill (handles vertical brightness gradients
            # while rejecting dark purple sky/mountains and sitting above the bottom waterline)
            ice_fill = ((g - r) > 28) & ((b - g) > 15) & (b > 110)
            y_lo, y_hi = int(h * 0.82), int(h * 0.88)
            col_ice = ice_fill[y_lo:y_hi, :].mean(axis=0) > 0.55
            min_plat_w = max(14, int(round(w * 0.025)))
            runs: list[tuple[int, int]] = []
            st: int | None = None
            for x in range(w):
                if col_ice[x] and st is None:
                    st = x
                elif not col_ice[x] and st is not None:
                    if x - st >= min_plat_w:
                        runs.append((st, x - 1))
                    st = None
            if st is not None and w - st >= min_plat_w:
                runs.append((st, w - 1))
            if len(runs) < 2:
                return []
            scan_y0 = int(h * 0.42)
            plats: list[tuple[int, int, int, int]] = []
            for sx0, sx1 in runs:
                pad = min(8, (sx1 - sx0) // 4)
                mx0, mx1 = sx0 + pad, sx1 - pad
                if mx1 <= mx0:
                    continue
                ice_row = ice_fill[scan_y0:y_hi, mx0:mx1].mean(axis=1) > 0.50
                top_y = y_hi
                gap_run = 0
                for off_y in range(len(ice_row) - 1, -1, -1):
                    if ice_row[off_y]:
                        top_y = scan_y0 + off_y
                        gap_run = 0
                    else:
                        gap_run += 1
                        if gap_run >= 5:
                            break
                # Include thin bright snow/highlight cap immediately above the solid body.
                # Measure at BOTH left and right gap-lip bands separately so mid-bank props
                # (igloos, characters, signs) never pull the landing height below the rim.
                def _cap_top_for_span(xa: int, xb: int) -> int:
                    ct = top_y
                    if xb <= xa:
                        return ct
                    for sy in range(top_y - 1, max(scan_y0, top_y - 22), -1):
                        row = rgb[sy, xa:xb]
                        if ((row[:, 0] > 205) & (row[:, 1] > 210) & (row[:, 2] > 225)).mean() > 0.50:
                            ct = sy
                        else:
                            break
                    return ct

                edge_w = max(8, min(36, (mx1 - mx0) // 3))
                left_lip_y = _cap_top_for_span(mx0, min(mx1, mx0 + edge_w))
                right_lip_y = _cap_top_for_span(max(mx0, mx1 - edge_w), mx1)
                plats.append((sx0, sx1, left_lip_y, right_lip_y))

            min_gap_w = max(16, int(round(w * 0.02)))
            max_gap_w = int(round(w * 0.48))
            gaps: list[tuple[float, float, float, float]] = []
            for (_lx0, lx1, _ll, ly), (rx0, _rx1, ry, _rr) in zip(plats, plats[1:], strict=False):
                gw = rx0 - lx1
                if gw < min_gap_w or gw > max_gap_w:
                    continue
                # Check if a bright stroke already spans the gap AND meets both bank lips within 28px
                gx0_px = lx1 + 2
                gx1_px = rx0 - 2
                span_w = gx1_px - gx0_px
                if span_w > 6:
                    xs_line = np.arange(gx0_px, gx1_px, dtype=np.int32)
                    frac = (xs_line - float(lx1)) / max(1.0, float(rx0 - lx1))
                    ys_line = np.rint(ly + (ry - ly) * frac).astype(np.int32)
                    half_band = max(20, int(round(h * 0.035)))
                    cov = np.zeros(span_w, dtype=bool)
                    end_ok = np.zeros(span_w, dtype=bool)
                    for col_i, (xc, yc) in enumerate(zip(xs_line, ys_line, strict=True)):
                        y0c = max(0, int(yc) - half_band)
                        y1c = min(h, int(yc) + half_band + 1)
                        strip = rgb[y0c:y1c, int(xc)]
                        if strip.size:
                            sm = (strip[:, 0] > 195) & (strip[:, 1] > 220) & (strip[:, 2] > 235)
                            if sm.any():
                                cov[col_i] = True
                                y_near = y0c + float(np.median(np.where(sm)[0]))
                                end_ok[col_i] = abs(y_near - float(yc)) <= 28.0
                    k_end = max(6, span_w // 5)
                    cov_mean = float(cov.mean())
                    if cov_mean >= 0.72 or (
                        cov_mean >= 0.58
                        and float(end_ok[:k_end].mean()) >= 0.45
                        and float(end_ok[-k_end:].mean()) >= 0.45
                    ):
                        continue
                # Overlap slightly onto both banks so walker never falls into seam
                ov = max(8, int(round(w * 0.012)))
                x_start = max(10.0, float(lx1 - ov)) * 1000.0 / max(1, w - 1)
                x_end = min(float(w - 10), float(rx0 + ov)) * 1000.0 / max(1, w - 1)
                y_start = float(max(20, ly - 1)) * 1000.0 / max(1, h - 1)
                y_end = float(max(20, ry - 1)) * 1000.0 / max(1, h - 1)
                gaps.append((x_start, y_start, x_end, y_end))
            return gaps

        try:
            while time.monotonic() < self.deadline and not self.interrupted():
                rgb, _, _ = await self.capture_rgb()
                now = time.monotonic()
                frames += 1
                while recent_mid_xs and (now - recent_mid_xs[0][0]) > 1.8:
                    recent_mid_xs.popleft()
                if (now - last_draw_s) < 0.28:
                    await asyncio.sleep(0.03)
                    continue
                # Prioritize horizontal hazard-shield bars (falling ice warns ~3s ahead)
                shields = _detect_shield_bars(rgb)
                gaps = shields if shields else _detect_unbridged_gaps(rgb)
                if not gaps:
                    # Detect stalled character on an existing slightly-low bridge lip and repair it gently
                    h_s, w_s = rgb.shape[:2]
                    play_sub = rgb[int(h_s * 0.62) : int(h_s * 0.82), int(w_s * 0.05) : int(w_s * 0.95)]
                    if last_motion_rgb is not None and last_motion_rgb.shape == play_sub.shape:
                        d_play = float(np.mean(np.abs(play_sub.astype(np.int16) - last_motion_rgb.astype(np.int16))))
                        if d_play > 1.2:
                            last_progress_s = now
                            stuck_repairs = 0
                            last_motion_rgb = play_sub.copy()
                    else:
                        last_motion_rgb = play_sub.copy()
                        last_progress_s = now
                    if (
                        last_bridge_info is not None
                        and stuck_repairs < 2
                        and (now - last_progress_s) >= 4.2
                        and (now - last_erase_s) >= 3.0
                    ):
                        lg0, lgy0, lg1, lgy1 = last_bridge_info
                        # Erase the right-hand lip of the previous stroke and redraw slightly higher (shallower ramp)
                        lift_n = 7.0 + 4.0 * stuck_repairs
                        await self.actor._press_chord("e", hold_ms=14.0)
                        await asyncio.sleep(0.05)
                        try:
                            pa = self.actor._norm_to_screen((max(15.0, lg0 + 10.0), lgy0), self.region)
                            pb = self.actor._norm_to_screen((min(985.0, lg1 + 10.0), lgy1), self.region)
                            await self.move(pa)
                            await client.button("left", True)
                            try:
                                for k in range(1, 5):
                                    if self.interrupted():
                                        break
                                    u = k / 4.0
                                    await self.move((int(round(pa[0] + (pb[0] - pa[0]) * u)), int(round(pa[1] + (pb[1] - pa[1]) * u))))
                                    await asyncio.sleep(0.025)
                            finally:
                                await client.button("left", False)
                        finally:
                            await asyncio.sleep(0.04)
                            await self.actor._press_chord("e", hold_ms=14.0)
                            await asyncio.sleep(0.05)
                        new_y0 = max(20.0, lgy0 - lift_n)
                        new_y1 = max(20.0, lgy1 - lift_n)
                        n_pts = 5
                        rpts = [
                            self.actor._norm_to_screen(
                                (lg0 + (lg1 - lg0) * i / (n_pts - 1), new_y0 + (new_y1 - new_y0) * i / (n_pts - 1)),
                                self.region,
                            )
                            for i in range(n_pts)
                        ]
                        await self.move(rpts[0])
                        await client.button("left", True)
                        try:
                            for p in rpts[1:]:
                                if self.interrupted():
                                    break
                                await self.move(p)
                                await asyncio.sleep(0.022)
                        finally:
                            await client.button("left", False)
                        last_erase_s = time.monotonic()
                        last_progress_s = last_erase_s
                        stuck_repairs += 1
                        drawn += 1
                        last_draw_s = last_erase_s
                        continue
                    await asyncio.sleep(0.04)
                    continue
                last_progress_s = now
                # Draw the leftmost unbridged gap (or active shield) first
                gx0, gy0, gx1, gy1 = gaps[0]
                mid_x = 0.5 * (gx0 + gx1)
                cooldown_x = 35.0 if not shields else 22.0
                if any(abs(mid_x - pmx) < cooldown_x for _pt, pmx in recent_mid_xs):
                    await asyncio.sleep(0.04)
                    continue
                # If the exact same bridge gap failed to fill twice in a row (likely out of ink),
                # toggle Erase ('e'), clear spent strokes behind the left bank, and toggle back.
                if not shields and last_gap_mid_x is not None and abs(mid_x - last_gap_mid_x) < 42.0:
                    same_gap_attempts += 1
                else:
                    last_gap_mid_x = mid_x if not shields else last_gap_mid_x
                    same_gap_attempts = 1 if not shields else 0
                if not shields and same_gap_attempts >= 1 and (now - last_erase_s) >= 2.6:
                    # Reclaim spent ink proactively when a gap stays open or top-left ink pill is low (<25%)
                    h_i, w_i = rgb.shape[:2]
                    bar = rgb[int(h_i * 0.172) : int(h_i * 0.185), int(w_i * 0.095) : int(w_i * 0.265)]
                    low_bar = bool(bar.size and float(((bar[:, :, 2] > 180) & (bar[:, :, 1] > 160)).mean()) < 0.25)
                    if same_gap_attempts >= 2 or low_bar:
                        if await _erase_behind_strokes(rgb, gx0):
                            last_erase_s = time.monotonic()
                            same_gap_attempts = 0
                            last_draw_s = last_erase_s - 0.10
                            continue
                n_pts = 5
                pts = [
                    self.actor._norm_to_screen(
                        (gx0 + (gx1 - gx0) * i / (n_pts - 1), gy0 + (gy1 - gy0) * i / (n_pts - 1)),
                        self.region,
                    )
                    for i in range(n_pts)
                ]
                await self.move(pts[0])
                await client.button("left", True)
                try:
                    for p in pts[1:]:
                        if self.interrupted():
                            break
                        await self.move(p)
                        await asyncio.sleep(0.022)
                finally:
                    await client.button("left", False)
                drawn += 1
                last_draw_s = time.monotonic()
                if not shields:
                    last_bridge_info = (gx0, gy0, gx1, gy1)
                    stuck_repairs = 0
                recent_mid_xs.append((last_draw_s, mid_x))
                if drawn >= max_strokes:
                    break
        finally:
            await client.button("left", False)
            self.result.metrics.update(frames=frames, bridges=drawn)
        if not drawn and self.result.status == "ok":
            self.result.status = "timeout"


    async def sort_topview(self) -> None:
        """60 FPS orthographic top-view visual-servo pick-and-place sorting controller.

        Generic controller for 3D manipulation apps that expose a right-side orthographic
        top-down drag viewport with a horizontal moving track/belt, colored items, labeled
        destination bins (A/B/C), color-to-bin rule pills (which may hide after an initial
        reveal window), and an Open/Closed + Height readout:
        - Auto-calibrates the neutral orthographic panel, dark belt bounds, and A/B/C bin centers.
        - Caches dot-anchored color->bin rules at the start of every round before they hide.
        - Tracks moving items & belt speed, listens for live spoken reroute/hold commands,
          leads the gripper over the target item, lowers with S until the crosshair turns green
          (or low clearance), closes with Space, lifts with W, carries to the target bin
          (respecting any temporary spoken override), lowers briefly, and releases with Space.
        """
        import re as _re
        import numpy as np
        from PIL import Image
        from .fast_ocr import get_fast_ocr

        client = self.actor.client
        ocr_inst = getattr(self.actor, "_fast_ocr", None)
        if ocr_inst is None and getattr(self.actor, "_use_fast_ocr", False):
            ocr_inst = get_fast_ocr()
        _, w_key = parse_key_spec("w")
        _, s_key = parse_key_spec("s")
        _, space_key = parse_key_spec("space")
        if w_key is None or s_key is None or space_key is None:
            raise ValueError("sort_topview requires w, s, and space key codes")

        max_drops = max(1, min(120, int(self.step.repeat or 60)))
        frames = drops = 0
        cur_level = ""
        cached_rules: dict[str, str] = {}
        last_ocr_s = 0.0
        last_status_s = 0.0
        status_open: bool | None = None
        geom: dict[str, Any] | None = None

        await_override = False
        override_bin: str | None = None
        override_wait_started = 0.0
        last_speech_recv = 0.0
        prev_item_xs: dict[str, tuple[float, float]] = {}
        est_vx_px_s = 12.0
        prev_item_luma: dict[str, float] = {}
        flash_first_color: str | None = None
        flash_watch_until = 0.0

        def _find_topview_geom(rgb: Any) -> dict[str, Any] | None:
            h, w = rgb.shape[:2]
            if h < 200 or w < 300:
                return None
            rx0, rx1 = int(w * 0.68), int(w * 0.99)
            ry0, ry1 = int(h * 0.38), int(h * 0.78)
            sub = rgb[ry0:ry1, rx0:rx1]
            light = (sub[:, :, 0] > 210) & (sub[:, :, 1] > 210) & (sub[:, :, 2] > 210)
            lrows = np.where(light.mean(axis=1) > 0.50)[0]
            if len(lrows) < max(40, int(h * 0.075)):
                return None
            py0, py1 = int(lrows[0]) + ry0, int(lrows[-1]) + ry0
            lcols = np.where(light[lrows[0] : lrows[-1] + 1, :].mean(axis=0) > 0.35)[0]
            if len(lcols) < max(80, int(w * 0.09)):
                return None
            px0, px1 = int(lcols[0]) + rx0, int(lcols[-1]) + rx0
            panel = rgb[py0:py1, px0:px1]
            dark = panel.max(axis=2) < 95
            brows = np.where(dark.mean(axis=1) > 0.40)[0]
            if len(brows) < 8:
                return None
            by0, by1 = int(brows[0]) + py0, int(brows[-1]) + py0
            ph = max(1, py1 - py0)
            bh = by1 - by0
            # Reject corrupted mid-transition belt detections (must sit below the robot base and match belt thickness)
            if bh < 18 or bh > int(ph * 0.48) or by0 < py0 + int(ph * 0.22) or by0 > py0 + int(ph * 0.68):
                return None
            bcols = np.where(dark[brows[0] : brows[-1] + 1, :].mean(axis=0) > 0.40)[0]
            if len(bcols) < 50:
                return None
            bx0, bx1 = int(bcols[0]) + px0, int(bcols[-1]) + px0
            # Locate 3 destination bin labels below the belt
            bins: dict[str, tuple[int, int]] = {}
            bl_y0 = min(py1 - 2, by1 + max(10, int((py1 - by1) * 0.16)))
            bl_y1 = max(bl_y0 + 1, py1 - max(4, int((py1 - by1) * 0.06)))
            below = rgb[bl_y0:bl_y1, bx0:bx1]
            if below.size:
                dlet = below.mean(axis=2) < 205
                cs = dlet.sum(axis=0) > max(3, int(below.shape[0] * 0.10))
                runs: list[tuple[int, int]] = []
                st_i: int | None = None
                for xi in range(len(cs)):
                    if cs[xi] and st_i is None:
                        st_i = xi
                    elif not cs[xi] and st_i is not None:
                        if xi - st_i >= 2:
                            runs.append((st_i + bx0, xi - 1 + bx0))
                        st_i = None
                if st_i is not None and len(cs) - st_i >= 2:
                    runs.append((st_i + bx0, len(cs) - 1 + bx0))
                # Merge split glyphs (e.g. faded "C" split into two strokes) within 8px
                merged: list[tuple[int, int]] = []
                for a, b in runs:
                    if merged and a - merged[-1][1] <= 8:
                        merged[-1] = (merged[-1][0], b)
                    else:
                        merged.append((a, b))
                runs = merged
                if len(runs) == 3:
                    ry_vals = np.where(dlet.any(axis=1))[0]
                    bin_y = bl_y0 + int(ry_vals.mean()) if len(ry_vals) else (by1 + py1) // 2
                    for lbl, (a, b) in zip(("A", "B", "C"), runs, strict=True):
                        bins[lbl] = ((a + b) // 2, bin_y)
            if len(bins) != 3:
                bw = bx1 - bx0
                by_def = by1 + int((py1 - by1) * 0.50)
                bins = {
                    "A": (bx0 + int(bw * 0.29), by_def),
                    "B": (bx0 + int(bw * 0.50), by_def),
                    "C": (bx0 + int(bw * 0.70), by_def),
                }
            return {"panel": (px0, py0, px1, py1), "belt": (bx0, by0, bx1, by1), "bins": bins}

        def _crop_jpeg(arr: Any, scale: int = 1) -> bytes:
            im = Image.fromarray(arr, mode="RGB")
            if scale > 1:
                im = im.resize((arr.shape[1] * scale, arr.shape[0] * scale), Image.Resampling.BICUBIC)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=92)
            return buf.getvalue()

        def _read_rules_and_level(rgb: Any, py1: int) -> tuple[str, dict[str, str]]:
            if ocr_inst is None or not getattr(ocr_inst, "available", False):
                return "", {}
            h, w = rgb.shape[:2]
            lvl_crop = rgb[int(h * 0.11) : int(h * 0.18), int(w * 0.02) : int(w * 0.20)]
            lvl_txt = ocr_inst.extract_text(_crop_jpeg(lvl_crop)) if lvl_crop.size else ""
            m_lv = _re.search(r"\bl\s*([1-9sio])\b", lvl_txt, _re.I)
            _lv_map = {"s": "5", "i": "1", "o": "0"}
            lv_ch = _lv_map.get(m_lv.group(1).lower(), m_lv.group(1)) if m_lv else ""
            lvl = f"L{lv_ch}" if lv_ch in "123456789" else ""
            rcrop = rgb[py1 : min(int(h * 0.92), py1 + int(h * 0.19)), int(w * 0.70) : int(w * 0.99)]
            rules: dict[str, str] = {}
            if rcrop.size:
                import cv2

                panel_txt = ocr_inst.extract_text(_crop_jpeg(rcrop)).lower()
                if "hidden" in panel_txt or "from memory" in panel_txt:
                    return lvl, {}
                rr = rcrop[:, :, 0].astype(np.int16)
                gg = rcrop[:, :, 1].astype(np.int16)
                bb = rcrop[:, :, 2].astype(np.int16)
                masks = {
                    "red": (rr > 165) & ((rr - gg) > 70) & ((rr - bb) > 70),
                    "blue": (bb > 165) & ((bb - rr) > 70) & ((bb - gg) > 15),
                    "green": (gg > 150) & ((gg - rr) > 45) & ((gg - bb) > 35),
                    "yellow": (rr > 155) & (gg > 135) & (bb < 130) & ((rr - bb) > 55) & ((gg - bb) > 45),
                }
                for cname, m in masks.items():
                    # Require a compact circular color dot (rejects thin lines of yellow warning text).
                    num, _lbl, stats, cents = cv2.connectedComponentsWithStats(m.astype(np.uint8))
                    best_dot: tuple[int, int, int] | None = None
                    for idx_c in range(1, num):
                        area_c = int(stats[idx_c, cv2.CC_STAT_AREA])
                        cw_c = int(stats[idx_c, cv2.CC_STAT_WIDTH])
                        ch_c = int(stats[idx_c, cv2.CC_STAT_HEIGHT])
                        if area_c < 90 or cw_c < 8 or ch_c < 8:
                            continue
                        aspect = max(cw_c / float(ch_c), ch_c / float(cw_c))
                        if aspect > 2.2:
                            continue
                        if best_dot is None or area_c > best_dot[0]:
                            best_dot = (area_c, int(round(cents[idx_c, 0])), int(round(cents[idx_c, 1])))
                    if best_dot is None:
                        continue
                    _area_d, cx, cy = best_dot
                    x0 = min(rcrop.shape[1] - 8, cx + 10)
                    x1 = min(rcrop.shape[1], cx + 110)
                    y0 = max(0, cy - 13)
                    y1 = min(rcrop.shape[0], cy + 13)
                    sub = rcrop[y0:y1, x0:x1]
                    if sub.size == 0:
                        continue
                    txt = ocr_inst.extract_text(_crop_jpeg(sub, scale=3)).strip().lower()
                    m_let = _re.search(r"([abc])\s*$", txt)
                    if m_let:
                        rules[cname] = m_let.group(1).upper()
            return lvl, rules

        def _read_status(rgb: Any) -> tuple[bool | None, bool, int | None]:
            if ocr_inst is None or not getattr(ocr_inst, "available", False):
                return None, False, None
            h, w = rgb.shape[:2]
            scrop = rgb[int(h * 0.915) : int(h * 0.992), int(w * 0.70) : int(w * 0.99)]
            if scrop.size == 0:
                return None, False, None
            txt = ocr_inst.extract_text(_crop_jpeg(scrop)).lower()
            holding = "holding" in txt
            is_open: bool | None = True if "open" in txt else (False if ("closed" in txt or holding) else None)
            m_h = _re.search(r"height\s*(\d{1,3})", txt)
            h_cm = int(m_h.group(1)) if m_h else None
            return is_open, holding, h_cm

        def _detect_items(rgb: Any, belt: tuple[int, int, int, int]) -> list[tuple[str, float, float, int, float]]:
            import cv2

            bx0, by0, bx1, by1 = belt
            sx0 = bx0 + max(16, int((bx1 - bx0) * 0.13))
            sx1 = max(sx0 + 1, bx1 - 6)
            sy0 = max(0, by0 - 2)
            sub = rgb[sy0 : by1 + 2, sx0:sx1]
            if sub.size == 0:
                return []
            rr = sub[:, :, 0].astype(np.int16)
            gg = sub[:, :, 1].astype(np.int16)
            bb = sub[:, :, 2].astype(np.int16)
            luma = (rr + gg + bb).astype(np.float32) / 3.0
            # Strict chromatic thresholds reject the cyan crosshair/robot-arm glare (b-g ~ 18 vs real blue ~ 88)
            masks = {
                "red": (rr > 150) & ((rr - gg) > 60) & ((rr - bb) > 60),
                "blue": (bb > 140) & ((bb - rr) > 65) & ((bb - gg) > 40),
                "green": (gg > 130) & ((gg - rr) > 35) & ((gg - bb) > 30),
                "yellow": (rr > 155) & (gg > 135) & (bb < 130) & ((rr - bb) > 55) & ((gg - bb) > 45),
            }
            out: list[tuple[str, float, float, int, float]] = []
            for cname, m in masks.items():
                num, lbl, stats, cents = cv2.connectedComponentsWithStats(m.astype(np.uint8))
                for idx in range(1, num):
                    area = int(stats[idx, cv2.CC_STAT_AREA])
                    cw = int(stats[idx, cv2.CC_STAT_WIDTH])
                    ch = int(stats[idx, cv2.CC_STAT_HEIGHT])
                    if area < 24 or cw < 5 or ch < 5:
                        continue
                    cx = float(cents[idx, 0]) + sx0
                    cy = float(cents[idx, 1]) + sy0
                    lum = float(luma[lbl == idx].mean())
                    out.append((cname, cx, cy, area, lum))
            out.sort(key=lambda it: it[1], reverse=True)
            return out

        def _crosshair_green(rgb: Any, panel: tuple[int, int, int, int]) -> bool:
            px0, py0, px1, py1 = panel
            sub = rgb[py0:py1, px0:px1]
            if sub.size == 0:
                return False
            rr = sub[:, :, 0].astype(np.int16)
            gg = sub[:, :, 1].astype(np.int16)
            bb = sub[:, :, 2].astype(np.int16)
            # Tight neon-lime crosshair threshold + reject large solid green blocks (which are ~200+ filled px)
            lime = (gg > 205) & ((gg - rr) > 85) & ((gg - bb) > 55)
            cnt = int(np.count_nonzero(lime))
            return 14 <= cnt <= 190

        def _consume_speech() -> None:
            nonlocal await_override, override_bin, override_wait_started, last_speech_recv, flash_watch_until
            for ev in self.speech():
                if ev.received <= last_speech_recv:
                    continue
                last_speech_recv = ev.received
                raw_t = str(ev.text or "").strip()
                t = raw_t.lower()
                if not t:
                    continue
                if any(p in t for p in ("hang on", "wait a second", "wait a sec", "wait a moment", "hold on", "hold it", "hold that", "keep holding", "keep the grip", "gripper closed", "grip or closed", "don't drop", "do not drop", "wait for", "wait until", "pause")):
                    await_override = True
                    override_bin = None
                    override_wait_started = time.monotonic()
                if "flash" in t or "flashed first" in t:
                    flash_watch_until = time.monotonic() + 8.0
                # Strip filler phrases like "a second"/"a moment" so English article "a" never maps to Bin A
                t_clean = _re.sub(
                    r"\ba\s+(?:second|sec|moment|bit|min|minute|little|part|block|box|cyl|cylinder|item|drop|bin)\b",
                    " ",
                    t,
                )
                m_pos = _re.search(
                    r"\b(left|far\s+left|first|middle|center|centre|second|right|far\s+right|third)\s+(?:bin|bay|slot|box|one)\b",
                    t_clean,
                )
                m_pos_in = _re.search(
                    r"\b(?:in|into|to|put\s+in|place.*?\bin|send\s+to|drop\s+in)\s+(?:the\s+)?(left|middle|center|centre|right)\b",
                    t_clean,
                )
                m_bin = _re.search(r"\b(?:bin|bay|slot|box|to|in|into|put\s+in|send\s+to|drop\s+in)\s+(?:bin\s+)?([abc]|alpha|bravo|charlie)\b", t_clean)
                _POS_BIN = {
                    "left": "A", "far left": "A", "first": "A",
                    "middle": "B", "center": "B", "centre": "B", "second": "B",
                    "right": "C", "far right": "C", "third": "C",
                }
                if m_pos:
                    pk = _re.sub(r"\s+", " ", m_pos.group(1))
                    override_bin = _POS_BIN[pk]
                    await_override = False
                elif m_pos_in:
                    override_bin = _POS_BIN[m_pos_in.group(1)]
                    await_override = False
                elif m_bin:
                    tok = m_bin.group(1)
                    override_bin = {"alpha": "A", "bravo": "B", "charlie": "C"}.get(tok, tok.upper())
                    await_override = False
                elif await_override:
                    m_phon = _re.search(r"\b(alpha|bravo|charlie|bee|see)\b", t_clean)
                    if m_phon:
                        override_bin = {"alpha": "A", "bravo": "B", "charlie": "C", "bee": "B", "see": "C"}[m_phon.group(1)]
                        await_override = False
                    else:
                        m_cap = _re.search(r"(?:^|[\s,])([ABC])(?:[\s,.\?!]|$)", raw_t)
                        if m_cap:
                            override_bin = m_cap.group(1).upper()
                            await_override = False
                        else:
                            m_lone = _re.search(r"\b([bc])\b", t_clean)
                            if m_lone:
                                override_bin = m_lone.group(1).upper()
                                await_override = False

        last_drag_xy: list[int | None] = [None, None]

        async def _drag_topview(tx: float, ty: float, steps: int = 5, dwell_s: float = 0.025) -> None:
            pt_end = (int(round(tx)), int(round(ty)))
            h_s = int(getattr(client, "height", 800) or 800)
            w_s = int(getattr(client, "width", 1280) or 1280)
            pt_end = (max(0, min(w_s - 1, pt_end[0])), max(0, min(h_s - 1, pt_end[1])))
            if geom is not None:
                px0, py0, px1, py1 = geom["panel"]
                sx = max(px0 + 4, min(px1 - 4, pt_end[0]))
                sy = max(py0 + 4, min(py1 - 4, pt_end[1]))
            else:
                sx, sy = pt_end
            # Perform a real multi-step pointer-held drag from the previous position so IK/drag handlers track smoothly
            if last_drag_xy[0] is not None and last_drag_xy[1] is not None:
                x_prev, y_prev = int(last_drag_xy[0]), int(last_drag_xy[1])
                if geom is not None:
                    px0, py0, px1, py1 = geom["panel"]
                    x_prev = max(px0 + 4, min(px1 - 4, x_prev))
                    y_prev = max(py0 + 4, min(py1 - 4, y_prev))
            else:
                x_prev, y_prev = sx, sy
            await self.move((x_prev, y_prev))
            await client.button("left", True)
            try:
                n_st = max(2, steps)
                for si in range(1, n_st + 1):
                    u = si / float(n_st)
                    mx = int(round(x_prev + (sx - x_prev) * u))
                    my = int(round(y_prev + (sy - y_prev) * u))
                    await asyncio.sleep(0.016)
                    await self.move((mx, my))
                if dwell_s > 0.0:
                    await self.delay(dwell_s)
            finally:
                await client.button("left", False)
            last_drag_xy[0], last_drag_xy[1] = sx, sy

        async def _hold_key_s(code: int, dur_s: float) -> None:
            await client.key(code, True)
            try:
                await self.delay(dur_s)
            finally:
                await client.key(code, False)

        s_down = False
        w_down = False
        try:
            while time.monotonic() < self.deadline and not self.interrupted():
                _consume_speech()
                rgb, _, _ = await self.capture_rgb()
                now = time.monotonic()
                frames += 1

                if geom is None:
                    g_new = _find_topview_geom(rgb)
                    if g_new is not None:
                        geom = g_new
                if geom is None:
                    await asyncio.sleep(0.08)
                    continue

                if (now - last_ocr_s) >= (0.45 if not cached_rules else 1.2):
                    last_ocr_s = now
                    lvl, rules = await asyncio.to_thread(_read_rules_and_level, rgb, geom["panel"][3])
                    if lvl and lvl != cur_level:
                        cur_level = lvl
                        cached_rules = {}
                        await_override = False
                        override_bin = None
                        flash_first_color = None
                        prev_item_xs.clear()
                        prev_item_luma.clear()
                        status_open = None
                        # Ensure gripper starts high & reset cleanly at every new level transition
                        last_drag_xy = [None, None]
                        await _hold_key_s(w_key, 0.35)
                    # Only fill missing color rules so a fading/hidden-rules frame never corrupts cached truth
                    for rc_k, rc_v in rules.items():
                        if rc_k not in cached_rules:
                            cached_rules[rc_k] = rc_v

                if (now - last_status_s) >= 0.40:
                    last_status_s = now
                    so, _shold, _hc = await asyncio.to_thread(_read_status, rgb)
                    if so is not None:
                        status_open = so

                items = _detect_items(rgb, geom["belt"])
                for cname, cx, _cy, _area, lum in items:
                    prev = prev_item_xs.get(cname)
                    if prev is not None and (now - prev[0]) > 0.05 and cx > prev[1]:
                        v = (cx - prev[1]) / (now - prev[0])
                        if 1.0 <= v <= 60.0:
                            est_vx_px_s = 0.6 * v + 0.4 * est_vx_px_s
                    prev_item_xs[cname] = (now, cx)
                    pl = prev_item_luma.get(cname)
                    if now < flash_watch_until and flash_first_color is None and pl is not None and (lum - pl) > 30.0:
                        flash_first_color = cname
                    prev_item_luma[cname] = lum

                if not items:
                    await asyncio.sleep(0.05)
                    continue

                bx0, by0, bx1, by1 = geom["belt"]
                belt_mid_y = 0.5 * (by0 + by1)
                # Urgency-first: if any item approaches the right exit ledge, rescue it before mid-belt items
                danger_x = bx0 + 0.62 * (bx1 - bx0)
                chosen = None
                if items and items[0][1] >= danger_x:
                    chosen = items[0]
                if chosen is None and flash_first_color:
                    chosen = next((it for it in items if it[0] == flash_first_color), None)
                    if chosen is None:
                        flash_first_color = None
                if chosen is None:
                    chosen = next((it for it in items if it[0] in cached_rules), items[0])
                cname, cx, cy, _area, _lum = chosen

                # Ensure gripper is open before descending onto belt
                if status_open is False:
                    await self.actor._press_chord("space", hold_ms=25.0)
                    status_open = True
                    await asyncio.sleep(0.06)
                # Clear any stale override that arrived after the previous drop before starting a new grasp
                _consume_speech()
                if override_bin and not await_override:
                    override_bin = None

                # Approach with belt-velocity lead along belt direction and let IK settle over target
                lead_px = min(28.0, est_vx_px_s * 0.55 + 10.0)
                tx = min(float(bx1 - 6), cx + lead_px)
                await _drag_topview(tx, belt_mid_y, steps=6, dwell_s=0.14)
                if self.interrupted():
                    break

                # Descend with S while holding the top-view pointer continuously on the moving item until green lock
                t_low0 = time.monotonic()
                track_x = cx
                px0_p, py0_p, px1_p, py1_p = geom["panel"]
                cur_dx = int(round(max(px0_p + 4, min(px1_p - 4, tx))))
                cur_dy = int(round(max(py0_p + 4, min(py1_p - 4, belt_mid_y))))
                await self.move((cur_dx, cur_dy))
                await client.button("left", True)
                await client.key(s_key, True)
                s_down = True
                try:
                    while time.monotonic() - t_low0 < 2.25 and not self.interrupted():
                        _consume_speech()
                        rgb2, _, _ = await self.capture_rgb()
                        # Require >=0.55s descent before trusting green lock so mid-air green objects never abort KeyS
                        if (time.monotonic() - t_low0) >= 0.55 and _crosshair_green(rgb2, geom["panel"]):
                            break
                        its2 = _detect_items(rgb2, geom["belt"])
                        cands = [it for it in its2 if it[0] == cname and abs(it[1] - track_x) <= 50.0]
                        if cands:
                            match2 = min(cands, key=lambda it: abs(it[1] - track_x))
                            track_x = match2[1]
                            desc_lead = min(14.0, est_vx_px_s * 0.25 + 3.0)
                            ntx = int(round(max(px0_p + 4, min(px1_p - 4, min(float(bx1 - 6), match2[1] + desc_lead)))))
                            if abs(ntx - cur_dx) >= 3:
                                cur_dx = ntx
                                await self.move((cur_dx, cur_dy))
                        await asyncio.sleep(0.045)
                finally:
                    await client.key(s_key, False)
                    s_down = False
                    await client.button("left", False)
                last_drag_xy[0], last_drag_xy[1] = cur_dx, cur_dy
                if self.interrupted():
                    break

                # Close gripper and lift cleanly above belt, then confirm we actually grabbed an item
                await self.actor._press_chord("space", hold_ms=30.0)
                status_open = False
                await _hold_key_s(w_key, 0.58)
                if self.interrupted():
                    break
                await asyncio.sleep(0.06)
                rgb_chk, _, _ = await self.capture_rgb()
                so_chk, got_item, _hc_chk = await asyncio.to_thread(_read_status, rgb_chk)
                if so_chk is False and not got_item:
                    # Confirmed empty closed grab: re-open and retry immediately instead of wasting a bin trip
                    await self.actor._press_chord("space", hold_ms=25.0)
                    status_open = True
                    continue

                # Remember whether a spoken override arrived while carrying; wait if a spoken
                # hold/reroute instruction is pending OR live speech started during carry!
                async def _wait_hold_if_needed() -> None:
                    nonlocal await_override
                    _consume_speech()
                    act_fn = getattr(self.source, "speech_activity", None) if self.source is not None else None
                    if not await_override and callable(act_fn):
                        is_act, onset_s = act_fn()
                        if (is_act or (onset_s > 0.0 and (time.monotonic() - onset_s) < 2.6)) and override_bin is None:
                            # Wait briefly for an in-flight voice clip/transcript (e.g. "Hold on..." -> "Bin B")
                            w_end = min(self.deadline, max(time.monotonic() + 0.6, onset_s + 3.8))
                            while override_bin is None and time.monotonic() < w_end and not self.interrupted():
                                _consume_speech()
                                if await_override:
                                    break
                                is_a2, onset2 = act_fn()
                                if not is_a2 and onset2 <= onset_s and (time.monotonic() - onset_s) >= 2.6:
                                    break
                                await asyncio.sleep(0.05)
                    if await_override:
                        w_end = min(self.deadline, override_wait_started + 7.5)
                        while await_override and time.monotonic() < w_end and not self.interrupted():
                            _consume_speech()
                            await asyncio.sleep(0.05)
                        await_override = False

                await _wait_hold_if_needed()
                dest_lbl = override_bin or cached_rules.get(cname, "B")
                override_bin = None
                if flash_first_color == cname:
                    flash_first_color = None
                bin_xy = geom["bins"].get(dest_lbl) or geom["bins"].get("B")
                if bin_xy is not None:
                    # Hold pointer over destination bin long enough for MuJoCo IK arm to finish traveling from belt
                    await _drag_topview(float(bin_xy[0]), float(bin_xy[1]), steps=12, dwell_s=1.05)
                    await _wait_hold_if_needed()
                    if override_bin and override_bin != dest_lbl:
                        dest_lbl = override_bin
                        override_bin = None
                        new_xy = geom["bins"].get(dest_lbl)
                        if new_xy is not None:
                            await _drag_topview(float(new_xy[0]), float(new_xy[1]), steps=10, dwell_s=0.85)
                    await _hold_key_s(s_key, 0.35)
                    await self.actor._press_chord("space", hold_ms=35.0)
                    status_open = True
                    drops += 1
                    await asyncio.sleep(0.08)
                    await _hold_key_s(w_key, 0.52)
                if drops >= max_drops:
                    break
        finally:
            if s_down:
                await client.key(s_key, False)
            if w_down:
                await client.key(w_key, False)
            await client.button("left", False)
            self.result.metrics.update(frames=frames, drops=drops, rules=dict(cached_rules))
        if not drops and self.result.status == "ok":
            self.result.status = "timeout"

