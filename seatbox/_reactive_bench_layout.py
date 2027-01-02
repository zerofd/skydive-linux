"""Geometry, matching, and grid benchmark controllers for ReactiveBenchMixin."""
from __future__ import annotations

import asyncio
import io
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .reactive import Reaction


class _ReactiveBenchLayoutMixin:
    """Color-row, silhouette, and schedule-grid benchmark controllers."""

    if TYPE_CHECKING:
        actor: Any
        result: Reaction
        deadline: float

        def interrupted(self) -> bool: ...
        async def move(self, point: tuple[int, int]) -> None: ...
        async def capture_rgb(self) -> tuple[Any, float, bool]: ...

    async def match_color_row(self) -> None:
        """General visual matcher for a row of small target swatches above clickable color-cycling buttons.

        Detects saturated circular target indicators (upper band) and larger clickable buttons (lower band)
        left-to-right, then clicks each mismatched button until its core hue/RGB matches the corresponding target.
        """
        import cv2
        import numpy as np

        def _detect_row_pass(
            rgb: Any,
            *,
            y_fracs: tuple[float, float],
            x_fracs: tuple[float, float],
            sat_min: int,
            val_min: int,
            aspect_tol: float,
            small_range: tuple[int, int],
            big_min: int,
            close_k: int = 0,
        ) -> tuple[list[tuple[float, float, Any]], list[tuple[float, float, Any]]]:
            h, w = rgb.shape[:2]
            y0, y1 = int(h * y_fracs[0]), int(h * y_fracs[1])
            x0, x1 = int(w * x_fracs[0]), int(w * x_fracs[1])
            sub = rgb[y0:y1, x0:x1]
            if sub.size == 0:
                return [], []
            hsv = cv2.cvtColor(sub, cv2.COLOR_RGB2HSV)
            mask = ((hsv[:, :, 1] > sat_min) & (hsv[:, :, 2] > val_min)).astype(np.uint8)
            if close_k > 0:
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
            num, _lbl, stats, cents = cv2.connectedComponentsWithStats(mask)
            small: list[tuple[float, float, Any]] = []
            big: list[tuple[float, float, Any]] = []
            for i in range(1, num):
                area = int(stats[i, cv2.CC_STAT_AREA])
                cw, ch = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
                if cw < 12 or ch < 12 or abs(cw - ch) > max(cw, ch) * aspect_tol:
                    continue
                cx, cy = float(cents[i, 0]) + x0, float(cents[i, 1]) + y0
                rr = max(4, min(cw, ch) // 3)
                patch = rgb[max(0, int(cy - rr)) : min(h, int(cy + rr)), max(0, int(cx - rr)) : min(w, int(cx + rr))].astype(np.float32)
                sat = patch.max(axis=2) - patch.min(axis=2)
                valid = sat > 45
                col = patch[valid].mean(axis=0) if valid.any() else patch.mean(axis=(0, 1))
                # Store normalized circular HSV hue [0..180) so bulb glow/specular whiteness never skews matching
                hsv_p = cv2.cvtColor(np.asarray([[col.clip(0, 255)]], dtype=np.uint8), cv2.COLOR_RGB2HSV)[0, 0]
                hue_v = float(hsv_p[0])
                if small_range[0] <= area <= small_range[1]:
                    small.append((cx, cy, hue_v))
                elif area >= big_min:
                    big.append((cx, cy, hue_v))

            def _cluster_rows(items: list[tuple[float, float, Any]], tol_y: float = 18.0) -> list[list[tuple[float, float, Any]]]:
                if not items:
                    return []
                by_y = sorted(items, key=lambda t: t[1])
                rows: list[list[tuple[float, float, Any]]] = [[by_y[0]]]
                for it in by_y[1:]:
                    if abs(it[1] - rows[-1][-1][1]) <= tol_y:
                        rows[-1].append(it)
                    else:
                        rows.append([it])
                return [sorted(r, key=lambda t: t[0]) for r in rows]

            big_rows = _cluster_rows(big)
            if not big_rows:
                return [], []
            big_row = max(big_rows, key=lambda r: (len(r), r[0][1]))
            big_y = float(np.mean([t[1] for t in big_row]))
            # Filter small circles to horizontal row bands strictly above the bulb row (rejects header icons/emojis)
            small_rows = [r for r in _cluster_rows(small) if float(np.mean([t[1] for t in r])) < big_y - 40.0]
            if not small_rows:
                return [], big_row
            exact_matches = [r for r in small_rows if len(r) == len(big_row)]
            if exact_matches:
                small_row = max(exact_matches, key=lambda r: float(np.mean([t[1] for t in r])))
            else:
                small_row = max(small_rows, key=lambda r: (len(r), float(np.mean([t[1] for t in r]))))
            return small_row, big_row

        def _detect_row(rgb: Any) -> tuple[list[tuple[float, float, Any]], list[tuple[float, float, Any]]]:
            sm, bg = _detect_row_pass(
                rgb,
                y_fracs=(0.22, 0.78),
                x_fracs=(0.16, 0.84),
                sat_min=85,
                val_min=155,
                aspect_tol=0.45,
                small_range=(320, 2200),
                big_min=2800,
            )
            if sm and len(sm) == len(bg) and len(sm) >= 2:
                return sm, bg
            # Fallback pass for dim/low-sat bulbs, wide rows, specular white centers, or 2200..2800 area dead zone
            sm2, bg2 = _detect_row_pass(
                rgb,
                y_fracs=(0.18, 0.82),
                x_fracs=(0.10, 0.90),
                sat_min=55,
                val_min=115,
                aspect_tol=0.55,
                small_range=(280, 2250),
                big_min=2251,
                close_k=11,
            )
            if sm2 and len(sm2) == len(bg2) and len(sm2) >= 2:
                return sm2, bg2
            return sm, bg

        def _color_match(a: float, b: float) -> bool:
            d = abs(float(a) - float(b)) % 180.0
            return min(d, 180.0 - d) <= 12.0

        clicks = 0
        max_clicks = 32
        targets: list[tuple[float, float, Any]] = []
        bulbs: list[tuple[float, float, Any]] = []
        # Poll briefly in case match_color_row fired right during a fade/transition onto the color row
        wait_end = min(self.deadline, time.monotonic() + 2.5)
        while time.monotonic() < wait_end and not self.interrupted():
            rgb0, _, _ = await self.capture_rgb()
            targets, bulbs = _detect_row(rgb0)
            if targets and len(targets) == len(bulbs) and len(targets) >= 2:
                break
            await asyncio.sleep(0.08)
        if not targets or len(targets) != len(bulbs):
            self.result.status = "not_found"
            self.result.metrics.update(targets=len(targets), bulbs=len(bulbs))
            return

        client = self.actor.client
        for idx in range(len(targets)):
            t_col = targets[idx][2]
            bx, by, b_col = bulbs[idx]
            attempts = 0
            while not _color_match(t_col, b_col) and attempts < 6 and clicks < max_clicks and not self.interrupted():
                await self.move((int(round(bx)), int(round(by))))
                await client.button("left", True)
                await asyncio.sleep(0.025)
                await client.button("left", False)
                clicks += 1
                attempts += 1
                # Wait for Wayland compositor + CSS glow transition so we never read a stale pre-click bulb color
                await asyncio.sleep(0.24)
                rgb_n, _, _ = await self.capture_rgb()
                tgts_n, bulbs_n = _detect_row(rgb_n)
                if len(tgts_n) != len(targets) or len(bulbs_n) != len(bulbs):
                    break
                t_col = tgts_n[idx][2]
                bx, by, b_col = bulbs_n[idx]
        self.result.metrics.update(matched=len(targets), clicks=clicks)


    async def match_silhouettes(self) -> None:
        """General visual matcher dragging colored bottom icon cards onto matching gray top silhouettes.

        Detects saturated rectangular cards in the lower band, isolates each card icon against its
        smooth gradient background, isolates each neutral-gray silhouette directly above it, solves
        optimal one-to-one pairing via soft-blur IoU + cosine similarity (Hungarian assignment), and
        drags every card onto its matched silhouette in a single fast pass.
        """
        import cv2
        import numpy as np
        from .tracking import _hungarian_min_cost

        def _pad_sq(crop: Any, size: int = 48) -> Any:
            ch, cw = crop.shape
            side = max(ch, cw)
            sq = np.zeros((side, side), np.uint8)
            oy, ox = (side - ch) // 2, (side - cw) // 2
            sq[oy : oy + ch, ox : ox + cw] = crop
            return cv2.resize(sq.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)

        def _extract_pairs(rgb: Any) -> tuple[list[tuple[int, int, int, int]], list[Any], list[Any]]:
            h, w = rgb.shape[:2]
            y0b, y1b, x0, x1 = int(h * 0.62), int(h * 0.89), int(w * 0.14), int(w * 0.86)
            sub_b = rgb[y0b:y1b, x0:x1]
            if sub_b.size == 0:
                return [], [], []
            hsv_b = cv2.cvtColor(sub_b, cv2.COLOR_RGB2HSV)
            card_m = ((hsv_b[:, :, 1] > 70) & (hsv_b[:, :, 2] > 95)).astype(np.uint8)
            card_m = cv2.morphologyEx(card_m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            n, _lbl, st, _ct = cv2.connectedComponentsWithStats(card_m)
            cards: list[tuple[int, int, int, int]] = []
            for i in range(1, n):
                a = int(st[i, cv2.CC_STAT_AREA])
                cw, ch = int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT])
                if a > 5000 and ch > 100 and cw > 60:
                    cards.append((x0 + int(st[i, cv2.CC_STAT_LEFT]), y0b + int(st[i, cv2.CC_STAT_TOP]), cw, ch))
            cards.sort(key=lambda b: b[0])
            if len(cards) < 2:
                return [], [], []
            cm: list[Any] = []
            sm: list[Any] = []
            y0t, y1t = int(h * 0.345), int(h * 0.560)
            for bx, by, bw, bh in cards:
                px, py = max(6, bw // 10), max(12, bh // 7)
                cp = rgb[by + py : by + bh - py, bx + px : bx + bw - px]
                if cp.size == 0:
                    return [], [], []
                bg_row = np.median(np.concatenate([cp[:, :4, :], cp[:, -4:, :]], axis=1).astype(np.float32), axis=1)
                diff = np.linalg.norm(cp.astype(np.float32) - bg_row[:, None, :], axis=2)
                cmask = (diff > 36.0).astype(np.uint8)
                cmask = cv2.morphologyEx(cmask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
                ys, xs = np.where(cmask > 0)
                cm.append(
                    _pad_sq(cmask[int(np.min(ys)) : int(np.max(ys)) + 1, int(np.min(xs)) : int(np.max(xs)) + 1])
                    if xs.size >= 50
                    else np.zeros((48, 48), np.float32)
                )

                spx = max(12, bw // 7)
                sp = rgb[y0t:y1t, bx + spx : bx + bw - spx]
                if sp.size == 0:
                    return [], [], []
                shsv = cv2.cvtColor(sp, cv2.COLOR_RGB2HSV)
                slum = sp.mean(axis=2).astype(np.float32)
                bg_l = float(np.percentile(slum, 25))
                smask = ((shsv[:, :, 1] < 58) & (slum > bg_l + 18.0)).astype(np.uint8)
                smask = cv2.morphologyEx(smask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                sys_i, sxs_i = np.where(smask > 0)
                sm.append(
                    _pad_sq(smask[int(np.min(sys_i)) : int(np.max(sys_i)) + 1, int(np.min(sxs_i)) : int(np.max(sxs_i)) + 1])
                    if sxs_i.size >= 40
                    else np.zeros((48, 48), np.float32)
                )
            return cards, cm, sm

        def _sim(a: Any, b: Any) -> float:
            ab = cv2.GaussianBlur(a, (5, 5), 1.3)
            bb = cv2.GaussianBlur(b, (5, 5), 1.3)
            na, nb = float(np.linalg.norm(ab)), float(np.linalg.norm(bb))
            cos = float(np.sum(ab * bb) / (na * nb)) if na > 1e-4 and nb > 1e-4 else 0.0
            inter = float(np.sum(np.minimum(a, b)))
            union = float(np.sum(np.maximum(a, b)))
            iou = inter / union if union > 1e-4 else 0.0
            return 0.50 * iou + 0.50 * cos

        cards: list[tuple[int, int, int, int]] = []
        cm: list[Any] = []
        sm: list[Any] = []
        slot_cy = 0
        # Park pointer off the card/slot area so the cursor never corrupts icon masks
        await self.move((10, 10))
        await asyncio.sleep(0.05)
        wait_end = min(self.deadline, time.monotonic() + 2.5)
        while time.monotonic() < wait_end and not self.interrupted():
            rgb0, _, _ = await self.capture_rgb()
            slot_cy = int(round(rgb0.shape[0] * 0.452))
            cards, cm, sm = _extract_pairs(rgb0)
            if len(cards) >= 2:
                # Settle briefly so CSS entrance fade finishes before computing silhouette masks
                await asyncio.sleep(0.18)
                rgb0, _, _ = await self.capture_rgb()
                cards2, cm2, sm2 = _extract_pairs(rgb0)
                if len(cards2) >= len(cards):
                    cards, cm, sm = cards2, cm2, sm2
                break
            await asyncio.sleep(0.08)
        if len(cards) < 2:
            self.result.status = "not_found"
            self.result.metrics.update(cards=len(cards))
            return

        n = len(cards)
        cost = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(n):
                cost[i, j] = 1.0 - _sim(cm[i], sm[j])
        pairs = _hungarian_min_cost(cost)
        client = self.actor.client
        dragged = 0
        for ci, sj in sorted(pairs):
            if self.interrupted():
                break
            bx, by, bw, bh = cards[ci]
            sx_b, _sy_b, sw_b, _sh_b = cards[sj]
            p_src = (bx + bw // 2, by + bh // 2)
            p_dst = (sx_b + sw_b // 2, slot_cy)
            await self.move(p_src)
            await client.button("left", True)
            await asyncio.sleep(0.03)
            try:
                for step_i in range(1, 6):
                    if self.interrupted():
                        break
                    u = step_i / 5.0
                    await self.move((int(round(p_src[0] + (p_dst[0] - p_src[0]) * u)), int(round(p_src[1] + (p_dst[1] - p_src[1]) * u))))
                    await asyncio.sleep(0.018)
            finally:
                await client.button("left", False)
            dragged += 1
            await asyncio.sleep(0.09)
        self.result.metrics.update(matched=n, dragged=dragged)


    async def solve_schedule_grid(self) -> None:
        """General visual constraint-grid solver: inspects each tray item's notes panel, solves placement, and submits.

        Detects colored stage header columns, left-hand time row labels, circular bottom tray badges,
        and the corner orange submit checkmark. Clicks each badge sequentially to read its right-side
        constraint panel (required/forbidden time chips with red diagonal strike detection + colored
        stage pills), runs an exact backtracking CSP assignment placing every badge into an open
        constraint-satisfying cell, verifies tray clearance, and clicks the checkmark button.
        """
        import re as _re

        import cv2
        import numpy as np
        from PIL import Image

        from .fast_ocr import get_fast_ocr

        ocr_inst = getattr(self.actor, "_fast_ocr", None)
        if ocr_inst is None and getattr(self.actor, "_use_fast_ocr", False):
            ocr_inst = get_fast_ocr()

        def _ocr_crop(arr: Any, scale: int = 2) -> str:
            if ocr_inst is None or not getattr(ocr_inst, "available", False) or arr.size == 0:
                return ""
            im = Image.fromarray(arr, mode="RGB")
            if scale > 1:
                im = im.resize((arr.shape[1] * scale, arr.shape[0] * scale), Image.Resampling.BICUBIC)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=92)
            return str(ocr_inst.extract_text(buf.getvalue()) or "").strip()

        def _detect_grid(rgb: Any) -> tuple[list[tuple[int, int, int, str]], list[tuple[int, str]], list[tuple[int, int]], tuple[int, int] | None]:
            h, w = rgb.shape[:2]
            hy0, hy1, hx0, hx1 = int(h * 0.25), int(h * 0.37), int(w * 0.22), int(w * 0.76)
            hdr = rgb[hy0:hy1, hx0:hx1]
            rr, gg, bb = hdr[:, :, 0].astype(np.int16), hdr[:, :, 1].astype(np.int16), hdr[:, :, 2].astype(np.int16)
            stage_masks = {
                "sun": ((rr > 215) & (gg > 140) & (bb < 95)).astype(np.uint8),
                "moon": ((bb > 205) & ((bb - rr) > 60)).astype(np.uint8),
                "star": ((rr > 205) & (bb > 130) & (gg < 155)).astype(np.uint8),
            }
            cols: list[tuple[int, int, int, str]] = []
            for sname, m in stage_masks.items():
                m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
                n, _lbl, st, _ct = cv2.connectedComponentsWithStats(m)
                for i in range(1, n):
                    if int(st[i, cv2.CC_STAT_AREA]) > 2500 and int(st[i, cv2.CC_STAT_WIDTH]) > 80:
                        cols.append((hx0 + int(st[i, 0]) + int(st[i, 2]) // 2, hy0 + int(st[i, 1]) + int(st[i, 3]) // 2, int(st[i, 2]), sname))
            cols.sort(key=lambda c: c[0])
            if not cols:
                return [], [], [], None

            tx1 = max(20, cols[0][0] - cols[0][2] // 2 - 6)
            tx0 = max(0, tx1 - int(w * 0.12))
            ty0, ty1 = int(h * 0.36), int(h * 0.82)
            t_sub = rgb[ty0:ty1, tx0:tx1]
            t_br = (t_sub.mean(axis=2) > 165).astype(np.uint8)
            row_sum = t_br.sum(axis=1)
            rows: list[tuple[int, str]] = []
            in_r = False
            ry_s = 0
            for y, v in enumerate(row_sum):
                if v >= 10 and not in_r:
                    in_r = True
                    ry_s = y
                elif v < 10 and in_r:
                    if y - ry_s >= 10:
                        cy = ty0 + (ry_s + y) // 2
                        crop = t_sub[max(0, ry_s - 6) : min(t_sub.shape[0], y + 6), :]
                        txt = _ocr_crop(crop, scale=2)
                        m_h = _re.search(r"(18|20|22|00|02|16|14)", txt)
                        rows.append((cy, m_h.group(1) if m_h else txt))
                    in_r = False
            if in_r and len(row_sum) - ry_s >= 10:
                cy = ty0 + (ry_s + len(row_sum)) // 2
                crop = t_sub[max(0, ry_s - 6) : len(row_sum), :]
                txt = _ocr_crop(crop, scale=2)
                m_h = _re.search(r"(18|20|22|00|02|16|14)", txt)
                rows.append((cy, m_h.group(1) if m_h else txt))

            by0, by1, bx0, bx1 = int(h * 0.80), int(h * 0.93), int(w * 0.24), int(w * 0.76)
            b_sub = rgb[by0:by1, bx0:bx1]
            lum = b_sub.mean(axis=2)
            bg_l = float(np.percentile(lum, 20))
            mid = lum[int(b_sub.shape[0] * 0.30) : int(b_sub.shape[0] * 0.72), :]
            col_on = (mid > bg_l + 55.0).mean(axis=0) > 0.35
            badges: list[tuple[int, int]] = []
            in_b = False
            sx = 0
            for x, v in enumerate(col_on):
                if v and not in_b:
                    in_b = True
                    sx = x
                elif not v and in_b:
                    bw = x - sx
                    if 40 <= bw <= 115:
                        badges.append((bx0 + (sx + x) // 2, by0 + b_sub.shape[0] // 2))
                    elif bw > 115:
                        k = max(2, int(round(bw / 86.0)))
                        for j in range(k):
                            badges.append((bx0 + int(sx + (j + 0.5) * bw / k), by0 + b_sub.shape[0] // 2))
                    in_b = False
            if in_b and len(col_on) - sx >= 40:
                bw = len(col_on) - sx
                badges.append((bx0 + (sx + len(col_on)) // 2, by0 + b_sub.shape[0] // 2))

            sy0, sy1, sx0, sx1 = int(h * 0.78), int(h * 0.93), int(w * 0.76), int(w * 0.92)
            s_sub = rgb[sy0:sy1, sx0:sx1]
            sm = (s_sub[:, :, 0].astype(np.int16) > 215) & (s_sub[:, :, 1].astype(np.int16) > 130) & (s_sub[:, :, 2].astype(np.int16) < 90)
            ys, xs = np.where(sm)
            submit_xy = (sx0 + int(xs.mean()), sy0 + int(ys.mean())) if xs.size > 500 else None
            return cols, rows, badges, submit_xy

        def _badge_vec(rgb: Any, cx: int, cy: int, r: int = 28) -> Any:
            crop = rgb[max(0, cy - r) : cy + r, max(0, cx - r) : cx + r]
            if crop.size == 0:
                return np.zeros((320, 3), dtype=np.float32)
            small = cv2.resize(crop, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
            yy, xx = np.ogrid[:24, :24]
            mask = (xx - 11.5) ** 2 + (yy - 11.5) ** 2 <= 10.5**2
            return small[mask]

        def _parse_notes(rgb: Any, badge_vecs: list[Any]) -> dict[str, Any]:
            h, w = rgb.shape[:2]
            ny0, ny1, nx0, nx1 = int(h * 0.31), int(h * 0.74), int(w * 0.72), int(w * 0.92)
            notes = rgb[ny0:ny1, nx0:nx1]
            res: dict[str, Any] = {
                "req_times": set(),
                "forb_times": set(),
                "req_stages": set(),
                "forb_stages": set(),
                "rels": [],  # list of (direction, exact_k_or_None, target_badge_idx, negated)
            }
            if notes.size == 0:
                return res
            rr, gg, bb = notes[:, :, 0].astype(np.int16), notes[:, :, 1].astype(np.int16), notes[:, :, 2].astype(np.int16)
            red_m = (rr > 185) & ((rr - gg) > 95) & ((rr - bb) > 95)
            # Split notes vertically into chip bands so a slash on a time chip never poisons a stage pill below it
            row_act = ((notes.mean(axis=2) > 95) | red_m).sum(axis=1) > 10
            bands: list[tuple[int, int]] = []
            in_a = False
            a0 = 0
            for yi, v in enumerate(row_act):
                if v and not in_a:
                    in_a = True
                    a0 = yi
                elif not v and in_a:
                    if yi - a0 >= 14:
                        bands.append((a0, yi))
                    in_a = False
            if in_a and len(row_act) - a0 >= 14:
                bands.append((a0, len(row_act)))

            _hr_re = _re.compile(r"\b(18|20|22|00|02|16|14)\s*[:.]?\s*(?:00|50|60|80)\b", _re.I)

            def _norm_digits(s: str) -> str:
                return s.lower().translate(str.maketrans({"o": "0", "z": "2", "s": "5", "i": "1", "l": "1"}))

            for y0b, y1b in bands:
                band = notes[y0b:y1b, :]
                br, bg, bbl = band[:, :, 0].astype(np.int16), band[:, :, 1].astype(np.int16), band[:, :, 2].astype(np.int16)
                b_red = (br > 185) & ((br - bg) > 95) & ((br - bbl) > 95)
                has_slash = int(np.count_nonzero(b_red)) >= 120
                sun_n = int(np.count_nonzero((br > 215) & (bg > 140) & (bbl < 95)))
                moon_n = int(np.count_nonzero((bbl > 205) & ((bbl - br) > 60)))
                star_n = int(np.count_nonzero((br > 205) & (bbl > 130) & (bg < 155)))
                stage_hit = ""
                if sun_n > 1000:
                    stage_hit = "sun"
                elif moon_n > 1000:
                    stage_hit = "moon"
                elif star_n > 1000:
                    stage_hit = "star"
                if stage_hit:
                    if has_slash:
                        res["forb_stages"].add(stage_hit)
                    else:
                        res["req_stages"].add(stage_hit)
                    continue
                # Inpaint diagonal red slash cleanly to local pill background before 3x OCR,
                # and match only the leading hour digits of HH:MM so ':00' is never parsed as midnight!
                clean = cv2.inpaint(band, b_red.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA) if b_red.any() else band
                hits_hr = _hr_re.findall(_norm_digits(_ocr_crop(clean, scale=3)))
                if not hits_hr and b_red.any():
                    hits_hr = _hr_re.findall(_norm_digits(_ocr_crop(band, scale=3)))
                for hr in hits_hr:
                    if has_slash:
                        res["forb_times"].add(hr)
                    else:
                        res["req_times"].add(hr)

            # Parse ALL relative constraints ('before'/'after'/'exactly K slot(s) before/after [badge icon]')
            # by finding each circular badge icon blob inside notes (excluding header & stage pills),
            # then OCR'ing the dark-background text strictly to its left or above it without icon glare.
            if badge_vecs:
                rel_y0 = int(h * 0.36)
                sub_i = rgb[rel_y0:ny1, nx0:nx1]
                if sub_i.size:
                    ihsv = cv2.cvtColor(sub_i, cv2.COLOR_RGB2HSV)
                    cm = ((ihsv[:, :, 1] > 45) & (ihsv[:, :, 2] > 120)).astype(np.uint8)
                    cm = cv2.morphologyEx(cm, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
                    ni, _il, ist, _ic = cv2.connectedComponentsWithStats(cm)
                    icons: list[tuple[int, int, int, int]] = []
                    for ii in range(1, ni):
                        a = int(ist[ii, cv2.CC_STAT_AREA])
                        cw_i, ch_i = int(ist[ii, cv2.CC_STAT_WIDTH]), int(ist[ii, cv2.CC_STAT_HEIGHT])
                        if 400 <= a <= 3200 and 22 <= cw_i <= 65 and 22 <= ch_i <= 65 and abs(cw_i - ch_i) <= 14:
                            icons.append((
                                nx0 + int(ist[ii, 0]) + cw_i // 2,
                                rel_y0 + int(ist[ii, 1]) + ch_i // 2,
                                cw_i,
                                ch_i,
                            ))
                    icons.sort(key=lambda it: it[1])
                    for icx, icy, cw_i, ch_i in icons:
                        ir = max(12, min(cw_i, ch_i) // 2)
                        # Check red diagonal slash strictly over this relative-constraint card
                        card = rgb[max(ny0, icy - ir - 52) : min(ny1, icy + ir + 8), nx0:nx1]
                        cr, cg, cb = card[:, :, 0].astype(np.int16), card[:, :, 1].astype(np.int16), card[:, :, 2].astype(np.int16)
                        c_red = (cr > 185) & ((cr - cg) > 95) & ((cr - cb) > 95)
                        negated = int(np.count_nonzero(c_red)) >= 120
                        # 1) Inline text strictly left of icon (e.g. "Before [icon]")
                        left_crop = rgb[max(ny0, icy - ir - 4) : min(ny1, icy + ir + 4), nx0 : max(nx0 + 1, icx - ir - 4)]
                        # 2) Stacked text strictly above icon (e.g. "Exactly 3 slot(s)\nbefore")
                        above_crop = rgb[max(ny0, icy - ir - 56) : max(ny0 + 1, icy - ir - 2), nx0:nx1]
                        txt_parts: list[str] = []
                        if above_crop.shape[0] >= 12 and above_crop.shape[1] >= 20:
                            txt_parts.append(_ocr_crop(above_crop, scale=3))
                        if left_crop.shape[0] >= 12 and left_crop.shape[1] >= 24:
                            txt_parts.append(_ocr_crop(left_crop, scale=3))
                        ntxt = " ".join(txt_parts).replace("\n", " ").lower()
                        m_dir = _re.search(r"\b(before|after|bef\w*|aft\w*)\b", ntxt)
                        if not m_dir:
                            continue
                        direction = "before" if m_dir.group(1).startswith("bef") else "after"
                        exact_k: int | None = None
                        m_ex = _re.search(r"ex\w*\s*([1-9il|])", ntxt)
                        if m_ex:
                            ch_k = m_ex.group(1)
                            exact_k = 1 if ch_k in ("i", "l", "|") else int(ch_k)
                        iv = _badge_vec(rgb, icx, icy, r=ir)
                        best_j = int(np.argmin([float(np.mean(np.abs(iv - bv))) for bv in badge_vecs]))
                        res["rels"].append((direction, exact_k, best_j, negated))
            return res

        cols: list[tuple[int, int, int, str]] = []
        rows: list[tuple[int, str]] = []
        badges: list[tuple[int, int]] = []
        submit_xy: tuple[int, int] | None = None
        await self.move((10, 10))
        await asyncio.sleep(0.05)
        wait_end = min(self.deadline, time.monotonic() + 2.5)
        while time.monotonic() < wait_end and not self.interrupted():
            rgb0, _, _ = await self.capture_rgb()
            cols, rows, badges, submit_xy = _detect_grid(rgb0)
            if len(cols) >= 2 and len(rows) >= 2 and len(badges) >= 2:
                break
            await asyncio.sleep(0.08)
        if not cols or not rows or not badges:
            self.result.status = "not_found"
            self.result.metrics.update(cols=len(cols), rows=len(rows), badges=len(badges))
            return

        client = self.actor.client
        # Snapshot clean circular RGB signatures for every tray badge BEFORE clicking so relative constraints match 100%
        rgb_base, _, _ = await self.capture_rgb()
        badge_vecs = [_badge_vec(rgb_base, bx, by, r=28) for bx, by in badges]
        constraints: list[dict[str, Any]] = []
        for bx, by in badges:
            if self.interrupted():
                break
            await self.move((bx, by))
            await client.button("left", True)
            await asyncio.sleep(0.025)
            await client.button("left", False)
            await asyncio.sleep(0.16)
            await self.move((10, 10))
            await asyncio.sleep(0.04)
            rgb_n, _, _ = await self.capture_rgb()
            constraints.append(_parse_notes(rgb_n, badge_vecs))

        slots: list[tuple[int, int, str, str]] = [
            (c_x, r_y, r_hr, s_name)
            for c_x, _c_y, _c_w, s_name in cols
            for r_y, r_hr in rows
        ]
        row_idx_by_hr = {r_hr: ri for ri, (_ry, r_hr) in enumerate(rows)}
        n_b = len(badges)
        n_s = len(slots)

        def _pen(bi: int, si: int) -> int:
            con = constraints[bi]
            hr, stg = slots[si][2], slots[si][3]
            p = 0
            if con["req_times"] and hr not in con["req_times"]:
                p += 10
            if hr in con["forb_times"]:
                p += 10
            if con["req_stages"] and stg not in con["req_stages"]:
                p += 10
            if stg in con["forb_stages"]:
                p += 10
            return p

        def _rel_pen(bi: int, si: int) -> int:
            ri_b = row_idx_by_hr.get(slots[si][2], -1)
            if ri_b < 0:
                return 0
            p = 0
            # Outgoing constraints from bi -> bj
            for rel_t in constraints[bi].get("rels", []):
                direction, exact_k, bj = rel_t[0], rel_t[1], rel_t[2]
                negated = bool(rel_t[3]) if len(rel_t) > 3 else False
                if bj in cur_assign and bj != bi:
                    ri_j = row_idx_by_hr.get(slots[cur_assign[bj]][2], -1)
                    if ri_j >= 0:
                        diff_r = ri_j - ri_b
                        if direction == "before":
                            ok = (diff_r == exact_k) if exact_k is not None else (diff_r > 0)
                        else:
                            ok = (-diff_r == exact_k) if exact_k is not None else (diff_r < 0)
                        if negated:
                            ok = not ok
                        if not ok:
                            p += 14
            # Incoming constraints from already-assigned bk -> bi
            for bk, sk in cur_assign.items():
                if bk == bi:
                    continue
                ri_k = row_idx_by_hr.get(slots[sk][2], -1)
                if ri_k < 0:
                    continue
                for rel_t in constraints[bk].get("rels", []):
                    direction, exact_k, bj = rel_t[0], rel_t[1], rel_t[2]
                    negated = bool(rel_t[3]) if len(rel_t) > 3 else False
                    if bj == bi:
                        diff_r = ri_b - ri_k
                        if direction == "before":
                            ok = (diff_r == exact_k) if exact_k is not None else (diff_r > 0)
                        else:
                            ok = (-diff_r == exact_k) if exact_k is not None else (diff_r < 0)
                        if negated:
                            ok = not ok
                        if not ok:
                            p += 14
            return p

        # Order most-constrained items first for instant optimal CSP backtracking (<1 ms)
        order = sorted(
            range(n_b),
            key=lambda bi: (
                len(constraints[bi]["req_times"]) * 3
                + len(constraints[bi]["req_stages"]) * 3
                + len(constraints[bi].get("rels", [])) * 3
                + len(constraints[bi]["forb_times"])
                + len(constraints[bi]["forb_stages"])
            ),
            reverse=True,
        )
        best_cost = 10**9
        best_assign: dict[int, int] = {}
        cur_assign: dict[int, int] = {}
        used: set[int] = set()
        nodes = 0

        def _dfs(pos: int, acc: int) -> None:
            nonlocal best_cost, best_assign, nodes
            nodes += 1
            if acc >= best_cost or nodes > 12000:
                return
            if pos == n_b:
                best_cost = acc
                best_assign = dict(cur_assign)
                return
            bi = order[pos]
            cands = sorted((si for si in range(n_s) if si not in used), key=lambda si: _pen(bi, si) + _rel_pen(bi, si))
            for si in cands:
                p = _pen(bi, si) + _rel_pen(bi, si)
                if acc + p >= best_cost:
                    break
                used.add(si)
                cur_assign[bi] = si
                _dfs(pos + 1, acc + p)
                cur_assign.pop(bi, None)
                used.remove(si)
                if best_cost == 0:
                    return

        _dfs(0, 0)
        if len(best_assign) < n_b:
            used_fb: set[int] = set()
            for bi in range(n_b):
                if bi not in best_assign:
                    si = next((s_i for s_i in range(n_s) if s_i not in used_fb), 0)
                    best_assign[bi] = si
                    used_fb.add(si)

        # Also deselect the last inspected badge so placement clicks always select cleanly
        if not self.interrupted():
            await self.move((160, 260))
            await client.button("left", True)
            await asyncio.sleep(0.02)
            await client.button("left", False)
            await asyncio.sleep(0.04)

        placed = 0
        # Because removing a badge re-centers the bottom tray AND the DOM flight/slide animation
        # takes ~200-350 ms, wait until BOTH (a) badge count drops to <= n_b - bi AND
        # (b) rem_badges[0][0] stops sliding (|dx| <= 4 px across consecutive reads) so we click
        # dead-center instead of hitting the old gap mid-transition!
        for bi in range(n_b):
            if self.interrupted():
                break
            expected_rem = n_b - bi
            rem_badges: list[tuple[int, int]] = []
            prev_bx: int | None = None
            stable_n = 0
            poll_end = min(self.deadline, time.monotonic() + (0.25 if bi == 0 else 0.70))
            while not self.interrupted():
                rgb_p, _, _ = await self.capture_rgb()
                _, _, rem_badges, _ = _detect_grid(rgb_p)
                if len(rem_badges) <= expected_rem and rem_badges:
                    cur_bx = int(rem_badges[0][0])
                    if bi == 0:
                        break
                    if prev_bx is not None and abs(cur_bx - prev_bx) <= 4:
                        stable_n += 1
                        if stable_n >= 1:
                            break
                    else:
                        stable_n = 0
                    prev_bx = cur_bx
                elif not rem_badges and time.monotonic() >= poll_end:
                    break
                if time.monotonic() >= poll_end:
                    break
                await asyncio.sleep(0.04)
            if not rem_badges:
                break
            bx, by = rem_badges[0]
            sx, sy = slots[best_assign[bi]][0], slots[best_assign[bi]][1]
            await self.move((bx, by))
            await client.button("left", True)
            await asyncio.sleep(0.030)
            await client.button("left", False)
            await asyncio.sleep(0.085)
            await self.move((sx, sy))
            await client.button("left", True)
            await asyncio.sleep(0.030)
            await client.button("left", False)
            await asyncio.sleep(0.20)
            placed += 1

        # Verify tray is empty before submitting; place any remaining unplaced badge into an open slot
        used_slots = {best_assign[i] for i in range(min(placed, n_b)) if i in best_assign}
        for _retry in range(n_b):
            if self.interrupted():
                break
            rgb_chk, _, _ = await self.capture_rgb()
            _, _, rem_b, _ = _detect_grid(rgb_chk)
            if not rem_b:
                break
            open_si = next((si for si in range(n_s) if si not in used_slots), None)
            if open_si is None:
                break
            bx, by = rem_b[0]
            sx, sy = slots[open_si][0], slots[open_si][1]
            await self.move((bx, by))
            await client.button("left", True)
            await asyncio.sleep(0.030)
            await client.button("left", False)
            await asyncio.sleep(0.085)
            await self.move((sx, sy))
            await client.button("left", True)
            await asyncio.sleep(0.030)
            await client.button("left", False)
            await asyncio.sleep(0.24)
            used_slots.add(open_si)
            placed += 1

        if submit_xy is not None and not self.interrupted():
            await asyncio.sleep(0.10)
            await self.move(submit_xy)
            await client.button("left", True)
            await asyncio.sleep(0.03)
            await client.button("left", False)
        self.result.metrics.update(badges=n_b, placed=placed, penalty=best_cost, submitted=submit_xy is not None)

