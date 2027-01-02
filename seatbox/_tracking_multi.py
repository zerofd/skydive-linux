"""Multi-object motion tracking and reveal/burst analysis helpers."""

from __future__ import annotations

import math
from typing import Any

from ._tracking_ops import (
    _backend_name_ops as tracking_backend,
    _decode_jpeg_gray_ops,
    _downscale_area_u8,
    _hungarian_min_cost,
    _ncc_2d_numpy,
    _next_fft_len,
    cv2,
    np,
)


def decode_jpeg_gray(jpeg: bytes, *, backend: str | None = None) -> np.ndarray:
    eff = backend or tracking_backend()
    return _decode_jpeg_gray_ops(jpeg, backend=eff)


class MultiObjectMotionTracker:
    """High-FPS multi-object visual tracker for moving UI elements with identical peers.

    Automatically discovers visually similar sibling objects inside `watch_box`, runs a single
    precomputed-FFT 2x-pyramid NCC pass per frame (~1 ms in pure NumPy), solves optimal
    velocity-predicted Hungarian assignment, and coasts cleanly through brief occlusions/crossings.
    """

    def __init__(
        self,
        frame_or_jpeg: bytes | np.ndarray,
        x: float,
        y: float,
        *,
        watch_box: tuple[float, float, float, float] | None = None,
        roi_px: tuple[int, int, int, int] | None = None,
        radius: int | None = None,
        max_peers: int = 12,
        peer_threshold: float = 0.85,
        backend: str | None = None,
    ) -> None:
        eff_backend = backend or tracking_backend()
        if eff_backend not in ("cv2", "numpy"):
            raise RuntimeError("No tracking backend available (install opencv-python-headless or pillow+numpy)")
        self._backend = eff_backend
        gray = (
            frame_or_jpeg
            if isinstance(frame_or_jpeg, np.ndarray)
            else decode_jpeg_gray(frame_or_jpeg, backend=eff_backend)
        )
        h, w = gray.shape[:2]
        self._geometry = (h, w)

        r = int(radius) if radius is not None else max(12, min(18, int(round(min(h, w) * 0.038))))
        px = max(r, min(w - 1 - r, int(round(max(0.0, min(1000.0, float(x))) * (w - 1) / 1000.0))))
        py = max(r, min(h - 1 - r, int(round(max(0.0, min(1000.0, float(y))) * (h - 1) / 1000.0))))
        if r < 6 or py - r < 0 or px - r < 0 or py + r + 1 > h or px + r + 1 > w:
            raise ValueError("target too close to frame border for multi-object tracking")

        if roi_px is not None:
            rx0, ry0, rx1, ry1 = roi_px
        elif watch_box is not None:
            rx0 = int(round(max(0.0, min(1000.0, watch_box[0])) * (w - 1) / 1000.0))
            ry0 = int(round(max(0.0, min(1000.0, watch_box[1])) * (h - 1) / 1000.0))
            rx1 = int(round(max(0.0, min(1000.0, watch_box[2])) * (w - 1) / 1000.0))
            ry1 = int(round(max(0.0, min(1000.0, watch_box[3])) * (h - 1) / 1000.0))
        else:
            rx0, ry0, rx1, ry1 = 0, 0, w, h

        rx0 = max(0, min(rx0, px - r))
        ry0 = max(0, min(ry0, py - r))
        rx1 = min(w, max(rx1, px + r + 1))
        ry1 = min(h, max(ry1, py + r + 1))
        self._rx0, self._ry0, self._rx1, self._ry1 = rx0, ry0, rx1, ry1
        self._r = r
        self._tmpl = gray[py - r : py + r + 1, px - r : px + r + 1].copy()
        t_stat = self._tmpl.astype(np.float32)
        self._tmpl_mean = float(t_stat.mean())
        self._tmpl_std = float(t_stat.std())
        # With cv2 available, full-resolution (step=1) NCC runs in ~1.4 ms on a half-res ROI and
        # preserves vertical separation between crossing foreground/background objects.
        # On pure-NumPy fallback, retain 2x pyramid only when texture survives box downsampling.
        roughness = np.abs(np.diff(self._tmpl.astype(np.int16), axis=1)).mean()
        self._step = 1 if (self._backend == "cv2" or r < 10 or roughness >= 0.65 * self._tmpl.std()) else 2
        self._t2 = _downscale_area_u8(self._tmpl, self._step) if self._step > 1 else self._tmpl
        roi = gray[ry0:ry1, rx0:rx1]
        roi2 = _downscale_area_u8(roi, self._step) if self._step > 1 else roi

        self._t2_zero: np.ndarray | None = None
        self._t2_energy: float | None = None
        self._fft_shape: tuple[int, int] | None = None
        self._f_tmpl: np.ndarray | None = None
        if self._backend == "numpy":
            t_f32 = self._t2.astype(np.float32)
            self._t2_zero = t_f32 - np.float32(t_f32.mean())
            self._t2_energy = float(np.sum(self._t2_zero * self._t2_zero, dtype=np.float64))
            fh = _next_fft_len(roi2.shape[0] + self._t2.shape[0] - 1)
            fw = _next_fft_len(roi2.shape[1] + self._t2.shape[1] - 1)
            self._fft_shape = (fh, fw)
            self._f_tmpl = np.fft.rfft2(self._t2_zero[::-1, ::-1], s=(fh, fw))

        self._prev_roi = roi.copy()
        self._last_roi_motion = 0.0
        self._last_group_motion_px = 0.0
        self._max_group_disp = 0.0
        self._max_group_x_disp = 0.0
        self._matched_moving_frames = 0
        self._target_last_score = 1.0

        peaks = self._detect(gray, min_score=float(peer_threshold), max_peaks=max(2, int(max_peers) + 2), photo_strict=True)
        best_i = -1
        best_d = 1e9
        for i, (dx, dy, _sc) in enumerate(peaks):
            d = math.hypot(dx - px, dy - py)
            if d < best_d:
                best_d = d
                best_i = i
        if best_i >= 0 and best_d <= r * 1.5:
            t0 = peaks.pop(best_i)
            cx0, cy0 = t0[0], t0[1]
            peer_scores = [t0[2]]
        else:
            cx0, cy0 = float(px), float(py)
            peer_scores = [0.95]

        self._tracks: list[dict[str, float]] = [
            {"cx": cx0, "cy": cy0, "sx": cx0, "sy": cy0, "vx": 0.0, "vy": 0.0, "occ": 0.0, "score": peer_scores[0]}
        ]
        for dx, dy, sc in peaks:
            if len(self._tracks) >= max_peers:
                break
            if all(math.hypot(dx - tr["cx"], dy - tr["cy"]) >= r * 1.6 for tr in self._tracks):
                self._tracks.append(
                    {"cx": dx, "cy": dy, "sx": dx, "sy": dy, "vx": 0.0, "vy": 0.0, "occ": 0.0, "score": sc}
                )
                peer_scores.append(sc)
        # Adaptive detection threshold: rejects static border/background noise while keeping
        # 3D perspective-scaled (0.86x..1.14x) and partially occluded moving peers locked.
        self._detect_thresh = min(0.58, max(0.52, min(peer_scores) * 0.62))

    @property
    def track_count(self) -> int:
        return len(self._tracks)

    @property
    def detect_threshold(self) -> float:
        return self._detect_thresh

    @property
    def last_roi_motion(self) -> float:
        return self._last_roi_motion

    @property
    def last_group_motion_px(self) -> float:
        return self._last_group_motion_px

    @property
    def max_group_disp(self) -> float:
        return self._max_group_disp

    @property
    def max_group_x_disp(self) -> float:
        return self._max_group_x_disp

    @property
    def matched_moving_frames(self) -> int:
        return self._matched_moving_frames

    @property
    def target_last_score(self) -> float:
        return self._target_last_score

    @property
    def point_norm(self) -> tuple[float, float]:
        h, w = self._geometry
        tr = self._tracks[0]
        return (
            round(tr["cx"] * 1000.0 / max(1, w - 1), 2),
            round(tr["cy"] * 1000.0 / max(1, h - 1), 2),
        )

    def _detect(
        self,
        gray: np.ndarray,
        *,
        min_score: float,
        max_peaks: int = 16,
        photo_strict: bool | None = False,
    ) -> list[tuple[float, float, float]]:
        roi = gray[self._ry0 : self._ry1, self._rx0 : self._rx1]
        roi2 = _downscale_area_u8(roi, self._step) if self._step > 1 else roi
        if roi2.shape[0] < self._t2.shape[0] or roi2.shape[1] < self._t2.shape[1]:
            return []
        if self._backend == "cv2":
            scores = cv2.matchTemplate(roi2, self._t2, cv2.TM_CCOEFF_NORMED)
            # Vectorized C++ photometric mask rejects affine-invariant NCC false peaks (e.g. flat borders/shadows)
            # in ~0.4 ms before peak scanning, keeping the loop at 3..7 real peaks and 50+ FPS!
            if photo_strict is not None and self._tmpl_std >= 6.0:
                rf = roi2.astype(np.float32)
                th_k, tw_k = self._t2.shape
                # Anchor boxFilter at top-left (0, 0) via slice offset so it matches matchTemplate output exactly
                mu = cv2.boxFilter(rf, -1, (tw_k, th_k), normalize=True, borderType=cv2.BORDER_REPLICATE)
                mu2 = cv2.boxFilter(rf * rf, -1, (tw_k, th_k), normalize=True, borderType=cv2.BORDER_REPLICATE)
                oy, ox = th_k // 2, tw_k // 2
                sh_s, sw_s = scores.shape
                mu_v = mu[oy : oy + sh_s, ox : ox + sw_s]
                var_v = np.maximum(0.0, mu2[oy : oy + sh_s, ox : ox + sw_s] - mu_v * mu_v)
                std_v = np.sqrt(var_v)
                if self._step == 1:
                    lo_s, hi_s = (0.45, 1.25) if photo_strict else (0.40, 1.75)
                    dm_lim = max(24.0, 0.55 * self._tmpl_std) if photo_strict else max(34.0, 0.85 * self._tmpl_std)
                else:
                    lo_s, hi_s = (0.45, 1.35) if photo_strict else (0.38, 1.85)
                    dm_lim = max(28.0, 0.65 * self._tmpl_std) if photo_strict else max(38.0, 0.95 * self._tmpl_std)
                bad = ~((std_v >= lo_s * self._tmpl_std) & (std_v <= hi_s * self._tmpl_std) & (np.abs(mu_v - self._tmpl_mean) <= dm_lim))
                scores[bad] = -1.0
        else:
            scores = _ncc_2d_numpy(
                roi2,
                self._t2,
                t_zero=self._t2_zero,
                t_energy=self._t2_energy,
                f_tmpl=self._f_tmpl,
                fft_shape=self._fft_shape,
                min_score=min_score,
            )
        if scores.size == 0:
            return []
        sh, sw = scores.shape
        th2, tw2 = self._t2.shape
        if self._step == 1:
            nms_rx = max(6, int(round(self._r * 1.1)))
            nms_ry = max(3, int(round(self._r * 0.45)))
            sidelobe_rx = max(22.0, float(self._r) * 1.6)
            sidelobe_ry = max(8.0, float(self._r) * 0.65)
        else:
            nms_rx = max(4, int(round(self._r * 0.78)))
            nms_ry = nms_rx
            sidelobe_rx = max(24.0, float(self._r) * 2.2)
            sidelobe_ry = sidelobe_rx
        sc_work = scores.copy()
        out: list[tuple[float, float, float]] = []
        attempts = 0
        max_attempts = max_peaks if (self._backend == "cv2" and photo_strict is not None) else max(max_peaks * 3, 24)
        while len(out) < max_peaks and attempts < max_attempts:
            attempts += 1
            idx = int(np.argmax(sc_work))
            y2, x2 = divmod(idx, sw)
            val = float(sc_work[y2, x2])
            if val < min_score:
                break
            fx2, fy2 = float(x2), float(y2)
            if 0 < x2 < sw - 1:
                a, b, c = float(scores[y2, x2 - 1]), val, float(scores[y2, x2 + 1])
                den = a - 2.0 * b + c
                if den < -1e-6:
                    fx2 += max(-0.5, min(0.5, 0.5 * (a - c) / den))
            if 0 < y2 < sh - 1:
                a, b, c = float(scores[y2 - 1, x2]), val, float(scores[y2 + 1, x2])
                den = a - 2.0 * b + c
                if den < -1e-6:
                    fy2 += max(-0.5, min(0.5, 0.5 * (a - c) / den))
            cx = self._rx0 + (fx2 + tw2 * 0.5) * self._step
            cy = self._ry0 + (fy2 + th2 * 0.5) * self._step
            sc_work[
                max(0, y2 - nms_ry) : min(sh, y2 + nms_ry + 1),
                max(0, x2 - nms_rx) : min(sw, x2 + nms_rx + 1),
            ] = -1.0
            # Reject weaker template sidelobe peaks sitting near an already-accepted stronger peak
            if any(abs(cx - ox) < sidelobe_rx and abs(cy - oy) < sidelobe_ry and val < ov - 0.16 for ox, oy, ov in out):
                continue
            # NumPy fallback still filters photometrically per peak; cv2 already masked via boxFilter above
            if self._backend != "cv2" and photo_strict is not None and not self._photo_ok_gray(gray, cx, cy, strict=photo_strict):
                continue
            out.append((cx, cy, val))
        return out

    def _photo_ok_gray(self, gray: np.ndarray, cx_p: float, cy_p: float, *, strict: bool = False) -> bool:
        """Per-frame photometric consistency check rejecting flat border/shadow NCC false peaks."""
        if self._tmpl_std < 6.0:
            return True
        r = self._r
        qx, qy = int(round(cx_p)), int(round(cy_p))
        p = gray[qy - r : qy + r + 1, qx - r : qx + r + 1]
        if p.shape != self._tmpl.shape:
            return False
        pf = p.astype(np.float32)
        sr = float(pf.std()) / self._tmpl_std
        dm = abs(float(pf.mean()) - self._tmpl_mean)
        if strict:
            return 0.45 <= sr <= 1.25 and dm <= max(24.0, 0.55 * self._tmpl_std)
        return 0.40 <= sr <= 1.75 and dm <= max(34.0, 0.85 * self._tmpl_std)

    def update_gray(self, gray: np.ndarray) -> tuple[tuple[float, float], float, float]:
        """Track target & siblings into next grayscale frame. Returns ((nx, ny), target_moved_px, group_moved_px)."""
        if gray.shape[:2] != self._geometry:
            raise ValueError("frame geometry changed")
        roi = gray[self._ry0 : self._ry1, self._rx0 : self._rx1]
        self._last_roi_motion = float(np.mean(np.abs(roi.astype(np.int16) - self._prev_roi.astype(np.int16))))
        self._prev_roi = roi.copy()
        if self._last_roi_motion < 0.025:
            for tr in self._tracks:
                tr["vx"] *= 0.2
                tr["vy"] *= 0.2
            self._last_group_motion_px = 0.0
            return self.point_norm, 0.0, 0.0

        dets = self._detect(gray, min_score=self._detect_thresh, max_peaks=len(self._tracks) + 4, photo_strict=False)
        n_tr = len(self._tracks)
        n_dt = len(dets)
        merged = n_dt < n_tr
        max_mv = 0.0
        tgt_mv = 0.0
        if n_dt == 0:
            for tr in self._tracks:
                tr["occ"] += 1.0
                if tr["occ"] <= 8.0:
                    tr["cx"] = max(self._rx0 + self._r, min(self._rx1 - self._r, tr["cx"] + tr["vx"]))
                    tr["cy"] = max(self._ry0 + self._r, min(self._ry1 - self._r, tr["cy"] + tr["vy"]))
                    tr["vx"] *= 0.90
                    tr["vy"] *= 0.90
                else:
                    tr["vx"] *= 0.5
                    tr["vy"] *= 0.5
            self._last_group_motion_px = 0.0
            return self.point_norm, 0.0, 0.0

        big = 1e5
        cost = np.full((n_tr, n_dt), big, dtype=np.float64)
        for i, tr in enumerate(self._tracks):
            px = tr["cx"] + tr["vx"]
            py = tr["cy"] + tr["vy"]
            spd = math.hypot(tr["vx"], tr["vy"])
            # Tighter gate for stationary tracks during merged crossings prevents jumping onto passing occluders
            if merged and spd < 2.0 and tr["occ"] <= 10.0:
                gate = 12.0
            else:
                gate = max(35.0, 2.5 * spd + 25.0)
            for j, (dx, dy, sc) in enumerate(dets):
                dp = math.hypot(dx - px, dy - py)
                if dp <= gate:
                    # Anisotropic arc distance: during horizontal crossings of elliptical/2.5D swaps,
                    # vertical separation (~18-24 px half-res) cleanly distinguishes front vs back arcs
                    # even when horizontal speed fluctuates or a frame drops.
                    if abs(tr["vx"]) > 2.5 and abs(tr["vy"]) < 6.0:
                        c = math.hypot(dx - px, 2.8 * (dy - py)) + (1.0 - sc) * 3.0
                        if abs(dy - tr["cy"]) > 11.0:
                            c += 95.0
                        if (dx - tr["cx"]) * tr["vx"] < -18.0:
                            c += 110.0
                    else:
                        c = dp + (1.0 - sc) * 3.0
                    # Guard against backward opposite-direction snaps while emerging from occlusion
                    if tr["occ"] >= 1.0 and abs(tr["vx"]) > 6.0 and (dx - tr["cx"]) * tr["vx"] < -40.0:
                        c += 90.0
                    cost[i, j] = c

        pairs = _hungarian_min_cost(cost)
        matched: set[int] = set()
        for i, j in pairs:
            if cost[i, j] >= big * 0.5:
                continue
            matched.add(i)
            tr = self._tracks[i]
            dx, dy, sc = dets[j]
            mvx = dx - tr["cx"]
            mvy = dy - tr["cy"]
            mv = math.hypot(mvx, mvy)
            if mv > max_mv:
                max_mv = mv
            if i == 0:
                tgt_mv = mv
                self._target_last_score = sc
            # Blend velocity more gently when re-acquiring after occlusion to avoid jump spikes
            alpha = 0.35 if tr["occ"] >= 1.0 else 0.68
            tr["vx"] = alpha * mvx + (1.0 - alpha) * tr["vx"]
            tr["vy"] = alpha * mvy + (1.0 - alpha) * tr["vy"]
            tr["cx"] = dx
            tr["cy"] = dy
            tr["occ"] = 0.0
            tr["score"] = sc
            disp = math.hypot(dx - tr["sx"], dy - tr["sy"])
            if disp > self._max_group_disp:
                self._max_group_disp = disp
            x_disp = abs(dx - tr["sx"])
            if x_disp > self._max_group_x_disp:
                self._max_group_x_disp = x_disp

        if max_mv >= 1.2 and matched:
            self._matched_moving_frames += 1

        for i, tr in enumerate(self._tracks):
            if i not in matched:
                tr["occ"] += 1.0
                spd = math.hypot(tr["vx"], tr["vy"])
                max_occ = 14.0 if merged else 10.0
                if spd < 1.5:
                    # Pin stationary occluded tracks at their resting position instead of drifting
                    if tr["occ"] <= max_occ:
                        tr["vx"] *= 0.5
                        tr["vy"] *= 0.5
                elif tr["occ"] <= max_occ:
                    tr["cx"] = max(self._rx0 + self._r, min(self._rx1 - self._r, tr["cx"] + tr["vx"]))
                    tr["cy"] = max(self._ry0 + self._r, min(self._ry1 - self._r, tr["cy"] + tr["vy"]))
                    decay = 0.99 if merged else 0.96
                    tr["vx"] *= decay
                    tr["vy"] *= decay
                else:
                    tr["vx"] *= 0.5
                    tr["vy"] *= 0.5
        self._last_group_motion_px = max_mv
        return self.point_norm, tgt_mv, max_mv

    def update(self, jpeg: bytes) -> tuple[tuple[float, float], float, float]:
        return self.update_gray(decode_jpeg_gray(jpeg, backend=self._backend))



def analyze_reveal_and_motion_burst(
    frames: list[np.ndarray],
    *,
    watch_box: tuple[float, float, float, float] | None = None,
    backend: str | None = None,
) -> tuple[MultiObjectMotionTracker, dict[str, Any]] | None:
    """Given a ring-buffer of grayscale frames ending in a motion burst, auto-latch the revealed object.

    General-purpose spatiotemporal detector:
    1. Rewinds to `k_onset` (the last quiet frame immediately before sustained motion began).
    2. Isolates the active moving band via multi-frame pixel-change persistence (immune to 1-frame HUD swaps).
    3. Walks backwards before `k_onset` to isolate the most recent transient reveal/highlight event
       (automatically excluding earlier countdowns, title fades, or prior-round animations).
    4. Anchors a `MultiObjectMotionTracker` at the revealed object's resting position on `k_onset`,
       replays `k_onset+1..end`, and rejects static fade/countdown false positives unless genuine
       matched object translation occurred.
    """
    n = len(frames)
    if n < 24:
        return None
    h, w = frames[-1].shape[:2]
    wb = watch_box if watch_box is not None else (0.0, 0.0, 1000.0, 1000.0)
    wx0 = max(0, min(w - 2, int(round(max(0.0, min(1000.0, wb[0])) * (w - 1) / 1000.0))))
    wy0 = max(0, min(h - 2, int(round(max(0.0, min(1000.0, wb[1])) * (h - 1) / 1000.0))))
    wx1 = max(wx0 + 2, min(w, int(round(max(0.0, min(1000.0, wb[2])) * (w - 1) / 1000.0))))
    wy1 = max(wy0 + 2, min(h, int(round(max(0.0, min(1000.0, wb[3])) * (h - 1) / 1000.0))))

    k_onset = max(0, n - 28)
    quiet_run = 0
    for i in range(n - 2, 0, -1):
        di = np.abs(frames[i][wy0:wy1, wx0:wx1].astype(np.int16) - frames[i - 1][wy0:wy1, wx0:wx1].astype(np.int16))
        if int(np.count_nonzero(di > 16)) < 90:
            quiet_run += 1
            if quiet_run >= 2:
                k_onset = i
                break
        else:
            quiet_run = 0

    onset_g = frames[k_onset]
    hit_cnt = np.zeros((wy1 - wy0, wx1 - wx0), dtype=np.int16)
    for i in range(k_onset + 1, n):
        di = np.abs(frames[i][wy0:wy1, wx0:wx1].astype(np.int16) - frames[i - 1][wy0:wy1, wx0:wx1].astype(np.int16))
        hit_cnt += di > 16
    ys_m, _xs_m = np.nonzero(hit_cnt >= 3)
    if ys_m.size < 50:
        ys_m, _xs_m = np.nonzero(hit_cnt >= 1)
    by0 = max(wy0, wy0 + int(np.min(ys_m)) - 28) if ys_m.size else wy0
    by1 = min(wy1, wy0 + int(np.max(ys_m)) + 28) if ys_m.size else wy1

    # Pad slightly upwards to capture vertical lift/flip reveal above the resting band
    rev_y0 = max(wy0, by0 - 52)
    rev_y1 = min(wy1, by1 + 12)

    rev_frames: list[tuple[int, int, np.ndarray]] = []
    in_event = False
    for i in range(k_onset - 1, max(-1, k_onset - 150), -1):
        diff_ev = np.abs(
            frames[i][rev_y0:rev_y1, wx0:wx1].astype(np.int16)
            - onset_g[rev_y0:rev_y1, wx0:wx1].astype(np.int16)
        )
        chg = int(np.count_nonzero(diff_ev > 20))
        if not in_event:
            if chg >= 160:
                in_event = True
                rev_frames.append((chg, i, diff_ev))
        else:
            if chg < 110:
                break
            rev_frames.append((chg, i, diff_ev))

    if not rev_frames:
        return None

    rev_frames.sort(key=lambda item: item[0], reverse=True)
    peak_diff = rev_frames[0][2]
    mask = peak_diff > 22
    col_sum = mask.sum(axis=0).astype(np.float64)
    k_win = max(12, min(36, (wx1 - wx0) // 16))
    ksum = np.convolve(col_sum, np.ones(k_win, dtype=np.float64), mode="same")
    best_x_rel = int(np.argmax(ksum))
    rx_est = float(wx0 + best_x_rel)

    row_med = np.median(onset_g[by0:by1, wx0:wx1], axis=1, keepdims=True)
    fg = np.abs(onset_g[by0:by1, wx0:wx1].astype(np.float32) - row_med)
    x_lo = max(0, best_x_rel - 20)
    x_hi = min(wx1 - wx0, best_x_rel + 21)
    row_prof = fg[:, x_lo:x_hi].mean(axis=1)
    ry_est = float(by0 + int(np.argmax(row_prof)))
    y_lo = max(0, int(ry_est - by0) - 20)
    y_hi = min(by1 - by0, int(ry_est - by0) + 21)
    sub = fg[y_lo:y_hi, x_lo:x_hi]
    if sub.size > 0:
        sub_w = np.maximum(0.0, sub - np.percentile(sub, 50))
        if float(sub_w.sum()) > 1e-3:
            yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
            ry_est = float(by0 + (yy * sub_w).sum() / sub_w.sum())
            rx_est = float(wx0 + (xx * sub_w).sum() / sub_w.sum())

    nx_est = rx_est * 1000.0 / max(1, w - 1)
    ny_est = ry_est * 1000.0 / max(1, h - 1)
    roi_px = (wx0, max(wy0, by0 - 32), wx1, min(wy1, by1 + 32))
    try:
        tracker = MultiObjectMotionTracker(onset_g, nx_est, ny_est, roi_px=roi_px, backend=backend)
    except ValueError:
        return None

    for i in range(k_onset + 1, n):
        tracker.update_gray(frames[i])

    # Reject non-translational title/countdown fades and pure vertical reveal/celebration lifts:
    # require genuine matched object displacement AND horizontal translation (for multi-object peers)!
    if tracker.max_group_disp < 12.0 or tracker.matched_moving_frames < 5:
        return None
    if tracker.track_count >= 2 and tracker.max_group_x_disp < 14.0:
        return None
    if tracker.track_count == 1 and (tracker.matched_moving_frames < 6 or tracker.target_last_score < 0.74):
        return None

    return tracker, {
        "peers": tracker.track_count,
        "detect_threshold": round(tracker.detect_threshold, 3),
        "start_point": [round(nx_est, 2), round(ny_est, 2)],
        "replay_frames": n - 1 - k_onset,
        "max_group_disp": round(tracker.max_group_disp, 1),
    }

