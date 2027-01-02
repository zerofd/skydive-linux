"""Generic UI target tracking with OpenCV fast path and pure-NumPy/PIL fallback (T0023)."""

from __future__ import annotations

import io
import math
from typing import Any

from ._tracking_multi import (
    MultiObjectMotionTracker as MultiObjectMotionTracker,
)
from ._tracking_multi import (
    analyze_reveal_and_motion_burst as analyze_reveal_and_motion_burst,
)
from ._tracking_ops import (
    _downscale_area_u8,
    _ncc_2d_numpy,
    _ncc_color_patch_numpy,
    _ncc_zero_lag,
    _next_fft_len,
    _rgb_to_gray_u8,
)
from ._tracking_ops import (
    _hungarian_min_cost as _hungarian_min_cost,
)
from ._tracking_ops import (
    _sliding_sums_2d as _sliding_sums_2d,
)

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:
    cv2 = None  # type: ignore[assignment]

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore[assignment]


def tracking_backend() -> str:
    """Return active visual template tracking backend: 'cv2' | 'numpy' | 'unavailable'."""
    if np is None:
        return "unavailable"
    if cv2 is not None:
        return "cv2"
    if Image is not None:
        return "numpy"
    return "unavailable"



def _decode_rgb_u8(frame_or_jpeg: bytes | np.ndarray, *, backend: str) -> np.ndarray | None:
    """Extract canonical RGB uint8 (H, W, 3) array when color data is present, else None."""
    if isinstance(frame_or_jpeg, np.ndarray):
        if frame_or_jpeg.size == 0:
            raise ValueError("empty frame array")
        if frame_or_jpeg.ndim == 3 and frame_or_jpeg.shape[2] >= 3:
            return frame_or_jpeg[:, :, :3].astype(np.uint8, copy=False)
        if frame_or_jpeg.ndim == 2:
            return None
        raise ValueError("unsupported frame array shape")
    if not isinstance(frame_or_jpeg, (bytes, bytearray)) or not frame_or_jpeg:
        raise ValueError("frame must be JPEG bytes")
    if backend == "cv2":
        bgr = cv2.imdecode(np.frombuffer(frame_or_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise ValueError("invalid JPEG frame")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    assert Image is not None
    with Image.open(io.BytesIO(frame_or_jpeg)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)



class TargetTemplate:
    """Track a small visual target across same-sized JPEG frames.

    Coordinates use a 0..1000 normalized canvas. ``radius`` controls the
    template crop around the supplied center.
    """

    def __init__(self, jpeg: bytes, x: float, y: float, radius: int = 36, *, backend: str | None = None):
        eff_backend = backend or tracking_backend()
        if eff_backend not in ("cv2", "numpy"):
            raise RuntimeError("No tracking backend available (install opencv-python-headless or pillow+numpy)")
        if eff_backend == "cv2" and cv2 is None:
            raise RuntimeError("cv2 backend requested but cv2 is not installed")
        if eff_backend == "numpy" and Image is None:
            raise RuntimeError("numpy backend requested but PIL is not installed")
        self._backend = eff_backend

        frame = self._decode(jpeg)
        if not isinstance(radius, int) or radius < 2:
            raise ValueError("radius must be an integer of at least 2")
        if not (0 <= x <= 1000 and 0 <= y <= 1000):
            raise ValueError("x and y must be normalized to 0..1000")
        self._geometry = frame.shape[:2]
        px, py = round(x * (frame.shape[1] - 1) / 1000), round(y * (frame.shape[0] - 1) / 1000)
        x0, x1 = px - radius, px + radius + 1
        y0, y1 = py - radius, py + radius + 1
        if x0 < 0 or y0 < 0 or x1 > frame.shape[1] or y1 > frame.shape[0]:
            raise ValueError("template crop is clipped by frame boundary")
        template = frame[y0:y1, x0:x1].copy()
        gray = self._to_gray(template)
        if float(gray.std()) < 4.0:
            raise ValueError("template is too flat")
        self._template = template
        self._gray = gray
        # Coarse-to-fine pyramid: prefer 4x (if texture survives), then 2x, else 1x.
        self._step = 1
        self._search = gray
        if radius >= 16:
            small4 = self._downscale_gray(gray, 4)
            if float(small4.std()) >= 0.75 * float(gray.std()):
                self._search = small4
                self._step = 4
            elif self._backend == "numpy":
                small2 = self._downscale_gray(gray, 2)
                if float(small2.std()) >= 0.72 * float(gray.std()):
                    self._search = small2
                    self._step = 2

        # Precompute NumPy FFT of search template for fixed frame geometry (~2x faster per find())
        self._np_t_zero: np.ndarray | None = None
        self._np_t_energy: float | None = None
        self._np_f_tmpl: np.ndarray | None = None
        self._np_fft_shape: tuple[int, int] | None = None
        if self._backend == "numpy":
            sh, sw = self._search.shape
            ih = max(1, self._geometry[0] // self._step)
            iw = max(1, self._geometry[1] // self._step)
            t_f32 = self._search.astype(np.float32)
            self._np_t_zero = t_f32 - np.float32(t_f32.mean())
            self._np_t_energy = float(np.sum(self._np_t_zero * self._np_t_zero, dtype=np.float64))
            if (ih - sh + 1) * (iw - sw + 1) > 256:
                fh = _next_fft_len(ih + sh - 1)
                fw = _next_fft_len(iw + sw - 1)
                self._np_fft_shape = (fh, fw)
                self._np_f_tmpl = np.fft.rfft2(self._np_t_zero[::-1, ::-1], s=(fh, fw))

    @property
    def backend(self) -> str:
        return self._backend

    def _to_gray(self, frame: np.ndarray) -> np.ndarray:
        if self._backend == "cv2":
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return _rgb_to_gray_u8(frame)

    def _downscale_gray(self, gray: np.ndarray, step: int) -> np.ndarray:
        if step <= 1:
            return gray
        if self._backend == "cv2":
            return cv2.resize(gray, None, fx=1.0 / step, fy=1.0 / step, interpolation=cv2.INTER_AREA)
        return _downscale_area_u8(gray, step)

    def _decode(self, jpeg: bytes) -> np.ndarray:
        if not isinstance(jpeg, (bytes, bytearray)) or not jpeg:
            raise ValueError("frame must be JPEG bytes")
        if self._backend == "cv2":
            frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None or frame.size == 0:
                raise ValueError("invalid JPEG frame")
            return frame
        assert Image is not None
        try:
            with Image.open(io.BytesIO(jpeg)) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        except Exception as exc:
            raise ValueError(f"invalid JPEG frame: {exc}") from exc
        if arr.size == 0:
            raise ValueError("invalid JPEG frame")
        return arr

    def find(self, jpeg: bytes) -> tuple[float, float] | None:
        frame = self._decode(jpeg)
        if frame.shape[:2] != self._geometry:
            raise ValueError("frame geometry changed")
        th, tw = self._gray.shape
        step = self._step

        if self._backend == "cv2":
            small = frame if step == 1 else cv2.resize(
                frame, None, fx=1.0 / step, fy=1.0 / step, interpolation=cv2.INTER_AREA,
            )
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            scores = cv2.matchTemplate(gray, self._search, cv2.TM_CCOEFF_NORMED)
        else:
            full_gray = _rgb_to_gray_u8(frame)
            gray = full_gray if step == 1 else _downscale_area_u8(full_gray, step)
            scores = _ncc_2d_numpy(
                gray,
                self._search,
                t_zero=self._np_t_zero,
                t_energy=self._np_t_energy,
                f_tmpl=self._np_f_tmpl,
                fft_shape=self._np_fft_shape,
                min_score=0.68,
            )

        if scores.size == 0:
            return None

        match: tuple[float, float] | None = None
        match_px: tuple[int, int] | None = None
        # Bound work on repetitive backgrounds. Reject unresolved candidates.
        for _ in range(16):
            if self._backend == "cv2":
                _, peak, _, (x, y) = cv2.minMaxLoc(scores)
            else:
                flat_idx = int(np.argmax(scores))
                y, x = divmod(flat_idx, scores.shape[1])
                peak = float(scores[y, x])
            if peak < 0.70:
                return match
            dx, dy = max(1, tw // (4 * step)), max(1, th // (4 * step))
            scores[max(0, y - dy) : y + dy + 1, max(0, x - dx) : x + dx + 1] = -1.0
            left, top = max(0, x * step - step), max(0, y * step - step)
            region = frame[top : y * step + th + step, left : x * step + tw + step]
            if region.shape[0] < th or region.shape[1] < tw:
                continue

            if self._backend == "cv2":
                refined = cv2.matchTemplate(region, self._template, cv2.TM_CCOEFF_NORMED)
                _, score, _, (rx, ry) = cv2.minMaxLoc(refined)
            else:
                refined = _ncc_color_patch_numpy(region, self._template)
                if refined.size == 0:
                    continue
                r_idx = int(np.argmax(refined))
                ry, rx = divmod(r_idx, refined.shape[1])
                score = float(refined[ry, rx])

            if score < 0.86:
                continue
            crop = region[ry : ry + th, rx : rx + tw]
            l1 = (
                float(cv2.norm(crop, self._template, cv2.NORM_L1))
                if self._backend == "cv2"
                else float(np.abs(crop.astype(np.int16) - self._template.astype(np.int16)).sum())
            )
            if l1 > 22.0 * crop.size:
                continue
            cx, cy = left + rx + tw // 2, top + ry + th // 2
            if match_px is not None:
                # Adjacent coarse peak converging to the same physical target is not a duplicate;
                # any distinct second peak (>= half-template away) IS genuinely ambiguous -> reject!
                if abs(cx - match_px[0]) <= tw // 2 and abs(cy - match_px[1]) <= th // 2:
                    continue
                return None
            match_px = (cx, cy)
            match = cx * 1000.0 / (frame.shape[1] - 1), cy * 1000.0 / (frame.shape[0] - 1)
        return match



class TrackedTarget:
    """One model selection followed by fresh, single-use visual click proposals."""

    def __init__(self, frame: Any, point: tuple[float, float], radius: int = 16, *, window_id: str | None = None, backend: str | None = None):
        self.point = point
        self._template = TargetTemplate(frame.jpeg_bytes, *point, radius=radius, backend=backend)
        self._generation = frame.generation
        self._geometry = frame.src_width, frame.src_height
        self._output_scale = getattr(frame, "output_scale", 1)
        self._output_transform = getattr(frame, "output_transform", 0)
        self._window_id = window_id
        self._last_id = frame.frame_id
        self._last_hash = None
        self.needs_reacquire: bool = False

    @property
    def backend(self) -> str:
        return self._template.backend

    @classmethod
    async def acquire(cls, frame: Any, description: str, radius: int = 16, *, window_id: str | None = None, backend: str | None = None):
        from .pointing import locate_target
        point = await locate_target(frame.jpeg_bytes, description)
        return cls(frame, point, radius, window_id=window_id, backend=backend)

    @staticmethod
    async def capture(agent: Any):
        """Omit both cursors so the pointer cannot obscure the target.

        Use 0.5x (640x360 on 1280x720) so capture hits the exact 2:1 SWAR box
        filter and avoids the ~30px centering drift measured at 480x270.
        """
        return await agent.client.capture(
            agent.fence.next_frame_id(),
            agent.fence.generation,
            scale=0.5,
            quality=86,
            overlay_cursor=False,
        )

    def propose(self, frame: Any, *, window_id: str | None = None) -> dict[str, Any] | None:
        """Require a new capture, unchanged geometry/output/window identity, and changed display."""
        if (
            frame.generation != self._generation
            or (frame.src_width, frame.src_height) != self._geometry
            or getattr(frame, "output_scale", 1) != self._output_scale
            or getattr(frame, "output_transform", 0) != self._output_transform
            or (self._window_id is not None and window_id is not None and window_id != self._window_id)
        ):
            self.needs_reacquire = True
            return None
        if frame.frame_id <= self._last_id or not frame.frame_hash or frame.frame_hash == self._last_hash:
            return None
        self._last_id = frame.frame_id
        try:
            point = self._template.find(frame.jpeg_bytes)
        except ValueError:
            self.needs_reacquire = True
            return None
        if point is None:
            self.needs_reacquire = True
            return None
        self.needs_reacquire = False
        self._last_hash = frame.frame_hash
        return {"type": "click", "x": point[0], "y": point[1]}



class LocalMotionTracker:
    """High-FPS local-window visual tracker with velocity prediction for moving UI objects.

    Unlike full-frame template matching (which rejects visually identical twins like multiple
    cups/cards/icons), this searches a small local neighborhood around the constant-velocity
    predicted position, running in ~2-5 ms/frame in pure NumPy or OpenCV.
    """

    def __init__(
        self,
        jpeg: bytes | np.ndarray,
        x: float,
        y: float,
        *,
        radius: int = 20,
        search_radius: int = 58,
        min_score: float = 0.45,
        allow_in_place_handoff: bool = True,
        backend: str | None = None,
    ) -> None:
        eff_backend = backend or tracking_backend()
        if eff_backend not in ("cv2", "numpy"):
            raise RuntimeError("No tracking backend available (install opencv-python-headless or pillow+numpy)")
        self._backend = eff_backend
        rgb = _decode_rgb_u8(jpeg, backend=eff_backend)
        frame = _rgb_to_gray_u8(rgb) if rgb is not None else self._to_gray(jpeg)
        h, w = frame.shape[:2]
        self._geometry = (h, w)
        px = int(round(max(0.0, min(1000.0, float(x))) * (w - 1) / 1000.0))
        py = int(round(max(0.0, min(1000.0, float(y))) * (h - 1) / 1000.0))
        r = max(6, min(int(radius), px, py, w - 1 - px, h - 1 - py))
        if r < 6:
            raise ValueError("target too close to frame border for local motion tracking")
        tmpl = frame[py - r : py + r + 1, px - r : px + r + 1].copy()
        self._radius = r
        self._search_radius = max(r + 8, int(search_radius))
        self._min_score = float(min_score)
        self._allow_in_place_handoff = bool(allow_in_place_handoff)
        self._tmpl = tmpl
        self._tmpl_rgb: np.ndarray | None = (
            rgb[py - r : py + r + 1, px - r : px + r + 1].copy() if rgb is not None else None
        )
        self._cx = float(px)
        self._cy = float(py)
        self._start_cx = float(px)
        self._start_cy = float(py)
        self._vx = 0.0
        self._vy = 0.0
        self._last_score = 1.0
        self._prev_gray: np.ndarray | None = frame
        self._pre_motion = bool(allow_in_place_handoff)
        self._in_place_stable_frames = 0
        self._last_scene_motion = 0.0
        self._last_roi_motion = 0.0

    def _to_gray(self, frame_or_jpeg: bytes | np.ndarray) -> np.ndarray:
        if isinstance(frame_or_jpeg, np.ndarray):
            if frame_or_jpeg.size == 0:
                raise ValueError("empty frame array")
            if frame_or_jpeg.ndim == 2:
                return frame_or_jpeg.astype(np.uint8, copy=False)
            if frame_or_jpeg.ndim == 3 and frame_or_jpeg.shape[2] >= 3:
                return _rgb_to_gray_u8(frame_or_jpeg[:, :, :3])
            raise ValueError("unsupported frame array shape")
        return self._decode_gray(frame_or_jpeg)

    def _decode_gray(self, jpeg: bytes) -> np.ndarray:
        if not isinstance(jpeg, (bytes, bytearray)) or not jpeg:
            raise ValueError("frame must be JPEG bytes")
        if self._backend == "cv2":
            arr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if arr is None or arr.size == 0:
                raise ValueError("invalid JPEG frame")
            return arr
        assert Image is not None
        with Image.open(io.BytesIO(jpeg)) as im:
            return np.asarray(im.convert("L"), dtype=np.uint8)

    @property
    def point_norm(self) -> tuple[float, float]:
        h, w = self._geometry
        return (
            round(self._cx * 1000.0 / max(1, w - 1), 2),
            round(self._cy * 1000.0 / max(1, h - 1), 2),
        )

    @property
    def last_score(self) -> float:
        return self._last_score

    @property
    def last_scene_motion(self) -> float:
        """Mean absolute pixel delta (0..255) across the frame on the most recent update."""
        return self._last_scene_motion

    @property
    def last_roi_motion(self) -> float:
        """Mean absolute pixel delta (0..255) across the target's horizontal motion band."""
        return self._last_roi_motion

    def update(self, jpeg: bytes | np.ndarray) -> tuple[tuple[float, float], float, float]:
        """Track target into the next frame. Returns ((nx, ny), moved_px, match_score)."""
        gray = self._to_gray(jpeg)
        h, w = gray.shape[:2]
        if (h, w) != self._geometry:
            raise ValueError("frame geometry changed")
        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            diff_full = np.abs(gray.astype(np.int16) - self._prev_gray.astype(np.int16))
            self._last_scene_motion = float(np.mean(diff_full))
            band_y0 = max(0, int(round(self._cy)) - self._radius * 3)
            band_y1 = min(h, int(round(self._cy)) + self._radius * 3 + 1)
            self._last_roi_motion = float(np.mean(diff_full[band_y0:band_y1, :]))
        else:
            diff_full = None
            self._last_scene_motion = 0.0
            self._last_roi_motion = 0.0

        r = self._radius
        th, tw = self._tmpl.shape
        speed = math.hypot(self._vx, self._vy)
        sr = max(self._search_radius, int(round(1.9 * speed + 44)))
        pred_x = max(float(r), min(float(w - 1 - r), self._cx + self._vx))
        pred_y = max(float(r), min(float(h - 1 - r), self._cy + self._vy))

        x0 = max(0, int(round(pred_x)) - sr - r)
        y0 = max(0, int(round(pred_y)) - sr - r)
        x1 = min(w, int(round(pred_x)) + sr + r + 1)
        y1 = min(h, int(round(pred_y)) + sr + r + 1)
        crop = gray[y0:y1, x0:x1]
        if crop.shape[0] < th or crop.shape[1] < tw:
            self._prev_gray = gray
            return self.point_norm, 0.0, 0.0

        if self._backend == "cv2":
            scores = cv2.matchTemplate(crop, self._tmpl, cv2.TM_CCOEFF_NORMED)
        else:
            scores = _ncc_2d_numpy(crop, self._tmpl)
        if scores.size == 0:
            self._prev_gray = gray
            return self.point_norm, 0.0, 0.0

        # Apply mild proximity prior around velocity-predicted center so crossing identical objects don't swap IDs
        oh, ow = scores.shape
        ys = (np.arange(oh, dtype=np.float32) + (y0 + r) - pred_y) / float(sr)
        xs = (np.arange(ow, dtype=np.float32) + (x0 + r) - pred_x) / float(sr)
        dist2 = ys[:, None] * ys[:, None] + xs[None, :] * xs[None, :]
        weighted = scores - 0.14 * dist2
        flat_idx = int(np.argmax(weighted))
        ry, rx = divmod(flat_idx, ow)
        raw_score = float(scores[ry, rx])
        self._last_score = raw_score

        # Pre-motion in-place appearance handoff (e.g. cup lowering onto ball or card flipping face-down)
        if self._allow_in_place_handoff and self._pre_motion and raw_score < 0.72:
            cxi = max(r, min(w - 1 - r, int(round(self._cx))))
            cyi = max(r, min(h - 1 - r, int(round(self._cy))))
            local_diff = (
                float(np.mean(diff_full[cyi - r : cyi + r + 1, cxi - r : cxi + r + 1]))
                if diff_full is not None
                else 0.0
            )
            if local_diff < 4.5:
                self._in_place_stable_frames += 1
            else:
                self._in_place_stable_frames = 0
            # Re-anchor template once in-place cover/flip animation settles (reject flat empty background)
            if self._in_place_stable_frames >= 2 or (raw_score < self._min_score and local_diff < 12.0):
                fresh = gray[cyi - r : cyi + r + 1, cxi - r : cxi + r + 1]
                if fresh.shape == self._tmpl.shape and float(fresh.std()) >= 6.0:
                    self._tmpl = fresh.copy()
                    if isinstance(jpeg, np.ndarray) and jpeg.ndim == 3 and jpeg.shape[2] >= 3:
                        self._tmpl_rgb = jpeg[cyi - r : cyi + r + 1, cxi - r : cxi + r + 1, :3].astype(
                            np.uint8, copy=True
                        )
                    else:
                        self._tmpl_rgb = None
                    self._last_score = 1.0
                    self._in_place_stable_frames = 0
                    self._prev_gray = gray
                    return self.point_norm, 0.0, 1.0

        if raw_score < self._min_score:
            # Decay velocity gently on momentary occlusion without jumping away
            self._vx *= 0.5
            self._vy *= 0.5
            self._prev_gray = gray
            return self.point_norm, 0.0, raw_score

        fx, fy = float(rx), float(ry)
        if 0 < rx < ow - 1:
            a, b, c = float(scores[ry, rx - 1]), raw_score, float(scores[ry, rx + 1])
            den = a - 2.0 * b + c
            if den < -1e-6:
                fx += max(-0.5, min(0.5, 0.5 * (a - c) / den))
        if 0 < ry < oh - 1:
            a, b, c = float(scores[ry - 1, rx]), raw_score, float(scores[ry + 1, rx])
            den = a - 2.0 * b + c
            if den < -1e-6:
                fy += max(-0.5, min(0.5, 0.5 * (a - c) / den))

        new_cx = float(x0) + fx + float(r)
        new_cy = float(y0) + fy + float(r)
        dx = new_cx - self._cx
        dy = new_cy - self._cy
        moved_px = math.hypot(dx, dy)
        total_disp = math.hypot(new_cx - self._start_cx, new_cy - self._start_cy)
        if moved_px >= 3.2 or total_disp >= 12.0:
            self._pre_motion = False
            self._in_place_stable_frames = 0
        self._vx = 0.50 * dx + 0.50 * self._vx
        self._vy = 0.50 * dy + 0.50 * self._vy
        self._cx = new_cx
        self._cy = new_cy
        # Slowly adapt template when match is strong and nearly stationary
        if raw_score >= 0.85 and moved_px < 4.0:
            cxi = max(r, min(w - 1 - r, int(round(new_cx))))
            cyi = max(r, min(h - 1 - r, int(round(new_cy))))
            patch = gray[cyi - r : cyi + r + 1, cxi - r : cxi + r + 1]
            if patch.shape == self._tmpl.shape:
                self._tmpl = (0.85 * self._tmpl.astype(np.float32) + 0.15 * patch.astype(np.float32)).astype(np.uint8)
                if (
                    self._tmpl_rgb is not None
                    and isinstance(jpeg, np.ndarray)
                    and jpeg.ndim == 3
                    and jpeg.shape[2] >= 3
                ):
                    patch_rgb = jpeg[cyi - r : cyi + r + 1, cxi - r : cxi + r + 1, :3]
                    if patch_rgb.shape == self._tmpl_rgb.shape:
                        self._tmpl_rgb = (
                            0.85 * self._tmpl_rgb.astype(np.float32) + 0.15 * patch_rgb.astype(np.float32)
                        ).astype(np.uint8)
        self._prev_gray = gray
        return self.point_norm, moved_px, raw_score

    def reset_position_px(
        self,
        cx: float,
        cy: float,
        *,
        gray: np.ndarray | None = None,
        rgb: np.ndarray | None = None,
        score: float = 1.0,
        refresh_template: bool = False,
    ) -> tuple[float, float]:
        """Re-anchor tracker at full-frame pixel coordinates and clear stale velocity."""
        h, w = self._geometry
        r = self._radius
        self._cx = max(float(r), min(float(w - 1 - r), float(cx)))
        self._cy = max(float(r), min(float(h - 1 - r), float(cy)))
        self._vx = 0.0
        self._vy = 0.0
        self._pre_motion = False
        self._in_place_stable_frames = 0
        self._last_score = float(score)
        if gray is not None:
            if refresh_template:
                cxi = max(r, min(w - 1 - r, int(round(self._cx))))
                cyi = max(r, min(h - 1 - r, int(round(self._cy))))
                patch = gray[cyi - r : cyi + r + 1, cxi - r : cxi + r + 1]
                if patch.shape == self._tmpl.shape and float(patch.std()) >= 4.0:
                    self._tmpl = patch.copy()
                    if rgb is not None and rgb.ndim == 3 and rgb.shape[2] >= 3:
                        patch_rgb = rgb[cyi - r : cyi + r + 1, cxi - r : cxi + r + 1, :3]
                        self._tmpl_rgb = patch_rgb.astype(np.uint8, copy=True) if patch_rgb.shape == (*self._tmpl.shape, 3) else None
                    else:
                        self._tmpl_rgb = None
            self._prev_gray = gray
        return self.point_norm

    def reset_position_norm(
        self,
        nx: float,
        ny: float,
        frame_or_jpeg: bytes | np.ndarray | None = None,
        *,
        score: float = 1.0,
        refresh_template: bool = False,
    ) -> tuple[float, float]:
        """Re-anchor tracker at 0..1000 normalized coordinates."""
        h, w = self._geometry
        cx = max(0.0, min(1000.0, float(nx))) * (w - 1) / 1000.0
        cy = max(0.0, min(1000.0, float(ny))) * (h - 1) / 1000.0
        rgb = _decode_rgb_u8(frame_or_jpeg, backend=self._backend) if frame_or_jpeg is not None else None
        gray = (
            _rgb_to_gray_u8(rgb)
            if rgb is not None
            else (self._to_gray(frame_or_jpeg) if frame_or_jpeg is not None else None)
        )
        return self.reset_position_px(cx, cy, gray=gray, rgb=rgb, score=score, refresh_template=refresh_template)

    def _search_reacquire(
        self,
        frame_or_jpeg: bytes | np.ndarray,
        *,
        region_px: tuple[int, int, int, int] | None = None,
        min_score: float = 0.62,
    ) -> tuple[tuple[float, float] | None, float, np.ndarray, np.ndarray | None]:
        """Pure (non-mutating) coarse-to-fine re-acquisition search safe to run off the event loop."""
        rgb = _decode_rgb_u8(frame_or_jpeg, backend=self._backend)
        gray = _rgb_to_gray_u8(rgb) if rgb is not None else self._to_gray(frame_or_jpeg)
        if gray.shape[:2] != self._geometry:
            raise ValueError("frame geometry changed")
        hit = coarse_to_fine_template_search(
            rgb if (rgb is not None and self._tmpl_rgb is not None) else gray,
            self._tmpl,
            template_rgb=self._tmpl_rgb,
            frame_gray=gray,
            region_px=region_px,
            min_score=min_score,
            backend=self._backend,
        )
        if hit is None:
            return None, 0.0, gray, rgb
        return hit[0], hit[1], gray, rgb

    def reacquire(
        self,
        frame_or_jpeg: bytes | np.ndarray,
        *,
        region_px: tuple[int, int, int, int] | None = None,
        min_score: float = 0.62,
    ) -> tuple[tuple[float, float], float] | None:
        """Run fast coarse-to-fine full-frame/region template search to recover from abrupt jumps."""
        pos, score, gray, rgb = self._search_reacquire(
            frame_or_jpeg,
            region_px=region_px,
            min_score=min_score,
        )
        if pos is None:
            self._prev_gray = gray
            return None
        pt = self.reset_position_px(pos[0], pos[1], gray=gray, rgb=rgb, score=score)
        return pt, score



def coarse_to_fine_template_search(
    frame_or_jpeg: bytes | np.ndarray,
    template_gray: np.ndarray,
    *,
    template_rgb: np.ndarray | None = None,
    frame_gray: np.ndarray | None = None,
    region_px: tuple[int, int, int, int] | None = None,
    min_score: float = 0.62,
    coarse_step: int = 4,
    max_candidates: int = 5,
    backend: str | None = None,
) -> tuple[tuple[float, float], float] | None:
    """Fast coarse-to-fine full-frame or region NCC template search.

    Uses grayscale coarse search with optional 3-channel RGB fine refinement and interior texture
    verification to reject same-silhouette false positives.
    Returns ((cx_px, cy_px), score) in full-frame pixel coordinates, or None when below `min_score`.
    """
    eff = backend or tracking_backend()
    if eff not in ("cv2", "numpy"):
        raise RuntimeError("No tracking backend available (install opencv-python-headless or pillow+numpy)")
    rgb = _decode_rgb_u8(frame_or_jpeg, backend=eff) if template_rgb is not None else None
    if frame_gray is not None:
        gray = frame_gray.astype(np.uint8, copy=False)
    elif rgb is not None:
        gray = _rgb_to_gray_u8(rgb)
    elif isinstance(frame_or_jpeg, np.ndarray):
        gray = (
            frame_or_jpeg.astype(np.uint8, copy=False)
            if frame_or_jpeg.ndim == 2
            else _rgb_to_gray_u8(frame_or_jpeg[:, :, :3])
        )
    else:
        gray = decode_jpeg_gray(frame_or_jpeg, backend=eff)
    h, w = gray.shape[:2]
    th, tw = template_gray.shape[:2]
    if th < 4 or tw < 4 or float(template_gray.std()) < 3.0:
        return None
    if region_px is not None:
        rx0 = max(0, min(w, int(region_px[0])))
        ry0 = max(0, min(h, int(region_px[1])))
        rx1 = max(rx0, min(w, int(region_px[2])))
        ry1 = max(ry0, min(h, int(region_px[3])))
    else:
        rx0, ry0, rx1, ry1 = 0, 0, w, h
    roi = gray[ry0:ry1, rx0:rx1]
    rgb_roi = rgb[ry0:ry1, rx0:rx1] if rgb is not None else None
    if roi.shape[0] < th or roi.shape[1] < tw:
        return None

    use_color = (
        rgb_roi is not None
        and template_rgb is not None
        and template_rgb.shape == (th, tw, 3)
    )
    t_std = float(template_gray.std())
    step = 1
    tmpl_s = template_gray
    for cand_step in (int(coarse_step), 2):
        if cand_step <= 1 or min(th, tw) < cand_step * 5:
            continue
        ts = (
            cv2.resize(template_gray, None, fx=1.0 / cand_step, fy=1.0 / cand_step, interpolation=cv2.INTER_AREA)
            if eff == "cv2"
            else _downscale_area_u8(template_gray, cand_step)
        )
        if ts.shape[0] >= 4 and ts.shape[1] >= 4 and float(ts.std()) >= 0.55 * t_std:
            step = cand_step
            tmpl_s = ts
            break

    if step > 1:
        roi_s = (
            cv2.resize(roi, None, fx=1.0 / step, fy=1.0 / step, interpolation=cv2.INTER_AREA)
            if eff == "cv2"
            else _downscale_area_u8(roi, step)
        )
    else:
        roi_s = roi
    if roi_s.shape[0] < tmpl_s.shape[0] or roi_s.shape[1] < tmpl_s.shape[1]:
        step = 1
        roi_s = roi
        tmpl_s = template_gray

    coarse_floor = max(0.35, float(min_score) - 0.18)
    if eff == "cv2":
        coarse_scores = cv2.matchTemplate(roi_s, tmpl_s, cv2.TM_CCOEFF_NORMED)
    else:
        coarse_scores = _ncc_2d_numpy(roi_s, tmpl_s, min_score=coarse_floor)
    if coarse_scores.size == 0:
        return None

    sh, sw = coarse_scores.shape
    work = coarse_scores.copy()
    nms_x = max(2, tmpl_s.shape[1] // 2)
    nms_y = max(2, tmpl_s.shape[0] // 2)
    best: tuple[tuple[float, float], float] | None = None
    best_score = -1.0
    pad = step + 3
    my, mx = th // 4, tw // 4
    ih, iw = th - 2 * my, tw - 2 * mx
    inner_floor = max(0.35, float(min_score) - 0.25)
    for _ in range(max(1, int(max_candidates))):
        flat_idx = int(np.argmax(work))
        cy_s, cx_s = divmod(flat_idx, sw)
        peak = float(work[cy_s, cx_s])
        if peak < coarse_floor:
            break
        work[
            max(0, cy_s - nms_y) : min(sh, cy_s + nms_y + 1),
            max(0, cx_s - nms_x) : min(sw, cx_s + nms_x + 1),
        ] = -1.0
        left = max(0, cx_s * step - pad)
        top = max(0, cy_s * step - pad)
        right = min(roi.shape[1], cx_s * step + tw + pad)
        bottom = min(roi.shape[0], cy_s * step + th + pad)
        patch = roi[top:bottom, left:right]
        if patch.shape[0] < th or patch.shape[1] < tw:
            continue
        if eff == "cv2":
            fine = cv2.matchTemplate(patch, template_gray, cv2.TM_CCOEFF_NORMED)
        else:
            fine = _ncc_2d_numpy(patch, template_gray)
        if fine.size == 0:
            continue
        f_idx = int(np.argmax(fine))
        fy, fx = divmod(f_idx, fine.shape[1])
        gray_score = float(fine[fy, fx])
        if gray_score < float(min_score):
            continue
        if use_color:
            assert rgb_roi is not None and template_rgb is not None
            crop_rgb = rgb_roi[top + fy : top + fy + th, left + fx : left + fx + tw]
            if crop_rgb.shape != template_rgb.shape:
                continue
            score = _ncc_zero_lag(crop_rgb, template_rgb)
            if score < float(min_score):
                continue
        else:
            score = gray_score
        if ih >= 6 and iw >= 6:
            if use_color:
                assert template_rgb is not None
                t_in = template_rgb[my : my + ih, mx : mx + iw]
                if float(t_in.std(axis=(0, 1)).max()) >= 6.0:
                    c_in = crop_rgb[my : my + ih, mx : mx + iw]
                    if _ncc_zero_lag(c_in, t_in) < inner_floor:
                        continue
            else:
                t_in = template_gray[my : my + ih, mx : mx + iw]
                if float(t_in.std()) >= 6.0:
                    c_in = patch[fy + my : fy + my + ih, fx + mx : fx + mx + iw]
                    if _ncc_zero_lag(c_in, t_in) < inner_floor:
                        continue
        if score > best_score:
            best_score = score
            cx_full = float(rx0 + left + fx) + (tw - 1) * 0.5
            cy_full = float(ry0 + top + fy) + (th - 1) * 0.5
            best = ((cx_full, cy_full), score)

    if best is None or best_score < float(min_score):
        return None
    return best



def decode_jpeg_gray(jpeg: bytes, *, backend: str | None = None) -> np.ndarray:
    """Decode JPEG bytes into a 2D uint8 grayscale NumPy array."""
    eff = backend or tracking_backend()
    if eff not in ("cv2", "numpy"):
        raise RuntimeError("No tracking backend available (install opencv-python-headless or pillow+numpy)")
    if not isinstance(jpeg, (bytes, bytearray)) or not jpeg:
        raise ValueError("frame must be JPEG bytes")
    if eff == "cv2":
        arr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if arr is None or arr.size == 0:
            raise ValueError("invalid JPEG frame")
        return arr
    assert Image is not None
    with Image.open(io.BytesIO(jpeg)) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)

