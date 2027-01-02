"""Low-level NumPy/PIL array, FFT NCC, and assignment helpers for visual tracking."""

from __future__ import annotations

import io
import math
from typing import Any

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


def _next_fft_len(n: int) -> int:
    """Smallest 2/3/5-smooth length >= n to avoid large power-of-2 FFT padding overhead."""
    if n <= 1:
        return 1
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p3 = p5
        while p3 < best:
            p2 = p3
            while p2 < n:
                p2 <<= 1
            if p2 < best:
                best = p2
            p3 *= 3
        p5 *= 5
    return best



def _sliding_sums_2d(arr: np.ndarray, th: int, tw: int) -> tuple[np.ndarray, np.ndarray]:
    """Separable exact sliding-window sum and sum-of-squares (int32 fast path when overflow-free)."""
    h, w = arr.shape
    oh = h - th + 1

    sum_dtype = np.int32 if max(h, w * th) * 255 < 2_000_000_000 else np.int64
    img_s = arr.astype(sum_dtype, copy=False)
    cs_v: np.ndarray = np.empty((h + 1, w), dtype=sum_dtype)
    cs_v[0] = 0
    np.cumsum(img_s, axis=0, out=cs_v[1:])
    v_sum = cs_v[th:] - cs_v[:-th]
    cs_h: np.ndarray = np.empty((oh, w + 1), dtype=sum_dtype)
    cs_h[:, 0] = 0
    np.cumsum(v_sum, axis=1, out=cs_h[:, 1:])
    win_sum = cs_h[:, tw:] - cs_h[:, :-tw]

    sq_dtype = np.int32 if max(h, w * th) * 65025 < 2_000_000_000 else np.int64
    img_sq: np.ndarray = arr.astype(sq_dtype, copy=False)
    img_sq = np.square(img_sq)
    csq_v: np.ndarray = np.empty((h + 1, w), dtype=sq_dtype)
    csq_v[0] = 0
    np.cumsum(img_sq, axis=0, out=csq_v[1:])
    v_sq = csq_v[th:] - csq_v[:-th]
    csq_h: np.ndarray = np.empty((oh, w + 1), dtype=sq_dtype)
    csq_h[:, 0] = 0
    np.cumsum(v_sq, axis=1, out=csq_h[:, 1:])
    win_sq = csq_h[:, tw:] - csq_h[:, :-tw]
    return win_sum, win_sq



def _ncc_2d_numpy(
    image: np.ndarray,
    template: np.ndarray,
    *,
    t_zero: np.ndarray | None = None,
    t_energy: float | None = None,
    f_tmpl: np.ndarray | None = None,
    fft_shape: tuple[int, int] | None = None,
    min_score: float | None = None,
) -> np.ndarray:
    """Exact zero-mean normalized cross-correlation (equivalent to cv2.TM_CCOEFF_NORMED)."""
    ih, iw = image.shape
    th, tw = template.shape
    oh, ow = ih - th + 1, iw - tw + 1
    if oh <= 0 or ow <= 0:
        return np.empty((0, 0), dtype=np.float32)

    if t_zero is None:
        tmpl = template.astype(np.float32, copy=False)
        t_zero = tmpl - np.float32(tmpl.mean())
    if t_energy is None:
        t_energy = float(np.sum(t_zero * t_zero, dtype=np.float64))
    if t_energy <= 1e-9:
        return np.zeros((oh, ow), dtype=np.float32)

    img_f32 = image.astype(np.float32, copy=False)
    if oh * ow <= 256:
        windows = np.lib.stride_tricks.sliding_window_view(img_f32, (th, tw))
        num = np.einsum("ijkl,kl->ij", windows, t_zero)
    else:
        if fft_shape is not None and f_tmpl is not None:
            fh, fw = fft_shape
        else:
            fh = _next_fft_len(ih + th - 1)
            fw = _next_fft_len(iw + tw - 1)
            f_tmpl = np.fft.rfft2(t_zero[::-1, ::-1], s=(fh, fw))
        f_img = np.fft.rfft2(img_f32, s=(fh, fw))
        corr_full = np.fft.irfft2(f_img * f_tmpl, s=(fh, fw))
        num = corr_full[th - 1 : th - 1 + oh, tw - 1 : tw - 1 + ow]

    n_pix = float(th * tw)
    out = np.zeros((oh, ow), dtype=np.float32)

    if min_score is not None and min_score > 0.0:
        # Exact sparse evaluation: any match with win_var >= 0.54 (std >= 0.02) and score >= min_score
        # satisfies num > 0.5 * sqrt(t_energy). Eliminates flat-background FFT noise and bounds SAT
        # strictly to the candidate bounding box (100% lossless vs full-frame SAT).
        num_floor = 0.5 * math.sqrt(t_energy)
        pos_ys, pos_xs = np.nonzero(num > num_floor)
        if pos_ys.size == 0:
            return out
        y0 = int(pos_ys.min())
        y1 = int(pos_ys.max()) + th
        x0 = int(pos_xs.min())
        x1 = int(pos_xs.max()) + tw
        win_sum, win_sq = _sliding_sums_2d(image[y0:y1, x0:x1], th, tw)

        ry = pos_ys - y0
        rx = pos_xs - x0
        n_pos = num[pos_ys, pos_xs].astype(np.float64, copy=False)
        ws_pos = win_sum[ry, rx].astype(np.float64, copy=False)
        wsq_pos = win_sq[ry, rx].astype(np.float64, copy=False)
        wvar = np.maximum(0.0, wsq_pos - (ws_pos * ws_pos) / n_pix)
        denom_sq = t_energy * wvar
        thresh = float(min_score * min_score)
        keep = (denom_sq > 1e-12) & ((n_pos * n_pos) >= thresh * denom_sq)
        if np.any(keep):
            ky = pos_ys[keep]
            kx = pos_xs[keep]
            sc = n_pos[keep] / np.sqrt(denom_sq[keep])
            out[ky, kx] = np.clip(sc, -1.0, 1.0).astype(np.float32)
        return out

    win_sum, win_sq = _sliding_sums_2d(image, th, tw)
    ws_f = win_sum.astype(np.float64)
    win_var = win_sq - (ws_f * ws_f) / n_pix
    np.maximum(win_var, 0.0, out=win_var)
    denom = np.sqrt(win_var * t_energy)
    np.divide(num, denom, out=out, where=denom > 1e-6, casting="unsafe")
    np.clip(out, -1.0, 1.0, out=out)
    return out



def _ncc_color_patch_numpy(region: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Exact multi-channel TM_CCOEFF_NORMED on a small refinement patch."""
    reg = region.astype(np.float64, copy=False)
    tmpl = template.astype(np.float64, copy=False)
    rh, rw, _ = reg.shape
    th, tw, _ = tmpl.shape
    oh, ow = rh - th + 1, rw - tw + 1
    if oh <= 0 or ow <= 0:
        return np.empty((0, 0), dtype=np.float32)

    t_means = tmpl.mean(axis=(0, 1), keepdims=True)
    t_zero = tmpl - t_means
    t_energy = float(np.sum(t_zero * t_zero))
    if t_energy <= 1e-9:
        return np.zeros((oh, ow), dtype=np.float32)

    # sliding_window_view on (rh, rw, 3) with window (th, tw, 3) -> (oh, ow, 1, th, tw, 3)
    wins = np.lib.stride_tricks.sliding_window_view(reg, (th, tw, 3))[:, :, 0]
    w_means = wins.mean(axis=(2, 3), keepdims=True)
    w_zero = wins - w_means
    num = np.sum(w_zero * t_zero[None, None, :, :, :], axis=(2, 3, 4))
    w_energy = np.sum(w_zero * w_zero, axis=(2, 3, 4))
    denom = np.sqrt(t_energy * np.maximum(0.0, w_energy))
    out = np.zeros((oh, ow), dtype=np.float32)
    valid = denom > 1e-6
    out[valid] = np.clip(num[valid] / denom[valid], -1.0, 1.0).astype(np.float32)
    return out



def _ncc_zero_lag(a: np.ndarray, b: np.ndarray) -> float:
    """Zero-mean normalized cross-correlation between two identically shaped arrays (2D or 3D)."""
    af = a.astype(np.float64, copy=False)
    bf = b.astype(np.float64, copy=False)
    if af.ndim == 3:
        az = af - af.mean(axis=(0, 1), keepdims=True)
        bz = bf - bf.mean(axis=(0, 1), keepdims=True)
    else:
        az = af - float(af.mean())
        bz = bf - float(bf.mean())
    denom = math.sqrt(float(np.sum(az * az)) * float(np.sum(bz * bz)))
    if denom <= 1e-6:
        return 0.0
    return float(max(-1.0, min(1.0, float(np.sum(az * bz)) / denom)))



def _rgb_to_gray_u8(arr: np.ndarray) -> np.ndarray:
    # Fast integer BT.601 luminance: (77*R + 150*G + 29*B + 128) >> 8
    r = arr[:, :, 0].astype(np.uint16)
    g = arr[:, :, 1].astype(np.uint16)
    b = arr[:, :, 2].astype(np.uint16)
    return ((77 * r + 150 * g + 29 * b + 128) >> 8).astype(np.uint8)



def _downscale_area_u8(gray: np.ndarray, step: int) -> np.ndarray:
    if step <= 1:
        return gray
    h, w = gray.shape
    nh, nw = max(1, h // step), max(1, w // step)
    if Image is not None:
        return np.asarray(Image.fromarray(gray).resize((nw, nh), Image.Resampling.BOX), dtype=np.uint8)
    trimmed = gray[: nh * step, : nw * step]
    return trimmed.reshape(nh, step, nw, step).mean(axis=(1, 3)).astype(np.uint8)



def _hungarian_min_cost(cost: np.ndarray) -> list[tuple[int, int]]:
    """Exact Kuhn-Munkres minimum-cost bipartite assignment for small matrices (zero external deps)."""
    n, m = cost.shape
    if n == 0 or m == 0:
        return []
    transposed = False
    work = cost
    if n > m:
        work = cost.T
        n, m = m, n
        transposed = True
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(m + 1, dtype=np.float64)
    p = np.zeros(m + 1, dtype=np.int32)
    way = np.zeros(m + 1, dtype=np.int32)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf, dtype=np.float64)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            row = work[i0 - 1]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = float(row[j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    out: list[tuple[int, int]] = []
    for j in range(1, m + 1):
        if p[j] > 0:
            r, c = int(p[j] - 1), j - 1
            out.append((c, r) if transposed else (r, c))
    return out



def _decode_jpeg_gray_ops(jpeg: bytes, *, backend: str) -> Any:
    """Decode JPEG bytes into a 2D uint8 grayscale NumPy array."""
    if backend not in ("cv2", "numpy"):
        raise RuntimeError("No tracking backend available (install opencv-python-headless or pillow+numpy)")
    if not isinstance(jpeg, (bytes, bytearray)) or not jpeg:
        raise ValueError("frame must be JPEG bytes")
    if backend == "cv2":
        arr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if arr is None or arr.size == 0:
            raise ValueError("invalid JPEG frame")
        return arr
    assert Image is not None
    with Image.open(io.BytesIO(jpeg)) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def _backend_name_ops() -> str:
    """Return active visual template tracking backend: 'cv2' | 'numpy' | 'unavailable'."""
    if np is None:
        return "unavailable"
    if cv2 is not None:
        return "cv2"
    if Image is not None:
        return "numpy"
    return "unavailable"
