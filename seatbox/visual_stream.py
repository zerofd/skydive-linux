"""Non-blocking visual event ring buffer for capturing transient UI changes during LLM latency.

Runs continuously in the background while a planner LLM is thinking, detects visual change
spikes (flash reveals, transient overlays, brief animations), and builds a compact labeled
timeline contact-strip JPEG ONLY when transient states occurred that are no longer visible
in the current screenshot (zero overhead on static screens).
"""
from __future__ import annotations
import logging

import asyncio
import contextlib
import io
from collections import deque
from dataclasses import dataclass
from typing import Any

from .timing import monotonic_ms

_log = logging.getLogger(__name__)

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

_IMAGE_ERRORS: tuple[type[Exception], ...] = (OSError, ValueError, TypeError, SyntaxError)
try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
else:
    _IMAGE_ERRORS = (*_IMAGE_ERRORS, Image.DecompressionBombError)
_IMAGE_INDEX_ERRORS: tuple[type[Exception], ...] = (*_IMAGE_ERRORS, IndexError)


@dataclass
class VisualKeyframe:
    """Single timestamped transient frame captured by VisualEventStream."""

    mono_ms: float
    jpeg_bytes: bytes
    change_score: float
    frame_hash: str = ""
    gray_thumb: Any = None
    tag: str = ""


def decode_gray_thumb(jpeg: bytes, size: tuple[int, int] = (160, 90)) -> Any:
    """Decode JPEG bytes into a tiny grayscale uint8 NumPy thumbnail for sub-ms diffing."""
    if not jpeg or np is None or Image is None:
        return None
    try:
        with Image.open(io.BytesIO(jpeg)) as im:
            g = im.convert("L").resize(size, Image.Resampling.BILINEAR)
            return np.asarray(g, dtype=np.uint8)
    except _IMAGE_ERRORS as exc:
        _log.debug("ignored fallback error in visual_stream.decode_gray_thumb: %s", exc)
        return None


def frame_change_score(thumb_a: Any, thumb_b: Any) -> float:
    """Compute a normalized [0.0, 1.0] visual change score sensitive to localized flash regions."""
    if thumb_a is None or thumb_b is None or np is None:
        return 0.0
    if thumb_a.shape != thumb_b.shape:
        return 1.0
    diff = np.abs(thumb_a.astype(np.int16) - thumb_b.astype(np.int16))
    mae = float(diff.mean()) / 255.0
    changed_frac = float(np.count_nonzero(diff > 22)) / float(diff.size)
    return min(1.0, 0.45 * mae + 0.55 * changed_frac)


def compute_change_bbox(
    prev_rgb: Any,
    cur_rgb: Any,
    *,
    threshold: int = 22,
    logical_size: tuple[int, int] | None = None,
) -> tuple[tuple[int, int, int, int] | None, float]:
    """Compute logical `(x, y, w, h)` dirty bounding box and area fraction between two RGB arrays."""
    if prev_rgb is None or cur_rgb is None or np is None:
        return None, 0.0
    if getattr(prev_rgb, "shape", None) != getattr(cur_rgb, "shape", None):
        h, w = int(cur_rgb.shape[0]), int(cur_rgb.shape[1])
        lw, lh = logical_size or (w, h)
        return (0, 0, int(lw), int(lh)), 1.0
    diff = np.max(np.abs(cur_rgb.astype(np.int16) - prev_rgb.astype(np.int16)), axis=2) if cur_rgb.ndim == 3 else np.abs(cur_rgb.astype(np.int16) - prev_rgb.astype(np.int16))
    ys, xs = np.where(diff > int(threshold))
    if ys.size == 0:
        return None, 0.0
    ih, iw = int(cur_rgb.shape[0]), int(cur_rgb.shape[1])
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    area_frac = float((x1 - x0) * (y1 - y0)) / float(max(1, iw * ih))
    lw, lh = logical_size or (iw, ih)
    sx = float(lw) / float(max(1, iw))
    sy = float(lh) / float(max(1, ih))
    bbox = (
        int(round(x0 * sx)),
        int(round(y0 * sy)),
        max(1, int(round((x1 - x0) * sx))),
        max(1, int(round((y1 - y0) * sy))),
    )
    return bbox, min(1.0, area_frac)


def is_region_stable(
    thumb_a: Any,
    thumb_b: Any,
    region_frac: tuple[float, float, float, float],
    *,
    threshold: float = 0.02,
) -> bool:
    """Check visual stability strictly inside normalized `(x0, y0, x1, y1)` so unrelated spinners don't block."""
    if thumb_a is None or thumb_b is None or np is None:
        return True
    if thumb_a.shape != thumb_b.shape:
        return False
    h, w = int(thumb_a.shape[0]), int(thumb_a.shape[1])
    rx0 = max(0, min(w - 1, int(round(region_frac[0] * w))))
    ry0 = max(0, min(h - 1, int(round(region_frac[1] * h))))
    rx1 = max(rx0 + 1, min(w, int(round(region_frac[2] * w))))
    ry1 = max(ry0 + 1, min(h, int(round(region_frac[3] * h))))
    return frame_change_score(thumb_a[ry0:ry1, rx0:rx1], thumb_b[ry0:ry1, rx0:rx1]) < float(threshold)


def extract_dirty_crop(
    jpeg_bytes: bytes,
    dirty_bbox: tuple[int, int, int, int],
    *,
    src_size: tuple[int, int],
    pad_px: int = 16,
    quality: int = 85,
) -> bytes:
    """Extract a crisp high-res JPEG crop around a logical dirty rectangle (`<35%` screen area)."""
    if not jpeg_bytes or Image is None:
        return b""
    src_w, src_h = max(1, int(src_size[0])), max(1, int(src_size[1]))
    with Image.open(io.BytesIO(jpeg_bytes)) as im:
        rgb = im.convert("RGB")
    iw, ih = rgb.size
    sx = iw / float(src_w)
    sy = ih / float(src_h)
    bx, by, bw, bh = dirty_bbox
    x0 = max(0, int(round(bx * sx)) - pad_px)
    y0 = max(0, int(round(by * sy)) - pad_px)
    x1 = min(iw, int(round((bx + bw) * sx)) + pad_px)
    y1 = min(ih, int(round((by + bh) * sy)) + pad_px)
    if x1 <= x0 or y1 <= y0:
        return b""
    crop = rgb.crop((x0, y0, x1, y1))
    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue()


class SeatCaptureHub:
    """Single capture owner per seat feeding VisualEventStream + subscribers without pausing during actions (Task 7)."""

    def __init__(
        self,
        client: Any,
        *,
        stream: VisualEventStream | None = None,
        max_buffer: int = 16,
        dirty_crop_area_ceiling: float = 0.35,
    ) -> None:
        self.client = client
        self.stream = stream or VisualEventStream(client)
        self.max_buffer = max(4, int(max_buffer))
        self.dirty_crop_area_ceiling = float(dirty_crop_area_ceiling)
        self.frames: deque[dict[str, Any]] = deque(maxlen=self.max_buffer)
        self._subscribers: list[Any] = []
        self._seq: int = 1
        self._last_hash: str = ""
        self._last_geometry_seq: int = int(getattr(client, "geometry_seq", 1) or 1)
        self._last_rgb: Any = None

    def subscribe(self, fn: Any) -> None:
        if fn not in self._subscribers:
            self._subscribers.append(fn)

    def unsubscribe(self, fn: Any) -> None:
        if fn in self._subscribers:
            self._subscribers.remove(fn)

    async def poll_once(self, *, quality: int = 75) -> dict[str, Any]:
        """Perform one owned capture (preferring CAP_DIFF), computing dirty rect & optional hi-res crop."""
        fid = self._seq
        self._seq += 1
        now_ms = monotonic_ms()
        cap_diff = getattr(self.client, "capture_diff", None)
        if callable(cap_diff) and self._last_hash:
            frame = await cap_diff(fid, 1, quality=quality, prev_hash=self._last_hash)
        else:
            frame = await self.client.capture(fid, 1, scale=1.0, quality=quality, overlay_cursor=False)

        jpeg = getattr(frame, "jpeg_bytes", b"") or b""
        fhash = str(getattr(frame, "frame_hash", "") or "")
        geom_seq = int(getattr(frame, "geometry_seq", self._last_geometry_seq) or self._last_geometry_seq)
        need_full_refresh = geom_seq != self._last_geometry_seq or bool(getattr(frame, "full_frame", False))
        self._last_geometry_seq = geom_seq
        if fhash:
            self._last_hash = fhash

        src_w = int(getattr(frame, "src_width", 0) or getattr(frame, "width", 1280) or 1280)
        src_h = int(getattr(frame, "src_height", 0) or getattr(frame, "height", 720) or 720)
        dirty_bbox = getattr(frame, "logical_diff_bbox", None) or getattr(frame, "diff_bbox", None)
        area_frac = 1.0 if need_full_refresh else 0.0

        if jpeg and np is not None and Image is not None:
            try:
                with Image.open(io.BytesIO(jpeg)) as im:
                    cur_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                if dirty_bbox is None and self._last_rgb is not None:
                    dirty_bbox, area_frac = compute_change_bbox(
                        self._last_rgb,
                        cur_rgb,
                        logical_size=(src_w, src_h),
                    )
                elif dirty_bbox is not None:
                    area_frac = float(dirty_bbox[2] * dirty_bbox[3]) / float(max(1, src_w * src_h))
                self._last_rgb = cur_rgb
            except _IMAGE_INDEX_ERRORS as exc:
                _log.debug("ignored fallback error in visual_stream.SeatCaptureHub.poll_once: %s", exc)

        dirty_crop = b""
        if (
            jpeg
            and dirty_bbox is not None
            and not need_full_refresh
            and 0.0 < area_frac <= self.dirty_crop_area_ceiling
        ):
            dirty_crop = extract_dirty_crop(jpeg, dirty_bbox, src_size=(src_w, src_h))

        if jpeg:
            self.stream.push_frame(jpeg, mono_ms=now_ms, frame_hash=fhash)

        packet: dict[str, Any] = {
            "frame_id": fid,
            "mono_ms": now_ms,
            "frame_hash": fhash,
            "geometry_seq": geom_seq,
            "full_refresh": need_full_refresh,
            "changed": bool(getattr(frame, "changed", bool(jpeg))),
            "dirty_bbox": dirty_bbox,
            "dirty_area_frac": round(area_frac, 4),
            "jpeg_bytes": jpeg,
            "dirty_crop_bytes": dirty_crop,
        }
        self.frames.append(packet)
        for sub in list(self._subscribers):
            res = sub(packet)
            if asyncio.iscoroutine(res):
                await res
        return packet


def compose_keyframe_strip(
    keyframes: list[VisualKeyframe],
    *,
    now_mono_ms: float | None = None,
    max_frames: int = 6,
    tile_width: int = 440,
) -> bytes:
    """Compose up to `max_frames` transient keyframes into a crisp timestamped strip or 2-row grid JPEG."""
    if not keyframes or Image is None:
        return b""
    now_ms = monotonic_ms() if now_mono_ms is None else float(now_mono_ms)
    chosen = keyframes[-max(1, int(max_frames)) :]
    eff_tw = min(int(tile_width), 360) if len(chosen) > 3 else int(tile_width)
    tiles: list[Any] = []
    banner_h = 22
    for idx, kf in enumerate(chosen, start=1):
        try:
            with Image.open(io.BytesIO(kf.jpeg_bytes)) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                if w <= 0 or h <= 0:
                    continue
                tw = max(160, eff_tw)
                th = max(90, int(round(h * (tw / float(w)))))
                resized = rgb.resize((tw, th), Image.Resampling.BILINEAR)
                tile = Image.new("RGB", (tw, th + banner_h), (14, 18, 24))
                tile.paste(resized, (0, banner_h))
                if ImageDraw is not None:
                    draw = ImageDraw.Draw(tile)
                    age_s = max(0.0, (now_ms - kf.mono_ms) / 1000.0)
                    tag_str = f" [{kf.tag}]" if kf.tag else ""
                    label = f"#{idx} T-{age_s:.1f}s{tag_str}"
                    bg = (48, 28, 8) if kf.tag else (12, 22, 32)
                    fg = (255, 210, 60) if kf.tag else (0, 245, 255)
                    draw.rectangle([(0, 0), (tw - 1, banner_h - 1)], fill=bg)
                    draw.text((8, 5), label, fill=fg)
                tiles.append(tile)
        except _IMAGE_ERRORS as exc:
            _log.debug("ignored fallback error in visual_stream.compose_keyframe_strip: %s", exc)
            continue
    if not tiles:
        return b""
    gap = 4
    cols = 3 if len(tiles) > 3 else len(tiles)
    rows = (len(tiles) + cols - 1) // cols
    cell_w = max(t.size[0] for t in tiles)
    cell_h = max(t.size[1] for t in tiles)
    total_w = cols * cell_w + gap * (cols - 1)
    total_h = rows * cell_h + gap * (rows - 1)
    canvas = Image.new("RGB", (total_w, total_h), (0, 200, 220))
    for idx, t in enumerate(tiles):
        r, c = divmod(idx, cols)
        canvas.paste(t, (c * (cell_w + gap), r * (cell_h + gap)))
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=78)
    return buf.getvalue()


class VisualEventStream:
    """Async background capture stream recording transient UI changes while the planner is blocked."""

    def __init__(
        self,
        client: Any,
        *,
        overlay: Any = None,
        region: tuple[int, int, int, int] | None = None,
        target_fps: float = 6.0,
        change_threshold: float = 0.025,
        min_event_gap_ms: float = 450.0,
        maxlen: int = 24,
        scale: float = 0.5,
        quality: int = 65,
        mask_fn: Any = None,
    ) -> None:
        self.client = client
        self.overlay = overlay
        self.region = region
        self.target_fps = max(1.0, min(20.0, float(target_fps)))
        self.change_threshold = max(0.005, float(change_threshold))
        self.min_event_gap_ms = max(100.0, float(min_event_gap_ms))
        self.scale = float(scale)
        self.quality = int(quality)
        self.mask_fn = mask_fn
        self._keyframes: deque[VisualKeyframe] = deque(maxlen=max(4, int(maxlen)))
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._paused = False
        self._frame_seq = 500_000
        self._last_thumb: Any = None
        self._last_hash: str = ""
        self._last_saved_mono_ms: float = 0.0
        self.frames_sampled: int = 0
        self.events_recorded: int = 0

    @property
    def running(self) -> bool:
        return self._running

    def pause(self) -> None:
        """Pause background sampling (e.g., while FastActor owns the Wayland capture pipe)."""
        self._paused = True

    def resume(self) -> None:
        """Resume background sampling (e.g., while planner LLM is thinking)."""
        self._paused = False

    def note_reference_frame(self, jpeg: bytes, *, mono_ms: float | None = None, frame_hash: str = "") -> None:
        """Set the baseline frame from the latest planner turn so only subsequent changes trigger events."""
        thumb = decode_gray_thumb(jpeg)
        if thumb is not None:
            self._last_thumb = thumb
        if frame_hash:
            self._last_hash = frame_hash
        self._last_saved_mono_ms = monotonic_ms() if mono_ms is None else float(mono_ms)

    def push_frame(self, jpeg: bytes, *, mono_ms: float | None = None, frame_hash: str = "") -> bool:
        """Ingest one frame synchronously (used by the async loop and unit tests). Returns True if saved."""
        if not jpeg:
            return False
        now_ms = monotonic_ms() if mono_ms is None else float(mono_ms)
        self.frames_sampled += 1
        thumb = decode_gray_thumb(jpeg)
        if self._last_thumb is None:
            self._last_thumb = thumb
            self._last_hash = frame_hash
            return False

        if thumb is not None:
            score = frame_change_score(self._last_thumb, thumb)
        else:
            score = 1.0 if (frame_hash and self._last_hash and frame_hash != self._last_hash) else 0.0

        self._last_thumb = thumb if thumb is not None else self._last_thumb
        if frame_hash:
            self._last_hash = frame_hash

        if score >= self.change_threshold and (now_ms - self._last_saved_mono_ms) >= self.min_event_gap_ms:
            self._keyframes.append(
                VisualKeyframe(
                    mono_ms=now_ms,
                    jpeg_bytes=jpeg,
                    change_score=score,
                    frame_hash=frame_hash,
                    gray_thumb=thumb,
                )
            )
            self._last_saved_mono_ms = now_ms
            self.events_recorded += 1
            return True
        return False

    def pop_transient_keyframes(
        self,
        current_jpeg: bytes,
        *,
        max_frames: int = 3,
        min_diff_from_current: float = 0.022,
        dedupe_diff: float = 0.018,
        pinned_mono_ms: list[float] | None = None,
        pin_tag: str = "VOICE ONSET",
    ) -> list[VisualKeyframe]:
        """Drain buffered keyframes and return transient frames materially different from `current_jpeg`.

        When `pinned_mono_ms` timestamps (e.g. speech onsets) are supplied, the keyframe visible at or
        nearest each timestamp is preserved and tagged even under frame-budget pruning.
        """
        raw = list(self._keyframes)
        self._keyframes.clear()
        if not raw:
            return []
        cur_thumb = decode_gray_thumb(current_jpeg)
        distinct: list[VisualKeyframe] = []
        for kf in raw:
            if cur_thumb is not None and kf.gray_thumb is not None:
                if frame_change_score(kf.gray_thumb, cur_thumb) < min_diff_from_current:
                    continue
                if distinct and distinct[-1].gray_thumb is not None:
                    if frame_change_score(distinct[-1].gray_thumb, kf.gray_thumb) < dedupe_diff:
                        # Keep the stronger change peak
                        if kf.change_score > distinct[-1].change_score:
                            distinct[-1] = kf
                        continue
            distinct.append(kf)

        pinned_indices: set[int] = set()
        if pinned_mono_ms and distinct:
            for ts_ms in pinned_mono_ms:
                # Prefer the latest keyframe at or before onset (+150ms jitter), else nearest overall
                before = [i for i, kf in enumerate(distinct) if kf.mono_ms <= ts_ms + 150.0]
                if before:
                    best_i = max(before, key=lambda i: distinct[i].mono_ms)
                else:
                    best_i = min(range(len(distinct)), key=lambda i: abs(distinct[i].mono_ms - ts_ms))
                if abs(distinct[best_i].mono_ms - ts_ms) <= 4500.0:
                    distinct[best_i].tag = pin_tag
                    pinned_indices.add(best_i)

        limit = max(1, int(max_frames))
        if len(distinct) <= limit:
            return distinct
        # Keep pinned frames first, then fill remaining slots by highest novelty in chronological order
        keep = set(sorted(pinned_indices)[-limit:])
        remaining = limit - len(keep)
        if remaining > 0:
            others = [i for i in range(len(distinct)) if i not in keep]
            ranked = sorted(others, key=lambda i: distinct[i].change_score, reverse=True)[:remaining]
            keep.update(ranked)
        return [distinct[i] for i in sorted(keep)]

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._paused = False
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            task = self._task
            self._task = None
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=2.0)
            except (TimeoutError, asyncio.CancelledError, OSError, RuntimeError):
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, OSError, RuntimeError):
                    await task

    async def _loop(self) -> None:
        period = 1.0 / self.target_fps
        while self._running:
            if self._paused:
                await asyncio.sleep(0.04)
                continue
            t0 = monotonic_ms()
            try:
                self._frame_seq += 1
                if self.region is not None:
                    rx, ry, rw, rh = self.region
                    frame = await self.client.capture_region(
                        self._frame_seq, 1, rx, ry, rw, rh, quality=self.quality
                    )
                else:
                    frame = await self.client.capture(
                        self._frame_seq,
                        1,
                        scale=self.scale,
                        quality=self.quality,
                        overlay_cursor=False,
                    )
                if not self._paused:
                    jpeg = getattr(frame, "jpeg_bytes", b"")
                    self.push_frame(
                        self.mask_fn(jpeg, self.region) if self.mask_fn else jpeg,
                        mono_ms=monotonic_ms(),
                        frame_hash=str(getattr(frame, "frame_hash", "") or ""),
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                _log.debug("capture iteration failed in VisualEventStream._loop: %s", exc)
                await asyncio.sleep(0.1)
            elapsed_s = (monotonic_ms() - t0) / 1000.0
            sleep_s = period - elapsed_s
            if sleep_s > 0.002:
                await asyncio.sleep(sleep_s)
