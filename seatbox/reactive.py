"""Bounded, cancellable screen/audio actions executed between planner turns."""
from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any

from ._reactive_tracking import (
    VisualCue,
    _ReactiveTrackingMixin,
)
from ._reactive_tracking import (
    _normalize_key_specs as _normalize_key_specs,
)
from .keymap import parse_key_spec
from .reactive_bench import ReactiveBenchMixin, _coords
from .reactive_bench import _box as _box
from .speech_control import addressed_stop

_log = logging.getLogger(__name__)
KINDS = frozenset({
    "draw_path",
    "draw_paths",
    "bridge_gaps",
    "sort_topview",
    "match_color_row",
    "match_silhouettes",
    "solve_schedule_grid",
    "hold_and_track",
    "watch_trigger",
    "watch_cue_bars",
    "rhythm_lanes",
    "hold_key",
    "speech_loop",
    "select_by_speech",
    "audio_trigger",
    "servo_target",
})



@dataclass
class Reaction:
    status: str = "ok"
    metrics: dict[str, Any] = field(default_factory=dict)
    clicks: int = 0
    review: dict[str, Any] | None = None
    takeover: dict[str, Any] | None = None
    steering: str = ""



def _encode_rgb_jpeg(rgb: Any, quality: int = 85) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()



class ReactiveControl(_ReactiveTrackingMixin, ReactiveBenchMixin):
    """One action only. Every input still goes through the actor's safety policy."""

    def __init__(self, actor: Any, step: Any, region: Any, http: Any):
        self.actor = actor
        self.step = step
        self.region = region
        self.http = http
        self.source = actor.audio_source
        self.result = Reaction()
        self.start = time.monotonic()
        self.seq = 0
        raw_timeout_ms = float(step.track_timeout_ms)
        self.deadline = (
            self.start + max(0.01, min(360.0, raw_timeout_ms / 1000.0))
            if math.isfinite(raw_timeout_ms)
            else self.start
        )
        self._raw_unavailable = not callable(getattr(actor.client, "capture_raw", None))
        self._frame_shape: tuple[int, int] | None = None


    def interrupted(self) -> bool:
        if self.actor._check_external_abort():
            self.result.status = "aborted"
            return True
        event = self.actor.takeover.check()
        if event.detected:
            self.result.status = "user_takeover"
            self.result.takeover = {"reason": event.reason, "delta_px": event.delta_px}
            return True
        message = self.actor._pop_steering()
        if message:
            self.result.status, self.result.steering = "steered", message
            return True
        return False


    async def delay(self, seconds: float) -> bool:
        end = time.monotonic() + seconds
        abort_ev = getattr(self.actor, "_abort_event", None)
        while not self.interrupted():
            remaining = end - time.monotonic()
            if remaining <= 0:
                return True
            slice_s = min(remaining, 0.016)
            if isinstance(abort_ev, asyncio.Event):
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(abort_ev.wait(), timeout=slice_s)
            else:
                await asyncio.sleep(slice_s)
        return False


    async def run(self) -> Reaction:
        try:
            step = self.step
            if not math.isfinite(float(step.track_timeout_ms)):
                raise ValueError("track_timeout_ms must be finite")
            action = "drag" if step.kind in {"draw_path", "draw_paths", "bridge_gaps", "sort_topview", "hold_and_track"} else "key"
            texts = [
                step.target,
                str(getattr(step, "reacquire_label", "") or ""),
                str(step.keys),
                str(getattr(step, "trigger_keys", "")),
                step.stop_keys,
            ] + [str(v) for v in (getattr(step, "voice_targets", ()) or ())] + [str(c.get("keys", "")) for c in step.cues]
            for text in texts:
                if not text:
                    continue
                verdict = self.actor.safety.inspect(target_label=text, action_type=action)
                ok, final = await self.actor.safety.gate(
                    verdict, overlay=self.actor.overlay, abort_event=self.actor._abort_event,
                )
                if not ok:
                    return Reaction("blocked_safety", review=final.to_review_prompt())
            if not self.interrupted():
                await getattr(self, step.kind)()
        except (ValueError, TypeError, ImportError, IndexError, KeyError, AttributeError) as exc:
            self.result.status = "invalid"
            self.result.metrics["reason"] = str(exc)[:100]
        return self.result


    async def move(self, point: tuple[int, int]) -> None:
        self.actor.takeover.note_agent_move(*point)
        await self.actor.client.move_abs(*point)


    async def capture(self, *, scale: float | None = None) -> bytes:
        if scale is not None:
            return await self.actor._capture_masked(region=self.region, quality=78, scale=scale)
        return await self.actor._capture_masked(region=self.region, quality=78)


    def _encode_masked_jpeg(self, rgb: Any, quality: int = 85) -> bytes:
        jpeg = _encode_rgb_jpeg(rgb, quality=quality)
        mask_fn = getattr(self.actor, "_apply_privacy_mask", None)
        if callable(mask_fn):
            jpeg = mask_fn(jpeg, self.region)
        return jpeg


    def _needs_jpeg_for_target(self, label: str) -> bool:
        """Return True if resolving `label` or checking chrome-guard requires an encoded JPEG."""
        from .fast_actor import _resolve_xy_target

        low = str(label or "").strip().lower()
        hit = None
        if low == "@cursor":
            hit = self.actor._resolve_deictic_cursor(self.region)
        elif low.startswith("@xy:"):
            hit = _resolve_xy_target(label)
        if hit is None or hit.point is None:
            return True
        if (
            low.startswith("@xy:")
            and hit.point[1] <= 95.0
            and getattr(self.actor, "guard_session_chrome", False)
        ):
            return True
        return False


    async def capture_rgb(self) -> tuple[Any, float, bool]:
        """Capture uint8 RGB array via zero-copy capture_raw() when available, else fallback to JPEG capture()."""
        rgb, ts, used_raw, _ = await self._capture_rgb_opt_jpeg(need_jpeg=False)
        return rgb, ts, used_raw


    async def _capture_rgb_opt_jpeg(self, *, need_jpeg: bool) -> tuple[Any, float, bool, bytes]:
        import numpy as np
        from PIL import Image

        client = self.actor.client
        if not self._raw_unavailable:
            raw_fn = getattr(client, "capture_raw", None)
            if callable(raw_fn):
                ctx = self.actor.overlay.self_masked() if self.actor.overlay is not None else contextlib.nullcontext()
                try:
                    async with ctx:
                        raw = await raw_fn()
                    rgb = np.asarray(raw.rgb, dtype=np.uint8)
                    if rgb.ndim != 3 or rgb.shape[2] < 3 or rgb.size == 0:
                        self._raw_unavailable = True
                    else:
                        if rgb.shape[2] > 3:
                            rgb = rgb[:, :, :3]
                        if self.region is not None:
                            rx, ry, rw, rh = self.region
                            dw, dh = self.actor.display_size
                            fh, fw = rgb.shape[:2]
                            x0 = max(0, min(fw - 1, int(round(rx * fw / max(1, dw)))))
                            y0 = max(0, min(fh - 1, int(round(ry * fh / max(1, dh)))))
                            x1 = max(x0 + 1, min(fw, int(round((rx + rw) * fw / max(1, dw)))))
                            y1 = max(y0 + 1, min(fh, int(round((ry + rh) * fh / max(1, dh)))))
                            rgb = rgb[y0:y1, x0:x1]
                        if self._frame_shape is None:
                            self._frame_shape = (rgb.shape[0], rgb.shape[1])
                        elif (rgb.shape[0], rgb.shape[1]) != self._frame_shape:
                            th, tw = self._frame_shape
                            rgb = np.asarray(
                                Image.fromarray(rgb, mode="RGB").resize((tw, th), Image.Resampling.BILINEAR),
                                dtype=np.uint8,
                            )
                        raw_mono = getattr(raw, "mono_ms", None)
                        ts = float(raw_mono) / 1000.0 if (raw_mono is not None and float(raw_mono) > 0.0) else time.monotonic()
                        jpeg = self._encode_masked_jpeg(rgb) if need_jpeg else b""
                        return rgb, ts, True, jpeg
                except (
                    OSError,
                    RuntimeError,
                    TimeoutError,
                    ValueError,
                    TypeError,
                    AttributeError,
                    KeyError,
                    NotImplementedError,
                ) as exc:
                    _log.debug("raw capture unavailable, falling back to JPEG: %s", exc)
                    self._raw_unavailable = True

        jpeg = await self.capture(scale=1.0 if self._frame_shape is not None else None)
        ts = time.monotonic()
        with Image.open(io.BytesIO(jpeg)) as im:
            im_rgb = im.convert("RGB")
            if self._frame_shape is not None and (im_rgb.height, im_rgb.width) != self._frame_shape:
                th, tw = self._frame_shape
                im_rgb = im_rgb.resize((tw, th), Image.Resampling.BILINEAR)
            rgb = np.asarray(im_rgb, dtype=np.uint8)
        if self._frame_shape is None:
            self._frame_shape = (rgb.shape[0], rgb.shape[1])
        return rgb, ts, False, jpeg


    def _norm_to_screen_f(self, pt: tuple[float, float]) -> tuple[float, float]:
        if self.region is not None:
            rx, ry, rw, rh = self.region
            return rx + (pt[0] / 1000.0) * rw, ry + (pt[1] / 1000.0) * rh
        dw, dh = self.actor.display_size
        return (pt[0] / 1000.0) * dw, (pt[1] / 1000.0) * dh


    def _clamp_screen(self, x: float, y: float) -> tuple[int, int]:
        if self.region is not None:
            rx, ry, rw, rh = self.region
            return max(rx, min(rx + rw - 1, round(x))), max(ry, min(ry + rh - 1, round(y)))
        dw, dh = self.actor.display_size
        return max(0, min(dw - 1, round(x))), max(0, min(dh - 1, round(y)))


    async def _try_reacquire(
        self,
        tracker: Any,
        frame_rgb: Any,
        *,
        reacquire_label: str = "",
    ) -> tuple[tuple[float, float], float] | None:
        """Attempt fast coarse-to-fine full-frame template search, then optional FastOCR re-acquisition."""
        if hasattr(tracker, "_search_reacquire"):
            pos, score, gray, rgb = await asyncio.to_thread(
                tracker._search_reacquire, frame_rgb, min_score=0.62,
            )
            if pos is not None:
                pt = tracker.reset_position_px(pos[0], pos[1], gray=gray, rgb=rgb, score=score)
                return pt, score
            tracker._prev_gray = gray
        else:
            hit = tracker.reacquire(frame_rgb, min_score=0.62)
            if hit is not None:
                return hit
        label = str(reacquire_label or "").strip()
        if not label:
            return None
        from .fast_ocr import get_fast_ocr

        ocr_inst = self.actor._fast_ocr
        if ocr_inst is None and getattr(self.actor, "_use_fast_ocr", False):
            ocr_inst = get_fast_ocr()
        if ocr_inst is None or not getattr(ocr_inst, "available", False):
            return None
        try:
            raw_jpeg = await asyncio.to_thread(_encode_rgb_jpeg, frame_rgb)
            mask_fn = getattr(self.actor, "_apply_privacy_mask", None)
            jpeg = mask_fn(raw_jpeg, self.region) if callable(mask_fn) else raw_jpeg
            res_list = await asyncio.to_thread(ocr_inst.locate_targets, jpeg, [label])
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
            _log.debug("FastOCR reacquire failed: %s", exc)
            return None
        res = res_list[0] if res_list else None
        if res is None or res.status != "found" or res.point is None:
            return None
        pt = tracker.reset_position_norm(*res.point, frame_or_jpeg=frame_rgb, score=1.0, refresh_template=True)
        return pt, 1.0


    async def target(self, jpeg: bytes, *, rgb: Any = None) -> Any:
        if not jpeg and rgb is not None and self._needs_jpeg_for_target(self.step.target):
            jpeg = self._encode_masked_jpeg(rgb)
        hits, ocr, vlm, kv = await self.actor._locate_batch(jpeg, [self.step.target], self.http, region=self.region)
        self.result.metrics.update(ocr=ocr, vlm=vlm, kv=kv)
        hit = hits[0]
        if not hit or hit.status != "found" or hit.point is None:
            self.result.status = "not_found"
            return None
        if (
            not jpeg
            and rgb is not None
            and hit.point[1] <= 95.0
            and getattr(self.actor, "guard_session_chrome", False)
        ):
            jpeg = self._encode_masked_jpeg(rgb)
        if self.actor._check_chrome_guard(self.step.target, hit, jpeg):
            self.result.status = "blocked_chrome"
            return None
        return hit


    async def draw_path(self) -> None:
        path = self.step.points
        if not 2 <= len(path) <= 512:
            raise ValueError("draw_path needs 2..512 points")
        points = [self.actor._norm_to_screen(_coords(p, 2), self.region) for p in path]
        lengths = [math.dist(a, b) for a, b in zip(points, points[1:], strict=False)]
        total = sum(lengths)
        if total <= 0:
            raise ValueError("empty stroke")
        duration = min(10, max(0.01, self.step.drag_duration_ms / 1000))
        await self.move(points[0])
        if self.interrupted():
            return
        client = self.actor.client
        try:
            await client.button("left", True)
            t = time.monotonic()
            travelled = 0.0
            moves = 0
            for idx, length in enumerate(lengths):
                x, y = points[idx]
                dx, dy = points[idx + 1][0] - x, points[idx + 1][1] - y
                count = max(1, math.ceil(duration * 120 * length / total))
                for i in range(1, count + 1):
                    f = i / count
                    due = t + duration * (travelled + length * f) / total
                    if not await self.delay(due - time.monotonic()):
                        return
                    await self.move((round(x + dx * f), round(y + dy * f)))
                    moves += 1
                travelled += length
            self.result.metrics.update(points=len(points), moves=moves, distance_px=round(total, 1))
        finally:
            await client.button("left", False)


    async def draw_paths(self) -> None:
        """Execute multiple freehand polylines back-to-back in a single turn."""
        raw_paths = list(getattr(self.step, "paths", ()) or ())
        if not raw_paths:
            if self.step.points:
                raw_paths = [self.step.points]
            else:
                raise ValueError("draw_paths needs at least one path")
        if len(raw_paths) > 16:
            raise ValueError("too many paths")
        orig_points = self.step.points
        drawn = 0
        try:
            for path in raw_paths:
                if self.interrupted():
                    break
                self.step.points = path
                await self.draw_path()
                drawn += 1
                if drawn < len(raw_paths):
                    if not await self.delay(0.03):
                        break
            self.result.metrics["strokes"] = drawn
        finally:
            self.step.points = orig_points


    def speech(self) -> list[Any]:
        if self.source is None:
            return []
        events = self.source.speech_since(self.seq)
        if events:
            self.seq = events[-1].seq
        return [e for e in events if e.received >= self.start and e.onset >= self.start - 0.25]


    async def hold_key(self) -> None:
        mods, key = parse_key_spec(self.step.keys)
        if mods or key is None:
            raise ValueError("hold_key requires a single ordinary key")
        try:
            await self.actor.client.key(key, True)
            await self.delay(max(0.005, min(5, self.step.hold_ms / 1000)))
        finally:
            await self.actor.client.key(key, False)


    async def watch_trigger(self) -> None:
        s = self.step
        configs = s.cues or [{"watch_box": s.watch_box, "keys": s.keys, "color": s.color}]
        if len(configs) > 24:
            raise ValueError("too many cues")
        default_tol = int(s.tolerance if s.tolerance is not None else 54)
        cues = [
            (
                VisualCue(
                    c["watch_box"],
                    float(s.threshold if c.get("threshold") is None else c["threshold"]),
                    c.get("color"),
                    tolerance=int(default_tol if c.get("tolerance") is None else c["tolerance"]),
                    baseline_mode=str(c.get("baseline_mode") or s.baseline_mode or "auto"),
                ),
                c.get("keys", s.keys),
            )
            for c in configs
        ]
        click = any(not keys for _, keys in cues)
        if click and (not s.target or len(cues) != 1):
            raise ValueError("supply keys or one explicit click target")
        init_jpeg = await self.capture() if click else b""
        hit = await self.target(init_jpeg) if click else None
        if click and not hit:
            return
        for _, keys in cues:
            if keys and parse_key_spec(keys)[1] is None:
                raise ValueError("invalid trigger key")
        last = [0.0] * len(cues)
        frames = fired = 0
        used_raw = False
        while time.monotonic() < self.deadline and not self.interrupted():
            rgb, _, raw_ok = await self.capture_rgb()
            used_raw = used_raw or raw_ok
            sampled = time.monotonic()
            frames += 1
            for i, (cue, keys) in enumerate(cues):
                if not cue.update(rgb) or sampled - last[i] < max(0.04, s.interval_ms / 1000):
                    continue
                if self.interrupted() or time.monotonic() >= self.deadline:
                    break
                last[i] = sampled
                self.result.metrics["decision_ms"] = round((time.monotonic() - sampled) * 1000, 2)
                if keys:
                    await self.actor._press_chord(keys)
                else:
                    if self.actor._check_chrome_guard(s.target, hit, init_jpeg):
                        self.result.status = "blocked_chrome"
                        return
                    ok, blocked = await self.actor._execute_click(s.target, hit, self.region)
                    if not ok:
                        self.result.status = "blocked_safety"
                        self.result.review = blocked.to_review_prompt() if blocked else None
                        return
                    self.result.clicks += 1
                fired += 1
                if fired >= max(1, min(256, s.repeat)):
                    break
            if fired >= max(1, min(256, s.repeat)) or self.result.status != "ok":
                break
            await asyncio.sleep(0.001)
        self.result.metrics.update(frames=frames, fired=fired, used_raw=used_raw)
        if not fired and self.result.status == "ok":
            self.result.status = "timeout"


    async def select_by_speech(self) -> None:
        """Locate an item referred to in speech when earlier previews reappear."""
        from .fast_actor import _resolve_xy_target
        from .visual_timeline import VisualTimeline

        if not callable(getattr(self.source, "speech_since", None)):
            raise ValueError("select_by_speech requires timestamped speech")
        # When local masking is enabled, store only signatures of masked views.
        self._raw_unavailable |= self.actor.privacy_masking
        memory = VisualTimeline()
        frames = requests = 0
        # Guard against mistaken arming on non-slideshow or pre-start static screens.
        no_preview_limit_s = max(14.0, min(30.0, float(self.step.idle_timeout_ms or 16000.0) / 1000.0))
        no_static_limit_s = max(18.0, min(35.0, no_preview_limit_s + 10.0))
        saw_preview = False
        while time.monotonic() < self.deadline and not self.interrupted():
            rgb, sampled, _ = await self.capture_rgb()
            for event in self.speech():
                if not event.partial:
                    memory.hear(event.text, event.onset, event.received)
                    requests += 1
            frames += 1
            selection = memory.update(rgb, sampled)
            if memory.history:
                saw_preview = True
            elapsed_s = time.monotonic() - self.start
            if not self.result.clicks and (
                (not saw_preview and elapsed_s >= no_preview_limit_s)
                or (not requests and len(memory.history) <= 1 and elapsed_s >= no_static_limit_s)
            ):
                self.result.status = "not_found"
                break
            if selection is not None:
                label = "@xy:{:.3f},{:.3f}".format(*selection.point)
                hit = _resolve_xy_target(label)
                if hit is None:
                    raise ValueError("Invalid visual match")
                jpeg = self._encode_masked_jpeg(rgb)
                if await asyncio.to_thread(self.actor._check_chrome_guard, label, hit, jpeg):
                    self.result.status = "blocked_chrome"
                    return
                if self.interrupted() or time.monotonic() >= self.deadline:
                    break
                ok, blocked = await self.actor._execute_click(label, hit, self.region)
                if not ok:
                    self.result.status = "blocked_safety"
                    self.result.review = blocked.to_review_prompt() if blocked else None
                    return
                memory.clear(time.monotonic())
                self.result.clicks += 1
                self.result.metrics.update(match_error=round(selection.distance, 2),
                                           margin=round(selection.margin, 2))
                if self.result.clicks >= max(1, min(128, self.step.repeat)):
                    break
            if not await self.delay(.05):
                break
        self.result.metrics.update(frames=frames, utterances=requests)
        if not self.result.clicks and self.result.status == "ok":
            self.result.status = "timeout"


    async def speech_loop(self) -> None:
        import re as _re

        step = self.step
        if self.source is None or not step.keys or parse_key_spec(step.keys)[1] is None:
            raise ValueError("speech_loop needs live audio and a key")
        if step.stop_keys and parse_key_spec(step.stop_keys)[1] is None:
            raise ValueError("unknown stop key")
        # Guard against inverted/duplicate loop key matching stop_keys (e.g. model passing "space" for both)
        loop_key = str(step.keys or "").strip()
        if step.stop_keys and loop_key.lower() == str(step.stop_keys).strip().lower():
            loop_key = "return" if str(step.stop_keys).strip().lower() == "space" else loop_key
        eff_addressee = str(step.addressee or "").strip()
        if eff_addressee.casefold() in ("<your name>", "your name", "agent", "you", "player", "name", "none", ""):
            eff_addressee = ""
        if not eff_addressee:
            goal_txt = str(getattr(self.actor, "_active_goal", "") or "")
            m_addr = _re.search(
                r"\b(?:you are|you're|your name is|called|respond to|act as)\s+([A-Z][a-z]{1,15})\b",
                goal_txt,
            )
            if m_addr:
                eff_addressee = m_addr.group(1)
        if not eff_addressee:
            try:
                from .fast_ocr import get_fast_ocr
                ocr_s = getattr(self.actor, "_fast_ocr", None) or (get_fast_ocr() if getattr(self.actor, "_use_fast_ocr", True) else None)
                if ocr_s is not None and getattr(ocr_s, "available", False):
                    rgb_i, _, _ = await self.capture_rgb()
                    scr_txt = ocr_s.extract_text(self._encode_masked_jpeg(rgb_i, quality=85))
                    m_scr = _re.search(r"\b(?:you are|you're|your name is)\s+([A-Z]?[a-z]{2,15})\b", scr_txt, _re.I)
                    if m_scr:
                        eff_addressee = m_scr.group(1).strip(".,!?;:").capitalize()
            except (ImportError, OSError, RuntimeError, TimeoutError, ValueError, TypeError, AttributeError) as exc:
                _log.debug("speech_loop addressee OCR failed: %s", exc)
        orig_partial = getattr(self.source, "partial_interval_s", None)
        if isinstance(orig_partial, (int, float)) and orig_partial > 0.12:
            self.source.partial_interval_s = 0.12
        cycles_target = max(1, min(32, int(step.repeat or 1)))
        cycles_done = 0
        next_press = self.start
        count = 0
        ignore_before = self.start - 0.25
        try:
            while time.monotonic() < self.deadline and not self.interrupted():
                stopped_this_cycle = False
                for event in self.speech():
                    if event.onset < ignore_before:
                        continue
                    # Avoid committing to unfinished negations or quotes when addressee is unknown.
                    if event.partial and not eff_addressee:
                        continue
                    if addressed_stop(event.text, eff_addressee, require_name=False):
                        delay = (time.monotonic() - event.received) * 1000
                        if step.stop_keys:
                            await self.actor._press_chord(step.stop_keys)
                        cycles_done += 1
                        self.result.metrics.update(
                            reaction_ms=round(delay, 2),
                            stopped=True,
                            presses=count,
                            cycles=cycles_done,
                        )
                        if cycles_done >= cycles_target:
                            self.result.status = "interrupted"
                            return
                        stopped_this_cycle = True
                        # Wait cleanly through automatic inter-round transition before resuming next cycle.
                        if not await self.delay(4.8):
                            return
                        ignore_before = time.monotonic() - 0.1
                        self.speech()  # drain any stale transition speech
                        next_press = time.monotonic()
                        break
                if stopped_this_cycle:
                    continue
                if time.monotonic() >= next_press:
                    await self.actor._press_chord(loop_key)
                    count += 1
                    next_press = time.monotonic() + max(0.08, step.interval_ms / 1000)
                await asyncio.sleep(0.01)
            self.result.metrics.update(presses=count, stopped=cycles_done > 0, cycles=cycles_done)
        finally:
            if isinstance(orig_partial, (int, float)):
                self.source.partial_interval_s = orig_partial


    async def audio_trigger(self) -> None:
        import statistics

        from .audio_dsp import matches_phrase

        dsp = getattr(self.source, "dsp", None)
        step = self.step
        if dsp is None or parse_key_spec(step.keys)[1] is None:
            raise ValueError("audio_trigger needs a DSP source and a key")
        length = int(step.sample_notes)
        if not -1 <= length <= 32:
            raise ValueError("invalid sample length")
        auto_length = length < 0
        reset_on_pause_ms = int(getattr(step, "reset_on_pause_ms", 0) or 0)
        if reset_on_pause_ms < 0:
            raise ValueError("invalid reset_on_pause_ms")
        pause_s = reset_on_pause_ms / 1000.0
        on_beat = bool(getattr(step, "on_beat", False))
        notes: list[int] = []
        ref_levels: list[float] = []
        relearning = False
        resets = 0
        seq = hits = 0
        reference: list[int] = []
        target_len = 0 if auto_length else length
        last_ts: float | None = None
        playback_seen = 0
        locked_sample = False
        consec_tonal = 0
        max_consec_tonal = 0
        no_sample_limit_s = max(
            14.0, min(30.0, float(getattr(step, "idle_timeout_ms", 0) or 18000.0) / 1000.0)
        )
        # Include notes from up to 2.5s before step start when learning a sample phrase so we don't miss its attack.
        cutoff = self.start - 2.5 if (length != 0) else self.start
        try:
            while time.monotonic() < self.deadline and not self.interrupted():
                for event in dsp.since(seq):
                    seq = event.seq
                    if event.timestamp < cutoff:
                        continue
                    if length != 0:
                        ev_midi = getattr(event, "midi", None)
                        if ev_midi is None:
                            consec_tonal = 0
                        else:
                            consec_tonal += 1
                            if consec_tonal > max_consec_tonal:
                                max_consec_tonal = consec_tonal
                        ev_lvl = float(getattr(event, "level", 0.0) or 0.0)
                        ev_ts = float(event.timestamp)
                        learning = (target_len == 0) or (len(reference) < target_len) or relearning
                        if learning:
                            if ev_midi is None:
                                # Non-tonal speech/noise clears any incomplete musical reference buffer.
                                reference.clear()
                                ref_levels.clear()
                                last_ts = ev_ts
                                continue
                            gap = (ev_ts - last_ts) if last_ts is not None else 0.0
                            if auto_length and len(reference) >= 3 and gap >= 0.90:
                                # Silence gap after a clean tonal phrase locks in auto-detected phrase length.
                                target_len = len(reference)
                                locked_sample = True
                                if relearning:
                                    resets += 1
                                    self.result.metrics["reference_resets"] = resets
                                    relearning = False
                                notes.clear()
                                playback_seen = 0
                                # Process this post-gap event as the first playback note below.
                                learning = False
                            else:
                                if reference and (gap >= 0.95 or (len(reference) < 3 and gap >= 0.55)):
                                    reference.clear()
                                    ref_levels.clear()
                                reference.append(int(ev_midi))
                                if ev_lvl > 0.0:
                                    ref_levels.append(ev_lvl)
                                last_ts = ev_ts
                                if target_len > 0 and len(reference) == target_len:
                                    locked_sample = True
                                    if relearning:
                                        resets += 1
                                        self.result.metrics["reference_resets"] = resets
                                        relearning = False
                                    notes.clear()
                                    playback_seen = 0
                                continue

                        # Playback phase
                        gap = (ev_ts - last_ts) if last_ts is not None else 0.0
                        # Only treat a silence pause or speech burst as a mid-stream reference change
                        # once playback has actually started (so the post-sample silence gap never resets).
                        if pause_s > 0.0 and playback_seen >= max(1, len(reference)) and (
                            gap >= pause_s or ev_midi is None
                        ):
                            relearning = True
                            reference.clear()
                            ref_levels.clear()
                            notes.clear()
                            playback_seen = 0
                            if auto_length:
                                target_len = 0
                            if ev_midi is not None:
                                reference.append(int(ev_midi))
                                if ev_lvl > 0.0:
                                    ref_levels.append(ev_lvl)
                            last_ts = ev_ts
                            continue
                        last_ts = ev_ts
                        if ev_midi is None:
                            continue
                        # General lead-melody level gating: ignore quiet background accompaniment notes
                        # when lead amplitude was measured during the clean sample phrase.
                        if ref_levels and ev_lvl > 0.0:
                            ref_med = statistics.median(ref_levels)
                            if ev_lvl < 0.45 * ref_med:
                                continue
                        note_m = int(ev_midi)
                        # Octave-fold rare bass subharmonic pulls on loud lead notes back into lead register
                        if reference and ref_levels and ev_lvl >= 0.65 * statistics.median(ref_levels):
                            ref_lo = min(reference)
                            while note_m <= ref_lo - 10:
                                note_m += 12
                        notes.append(note_m)
                        playback_seen += 1
                        if not matches_phrase(notes, reference, transpose=step.transpose):
                            continue
                        notes.clear()
                    beat_aligned = False
                    if on_beat:
                        beat_fn = getattr(dsp, "beat_phase", None)
                        if callable(beat_fn):
                            est = beat_fn(now_s=time.monotonic())
                            if est is not None and est.confidence >= 0.45 and est.bpm > 0.0:
                                beat_aligned = True
                                wait_s = est.next_beat_s - time.monotonic()
                                if wait_s > 0.0:
                                    remaining = self.deadline - time.monotonic()
                                    if remaining <= 0.0:
                                        break
                                    if not await self.delay(min(wait_s, remaining)):
                                        return
                                    if time.monotonic() >= self.deadline:
                                        break
                                self.result.metrics.update(
                                    beat_bpm=est.bpm,
                                    beat_confidence=round(est.confidence, 3),
                                )
                    if self.interrupted():
                        return
                    if time.monotonic() >= self.deadline:
                        break
                    await self.actor._press_chord(step.keys)
                    fired_at = time.monotonic()
                    hits += 1
                    self.result.metrics.update(
                        fired=hits,
                        latency_ms=round((fired_at - event.timestamp) * 1000, 2),
                    )
                    if hits >= max(1, min(step.repeat, 128)):
                        return
                    if beat_aligned:
                        if not length:
                            for stale in dsp.since(seq):
                                if stale.timestamp <= fired_at:
                                    seq = stale.seq
                                else:
                                    break
                        break
                if time.monotonic() >= self.deadline:
                    break
                if length != 0 and not hits:
                    elapsed_s = time.monotonic() - self.start
                    # Keep listening longer when a real tonal stream is present (e.g. late entry mid-round),
                    # while still bailing fast on non-tonal speech/misroutes.
                    eff_limit_s = max(no_sample_limit_s, 45.0) if max_consec_tonal >= 3 else no_sample_limit_s
                    if (not locked_sample and elapsed_s >= eff_limit_s) or (
                        elapsed_s >= eff_limit_s + 10.0
                    ):
                        self.result.status = "not_found"
                        self.result.metrics["no_sample"] = True
                        break
                await asyncio.sleep(0.004)
            if self.result.status == "ok" and not hits:
                self.result.status = "timeout"
        finally:
            if hits:
                self.result.metrics["fired"] = hits

