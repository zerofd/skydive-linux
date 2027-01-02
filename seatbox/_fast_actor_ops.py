"""Step-handler helpers for FastActor multi-step operations (fill, select, drag)."""
from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import httpx

from .actor_types import ActorRunResult, ActorStep, StepOutcome, normalize_date_input_value
from .fast_ocr import get_fast_ocr
from .live_protocols import scrub_secrets
from .pointing import PointingResult
from .privacy_mask import redact_sensitive_text
from .settle import wait_for_settle
from .takeover import TakeoverEvent
from .timing import monotonic_ms

if TYPE_CHECKING:
    from .fast_actor import FastActor

_log = logging.getLogger(__name__)


def _scrub_actor_text(text: str) -> str:
    return redact_sensitive_text(scrub_secrets(str(text or "")))


@dataclass
class _RunContext:
    t_start: float
    outcomes: list[StepOutcome] = field(default_factory=list)
    effect_warnings: list[dict[str, Any]] = field(default_factory=list)
    clicks: int = 0
    ocr_hits: int = 0
    vlm_calls: int = 0
    kv_hits: int = 0
    idx: int = 0
    t_step: float = 0.0

    def make_result(
        self,
        actor: FastActor,
        *,
        ok: bool,
        status: str,
        review_prompt: dict[str, Any] | None = None,
        takeover: dict[str, Any] | None = None,
        steering_message: str = "",
        include_meta: bool = True,
        verified: bool = False,
        verification_status: str = "",
    ) -> ActorRunResult:
        kwargs: dict[str, Any] = {
            "ok": ok,
            "status": status,
            "steps": self.outcomes,
            "total_ms": round(monotonic_ms() - self.t_start, 2),
            "clicks_executed": self.clicks,
            "fast_ocr_hits": self.ocr_hits,
            "vlm_calls": self.vlm_calls,
            "kv_cache_hits": self.kv_hits,
        }
        if review_prompt is not None:
            kwargs["review_prompt"] = review_prompt
        if takeover is not None:
            kwargs["takeover"] = takeover
        if steering_message:
            kwargs["steering_message"] = steering_message
        if include_meta:
            kwargs["privacy_masked_rects"] = actor._privacy_masked_total
            kwargs["effect_warnings"] = self.effect_warnings
        if verified:
            kwargs["verified"] = verified
        if verification_status:
            kwargs["verification_status"] = verification_status
        return ActorRunResult(**kwargs)

    def make_takeover_result(self, actor: FastActor, ev: TakeoverEvent) -> ActorRunResult:
        tk = {
            "reason": ev.reason,
            "delta_px": ev.delta_px,
            "cursor_pos": list(ev.cursor_pos) if ev.cursor_pos else None,
            "expected_pos": list(ev.expected_pos) if ev.expected_pos else None,
        }
        return self.make_result(actor, ok=False, status="user_takeover", takeover=tk)


async def run_fill_many(
    actor: FastActor,
    ctx: _RunContext,
    step: ActorStep,
    eff_region: tuple[int, int, int, int] | None,
    want_verify: bool,
    http: httpx.AsyncClient,
) -> ActorRunResult | None:
    field_labels = [lbl for lbl, _ in step.fields]
    if actor.overlay is not None:
        await actor.overlay.status("working", f"Fill {len(field_labels)} fields")
    jpeg = await actor._capture_masked(region=eff_region)
    results, dh_ocr, dh_vlm, dh_kv = await actor._locate_batch(
        jpeg, field_labels, http, region=eff_region, zoom_refine=step.zoom_refine,
    )
    ctx.ocr_hits += dh_ocr
    ctx.vlm_calls += dh_vlm
    ctx.kv_hits += dh_kv

    for (lbl, val), res in zip(step.fields, results, strict=True):
        if actor._check_external_abort():
            return ctx.make_result(actor, ok=False, status="aborted", include_meta=False)
        if res is None or res.status != "found" or res.point is None:
            ctx.outcomes.append(StepOutcome(
                index=ctx.idx, kind=step.kind, status="not_found",
                elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                detail={"target": lbl, "reason": res.reason if res else "not_found"},
            ))
            return ctx.make_result(actor, ok=False, status="escalate_planner", include_meta=False)
        ok_click, blocked_v = await actor._execute_click(
            lbl, res, eff_region, color="green", offset=step.click_offset,
        )
        if not ok_click:
            rp = actor._review_prompt_for(blocked_v)
            ctx.outcomes.append(StepOutcome(
                index=ctx.idx, kind=step.kind, status="blocked_safety",
                elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                detail={
                    "target": _scrub_actor_text(lbl),
                    "reason": _scrub_actor_text(blocked_v.reason if blocked_v else "blocked"),
                    "review_prompt": rp,
                },
            ))
            return ctx.make_result(actor, ok=False, status="blocked_safety", review_prompt=rp)
        ctx.clicks += 1
        await asyncio.sleep(0.015)
        typed_val, is_date_field = normalize_date_input_value(lbl, val)
        if is_date_field:
            await actor._press_chord("left", hold_ms=4.0)
            await actor._press_chord("left", hold_ms=4.0)
            await actor._type_text(typed_val, instant_paste=False)
        else:
            if step.clear_first:
                await actor._press_chord(["ctrl", "a"], hold_ms=4.0)
                await actor._press_chord("backspace", hold_ms=4.0)
            await actor._type_text(typed_val, instant_paste=step.instant_paste)
            if step.commit_enter:
                await actor._press_chord("return", hold_ms=4.0)
        if step.click_delay_ms > 0:
            await asyncio.sleep(step.click_delay_ms / 1000.0)

    verify_info = await actor._verify_post_action_effect(should_verify=want_verify)
    if verify_info.get("post_action_warning"):
        ctx.effect_warnings.append({"step": ctx.idx, "kind": step.kind, "fields": field_labels, **verify_info})
    ctx.outcomes.append(StepOutcome(
        index=ctx.idx, kind=step.kind, status="ok",
        elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
        detail={"fields": field_labels, **verify_info},
    ))
    return None


async def run_fill_cells(
    actor: FastActor,
    ctx: _RunContext,
    step: ActorStep,
    eff_region: tuple[int, int, int, int] | None,
    want_verify: bool,
    http: httpx.AsyncClient,
) -> ActorRunResult | None:
    cell_labels = [lbl for lbl, _ in step.fields]
    if actor.overlay is not None:
        await actor.overlay.status("working", f"Fill {len(cell_labels)} cells")
    jpeg = await actor._capture_masked(region=eff_region, scale=1.0, quality=88)
    a1_re = re.compile(r"^[A-Za-z]{1,2}\d{1,3}$")
    a1_prefix_re = re.compile(r"^([A-Za-z]{1,2}\d{1,3})(?:\b|\s*[:(\-])")

    def _extract_a1(label_s: str) -> str | None:
        ls = label_s.strip()
        if a1_re.match(ls):
            return ls.upper()
        m_pre = a1_prefix_re.match(ls)
        if m_pre:
            return m_pre.group(1).upper()
        return None

    has_a1 = any(_extract_a1(lbl) is not None for lbl in cell_labels)
    name_box_pt: tuple[float, float] | None = None
    if has_a1 and actor._use_fast_ocr:
        ocr_inst = actor._fast_ocr if actor._fast_ocr is not None else get_fast_ocr()
        if ocr_inst.available:
            try:
                from PIL import Image as _PILImage

                im_nb = _PILImage.open(io.BytesIO(jpeg)).convert("L")
                nw_im, nh_im = max(1, im_nb.width), max(1, im_nb.height)
                nb_words = ocr_inst._scan_gray_bytes(im_nb.tobytes(), nw_im, nh_im)
                fx_hits = [w for w in nb_words if w.word.lower() in ("fx", "vx")]
                for w in nb_words:
                    wl = w.word.lower()
                    if (a1_re.match(wl) or wl in ("al", "ai")) and any(
                        abs(w.y1 - fx.y1) <= 18 and 30 <= (fx.x1 - w.x2) <= 220
                        for fx in fx_hits
                    ):
                        name_box_pt = (
                            (w.x1 + w.x2) * 500.0 / nw_im,
                            (w.y1 + w.y2) * 500.0 / nh_im,
                        )
                        break
                if name_box_pt is None and fx_hits:
                    # Anchor directly left of the formula bar `fx` icon even if Name Box text OCR drops/garbles the cell ref
                    fx0 = min(fx_hits, key=lambda w: w.y1)
                    est_x_px = max(4.0, fx0.x1 - 165.0 * (nw_im / 1280.0))
                    est_y_px = (fx0.y1 + fx0.y2) * 0.5
                    name_box_pt = (
                        est_x_px * 1000.0 / nw_im,
                        est_y_px * 1000.0 / nh_im,
                    )
                if name_box_pt is not None:
                    actor._cached_name_box_pt = name_box_pt
            except Exception as exc:
                _log.debug("name-box lookup failed: %s", exc)
                name_box_pt = None
    if has_a1 and name_box_pt is None and actor._cached_name_box_pt is not None:
        name_box_pt = actor._cached_name_box_pt

    non_a1 = [lbl for lbl in cell_labels if not (name_box_pt is not None and _extract_a1(lbl) is not None)]
    non_a1_map: dict[str, PointingResult | None] = {}
    if non_a1:
        sub_res, dh_ocr, dh_vlm, dh_kv = await actor._locate_batch(
            jpeg, non_a1, http, region=eff_region, zoom_refine=step.zoom_refine,
        )
        ctx.ocr_hits += dh_ocr
        ctx.vlm_calls += dh_vlm
        ctx.kv_hits += dh_kv
        non_a1_map = dict(zip(non_a1, sub_res, strict=True))

    for lbl, val in step.fields:
        if actor._check_external_abort():
            return ctx.make_result(actor, ok=False, status="aborted", include_meta=False)
        a1_ref = _extract_a1(lbl)
        if name_box_pt is not None and a1_ref is not None:
            # Jump straight to exact cell via Name Box -> zero pixel-offset error!
            nb_res = PointingResult(
                status="found",
                point=name_box_pt,
                bbox=(
                    max(0.0, name_box_pt[0] - 12.0),
                    max(0.0, name_box_pt[1] - 10.0),
                    min(1000.0, name_box_pt[0] + 12.0),
                    min(1000.0, name_box_pt[1] + 10.0),
                ),
                source="fast_ocr",
                match_count=1,
            )
            ok_nb, blocked_v = await actor._execute_click(
                f"name_box:{a1_ref}", nb_res, eff_region, color="cyan",
            )
            if not ok_nb:
                rp = actor._review_prompt_for(blocked_v)
                ctx.outcomes.append(StepOutcome(
                    index=ctx.idx, kind=step.kind, status="blocked_safety",
                    elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                    detail={
                        "target": _scrub_actor_text(lbl),
                        "reason": _scrub_actor_text(blocked_v.reason if blocked_v else "blocked"),
                        "review_prompt": rp,
                    },
                ))
                return ctx.make_result(actor, ok=False, status="blocked_safety", review_prompt=rp)
            ctx.clicks += 1
            ctx.ocr_hits += 1
            await asyncio.sleep(0.02)
            await actor._press_chord("ctrl+a", hold_ms=4.0)
            await actor._type_text(a1_ref, instant_paste=False)
            await actor._press_chord("return", hold_ms=5.0)
            await asyncio.sleep(0.04)
        else:
            res = non_a1_map.get(lbl)
            if res is None or res.status != "found" or res.point is None:
                ctx.outcomes.append(StepOutcome(
                    index=ctx.idx, kind=step.kind, status="not_found",
                    elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                    detail={"target": lbl, "reason": res.reason if res else "not_found"},
                ))
                return ctx.make_result(actor, ok=False, status="escalate_planner", include_meta=False)
            ok_click, blocked_v = await actor._execute_click(
                lbl, res, eff_region, color="green", offset=step.click_offset,
            )
            if not ok_click:
                rp = actor._review_prompt_for(blocked_v)
                ctx.outcomes.append(StepOutcome(
                    index=ctx.idx, kind=step.kind, status="blocked_safety",
                    elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                    detail={
                        "target": _scrub_actor_text(lbl),
                        "reason": _scrub_actor_text(blocked_v.reason if blocked_v else "blocked"),
                        "review_prompt": rp,
                    },
                ))
                return ctx.make_result(actor, ok=False, status="blocked_safety", review_prompt=rp)
            ctx.clicks += 1
            await asyncio.sleep(0.025)
        # Clear existing cell value safely without Ctrl+A sheet-wipe (prevents concatenation like "800100")
        await actor._press_chord("backspace", hold_ms=4.0)
        if str(val) != "":
            await actor._type_text(str(val), instant_paste=False)
        await actor._press_chord("return", hold_ms=5.0)
        await asyncio.sleep(max(0.025, step.click_delay_ms / 1000.0))

    verify_info = await actor._verify_post_action_effect(should_verify=want_verify)
    if verify_info.get("post_action_warning"):
        ctx.effect_warnings.append({"step": ctx.idx, "kind": step.kind, "fields": cell_labels, **verify_info})
    ctx.outcomes.append(StepOutcome(
        index=ctx.idx, kind=step.kind, status="ok",
        elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
        detail={"cells": cell_labels, **verify_info},
    ))
    return None


async def run_select_option(
    actor: FastActor,
    ctx: _RunContext,
    step: ActorStep,
    eff_region: tuple[int, int, int, int] | None,
    want_verify: bool,
    http: httpx.AsyncClient,
) -> ActorRunResult | None:
    # Native dropdown selection: open target -> click option via FastOCR, else keyboard prefix + Return
    option_text = str(step.text or "").strip()
    if not step.target or not option_text:
        ctx.outcomes.append(StepOutcome(
            index=ctx.idx, kind=step.kind, status="error",
            elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
            detail={"error": "missing_target_or_option"},
        ))
        return None
    if actor.overlay is not None:
        await actor.overlay.status("working", f"Select '{option_text}' in {step.target}")
    jpeg = await actor._capture_masked(region=eff_region)
    results, dh_ocr, dh_vlm, dh_kv = await actor._locate_batch(
        jpeg, [step.target], http, region=eff_region, zoom_refine=step.zoom_refine,
    )
    ctx.ocr_hits += dh_ocr
    ctx.vlm_calls += dh_vlm
    ctx.kv_hits += dh_kv
    dd_res = results[0]
    if dd_res is None or dd_res.status != "found" or dd_res.point is None:
        ctx.outcomes.append(StepOutcome(
            index=ctx.idx, kind=step.kind, status="not_found",
            elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
            detail={"target": step.target},
        ))
        return ctx.make_result(actor, ok=False, status="escalate_planner")
    ok_click, blocked_v = await actor._execute_click(
        step.target, dd_res, eff_region, color="cyan", offset=step.click_offset,
    )
    if not ok_click:
        rp = actor._review_prompt_for(blocked_v)
        return ctx.make_result(actor, ok=False, status="blocked_safety", review_prompt=rp)
    ctx.clicks += 1
    await asyncio.sleep(0.14)
    # Try locating the rendered option directly via FastOCR on the open dropdown popup
    jpeg_open = await actor._capture_masked(region=eff_region)
    opt_hit: PointingResult | None = None
    if actor._use_fast_ocr:
        ocr_inst = actor._fast_ocr if actor._fast_ocr is not None else get_fast_ocr()
        if ocr_inst.available:
            opt_hit = ocr_inst.locate_targets(jpeg_open, [option_text])[0]
            if opt_hit is not None:
                ctx.ocr_hits += 1
    method = "ocr_click"
    if opt_hit is not None and opt_hit.status == "found" and opt_hit.point is not None:
        ok_opt, blocked_opt_v = await actor._execute_click(
            option_text, opt_hit, eff_region, color="green",
        )
        if not ok_opt:
            rp = actor._review_prompt_for(blocked_opt_v)
            ctx.outcomes.append(StepOutcome(
                index=ctx.idx, kind=step.kind, status="blocked_safety",
                elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                detail={
                    "target": _scrub_actor_text(step.target),
                    "option": _scrub_actor_text(option_text),
                    "reason": _scrub_actor_text(blocked_opt_v.reason if blocked_opt_v else "blocked"),
                    "review_prompt": rp,
                },
            ))
            return ctx.make_result(actor, ok=False, status="blocked_safety", review_prompt=rp)
        ctx.clicks += 1
    else:
        # Keyboard type-ahead without spaces (spaces toggle/close native <select>!) + Return to commit
        method = "keyboard_typeahead"
        active_app = actor._active_app_id()
        opt_verdict = actor.safety.inspect(
            target_label=option_text,
            ax_label=step.target,
            action_type="select_option",
            active_app=active_app,
            context={"region": list(eff_region) if eff_region else None, "option": option_text},
        )
        opt_allowed, final_opt_v = await actor.safety.gate(
            opt_verdict, overlay=actor.overlay, abort_event=actor._abort_event,
        )
        if not opt_allowed:
            rp = actor._review_prompt_for(final_opt_v)
            ctx.outcomes.append(StepOutcome(
                index=ctx.idx, kind=step.kind, status="blocked_safety",
                elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                detail={
                    "target": _scrub_actor_text(step.target),
                    "option": _scrub_actor_text(option_text),
                    "reason": _scrub_actor_text(final_opt_v.reason),
                    "review_prompt": rp,
                },
            ))
            return ctx.make_result(actor, ok=False, status="blocked_safety", review_prompt=rp)
        prefix = re.split(r"[\s'\"/]+", option_text)[0][:6]
        if prefix:
            await actor._type_text(prefix, instant_paste=False, char_delay_ms=12.0)
            await asyncio.sleep(0.04)
        await actor._press_chord("return", hold_ms=6.0)
    await asyncio.sleep(0.04)
    verify_info = await actor._verify_post_action_effect(should_verify=want_verify)
    ctx.outcomes.append(StepOutcome(
        index=ctx.idx, kind=step.kind, status="ok",
        elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
        detail={"target": step.target, "option": option_text, "method": method, **verify_info},
    ))
    return None


async def run_drag(
    actor: FastActor,
    ctx: _RunContext,
    step: ActorStep,
    eff_region: tuple[int, int, int, int] | None,
    want_verify: bool,
    http: httpx.AsyncClient,
) -> ActorRunResult | None:
    if actor.overlay is not None:
        await actor.overlay.status("working", f"Drag: {step.target} -> {step.drag_to}")
    jpeg = await actor._capture_masked(region=eff_region)
    pair = [step.target, step.drag_to]
    results, dh_ocr, dh_vlm, dh_kv = await actor._locate_batch(
        jpeg, pair, http, region=eff_region, zoom_refine=step.zoom_refine,
    )
    ctx.ocr_hits += dh_ocr
    ctx.vlm_calls += dh_vlm
    ctx.kv_hits += dh_kv
    src_res, dst_res = results[0], results[1]
    if (
        src_res is None or src_res.status != "found" or src_res.point is None
        or dst_res is None or dst_res.status != "found" or dst_res.point is None
    ):
        missing = step.target if (src_res is None or src_res.status != "found") else step.drag_to
        ctx.outcomes.append(StepOutcome(
            index=ctx.idx, kind=step.kind, status="not_found",
            elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
            detail={"target": missing},
        ))
        return ctx.make_result(actor, ok=False, status="escalate_planner")
    verdict = actor.safety.inspect(target_label=f"{step.target} {step.drag_to}", action_type="drag")
    allowed, final_v = await actor.safety.gate(verdict, overlay=actor.overlay, abort_event=actor._abort_event)
    if not allowed:
        rp = actor._review_prompt_for(final_v)
        ctx.outcomes.append(StepOutcome(
            index=ctx.idx, kind=step.kind, status="blocked_safety",
            elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
            detail={"reason": _scrub_actor_text(final_v.reason), "review_prompt": rp},
        ))
        return ctx.make_result(actor, ok=False, status="blocked_safety", review_prompt=rp)
    sx1, sy1 = actor._norm_to_screen(src_res.point, eff_region)
    sx2, sy2 = actor._norm_to_screen(dst_res.point, eff_region)
    if actor.overlay is not None:
        sb1 = actor._bbox_to_screen(src_res.bbox, eff_region)
        sb2 = actor._bbox_to_screen(dst_res.bbox, eff_region)
        if sb1 is not None:
            await actor.overlay.box(*sb1, color="amber", label=step.target)
        if sb2 is not None:
            await actor.overlay.box(*sb2, color="green", label=step.drag_to)
        await actor.overlay.cursor(sx1, sy1)
    actor.takeover.note_agent_move(sx1, sy1)
    await actor.client.move_abs(sx1, sy1)
    await asyncio.sleep(0.01)
    n_steps = max(2, int(step.drag_steps))
    dt_s = max(0.002, (step.drag_duration_ms / 1000.0) / n_steps)
    drag_takeover: TakeoverEvent | None = None
    try:
        await actor.client.button("left", True)
        await asyncio.sleep(0.015)
        for s_i in range(1, n_steps + 1):
            if actor._check_external_abort():
                break
            tk_drag = actor.takeover.check()
            if tk_drag.detected:
                drag_takeover = tk_drag
                break
            t_frac = s_i / n_steps
            ix = int(round(sx1 + (sx2 - sx1) * t_frac))
            iy = int(round(sy1 + (sy2 - sy1) * t_frac))
            actor.takeover.note_agent_move(ix, iy)
            await actor.client.move_abs(ix, iy)
            if actor.overlay is not None:
                await actor.overlay.cursor(ix, iy)
            await asyncio.sleep(dt_s)
    finally:
        await actor.client.button("left", False)
    if drag_takeover is not None:
        if actor.overlay is not None:
            await actor.overlay.status("paused", "User took over during drag — released")
        return ctx.make_takeover_result(actor, drag_takeover)
    ctx.clicks += 1
    await asyncio.sleep(0.035)
    if step.wait_after:
        ov_ctx = actor.overlay.self_masked() if actor.overlay is not None else contextlib.nullcontext()
        async with ov_ctx:
            await wait_for_settle(
                actor.client,
                frame_id_fn=actor._next_frame_id,
                prev_hash=actor._last_hash,
                require_change=False,
                stable_frames=2,
                settle_timeout_ms=400.0,
            )
    verify_info = await actor._verify_post_action_effect(should_verify=want_verify)
    if verify_info.get("post_action_warning"):
        ctx.effect_warnings.append(
            {"step": ctx.idx, "kind": step.kind, "from": step.target, "to": step.drag_to, **verify_info}
        )
    ctx.outcomes.append(StepOutcome(
        index=ctx.idx, kind=step.kind, status="ok",
        elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
        detail={"from": [sx1, sy1], "to": [sx2, sy2], **verify_info},
    ))
    return None


async def run_drag_many(
    actor: FastActor,
    ctx: _RunContext,
    step: ActorStep,
    eff_region: tuple[int, int, int, int] | None,
    want_verify: bool,
    http: httpx.AsyncClient,
) -> ActorRunResult | None:
    pairs = [(a, b) for a, b in step.drags if a and b]
    if not pairs:
        ctx.outcomes.append(StepOutcome(
            index=ctx.idx, kind=step.kind, status="ok",
            elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
            detail={"drags": 0},
        ))
        return None
    if actor.overlay is not None:
        await actor.overlay.status("working", f"Batch drag ({len(pairs)} items)")
    flat_labels: list[str] = []
    for src_lbl, dst_lbl in pairs:
        flat_labels.append(src_lbl)
        flat_labels.append(dst_lbl)
    jpeg = await actor._capture_masked(region=eff_region)
    results, dh_ocr, dh_vlm, dh_kv = await actor._locate_batch(
        jpeg, flat_labels, http, region=eff_region, zoom_refine=step.zoom_refine,
    )
    ctx.ocr_hits += dh_ocr
    ctx.vlm_calls += dh_vlm
    ctx.kv_hits += dh_kv
    resolved_pairs: list[tuple[str, str, PointingResult, PointingResult]] = []
    for p_i, (src_lbl, dst_lbl) in enumerate(pairs):
        src_r = results[p_i * 2]
        dst_r = results[p_i * 2 + 1]
        if (
            src_r is None or src_r.status != "found" or src_r.point is None
            or dst_r is None or dst_r.status != "found" or dst_r.point is None
        ):
            missing = src_lbl if (src_r is None or src_r.status != "found") else dst_lbl
            ctx.outcomes.append(StepOutcome(
                index=ctx.idx, kind=step.kind, status="not_found",
                elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                detail={"target": missing},
            ))
            return ctx.make_result(actor, ok=False, status="escalate_planner")
        resolved_pairs.append((src_lbl, dst_lbl, src_r, dst_r))

    executed_drags = 0
    for src_lbl, dst_lbl, src_r, dst_r in resolved_pairs:
        if actor._check_external_abort():
            return ctx.make_result(actor, ok=False, status="aborted")
        verdict = actor.safety.inspect(target_label=f"{src_lbl} {dst_lbl}", action_type="drag")
        allowed, final_v = await actor.safety.gate(verdict, overlay=actor.overlay, abort_event=actor._abort_event)
        if not allowed:
            rp = actor._review_prompt_for(final_v)
            ctx.outcomes.append(StepOutcome(
                index=ctx.idx, kind=step.kind, status="blocked_safety",
                elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
                detail={"reason": _scrub_actor_text(final_v.reason), "review_prompt": rp},
            ))
            return ctx.make_result(actor, ok=False, status="blocked_safety", review_prompt=rp)
        assert src_r.point is not None and dst_r.point is not None
        sx1, sy1 = actor._norm_to_screen(src_r.point, eff_region)
        sx2, sy2 = actor._norm_to_screen(dst_r.point, eff_region)
        if actor.overlay is not None:
            await actor.overlay.cursor(sx1, sy1)
        actor.takeover.note_agent_move(sx1, sy1)
        await actor.client.move_abs(sx1, sy1)
        await asyncio.sleep(0.01)
        n_steps = max(2, int(step.drag_steps))
        dt_s = max(0.002, (step.drag_duration_ms / 1000.0) / n_steps)
        drag_tk: TakeoverEvent | None = None
        try:
            await actor.client.button("left", True)
            await asyncio.sleep(0.012)
            for s_i in range(1, n_steps + 1):
                if actor._check_external_abort():
                    break
                tk_d = actor.takeover.check()
                if tk_d.detected:
                    drag_tk = tk_d
                    break
                t_frac = s_i / n_steps
                ix = int(round(sx1 + (sx2 - sx1) * t_frac))
                iy = int(round(sy1 + (sy2 - sy1) * t_frac))
                actor.takeover.note_agent_move(ix, iy)
                await actor.client.move_abs(ix, iy)
                await asyncio.sleep(dt_s)
        finally:
            await actor.client.button("left", False)
        if drag_tk is not None:
            return ctx.make_takeover_result(actor, drag_tk)
        ctx.clicks += 1
        executed_drags += 1
        await asyncio.sleep(0.03)
    verify_info = await actor._verify_post_action_effect(should_verify=want_verify)
    ctx.outcomes.append(StepOutcome(
        index=ctx.idx, kind=step.kind, status="ok",
        elapsed_ms=round(monotonic_ms() - ctx.t_step, 2),
        detail={"drags": executed_drags, **verify_info},
    ))
    return None
