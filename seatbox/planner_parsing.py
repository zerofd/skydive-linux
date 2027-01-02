"""Planner message pruning, prompt constants, routing, and JSON step parsing."""
from __future__ import annotations

import io
import json
import logging
import math
import re
import shutil
from dataclasses import dataclass, field
from typing import Any, Literal

from .actor_types import ActorStep
from .warm_providers import WARM_PROVIDER_ORDER


def __getattr__(name: str) -> Any:
    # Lazily expose legacy Arena prompt constants so importing planner_parsing never loads Arena prompts.
    if name in ("LIVE_PROMPT", "REACTION_PROMPT"):
        from . import prompt_profiles_arena

        return getattr(prompt_profiles_arena, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

_log = logging.getLogger(__name__)

_SUPPORTED_CLI_BRAINS: tuple[str, ...] = WARM_PROVIDER_ORDER


def detect_cli_planner(preferred: str = "auto") -> tuple[str, str] | None:
    """Detect an installed authenticated local coding CLI for zero-API-key planning (DeskDive #307, OpenSky #1002)."""
    pref = str(preferred or "").strip().lower()
    if pref in ("off", "none", "false", "0"):
        return None
    order = (pref,) if pref in _SUPPORTED_CLI_BRAINS else _SUPPORTED_CLI_BRAINS
    for name in order:
        path = shutil.which(name)
        if path:
            return name, path
    return None


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(p.get("text") or "")
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        ).strip()
    return ""


_PRUNED_SCREENSHOT_STUB = "[earlier screenshot omitted to preserve KV prefix cache]"
_PRUNED_AUX_IMAGE_STUB = "[earlier auxiliary images omitted to preserve KV prefix cache]"


def _strip_turn_images(
    content: list[dict[str, Any]],
    *,
    keep_first_image: bool,
    flatten_text_only: bool = False,
) -> list[dict[str, Any]] | str:
    """Strip all or auxiliary image_url parts from a user turn, emitting at most one concise text stub."""
    kept_first = False
    stripped_images = 0
    had_prev_stub = False
    out_parts: list[dict[str, Any]] = []
    stub_insert_at: int | None = None

    for part in content:
        if isinstance(part, dict) and part.get("type") == "image_url":
            if keep_first_image and not kept_first:
                kept_first = True
                out_parts.append(part)
            else:
                stripped_images += 1
                if stub_insert_at is None:
                    stub_insert_at = len(out_parts)
        elif (
            isinstance(part, dict)
            and part.get("type") == "text"
            and part.get("text") in (_PRUNED_SCREENSHOT_STUB, _PRUNED_AUX_IMAGE_STUB)
        ):
            had_prev_stub = True
            if stub_insert_at is None:
                stub_insert_at = len(out_parts)
        else:
            out_parts.append(part)

    if stripped_images > 0 or had_prev_stub:
        stub_txt = _PRUNED_AUX_IMAGE_STUB if (keep_first_image and kept_first) else _PRUNED_SCREENSHOT_STUB
        pos = stub_insert_at if stub_insert_at is not None else 0
        out_parts.insert(pos, {"type": "text", "text": stub_txt})

    if flatten_text_only and not (keep_first_image and kept_first):
        return "\n".join(str(p.get("text") or "") for p in out_parts if isinstance(p, dict))
    return out_parts


def _compact_prefix_history(
    messages: list[dict[str, Any]],
    *,
    max_in_prefix_images: int = 2,
) -> None:
    """Compact conv_messages in-place after a turn completes so aged-out/auxiliary base64 JPEGs do not accumulate."""
    keep_primary = max(0, int(max_in_prefix_images) - 1)
    img_indices = [
        idx
        for idx, msg in enumerate(messages)
        if msg.get("role") == "user"
        and isinstance(msg.get("content"), list)
        and any(isinstance(p, dict) and p.get("type") == "image_url" for p in msg["content"])
    ]
    keep_set = set(img_indices[-keep_primary:]) if keep_primary > 0 else set()
    for idx in img_indices:
        content = messages[idx].get("content")
        if not isinstance(content, list):
            continue
        compacted = _strip_turn_images(
            content,
            keep_first_image=(idx in keep_set),
            flatten_text_only=False,
        )
        messages[idx] = {**messages[idx], "content": compacted}


def prune_prefix_messages(
    messages: list[dict[str, Any]],
    *,
    max_in_prefix_images: int = 2,
    max_prefix_turns: int = 12,
    flatten_text_only: bool = False,
) -> list[dict[str, Any]]:
    """Build outbound multi-turn messages preserving the text prefix while capping images and turns.

    - Keeps only the latest `max_in_prefix_images` screenshots (replacing older `image_url` blocks
      with a stable text stub to preserve 55-90% server KV-cache hit rates).
    - Caps total user/assistant pairs to `max_prefix_turns` by folding dropped middle turns into a
      compact memory note attached to the first turn so long sessions never hit upstream context/400 limits.
    """
    keep = max(1, int(max_in_prefix_images))
    max_turns = max(2, int(max_prefix_turns))

    # Separate optional leading system prompt from conversation turns
    sys_msgs: list[dict[str, Any]] = []
    conv = list(messages)
    if conv and conv[0].get("role") == "system":
        sys_msgs.append(conv.pop(0))

    # Enforce strict user/assistant alternation (drop dangling consecutive same-role duplicates)
    clean_conv: list[dict[str, Any]] = []
    for msg in conv:
        role = msg.get("role")
        if clean_conv and clean_conv[-1].get("role") == role:
            clean_conv[-1] = msg
        else:
            clean_conv.append(msg)

    # Fold middle turns if conversation exceeds max_prefix_turns pairs (+ current user turn)
    max_conv_msgs = max_turns * 2 + 1
    if len(clean_conv) > max_conv_msgs:
        head = clean_conv[:2]  # initial user goal + first assistant reply
        tail_len = max(3, (max_turns - 1) * 2 + 1)
        if tail_len % 2 == 0:
            tail_len += 1
        tail = clean_conv[-tail_len:]
        dropped = clean_conv[2 : len(clean_conv) - tail_len]
        # Ensure tail starts with user after head ends with assistant
        while tail and tail[0].get("role") != "user":
            dropped.append(tail.pop(0))
        notes: list[str] = []
        for dm in dropped:
            if dm.get("role") == "assistant":
                raw_txt = _extract_text_from_content(dm.get("content"))
                obj = _extract_json_object(raw_txt)
                rep = str(obj.get("reply") or "").strip() if isinstance(obj, dict) else raw_txt[:120].strip()
                if rep:
                    notes.append(rep[:140])
        if notes:
            summary_line = "[Earlier turn notes: " + " | ".join(notes[-8:]) + "]"
            first_u = dict(head[0])
            c0 = first_u.get("content")
            if isinstance(c0, list):
                first_u["content"] = list(c0) + [{"type": "text", "text": summary_line}]
            else:
                first_u["content"] = f"{c0}\n{summary_line}"
            head[0] = first_u
        clean_conv = head + tail

    combined = sys_msgs + clean_conv
    img_msg_indices: list[int] = []
    for idx, msg in enumerate(combined):
        content = msg.get("content")
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") == "image_url" for part in content
        ):
            img_msg_indices.append(idx)
    keep_set = set(img_msg_indices[-keep:])
    last_user_idx = max(
        (i for i, m in enumerate(combined) if m.get("role") == "user"),
        default=-1,
    )
    out: list[dict[str, Any]] = []
    for idx, msg in enumerate(combined):
        content = msg.get("content")
        if not isinstance(content, list):
            out.append(msg)
            continue
        if idx in keep_set and idx == last_user_idx:
            out.append(msg)
            continue
        if idx in keep_set:
            pruned_content = _strip_turn_images(
                content,
                keep_first_image=True,
                flatten_text_only=False,
            )
            out.append({**msg, "content": pruned_content})
            continue
        pruned_content = _strip_turn_images(
            content,
            keep_first_image=False,
            flatten_text_only=flatten_text_only,
        )
        out.append({**msg, "content": pruned_content})
    return out


def extract_usage_tokens(data: dict[str, Any]) -> tuple[int, int, int]:
    """Return (prompt_tokens, cached_prompt_tokens, completion_tokens) across LLM payload formats."""
    usage = data.get("usage")
    prompt_toks = 0
    cached_toks = 0
    completion_toks = 0
    if isinstance(usage, dict):
        prompt_toks = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        completion_toks = int(
            usage.get("completion_tokens") or usage.get("output_tokens") or 0
        )
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            cached_toks = int(details.get("cached_tokens") or 0)
        if cached_toks <= 0:
            cached_toks = int(
                usage.get("prompt_cache_hit_tokens")
                or usage.get("cache_read_input_tokens")
                or 0
            )
    timings = data.get("timings")
    if isinstance(timings, dict):
        cache_n = int(timings.get("cache_n") or 0)
        prompt_n = int(timings.get("prompt_n") or 0)
        predicted_n = int(timings.get("predicted_n") or 0)
        if cache_n > 0 and cached_toks <= 0:
            cached_toks = cache_n
        if prompt_toks <= 0 and (cache_n + prompt_n) > 0:
            prompt_toks = cache_n + prompt_n
        if completion_toks <= 0 and predicted_n > 0:
            completion_toks = predicted_n
    return max(0, prompt_toks), max(0, cached_toks), max(0, completion_toks)


def extract_prompt_cache_usage(data: dict[str, Any]) -> tuple[int, int]:
    """Return (prompt_tokens, cached_prompt_tokens) from OpenAI/DeepSeek/Anthropic/llama.cpp payloads."""
    prompt_toks, cached_toks, _ = extract_usage_tokens(data)
    return prompt_toks, cached_toks

def draw_coordinate_grid(jpeg: bytes, *, step: int = 100) -> bytes:
    """Draw a subtle 0..1000 normalized ruler grid on outbound planner JPEGs for accurate @xy:X,Y targeting."""
    if not jpeg:
        return jpeg
    try:
        from PIL import Image, ImageDraw  # type: ignore[import-not-found]
    except ImportError:
        return jpeg
    try:
        with Image.open(io.BytesIO(jpeg)) as im:
            rgb = im.convert("RGBA")
        w, h = rgb.size
        if w < 120 or h < 120:
            return jpeg
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        line_col = (0, 230, 255, 58)
        minor_col = (0, 230, 255, 24)
        badge_bg = (0, 0, 0, 150)
        text_col = (0, 245, 255, 230)
        if step >= 100:
            half = step // 2
            for v in range(half, 1000, step):
                x = int(round(v * (w - 1) / 1000.0))
                y = int(round(v * (h - 1) / 1000.0))
                draw.line([(x, 0), (x, h)], fill=minor_col, width=1)
                draw.line([(0, y), (w, y)], fill=minor_col, width=1)
        for v in range(step, 1000, step):
            x = int(round(v * (w - 1) / 1000.0))
            y = int(round(v * (h - 1) / 1000.0))
            draw.line([(x, 0), (x, h)], fill=line_col, width=1)
            draw.line([(0, y), (w, y)], fill=line_col, width=1)
            lbl = str(v)
            draw.rectangle([(max(0, x - 14), 1), (min(w - 1, x + 16), 14)], fill=badge_bg)
            draw.text((max(1, x - 11), 2), lbl, fill=text_col)
            draw.rectangle([(1, max(0, y - 7)), (28, min(h - 1, y + 7))], fill=badge_bg)
            draw.text((3, max(0, y - 6)), lbl, fill=text_col)
        merged = Image.alpha_composite(rgb, overlay).convert("RGB")
        buf = io.BytesIO()
        merged.save(buf, format="JPEG", quality=82)
        return buf.getvalue()
    except Exception as exc:
        _log.debug("ignored fallback error in planner_parsing:%d: %s", 289, exc)
        return jpeg


CHUNK_SYSTEM_PROMPT = """You are Seatbox's high-speed Linux desktop planner.
Given a user goal, the current screen image, and optional visible UI labels or live audio transcript, emit a compact JSON object with a multi-step action chunk that executes locally at 30+ actions/sec without waiting per click.

Return ONLY valid JSON:
{
  "done": false,
  "reply": "short 1-line summary or remembered facts (keep key facts here across turns!)",
  "memory_set": {"key": "fact to persist across turns"},
  "memory_delete": ["obsolete_key"],
  "memory_pin_crop": [{"key": "crop_id", "box": [100, 200, 300, 400], "note": "short visual label"}],
  "memory_recall": ["crop_id"],
  "steps": [
    {"kind": "click", "target": "Analytics"},
    {"kind": "wait_settle"},
    {"kind": "click_many", "targets": ["Views", "Likes", "Apply Filter"]},
    {"kind": "fill_many", "fields": [["Recipient", "alice@example.com"], ["Subject", "Hi"]]},
    {"kind": "fill_cells", "fields": [["@xy:320,280", "4500"], ["@xy:420,280", "120"]]},
    {"kind": "select_option", "target": "Highest level of education", "text": "Master's degree"},
    {"kind": "drag", "target": "Card A", "drag_to": "In Progress"},
    {"kind": "drag_many", "drags": [["@xy:200,750", "@xy:300,320"], ["@xy:400,750", "@xy:500,320"]]},
    {"kind": "track_object", "target": "@xy:500,560", "click_after": true, "track_timeout_ms": 9000, "settle_ms": 650},
    {"kind": "watch_and_track", "click_after": true, "repeat": 1},
    {"kind": "hotkey", "keys": "ctrl+l"},
    {"kind": "type_text", "text": "hello"},
    {"kind": "scroll", "scroll_dy": 120},
    {"kind": "annotate", "card_rect": [100, 100, 320, 90], "text": "Look here"}
  ]
}

Rules:
- Batch consecutive clicks into "click_many", consecutive text/date form inputs into "fill_many", spreadsheet/grid cell edits into "fill_cells" (types directly and presses Return without Ctrl+A sheet-wipe), and multiple drag-and-drop pairs into one "drag_many".
- For dropdown/select menus (e.g. "Choose one"), ALWAYS use {"kind": "select_option", "target": "<dropdown label>", "text": "<option text>"} (never put dropdowns inside "fill_many"). Confirm all visible fields are populated before clicking Save/Submit.
- ONLY target elements currently visible in the screenshot! If fields or buttons are below the viewport, interact with the visible ones first, then emit {"kind": "scroll", "scroll_dy": 450} with "done": false and finish the rest on the next round.
- Use short exact visible labels as printed on screen (e.g. "Total years of full-time work", NOT concatenated help-text paragraphs).
- Always emit {"kind": "wait_settle"} after clicking a tab/navigation link that changes the view.
- For unlabeled canvas objects, icons, or spreadsheet cells, pass "@xy:X,Y" (0..1000 normalized screen coordinates — read the cyan 100..900 ruler ticks when shown) as "target" or "drag_to".
- When an object is about to move/shuffle rapidly on screen and you must follow where it lands:
  - If a dynamic challenge reveals/highlights an object and then rapidly moves/shuffles identical objects across one or more rounds (e.g. shell/cup shuffle or moving-target tracking), emit {"kind": "watch_and_track", "click_after": true, "repeat": <rounds>} right after clicking Start (in the SAME chunk!) so System-1 auto-latches every reveal at 60 FPS and tracks all objects until settled without missing fast windows between LLM turns.
  - If you already see the specific target right before motion starts, you may also emit {"kind": "track_object", "target": "@xy:X,Y", "click_after": true}.
- Additional images may be attached after Image 1 (the current screen) as labeled in the turn text: a transient screen changes strip (labeled T-X.Xs, showing brief flash reveals/overlays while the previous turn ran) and/or a [Pinned Visual Memory] contact sheet (attached as Image 2, or Image 3 when a transient strip is also attached). Read every attached image carefully.
- If [NEW SPOKEN INSTRUCTION] appears in the audio transcript, prioritize acting on that new spoken instruction immediately!
- NEVER click page/app header chrome controls (like Sound on/Muted, Exit, Records, Agent Guide, Help) unless the user goal explicitly asks you to.
- Use optional "memory_set" (key-value JSON) to store important rules, constraints, route/schedule facts, source data, or explicit arithmetic steps (e.g. summing individual date spans/durations before entering totals) across turns; it stays pinned in [Pinned Working Memory] and is never pruned.
- Use optional "memory_pin_crop" (list of {"key", "box":[x1,y1,x2,y2], "note"} in 0..1000 coords) to pin visual crops from the current screen into [Pinned Visual Memory] so icons, symbols, or visual details remain visible on a labeled contact sheet across view changes; use "memory_recall": ["key1", ...] to focus the next turn's recall sheet on specific keys, and "memory_delete" to remove stale text or visual keys.
- Before clicking a final Save/Submit button on a multi-field form, inspect EVERY visible field, checkbox (checked=true/false), dropdown, and date input in the UI digest/screenshot to confirm none are accidentally blank, unchecked, or extra-checked, and double-check computed numbers (e.g. full-time vs part-time years) and optional fields that should stay blank.
- Never set "done": true in the same round as clicking Save/Submit; confirm the saved/completed state on the next screenshot before setting "done": true with "steps": [].
- Put important remembered facts from the current screen or audio in "reply" (and "memory_set") so they persist across turns. When switching tabs/views or scrolling away from source information, transcribe ALL key values you will need later verbatim into "memory_set"/"reply" so they stay in text memory after earlier screenshots are pruned.
- In GUIDE mode, emit only {"kind": "annotate", ...} or target clicks to highlight — the runtime will highlight targets without clicking.
"""





@dataclass(frozen=True)
class TierDecision:
    """Deterministic Task 4 routing decision respecting local-only £0 default and spend limits."""

    tier: Literal["local", "budget", "frontier"]
    allowed: bool
    reason: str
    estimated_cost_usd: float = 0.0
    remaining_budget_usd: float = 0.0


class TieredPlannerRouter:
    """Routes turns across `local`, `budget`, and `frontier` by uncertainty, progress, and spend cap.

    Defaults strictly to `local`-only (`max_spend_usd=0.0`, `allow_remote=False`) so zero paid
    escalation or paid retry can occur unless explicitly authorized by the user.
    """

    def __init__(
        self,
        *,
        max_spend_usd: float = 0.0,
        allow_remote: bool = False,
        budget_turn_cost_usd: float = 0.002,
        frontier_turn_cost_usd: float = 0.02,
    ) -> None:
        self.max_spend_usd = max(0.0, float(max_spend_usd))
        self.allow_remote = bool(allow_remote)
        self.budget_turn_cost_usd = max(0.0, float(budget_turn_cost_usd))
        self.frontier_turn_cost_usd = max(0.0, float(frontier_turn_cost_usd))
        self.spent_usd: float = 0.0

    @property
    def remaining_budget_usd(self) -> float:
        return round(max(0.0, self.max_spend_usd - self.spent_usd), 6)

    def record_spend(self, cost_usd: float) -> None:
        self.spent_usd = round(self.spent_usd + max(0.0, float(cost_usd)), 6)

    def select_tier(
        self,
        *,
        deterministic_ready: bool = False,
        structured_screen: bool = True,
        no_progress_rounds: int = 0,
        sparse_canvas: bool = False,
        requested_tier: Literal["auto", "local", "budget", "frontier"] = "auto",
    ) -> TierDecision:
        if deterministic_ready or requested_tier == "local":
            return TierDecision(
                tier="local",
                allowed=True,
                reason="deterministic_or_local_requested",
                estimated_cost_usd=0.0,
                remaining_budget_usd=self.remaining_budget_usd,
            )

        wants_frontier = (
            requested_tier == "frontier"
            or sparse_canvas
            or int(no_progress_rounds) >= 2
        )
        desired: Literal["local", "budget", "frontier"]
        if wants_frontier:
            desired = "frontier"
            est_cost = self.frontier_turn_cost_usd
            reason = (
                "explicit_frontier"
                if requested_tier == "frontier"
                else ("sparse_canvas" if sparse_canvas else "two_no_progress_rounds")
            )
        elif requested_tier == "budget" or structured_screen:
            desired = "budget"
            est_cost = self.budget_turn_cost_usd
            reason = "routine_structured_screen"
        else:
            desired = "local"
            est_cost = 0.0
            reason = "local_default"

        if desired == "local":
            return TierDecision(
                tier="local",
                allowed=True,
                reason=reason,
                estimated_cost_usd=0.0,
                remaining_budget_usd=self.remaining_budget_usd,
            )

        if not self.allow_remote or self.max_spend_usd <= 0.0:
            if requested_tier in ("budget", "frontier"):
                return TierDecision(
                    tier=desired,
                    allowed=False,
                    reason="remote_spend_disabled_local_only_default",
                    estimated_cost_usd=est_cost,
                    remaining_budget_usd=self.remaining_budget_usd,
                )
            return TierDecision(
                tier="local",
                allowed=True,
                reason="local_only_default_fallback",
                estimated_cost_usd=0.0,
                remaining_budget_usd=self.remaining_budget_usd,
            )

        if est_cost > self.remaining_budget_usd + 1e-9:
            return TierDecision(
                tier=desired,
                allowed=False,
                reason="spend_limit_exceeded",
                estimated_cost_usd=est_cost,
                remaining_budget_usd=self.remaining_budget_usd,
            )

        return TierDecision(
            tier=desired,
            allowed=True,
            reason=reason,
            estimated_cost_usd=est_cost,
            remaining_budget_usd=round(self.remaining_budget_usd - est_cost, 6),
        )


@dataclass
class DoResult:
    """Unified receipt from ChunkPlanner.execute() across live, dry_run, and guide modes."""

    ok: bool
    status: str  # "completed" | "dry_run" | "guided" | "blocked_safety" | "aborted" | "steered" | "user_takeover" | "unavailable" | "error"
    mode: str  # "live" | "dry_run" | "guide"
    route: str  # "instant_local" | "chunk_planner" | "cli_planner" | "none"
    reply: str = ""
    total_ms: float = 0.0
    planner_calls: int = 0
    clicks_executed: int = 0
    fast_ocr_hits: int = 0
    vlm_calls: int = 0
    kv_cache_hits: int = 0
    conversation_mode: str = "prefix_cache"
    rounds_executed: int = 0
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    completion_tokens: int = 0
    kv_cache_hit_rate: float = 0.0
    warm_cli_hit: bool = False
    compaction_rollover_ms: float = 0.0
    thinking_ms: float = 0.0
    first_action_ms: float = 0.0
    prompt_addenda: list[str] = field(default_factory=list)
    reflection_triggers: int = 0
    transient_strips_attached: int = 0
    working_memory: dict[str, Any] = field(default_factory=dict)
    planned_steps: list[dict[str, Any]] = field(default_factory=list)
    review_prompt: dict[str, Any] | None = None
    takeover: dict[str, Any] | None = None
    effect_warnings: list[dict[str, Any]] = field(default_factory=list)
    guide_boxes: list[list[float]] = field(default_factory=list)
    guide_arrows: list[list[float]] = field(default_factory=list)
    profile: str = "desktop"
    transport: str = "http"
    capabilities: list[str] = field(default_factory=list)
    error: str = ""


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    # Scan backwards for balanced JSON dicts (handles CLI banners, hooks, or stray braces in prose)
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    pos = len(text)
    while True:
        idx = text.rfind("{", 0, pos)
        if idx < 0:
            break
        try:
            parsed, _end = decoder.raw_decode(text, idx)
            if isinstance(parsed, dict):
                if "steps" in parsed or "done" in parsed:
                    return parsed
                candidates.append(parsed)
        except json.JSONDecodeError:
            pass
        pos = idx
    return candidates[0] if candidates else None


def _parse_steps_list(raw_steps: list[Any], default_region: tuple[int, int, int, int] | None) -> list[ActorStep]:
    def _opt_int(val: Any, default: int) -> int:
        return default if val is None else int(val)

    def _opt_float(val: Any, default: float) -> float:
        return default if val is None else float(val)

    def _opt_rgb(val: Any) -> tuple[int, int, int] | None:
        if val is None:
            return None
        if not isinstance(val, (list, tuple)) or len(val) != 3:
            raise ValueError(f"invalid RGB color: {val!r}")
        channels: list[int] = []
        for v in val:
            if isinstance(v, bool) or v is None:
                raise ValueError(f"invalid RGB channel: {val!r}")
            fv = float(v)
            if not math.isfinite(fv) or not (0.0 <= fv <= 255.0):
                raise ValueError(f"RGB channel out of range 0..255: {val!r}")
            channels.append(int(round(fv)))
        return (channels[0], channels[1], channels[2])

    out: list[ActorStep] = []
    for item in raw_steps:
        if not isinstance(item, dict):
            continue
        reg = item.get("region")
        step_reg = (
            tuple(int(v) for v in reg)
            if isinstance(reg, list) and len(reg) == 4 and all(v is not None for v in reg)
            else default_region
        )
        crect = item.get("card_rect")
        card_rect = (
            tuple(int(v) for v in crect)
            if isinstance(crect, list) and len(crect) == 4 and all(v is not None for v in crect)
            else None
        )
        raw_fields = item.get("fields") or []
        fields = [
            (str(p[0]), str(p[1]))
            for p in raw_fields
            if isinstance(p, (list, tuple)) and len(p) == 2
        ]
        raw_drags = item.get("drags") or []
        drags = [
            (str(p[0]), str(p[1]))
            for p in raw_drags
            if isinstance(p, (list, tuple)) and len(p) == 2
        ]
        wbox = item.get("watch_box")
        watch_box = (
            (float(wbox[0]), float(wbox[1]), float(wbox[2]), float(wbox[3]))
            if isinstance(wbox, (list, tuple)) and len(wbox) == 4 and all(v is not None for v in wbox)
            else None
        )
        sxy = item.get("start_xy")
        start_xy = (
            (float(sxy[0]), float(sxy[1]))
            if isinstance(sxy, (list, tuple)) and len(sxy) == 2 and sxy[0] is not None and sxy[1] is not None
            else None
        )
        raw_tk = item.get("trigger_keys")
        if raw_tk is None:
            trigger_keys: str | list[str] = ""
        elif isinstance(raw_tk, (list, tuple)):
            trigger_keys = [
                " " if str(k) == " " else str(k).strip()
                for k in raw_tk
                if k is not None and (str(k) == " " or str(k).strip())
            ]
        else:
            s_tk = str(raw_tk)
            trigger_keys = " " if s_tk == " " else s_tk
        raw_kind = str(item.get("kind") or item.get("action") or "click").strip()
        if raw_kind == "type":
            raw_kind = "type_text"
        elif raw_kind in ("press_key", "keypress", "key_press"):
            raw_kind = "hotkey"
        raw_keys = item.get("keys")
        if raw_keys is None:
            raw_keys = item.get("key")
        raw_target = str(item.get("target") or "")
        default_repeat = {
            "bridge_gaps": 200,
            "sort_topview": 60,
            "rhythm_lanes": 500,
            "watch_cue_bars": 60,
            "audio_trigger": 20,
            "select_by_speech": 10,
            "speech_loop": 10,
            "watch_and_track": 10,
        }.get(raw_kind, 1)
        if raw_kind == "track_object" and raw_target.strip().lower() in ("@auto", "auto", ""):
            default_repeat = 10
        default_sample_notes = -1 if raw_kind == "audio_trigger" else 0
        out.append(
            ActorStep(
                kind=raw_kind,
                target=raw_target,
                targets=[str(t) for t in (item.get("targets") or [])],
                fields=fields,
                drags=drags,
                drag_to=str(item.get("drag_to") or ""),
                drag_steps=_opt_int(item.get("drag_steps"), 12),
                drag_duration_ms=_opt_float(item.get("drag_duration_ms"), 110.0),
                scroll_dx=_opt_float(item.get("scroll_dx"), 0.0),
                scroll_dy=_opt_float(item.get("scroll_dy"), 0.0),
                text=str(item.get("text") or ""),
                keys=raw_keys if raw_keys is not None else "",
                key_code=_opt_int(item.get("key_code"), 0),
                clear_first=bool(item.get("clear_first", True)),
                commit_enter=bool(item.get("commit_enter", False)),
                instant_paste=item.get("instant_paste"),
                region=step_reg,  # type: ignore[arg-type]
                card_rect=card_rect,  # type: ignore[arg-type]
                click_delay_ms=_opt_float(item.get("click_delay_ms"), 18.0),
                wait_after=bool(item.get("wait_after", False)),
                button=str(item.get("button") or "left"),
                click_count=_opt_int(item.get("click_count"), 1),
                zoom_refine=bool(item.get("zoom_refine", False)),
                verify_effect=item.get("verify_effect"),
                click_after=bool(item.get("click_after", True)),
                follow_cursor=bool(item.get("follow_cursor", False)),
                track_timeout_ms=_opt_float(item.get("track_timeout_ms"), 9000.0),
                settle_ms=float(item["settle_ms"]) if item.get("settle_ms") is not None else None,
                watch_box=watch_box,
                repeat=_opt_int(item.get("repeat"), default_repeat),
                idle_timeout_ms=_opt_float(item.get("idle_timeout_ms"), 8000.0),
                click_offset=(int(item["click_offset"][0]), int(item["click_offset"][1]))
                if isinstance(item.get("click_offset"), (list, tuple))
                and len(item["click_offset"]) == 2
                and all(v is not None for v in item["click_offset"])
                else (0, 0),
                points=item.get("points") or item.get("path") or [],
                paths=item.get("paths") or [],
                cues=item.get("cues") or [],
                color=_opt_rgb(item.get("color")),
                threshold=_opt_float(item.get("threshold"), 0.08),
                hold_ms=_opt_float(item.get("hold_ms"), 300.0),
                interval_ms=_opt_float(item.get("interval_ms"), 180.0),
                addressee=str(item.get("addressee") or ""),
                release_on=str(item.get("release_on") or ""),
                voice_targets=[str(v).strip() for v in (item.get("voice_targets") or []) if str(v).strip()],
                black_keys=str(item.get("black_keys") or ""),
                stop_keys=str(item.get("stop_keys") or ""),
                sample_notes=_opt_int(item.get("sample_notes"), default_sample_notes),
                transpose=bool(item.get("transpose", False)),
                reset_on_pause_ms=_opt_int(item.get("reset_on_pause_ms"), 0),
                on_beat=bool(item.get("on_beat", False)),
                start_xy=start_xy,
                reacquire_label=str(item.get("reacquire_label") or ""),
                baseline_mode=str(item.get("baseline_mode") or "auto").strip().lower() or "auto",
                lead_ms=_opt_float(item.get("lead_ms"), 80.0),
                trigger_color=_opt_rgb(item.get("trigger_color")),
                trigger_keys=trigger_keys,
                tolerance=int(item["tolerance"]) if item.get("tolerance") is not None else None,
                cooldown_ms=_opt_float(item.get("cooldown_ms"), 250.0),
                min_ratio=float(item["min_ratio"]) if item.get("min_ratio") is not None else None,
            )
        )
    return out
