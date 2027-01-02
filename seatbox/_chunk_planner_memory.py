"""Working memory, visual memory, audio/context digest, and app-memory helpers for ChunkPlanner."""
from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
from typing import TYPE_CHECKING, Any

from .timing import monotonic_ms
from .visual_memory import normalize_key
from .visual_stream import compose_keyframe_strip

if TYPE_CHECKING:
    from .chunk_planner import ChunkPlanner

_log = logging.getLogger(__name__)
_APP_MEMORY_ERRORS: tuple[type[Exception], ...] = (
    sqlite3.Error,
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
)
_SPEECH_SOURCE_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
    AttributeError,
)


def apply_memory_updates(
    planner: ChunkPlanner,
    plan_obj: dict[str, Any],
    *,
    source_jpeg: bytes | None = None,
) -> None:
    """Apply optional memory_set / memory_delete / memory_pin_crop / memory_recall updates."""
    mem_del = plan_obj.get("memory_delete")
    if isinstance(mem_del, list):
        for k in mem_del:
            if isinstance(k, bool) or k is None or isinstance(k, (dict, list)):
                continue
            ks = normalize_key(k if isinstance(k, str) else str(k))
            if ks:
                planner.working_memory.pop(ks, None)
                planner.visual_memory.delete(ks)
    mem_unpin = plan_obj.get("memory_unpin")
    if isinstance(mem_unpin, list):
        for k in mem_unpin:
            ks = normalize_key(k)
            if ks:
                planner.visual_memory.delete(ks)
    mem_set = plan_obj.get("memory_set")
    if isinstance(mem_set, dict):
        for k, v in mem_set.items():
            ks = normalize_key(k if isinstance(k, str) else str(k))
            if not ks:
                continue
            if v is None:
                planner.working_memory.pop(ks, None)
            elif isinstance(v, (str, int, float, bool)):
                planner.working_memory[ks] = v if not isinstance(v, str) else v[:240]
            else:
                planner.working_memory[ks] = json.dumps(v, ensure_ascii=False)[:240]
        while len(planner.working_memory) > 24:
            oldest = next(iter(planner.working_memory))
            planner.working_memory.pop(oldest, None)

    crop_src = planner._last_ungridded_jpeg if source_jpeg is None else source_jpeg
    pin_crops = plan_obj.get("memory_pin_crop")
    if isinstance(pin_crops, list) and crop_src:
        for entry in pin_crops:
            if not isinstance(entry, dict):
                continue
            ks = normalize_key(entry.get("key"))
            if not ks:
                continue
            box = entry.get("box")
            if not isinstance(box, (list, tuple)):
                continue
            note = entry.get("note", "")
            note_s = note if isinstance(note, str) else ("" if note is None else str(note))
            planner.visual_memory.pin_crop(ks, crop_src, box, note=note_s)

    raw_recall = plan_obj.get("memory_recall")
    if isinstance(raw_recall, list) and planner.visual_memory.max_items > 0:
        recall_cap = max(12, planner.visual_memory.max_items)
        req_keys: list[str] = []
        seen_recall: set[str] = set()
        for k in raw_recall:
            nk = normalize_key(k)
            if nk and nk not in seen_recall:
                seen_recall.add(nk)
                req_keys.append(nk)
                if len(req_keys) >= recall_cap:
                    break
        planner._pending_visual_recall = req_keys or None
    else:
        planner._pending_visual_recall = None


def has_fresh_pending_visual_recall(planner: ChunkPlanner) -> bool:
    """True only when pending recall resolves to pinned items different from the previous turn's sheet."""
    if not planner._pending_visual_recall or not planner.visual_memory:
        return False
    resolved = tuple(it.key for it in planner.visual_memory.select_items(planner._pending_visual_recall))
    return bool(resolved) and resolved != planner._last_delivered_recall_keys


def format_working_memory(planner: ChunkPlanner) -> str:
    if not planner.working_memory:
        return ""
    return "[Pinned Working Memory]:\n" + json.dumps(planner.working_memory, ensure_ascii=False)


def prepare_visual_memory_payload(planner: ChunkPlanner) -> tuple[bytes, str]:
    """Return (recall_sheet_jpeg, description_lines) for active/requested pinned visual crops."""
    if not planner.visual_memory:
        planner._last_delivered_recall_keys = ()
        return b"", ""
    recall_keys = planner._pending_visual_recall
    selected = planner.visual_memory.select_items(recall_keys)
    sheet_jpeg = planner.visual_memory.compose_recall_sheet(keys=recall_keys)
    planner._last_delivered_recall_keys = tuple(it.key for it in selected) if sheet_jpeg else ()
    all_desc = planner.visual_memory.describe_items()
    if recall_keys:
        matched_keys = [it.key for it in selected]
        if matched_keys:
            header = f"Showing recalled crops: {', '.join(matched_keys)}"
        else:
            header = f"Requested recall keys not found ({', '.join(recall_keys)}); available crops:"
        return sheet_jpeg, f"{header}\n{all_desc}"
    return sheet_jpeg, all_desc


def recent_speech_onsets(planner: ChunkPlanner) -> list[tuple[float, float, str]]:
    """Return recent (perf_mono_ms, age_s, text) tuples from audio_source for audio-visual alignment."""
    src = planner.audio_source
    if src is None or not hasattr(src, "speech_since"):
        return []
    try:
        events = [e for e in src.speech_since(0) if not getattr(e, "partial", False)]
    except _SPEECH_SOURCE_ERRORS as exc:
        _log.debug("speech_since failed in recent_speech_onsets: %s", exc)
        return []
    if not events:
        return []
    now_mono = time.monotonic()
    now_perf_ms = monotonic_ms()
    out: list[tuple[float, float, str]] = []
    for ev in events[-8:]:
        age_s = max(0.0, now_mono - float(ev.onset))
        if age_s <= 20.0:
            out.append((now_perf_ms - age_s * 1000.0, age_s, str(ev.text)))
    return out


def pop_transient_strip(
    planner: ChunkPlanner,
    current_jpeg: bytes,
    *,
    speech_onsets: list[tuple[float, float, str]] | None = None,
) -> tuple[bytes, list[tuple[int, float, str]]]:
    vs = planner._visual_stream
    if vs is None:
        return b"", []
    pinned = [ts for ts, _age, _txt in (speech_onsets or [])]
    max_f = 6 if planner.realtime else 3
    transient = vs.pop_transient_keyframes(
        current_jpeg,
        max_frames=max_f,
        pinned_mono_ms=pinned or None,
    )
    vs.note_reference_frame(current_jpeg)
    if not transient:
        return b"", []
    now_ms = monotonic_ms()
    strip = compose_keyframe_strip(transient, now_mono_ms=now_ms, max_frames=max_f, tile_width=440)
    meta = [
        (idx + 1, max(0.0, (now_ms - kf.mono_ms) / 1000.0), kf.tag)
        for idx, kf in enumerate(transient)
    ]
    return strip, meta


async def collect_context_digest(
    planner: ChunkPlanner,
    region: tuple[int, int, int, int] | None,
) -> str:
    """Optionally collect compact structured CDP/AT-SPI context for the planner (capped to 1800 chars)."""
    fn = planner.context_digest_fn
    if fn is None:
        return ""
    try:
        res = fn(region)
        if asyncio.iscoroutine(res):
            res = await res
        txt = str(res or "").strip()
        return txt[:1800]
    except Exception as exc:
        _log.debug("context_digest_fn failed in collect_context_digest: %s", exc)
        return ""


async def collect_audio_context(planner: ChunkPlanner) -> str:
    """Optionally collect recent live desktop/seat audio transcript (capped to 1200 chars)."""
    fn = planner.audio_context_fn
    if fn is None:
        return ""
    try:
        res = fn()
        if asyncio.iscoroutine(res):
            res = await res
        txt = str(res or "").strip()
        return txt[:1200]
    except Exception as exc:
        _log.debug("audio_context_fn failed in collect_audio_context: %s", exc)
        return ""


def infer_app_class(digest: str) -> str:
    for line in (digest or "").splitlines():
        low = line.lower()
        if "window:" in low or "app:" in low or "class:" in low:
            _, _, rhs = line.partition(":")
            tok = rhs.strip().split()[0] if rhs.strip() else ""
            if tok:
                return tok.lower()[:48]
    return ""


def render_app_memory_block(planner: ChunkPlanner, goal: str, *, digest: str = "") -> str:
    """Render optional bounded AppMemoryStore hint block (<250 tokens)."""
    if planner.app_memory is None:
        return ""
    try:
        app_class = infer_app_class(digest)
        return str(
            planner.app_memory.render_memory_block(
                app_class=app_class,
                query=goal,
                max_tokens=200,
            )
            or ""
        )
    except _APP_MEMORY_ERRORS as exc:
        _log.debug("render_memory_block failed in render_app_memory_block: %s", exc)
        return ""
