"""Modular Core Desktop Kernel + Lazy Domain Addenda (`seatbox` v0.6).

Replaces monolithic 2,400+ token system prompts on everyday desktop turns with:
- A byte-stable ~360-token `CORE_DESKTOP_KERNEL` (maximizing server KV prefix cache hits)
  using `steps_first` JSON ordering (`{"steps":[...],"done":false,"reply":"..."}`) so
  streaming action parsers can dispatch step 1 before `reply` finishes decoding.
- Lazy domain addenda (`spreadsheet`, `canvas_draw`, `guide_mode`, `realtime_bench`)
  injected ONLY when window title, UI digest, goal keywords, or explicit `prompt_profile`
  match — preserving 100% backward compatibility with Realtime-Bench tests without bloating
  everyday Linux desktop automation.
"""
from __future__ import annotations

import re
from typing import Literal

PromptProfile = Literal["auto", "desktop", "realtime-bench"]

CORE_DESKTOP_KERNEL = """You are Seatbox, a fast Linux desktop planner.
Given the user goal, current screen image, and optional UI digest, emit ONLY valid JSON with `"steps"` FIRST so execution begins while decoding:
{"steps":[{"kind":"click","target":"Save"}],"done":false,"reply":"short 1-line summary"}

Step kinds:
- click(target), click_many(targets:[...])
- fill_many(fields:[[label,val],...]), select_option(target,text)
- drag(target,drag_to), hotkey(keys), type_text(text), scroll(scroll_dy)
- wait_settle (always emit after clicks that change views/tabs)
- Optional top-level keys: memory_set:{k:v}, memory_delete:[k], memory_pin_crop:[{key,box:[x1,y1,x2,y2],note}], memory_recall:[k]

Rules:
- Use exact short visible labels for text controls, or "@xy:X,Y" (0..1000 coords) for unlabeled icons/canvas items.
- Prefer a verified app shortcut or command palette (Ctrl+K, Ctrl+Shift+P, /) when focus and context support it.
- Only act on elements currently visible; scroll first if off-screen.
- Batch consecutive clicks into click_many and form fields into fill_many.
- Never click page/app header chrome (Sound, Exit, Records, Help) unless explicitly asked.
- Never set done:true in the same round as clicking Save/Submit; verify the resulting state first.
- Put key facts needed after view changes in memory_set and reply."""

SPREADSHEET_ADDENDUM = """[Spreadsheet Rules]
- Use fill_cells(fields:[["F9","1459"],["@xy:320,280","120"]]) — types directly and presses Return without Ctrl+A sheet-wipe.
- Read column letters, row numbers, and active Name Box. Match rows by exact Column A label name (NOT position).
- Row 1 is headers; data starts at Column B, Row 2. NEVER overwrite Column A row labels or Row 1 headers. Batch all cell edits in one fill_cells call."""

CANVAS_DRAW_ADDENDUM = """[Canvas & Drawing Rules]
- Use draw_path(points:[[x,y],...], drag_duration_ms:220) or draw_paths(paths:[[[x,y],...],...]) for arcs, shapes, and multi-stroke sketches in ONE turn.
- Use drag_many(drags:[[src,dst],...]) to move multiple canvas cards/items together."""

GUIDE_MODE_ADDENDUM = """[Guide Mode Rules]
- Emit ONLY {"kind":"annotate","card_rect":[x,y,w,h],"text":"..."} or target clicks to highlight — runtime highlights targets with Glass HUD without posting OS inputs."""

def __getattr__(name: str) -> object:
    # Lazily expose Arena addendum so importing prompt_registry never loads benchmark prompt text.
    if name == "REALTIME_BENCH_ADDENDUM":
        from . import prompt_profiles_arena

        return getattr(prompt_profiles_arena, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_SPREADSHEET_RE = re.compile(
    r"\b(?:spreadsheet|libreoffice\s*calc|google\s*sheets|excel|formula\s*bar|name\s*box|"
    r"fill_cells|worksheet|cell\s+[a-z]\d+|column\s+[a-z]|row\s+\d+)\b",
    re.IGNORECASE,
)
_CANVAS_RE = re.compile(
    r"\b(?:draw|sketch|paint|excalidraw|krita|blender|canvas|stroke|freehand|whiteboard|figma|inkscape)\b",
    re.IGNORECASE,
)


def select_domain_addenda(
    *,
    goal: str = "",
    window_title: str = "",
    digest: str = "",
    mode: str = "live",
    profile: PromptProfile = "auto",
    realtime: bool = False,
) -> list[tuple[str, str]]:
    """Return ordered list of `(name, text)` domain addenda needed for this turn."""
    combined = f"{goal}\n{window_title}\n{digest}"
    out: list[tuple[str, str]] = []

    if mode == "guide":
        out.append(("guide_mode", GUIDE_MODE_ADDENDUM))
    if _SPREADSHEET_RE.search(combined):
        out.append(("spreadsheet", SPREADSHEET_ADDENDUM))
    if _CANVAS_RE.search(combined):
        out.append(("canvas_draw", CANVAS_DRAW_ADDENDUM))

    if profile == "realtime-bench":
        from .prompt_profiles_arena import REALTIME_BENCH_ADDENDUM

        out.append(("realtime_bench", REALTIME_BENCH_ADDENDUM))

    return out


def build_desktop_system_prompt(
    *,
    goal: str = "",
    window_title: str = "",
    digest: str = "",
    mode: str = "live",
    profile: PromptProfile = "auto",
    realtime: bool = False,
) -> tuple[str, list[str]]:
    """Compose byte-stable `CORE_DESKTOP_KERNEL` + lazy domain addenda.

    Returns `(full_system_prompt, selected_addenda_names)`.
    """
    addenda = select_domain_addenda(
        goal=goal,
        window_title=window_title,
        digest=digest,
        mode=mode,
        profile=profile,
        realtime=realtime,
    )
    if not addenda:
        return CORE_DESKTOP_KERNEL, []
    names = [name for name, _ in addenda]
    body = CORE_DESKTOP_KERNEL + "\n\n" + "\n\n".join(txt for _, txt in addenda)
    return body, names


def estimate_tokens(text: str) -> int:
    """Fast rough token estimator (~4 chars/token) for telemetry & prompt-size gates."""
    return max(1, (len(text) + 3) // 4) if text else 0
