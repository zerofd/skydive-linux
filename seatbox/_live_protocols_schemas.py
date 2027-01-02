"""Tool declarations, connect spec, and normalized inbound event schemas for live protocols."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

@dataclass(frozen=True)
class ConnectSpec:
    """WebSocket connection URL, headers, and scrubbed display URL."""

    url: str
    headers: dict[str, str]
    sanitized_url: str
    model: str


@dataclass(frozen=True)
class _SetupCompleteEvent:
    pass


@dataclass(frozen=True)
class _ToolCallEvent:
    call_id: str
    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class _ToolCallCancelEvent:
    call_ids: tuple[str, ...]


@dataclass(frozen=True)
class _GoAwayEvent:
    time_left: str = ""


@dataclass(frozen=True)
class _ServerTextEvent:
    text: str


@dataclass(frozen=True)
class _FatalErrorEvent:
    stop_reason: str
    message: str
    code: str = ""


@dataclass(frozen=True)
class _TransientErrorEvent:
    message: str
    code: str = ""


@dataclass(frozen=True)
class _ResponseStateEvent:
    in_flight: bool


_InboundEvent = (
    _SetupCompleteEvent
    | _ToolCallEvent
    | _ToolCallCancelEvent
    | _GoAwayEvent
    | _ServerTextEvent
    | _FatalErrorEvent
    | _TransientErrorEvent
    | _ResponseStateEvent
)


_GENERAL_REALTIME_TOOL_NAMES = frozenset({
    "track_object",
    "hold_and_track",
    "servo_target",
    "watch_trigger",
    "audio_trigger",
    "rhythm_lanes",
    "speech_loop",
    "select_by_speech",
})


def _general_realtime_tool_declarations() -> list[dict[str, Any]]:
    """Typed, domain-agnostic real-time controller tools shared across Live transports."""
    common_start = {
        "start_target": {
            "type": "string",
            "description": "Optional visible button label or @xy:X,Y to click right before starting (e.g. 'Start', 'Play').",
        },
        "timeout_ms": {
            "type": "number",
            "description": "Maximum runtime budget in milliseconds (default 300000 for continuous loops).",
        },
        "replace": {
            "type": "boolean",
            "description": "If true (default), interrupt any currently running motor job first.",
        },
    }
    return [
        {
            "name": "track_object",
            "description": (
                "Follow a moving target or identical object through motion at 60 FPS in the background. "
                "Leave target empty (or 'auto') to auto-latch onto the revealed/highlighted moving object; "
                "set follow_cursor=true to move the pointer along with it and click_after=true to click once motion settles."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Optional label or @xy:X,Y; omit or 'auto' for motion auto-latch."},
                    "follow_cursor": {"type": "boolean", "description": "Continuously move the pointer over the tracked object."},
                    "click_after": {"type": "boolean", "description": "Click the final tracked position after motion stops."},
                    "repeat": {"type": "integer", "description": "Number of reveal/motion/settle cycles to run."},
                    "watch_box": {"type": "array", "items": {"type": "number"}, "description": "Optional normalized [x1,y1,x2,y2] ROI."},
                    "settle_ms": {"type": "number", "description": "Quiet duration in ms that ends a motion burst."},
                    "idle_timeout_ms": {"type": "number", "description": "Max idle wait between cycles in ms."},
                    **common_start,
                },
            },
        },
        {
            "name": "hold_and_track",
            "description": (
                "Press and hold the pointer over a moving target region and follow it continuously at 60 FPS. "
                "Pass target for a single region, or voice_targets + optional release_on phrase to switch/release on live audio cues."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Visible label or @xy:X,Y for a single moving target."},
                    "voice_targets": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Candidate labeled targets switched by spoken audio instructions.",
                    },
                    "release_on": {"type": "string", "description": "Optional pipe-separated spoken release phrases."},
                    "reacquire_label": {"type": "string", "description": "Optional OCR label used to reacquire the target."},
                    **common_start,
                },
            },
        },
        {
            "name": "servo_target",
            "description": "Continuously steer the pointer toward a moving visual target using closed-loop visual tracking.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Target label or @xy:X,Y seed."},
                    "color": {"type": "array", "items": {"type": "integer"}, "description": "Optional RGB [r,g,b] color hint."},
                    "tolerance": {"type": "integer", "description": "Optional color tolerance."},
                    **common_start,
                },
            },
        },
        {
            "name": "watch_trigger",
            "description": (
                "Monitor a normalized [x1,y1,x2,y2] screen region at high frequency and fire a key press or click "
                "as soon as the region changes or matches trigger_color."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "watch_box": {"type": "array", "items": {"type": "number"}, "description": "Normalized [x1,y1,x2,y2] region."},
                    "keys": {"type": "string", "description": "Key or chord to press on trigger."},
                    "target": {"type": "string", "description": "Optional click target label or @xy:X,Y on trigger."},
                    "trigger_color": {"type": "array", "items": {"type": "integer"}, "description": "Optional RGB [r,g,b] match color."},
                    "threshold": {"type": "number", "description": "Change/match sensitivity threshold."},
                    "cooldown_ms": {"type": "number", "description": "Minimum ms between triggers."},
                    "repeat": {"type": "integer", "description": "Maximum number of triggers."},
                    **common_start,
                },
                "required": ["watch_box"],
            },
        },
        {
            "name": "audio_trigger",
            "description": (
                "Listen to live audio to capture a short reference melody or tonal motif, then press keys "
                "on each matching phrase repeat (supports transposition and silence reset)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "keys": {"type": "string", "description": "Key to press on each match (e.g. 'space')."},
                    "sample_notes": {"type": "integer", "description": "Number of sample notes to learn (-1 for auto-detect)."},
                    "transpose": {"type": "boolean", "description": "Match melodies transposed up or down in pitch."},
                    "reset_on_pause_ms": {"type": "integer", "description": "Pause duration in ms that starts a new sample motif."},
                    "repeat": {"type": "integer", "description": "Max triggers to fire."},
                    **common_start,
                },
            },
        },
        {
            "name": "rhythm_lanes",
            "description": (
                "Watch vertical lanes moving toward a horizontal key row and tap corresponding keys in real time "
                "when each item reaches the target line."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "keys": {"type": "string", "description": "Comma-separated primary lane keys (e.g. 'a,s,d,f,g,h,j,k,l,;')."},
                    "black_keys": {"type": "string", "description": "Optional secondary key mapping (e.g. '1:w,2:e,4:t,5:y,6:u')."},
                    "lead_ms": {"type": "number", "description": "Optional timing lead offset in ms."},
                    "repeat": {"type": "integer", "description": "Max notes/hits to execute."},
                    **common_start,
                },
            },
        },
        {
            "name": "speech_loop",
            "description": (
                "Press keys repeatedly at interval_ms while monitoring live audio, and immediately press stop_keys "
                "when hearing a stop command addressed to addressee."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "keys": {"type": "string", "description": "Key to press repeatedly (default 'enter')."},
                    "interval_ms": {"type": "number", "description": "Interval between repeated key presses in ms (default 140)."},
                    "addressee": {"type": "string", "description": "Name that must be addressed for a stop command to count."},
                    "stop_keys": {"type": "string", "description": "Key to press when stopped (default 'space')."},
                    "repeat": {"type": "integer", "description": "Number of loop rounds."},
                    **common_start,
                },
            },
        },
        {
            "name": "select_by_speech",
            "description": (
                "Monitor live audio for spoken references and select the matching visible item from a grid or sequence."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repeat": {"type": "integer", "description": "Number of spoken selection rounds."},
                    **common_start,
                },
            },
        },
    ]


def _translate_realtime_tool_call(name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Translate a top-level general real-time tool call into an equivalent `act` call."""
    if name not in _GENERAL_REALTIME_TOOL_NAMES:
        return name, args
    step: dict[str, Any] = {"kind": name}
    for k, v in args.items():
        if k in ("start_target", "replace"):
            continue
        if k == "timeout_ms":
            step["track_timeout_ms"] = v
        else:
            step[k] = v
    if name == "track_object" and "target" not in step:
        step["target"] = "auto"
    if name == "audio_trigger":
        step.setdefault("repeat", 60)
        step.setdefault("sample_notes", -1)
        step.setdefault("transpose", True)
        step.setdefault("reset_on_pause_ms", 1000)
    elif name == "rhythm_lanes":
        step.setdefault("repeat", 500)
    elif name == "speech_loop":
        step.setdefault("repeat", 10)
    elif name == "select_by_speech":
        step.setdefault("repeat", 30)
    if "track_timeout_ms" not in step:
        step["track_timeout_ms"] = 300000
    steps: list[dict[str, Any]] = []
    start_target = str(args.get("start_target") or "").strip()
    if start_target:
        steps.append({"kind": "click", "target": start_target})
    steps.append(step)
    return "act", {"steps": steps, "replace": bool(args.get("replace", True))}


def live_tool_declarations(
    profile: Literal["desktop", "realtime"] = "realtime",
    *,
    include_arena: bool = True,
) -> list[dict[str, Any]]:
    """Return Live tool JSON schemas shared by Gemini Live and OpenAI Realtime."""
    if profile == "desktop":
        act_desc = (
            "Execute a multi-step desktop action chunk locally via FastActor/LiveMotorController. "
            "Runs non-blocking in the background so video/audio keep streaming; replace=true interrupts "
            "any running action and releases held inputs in <50 ms. Prefer verified shortcuts, visible "
            "labels, and batched clicks/fills over single repeated calls."
        )
    elif include_arena:
        act_desc = (
            "Execute a multi-step desktop action chunk locally via FastActor/LiveMotorController. "
            "Runs non-blocking in the background so video/audio keep streaming; replace=true interrupts "
            "any running action and releases held inputs in <50 ms. Prefer matching 60-FPS local "
            "controllers (watch_and_track, match_silhouettes, solve_schedule_grid, match_color_row, "
            "bridge_gaps, sort_topview, select_by_speech, speech_loop, watch_cue_bars, rhythm_lanes, "
            "audio_trigger, hold_and_track) over repeated manual click/drag/hotkey calls."
        )
    else:
        act_desc = (
            "Execute a multi-step desktop action chunk locally via FastActor/LiveMotorController. "
            "Runs non-blocking in the background so video/audio keep streaming; replace=true interrupts "
            "any running action and releases held inputs in <50 ms. Use this for clicks, fills, drags, "
            "hotkeys, scrolls, and typing; for continuous 60-FPS tracking, timing, or audio-driven loops, "
            "call the dedicated real-time tools directly (track_object, hold_and_track, servo_target, "
            "watch_trigger, audio_trigger, rhythm_lanes, speech_loop, select_by_speech) so their full "
            "parameter schemas apply."
        )
    decls: list[dict[str, Any]] = [
        {
            "name": "act",
            "description": act_desc,
            "parameters": {
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "description": "Ordered list of action step objects (each with 'kind' and step parameters).",
                        "items": {
                            "type": "object",
                            "properties": {
                                "kind": {"type": "string"},
                                "target": {"type": "string"},
                                "targets": {"type": "array", "items": {"type": "string"}},
                                "fields": {
                                    "type": "array",
                                    "items": {"type": "array", "items": {"type": "string"}},
                                },
                                "drags": {
                                    "type": "array",
                                    "items": {"type": "array", "items": {"type": "string"}},
                                },
                                "drag_to": {"type": "string"},
                                "drag_steps": {"type": "integer"},
                                "drag_duration_ms": {"type": "number"},
                                "text": {"type": "string"},
                                "key": {"type": "string"},
                                "keys": {"type": "string"},
                                "key_code": {"type": "integer"},
                                "clear_first": {"type": "boolean"},
                                "commit_enter": {"type": "boolean"},
                                "button": {"type": "string"},
                                "click_count": {"type": "integer"},
                                "click_delay_ms": {"type": "number"},
                                "click_offset": {"type": "array", "items": {"type": "integer"}},
                                "wait_after": {"type": "boolean"},
                                "click_after": {"type": "boolean"},
                                "follow_cursor": {"type": "boolean"},
                                "zoom_refine": {"type": "boolean"},
                                "scroll_dx": {"type": "number"},
                                "scroll_dy": {"type": "number"},
                                "track_timeout_ms": {"type": "number"},
                                "idle_timeout_ms": {"type": "number"},
                                "settle_ms": {"type": "number"},
                                "hold_ms": {"type": "number"},
                                "interval_ms": {"type": "number"},
                                "cooldown_ms": {"type": "number"},
                                "repeat": {"type": "integer"},
                                "watch_box": {"type": "array", "items": {"type": "number"}},
                                "points": {
                                    "type": "array",
                                    "items": {"type": "array", "items": {"type": "number"}},
                                },
                                "path": {
                                    "type": "array",
                                    "items": {"type": "array", "items": {"type": "number"}},
                                },
                                "start_xy": {"type": "array", "items": {"type": "number"}},
                                "cues": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "watch_box": {"type": "array", "items": {"type": "number"}},
                                            "keys": {"type": "string"},
                                            "target": {"type": "string"},
                                            "color": {"type": "array", "items": {"type": "integer"}},
                                            "threshold": {"type": "number"},
                                        },
                                    },
                                },
                                "color": {"type": "array", "items": {"type": "integer"}},
                                "trigger_color": {"type": "array", "items": {"type": "integer"}},
                                "threshold": {"type": "number"},
                                "tolerance": {"type": "integer"},
                                "min_ratio": {"type": "number"},
                                "baseline_mode": {"type": "string"},
                                "release_on": {"type": "string"},
                                "reacquire_label": {"type": "string"},
                                "lead_ms": {"type": "number"},
                                "trigger_keys": {"type": "string"},
                                "addressee": {"type": "string"},
                                "stop_keys": {"type": "string"},
                                "black_keys": {"type": "string"},
                                "voice_targets": {"type": "array", "items": {"type": "string"}},
                                "paths": {
                                    "type": "array",
                                    "items": {
                                        "type": "array",
                                        "items": {"type": "array", "items": {"type": "number"}},
                                    },
                                },
                                "sample_notes": {"type": "integer"},
                                "transpose": {"type": "boolean"},
                                "reset_on_pause_ms": {"type": "integer"},
                                "on_beat": {"type": "boolean"},
                                "region": {"type": "array", "items": {"type": "integer"}},
                                "card_rect": {"type": "array", "items": {"type": "integer"}},
                            },
                            "required": ["kind"],
                        },
                    },
                    "replace": {
                        "type": "boolean",
                        "description": "If true (default), immediately interrupt and replace any active motor job.",
                    },
                },
                "required": ["steps"],
            },
        },
        {
            "name": "stop_current_action",
            "description": "Immediately interrupt any active background motor action and release all held buttons/keys.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "Short reason for stopping the action."},
                },
            },
        },
        {
            "name": "memory_set",
            "description": "Store or update a key-value fact in text working memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "value": {"type": "string"},
                },
                "required": ["key", "value"],
            },
        },
        {
            "name": "memory_delete",
            "description": "Delete a key from text working memory and remove any matching pinned visual crop.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                },
                "required": ["key"],
            },
        },
        {
            "name": "memory_pin_crop",
            "description": "Pin a normalized 0..1000 [x1, y1, x2, y2] crop from the latest frame into visual memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "box": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Normalized [x1, y1, x2, y2] bounding box in 0..1000 coordinates.",
                    },
                    "note": {"type": "string", "description": "Optional short label describing the crop."},
                },
                "required": ["key", "box"],
            },
        },
        {
            "name": "memory_recall",
            "description": "Compose a labeled contact sheet from pinned visual crops and inject it into the live stream.",
            "parameters": {
                "type": "object",
                "properties": {
                    "keys": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional subset of pinned crop keys to recall; omit to recall all.",
                    },
                },
            },
        },
        {
            "name": "done",
            "description": "Interrupt any running action and end the session once the goal is confirmed complete.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Brief summary of completed outcome."},
                },
            },
        },
    ]
    if profile == "realtime" and not include_arena:
        # Expose typed, domain-agnostic real-time tools before `done`.
        decls = decls[:-1] + _general_realtime_tool_declarations() + decls[-1:]
    return decls
