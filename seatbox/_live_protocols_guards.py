"""Step validation, controller goal-mismatch guards, and motor feedback formatting."""
from __future__ import annotations

import re
from typing import Any

from .actor_types import ActorRunResult
from .keymap import parse_key_spec
from .planner_parsing import _parse_steps_list
from .reactive import KINDS as REACTIVE_KINDS

_GEMINI_AUDIO_LIVE_RE = re.compile(
    r"(?:native-audio|gemini-(?:[3-9]|[1-9]\d)(?:\.\d+)?(?:-[a-z0-9]+)*-live(?:$|-))",
    re.IGNORECASE,
)


def _gemini_requires_audio_modality(model: str) -> bool:
    """Return True for Gemini Live models that require AUDIO responseModality."""
    bare = model.strip().removeprefix("models/")
    return bool(_GEMINI_AUDIO_LIVE_RE.search(bare))


_REACTIVE_STEP_KINDS = frozenset(
    {
        "watch_and_track",
        "track_object",
        "hold_and_track",
        "watch_trigger",
        "watch_cue_bars",
        "rhythm_lanes",
        "bridge_gaps",
        "sort_topview",
        "match_color_row",
        "match_silhouettes",
        "solve_schedule_grid",
        "draw_paths",
        "servo_target",
        "audio_trigger",
        "speech_loop",
        "select_by_speech",
    }
)

_AUTONOMOUS_CONTROLLER_KINDS = frozenset(
    {
        "watch_and_track",
        "track_object",
        "hold_and_track",
        "watch_cue_bars",
        "rhythm_lanes",
        "bridge_gaps",
        "sort_topview",
        "audio_trigger",
        "speech_loop",
        "select_by_speech",
    }
)

_FINITE_SOLVER_KINDS = frozenset(
    {
        "solve_schedule_grid",
        "match_silhouettes",
        "match_color_row",
    }
)


_SUPPORTED_STEPS = REACTIVE_KINDS | {
    "click", "click_many", "fill_many", "fill_cells", "select_option", "type_text", "key",
    "hotkey", "drag", "drag_many", "watch_and_track", "track_object", "scroll", "wait_settle", "annotate",
}


def _validated_live_steps(raw_steps: list[Any], region: tuple[int, int, int, int] | None) -> list[Any]:
    """Reject malformed batches atomically before they can interrupt good work."""
    if any(not isinstance(item, dict) or not item.get("kind") for item in raw_steps):
        raise ValueError("Every step must specify a kind")
    steps = _parse_steps_list(raw_steps, region)
    for step in steps:
        if step.kind not in _SUPPORTED_STEPS:
            raise ValueError("Unknown step kind")
        if step.kind == "key" and step.keys and not step.key_code:
            step.kind = "hotkey"
        if step.kind == "key" and not 0 < step.key_code <= 767:
            raise ValueError("Missing or invalid evdev key code")
        if step.kind in ("hotkey", "hold_key"):
            if not isinstance(step.keys, (str, list)) or parse_key_spec(step.keys)[1] is None:
                raise ValueError("Provide a key name or chord in keys")
        if step.kind == "click" and not step.target.strip():
            raise ValueError("Provide a click target")
    return steps


_CONTROLLER_GOAL_TERMS: dict[str, tuple[str, tuple[str, ...]]] = {
    "watch_and_track": (
        "watch_and_track is ONLY for tasks where identical objects physically shuffle/hide a marker.",
        ("shuffl", "scrambl", "rearrang", "hides", "conceal", "reveal", "uncover", "shell game"),
    ),
    "watch_cue_bars": (
        "watch_cue_bars is ONLY for countdown cue-bar sound-effect stages ('Play now').",
        ("cue bar", "play now", "filmstrip", "sound effect", "sound-effect"),
    ),
    "audio_trigger": (
        "audio_trigger is ONLY for listening to a sample melody/tune and triggering on a matching repeat.",
        ("melody", "chorus", "tune", "pitch", "full match", "new sample", "one-note", "continuous music"),
    ),
    "select_by_speech": (
        "select_by_speech is ONLY for watching a slideshow and picking a thumbnail by spoken timing.",
        ("slideshow", "voice onset", "image just before", "previous picture", "thumbnail"),
    ),
    "speech_loop": (
        "speech_loop is ONLY for repeated keypress loops that stop on a spoken addressee + stop order.",
        ("stop order", "stop phrase", "told to stop", "don't stop", "don\u2019t stop", "spoken stop"),
    ),
    "hold_and_track": (
        "hold_and_track is ONLY for press-and-hold covering/masking a moving target field.",
        ("hold the mouse", "press and hold", "press-and-hold", "moving field", "moving white field", "mask", "redact", "release to remove"),
    ),
    "rhythm_lanes": (
        "rhythm_lanes is ONLY for hitting notes that fall onto labeled keys/lanes on the beat.",
        ("reaches the keys", "falling note", "falling notes", "piano", "black keys", "tempo", "bpm", "half beat", "rhythm"),
    ),
    "bridge_gaps": (
        "bridge_gaps is ONLY for drawing bridges/arches across gaps to guide a character.",
        ("bridge", "bank to bank", "draw across", "arch", "ink bar", "refill ink"),
    ),
    "sort_topview": (
        "sort_topview is ONLY for sorting moving items on a top-view conveyor with a crosshair/gripper.",
        ("conveyor", "top view", "top-view", "aim just ahead", "crosshair", "lower over the bin", "hold s to lower"),
    ),
}

_CONTROLLER_PICKER_HINT = (
    "Pick the controller that matches BOTH the rules and screen: "
    "audio_trigger (heard sample melody/tune matching), select_by_speech (slideshow + thumbnail grid by spoken time), "
    "speech_loop (press Enter repeatedly until your name + stop phrase), "
    "hold_and_track (press-and-hold covering/redacting moving fields), "
    "watch_cue_bars (Ready->Play now countdown cue bars), rhythm_lanes (falling piano notes), "
    "bridge_gaps (draw bridges across gaps), sort_topview (top-view conveyor sorting), "
    "watch_and_track (identical shuffling objects), "
    "or click Start alone for spreadsheets, reports, quizzes, or memory puzzles."
)


def _controller_goal_mismatch(
    step_kinds: list[str],
    goal_text: str,
    *,
    used_speech_loop: bool = False,
) -> str:
    """Reject blatantly mismatched autonomous visual controllers against the task's goal text."""
    goal_l = str(goal_text or "").strip().lower()
    if len(goal_l) < 120:
        return ""
    for kind, (desc, terms) in _CONTROLLER_GOAL_TERMS.items():
        if kind in step_kinds and kind not in goal_l and not any(t in goal_l for t in terms):
            return f"{desc} {_CONTROLLER_PICKER_HINT}"
    if (
        "hotkey" in step_kinds
        and "speech_loop" not in step_kinds
        and not used_speech_loop
        and any(t in goal_l for t in _CONTROLLER_GOAL_TERMS["speech_loop"][1])
    ):
        return (
            "This task requires a continuous spoken-command loop — do NOT send manual hotkey presses first. "
            "Call speech_loop (keys='enter', interval_ms=140, addressee='<your name>', stop_keys='space', "
            "repeat=10, track_timeout_ms=300000) immediately (bundle click Start if Start is still visible)."
        )
    return ""


def _motor_feedback(result: ActorRunResult | None, *, include_arena: bool = False) -> str:
    """Summarize only status, never captured text, typed values or exception details."""
    if result is None:
        return "Motor execution failed. Check the current state before replanning."
    if result.ok and result.status == "completed":
        return "Previous inputs sent. Confirm their effect on screen."
    last_kind = result.steps[-1].kind if result.steps else ""
    status = result.steps[-1].status if result.steps else result.status
    if status == "blocked_chrome":
        return "Blocked a session control. Do not exit. Wait for automatic transitions."
    if status == "blocked_safety":
        return "Blocked by safety policy. Stop this action."
    if status == "not_found":
        if include_arena and last_kind in ("watch_and_track", "watch_cue_bars", "audio_trigger"):
            return (
                "Controller found no matching cues or melody on screen. Pick the matching controller for this screen instead "
                "(select_by_speech for slideshow + thumbnail grid by spoken time, audio_trigger for heard melody/tune matching, "
                "speech_loop for spoken stop commands, hold_and_track for press-and-hold covering/redacting moving fields, "
                "watch_cue_bars for countdown cue bars, rhythm_lanes for falling piano notes, bridge_gaps for drawing bridges, "
                "sort_topview for top-view conveyor, or manual click/memory_set for labeled card/memory tasks)."
            )
        if last_kind in ("track_object", "watch_and_track", "watch_cue_bars", "audio_trigger"):
            return "Controller found no matching target or signal on screen. Inspect the current state and retry with explicit parameters or coordinates."
        if last_kind == "hold_and_track":
            return (
                "hold_and_track found no target field! Include voice_targets: [\"<field1>\", \"<field2>\", ...] "
                "(e.g. the exact labeled fields named in the prompt) along with release_on and track_timeout_ms=300000, "
                "or pass an explicit visible target."
            )
        if last_kind == "fill_cells":
            return (
                "fill_cells could not locate that cell label by text OCR. Do NOT repeat the same text label! "
                "Pass exact spreadsheet column-row cell references like [[\"F9\", \"123\"], [\"G9\", \"456\"]] "
                "(jumps directly via the Name Box with zero OCR error) or direct @xy:X,Y normalized coordinates (0..1000)."
            )
        return "Target not found by text OCR. Retry immediately using direct @xy:X,Y normalized coordinates (0..1000) for the visible button!"
    if status == "timeout":
        return "Controller timed out. Inspect the scene and replan."
    return "Action did not complete. Check the current state before replanning."
