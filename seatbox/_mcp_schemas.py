"""Frozen MCP tool schemas, argument validation, and response redaction helpers."""
from __future__ import annotations

import math
import re
from typing import Any

from .live_protocols import scrub_secrets
from .privacy_mask import redact_sensitive_text


TOOLS: list[dict[str, Any]] = [
    {
        "name": "seatbox_snapshot",
        "description": "Capture the desktop in ~7ms via native Wayland screencopy + TurboJPEG, or a 1:1 native-sharpness crop region (`crop: [x,y,w,h]` in normalized 0..1000 coords) for reading small text, with in-band cursor crosshair, active window metadata, and optional AT-SPI2 AX diff (include_ax=true).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scale": {"type": "number", "default": 0.6667},
                "quality": {"type": "integer", "default": 82},
                "crop": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "Optional [x, y, w, h] region in 0..1000 normalized coords (or screen px if coord_space='screen') captured at 1:1 native pixel sharpness.",
                },
                "coord_space": {"type": "string", "enum": ["normalized", "screen"], "default": "normalized"},
                "include_ax": {"type": "boolean", "default": False},
                "disable_diff": {"default": False, "type": "boolean"},
                "seat_id": {"type": "string", "description": "Optional isolated seat_id (omit for default host runtime)."},
            },
        },
    },
    {
        "name": "seatbox_batch",
        "description": "Preflight an ordered input batch, stop on failure, and optionally return a new observation with a screenshot and accessibility diff. Returns contract_version '2' with additive v3 receipt fields (ok, status, verified, route, observation_in, observation_out, predicate, planner_calls, image_bytes, elapsed_ms, failed_step, completed_prefix, skipped_suffix, rolled_back=false). Note: launch is disabled by default (SecurityPolicy). Supported action types: move, click, double_click, right_click, middle_click, drag, scroll, scroll_until, text, paste, clipboard_read, press, hotkey, hold, release, sleep, focus_window, switch_workspace, launch, vfs, set_value, activate, ensure_checked, select_option, set_numeric, grab_focus, navigate, set_input_files, terminal_run, wait_until.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "actions": {"type": "array", "items": {"type": "object"}},
                "observation_id": {"type": "string", "description": "Optional observation_id from seatbox_snapshot; batch is rejected if stale or geometry/window changed."},
                "coord_space": {"type": "string", "enum": ["normalized", "screen"], "default": "normalized"},
                "cursor_speed": {"type": "string", "enum": ["fast", "balanced", "deliberate", "instant"], "default": "fast"},
                "settle_ms": {"type": "number", "description": "Max ms to poll for a screen change. Defaults to 50 for visual actions and 0 for waits, clipboard reads and VFS only."},
                "snapshot_after": {"type": "boolean", "default": True},
                "include_ax": {"type": "boolean", "default": False},
                "seat_id": {"type": "string", "description": "Optional isolated seat_id (omit for default host runtime)."},
            },
            "required": ["actions"],
        },
    },
    {
        "name": "seatbox_windows",
        "description": "List open windows, workspaces, the active window, the cursor position, and monitors through Hyprland IPC.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "seatbox_focus",
        "description": "Focus a window or workspace through Hyprland IPC using a window class, title substring, address, or workspace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "window_class": {"type": "string"},
                "title": {"type": "string"},
                "address": {"type": "string"},
                "workspace": {"type": "string"},
            },
        },
    },
    {
        "name": "seatbox_ax",
        "description": "Get compact AT-SPI2 accessibility tree with stable decimal element_id targets and structural diffing (+ ADDED / ~ CHANGED / - REMOVED).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "app": {"type": "string"},
                "disable_diff": {"type": "boolean", "default": False},
                "seat_id": {"type": "string", "description": "Optional isolated seat_id."},
            },
        },
    },
    {
        "name": "seatbox_run_subtask",
        "description": "Run a desktop subtask with the streaming agent and return its result and timing telemetry.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal": {"type": "string"},
                "model": {"type": "string", "default": ""},
                "api_base": {"type": "string", "default": ""},
                "api_key": {"type": "string", "default": "", "description": "Optional explicit API key override; omit to use endpoint-bound env credentials."},
                "include_ax": {"type": "boolean", "default": False},
                "max_turns": {"type": "integer", "default": 15},
            },
            "required": ["goal"],
        },
    },
    {
        "name": "seatbox_set_value",
        "description": "Replace an editable text field's exact value with local AT-SPI readback verification (never presses Enter, never reads password/protected fields, skips write if already exact).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "value": {"type": "string", "description": "Exact untrimmed target string."},
                "target": {"type": "string", "description": "Optional accessible label/name of the editable field."},
                "element_id": {"type": "integer", "description": "Optional AX element_id from seatbox_ax."},
                "app": {"type": "string", "description": "Optional AT-SPI application name filter."},
                "observation_id": {"type": "string", "description": "Optional observation_id to validate before mutating."},
                "seat_id": {"type": "string", "description": "Optional isolated seat_id."},
            },
            "required": ["value"],
        },
    },
    {
        "name": "seatbox_resume",
        "description": "Explicitly clear human-takeover lockout after a fresh seatbox_snapshot by supplying its observation_id (syncs expected cursor to current OS pointer).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "observation_id": {"type": "string", "description": "Fresh observation_id from seatbox_snapshot."},
                "seat_id": {"type": "string", "description": "Optional isolated seat_id."},
            },
            "required": ["observation_id"],
        },
    },
    {
        "name": "seatbox_baton_pause",
        "description": "Pause agent mutations and hand control to a human for manual login, 2FA, CAPTCHA, KYC, or approval. Releases held inputs and advances frame fence.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "reason": {"type": "string", "enum": ["login", "2fa", "captcha", "kyc", "approval"]},
                "note": {"type": "string", "default": ""},
                "seat_id": {"type": "string", "description": "Optional isolated seat_id."},
            },
            "required": ["reason"],
        },
    },
    {
        "name": "seatbox_baton_resume",
        "description": "Resume agent mutations after a human baton hold using a fresh post-human observation_id from seatbox_snapshot.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "observation_id": {"type": "string", "description": "Fresh observation_id captured after human completion."},
                "seat_id": {"type": "string", "description": "Optional isolated seat_id."},
            },
            "required": ["observation_id"],
        },
    },
    {
        "name": "seatbox_seat_create",
        "description": "Create an isolated headed Sway seat with private Wayland display, D-Bus/AT-SPI, clipboard, and ownership lock.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "width": {"type": "integer", "default": 1920},
                "height": {"type": "integer", "default": 1080},
                "scale": {"type": "number", "default": 1.0},
                "transform": {
                    "type": "string",
                    "enum": ["normal", "90", "180", "270", "flipped", "flipped-90", "flipped-180", "flipped-270"],
                    "default": "normal",
                },
                "enable_atspi": {"type": "boolean", "default": True},
                "seat_id": {"type": "string"},
            },
        },
    },
    {
        "name": "seatbox_seat_list",
        "description": "List the host runtime and all active isolated seats.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "seatbox_seat_close",
        "description": "Stop and tear down an isolated seat and release its processes, sockets, and ownership lock.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "seat_id": {"type": "string"},
            },
            "required": ["seat_id"],
        },
    },
    {
        "name": "seatbox_dom",
        "description": "Capture a compact, password-safe semantic DOM snapshot from a headed Chromium instance over loopback CDP (0 image bytes).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cdp_url": {"type": "string", "description": "Loopback CDP URL (e.g. http://127.0.0.1:9222); optional if seat_id has a running Chromium."},
                "seat_id": {"type": "string", "description": "Optional isolated seat_id to resolve its active Chromium CDP port."},
                "max_elements": {"type": "integer", "default": 120},
                "max_chars": {"type": "integer", "default": 4000},
                "include_hidden": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "seatbox_locate",
        "description": "Locate a visual UI target via presence-first crop pointing (local OCR or configured VLM grounder) with optional zoomed multi-view corroboration. Never clicks; returns found|absent|ambiguous|error|unavailable.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "description": {"type": "string", "description": "Visible label or visual description of the target control."},
                "window": {"type": "object", "description": "Optional window geometry {at:[x,y], size:[w,h]} or {x,y,w,h} for native CAP_REGION crop."},
                "crop": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "Optional explicit crop [x,y,w,h] in logical screen coords.",
                },
                "corroborate": {"type": "boolean", "default": False},
                "provider": {"type": "string", "enum": ["auto", "local_ocr", "vlm"], "default": "auto"},
                "observation_id": {"type": "string", "description": "Optional observation_id to validate before locating."},
                "seat_id": {"type": "string", "description": "Optional isolated seat_id."},
            },
            "required": ["description"],
        },
    },
    {
        "name": "seatbox_procedure_list",
        "description": "List saved parameterized procedures (0-VLM replayable workflows) in the ProcedureStore.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "store_path": {"type": "string", "description": "Optional override path to procedures.json."},
            },
        },
    },
    {
        "name": "seatbox_procedure_save",
        "description": "Validate and atomically save a parameterized Procedure (rejects coordinates, screenshots, and literal input values).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "procedure": {"type": "object", "description": "Procedure dict with name, app_class, app_version, steps, and optional prerequisites."},
                "store_path": {"type": "string", "description": "Optional override path to procedures.json."},
            },
            "required": ["procedure"],
        },
    },
    {
        "name": "seatbox_procedure_run",
        "description": "Replay a saved parameterized procedure at 0 VLM planner calls through ActionRouter (CDP + AT-SPI), with app-version & prerequisite drift fallback.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "params": {"type": "object", "default": {}},
                "current_app_class": {"type": "string"},
                "current_app_version": {"type": "string"},
                "cdp_url": {"type": "string"},
                "app": {"type": "string"},
                "seat_id": {"type": "string"},
                "store_path": {"type": "string"},
            },
            "required": ["name", "current_app_class", "current_app_version"],
        },
    },
    {
        "name": "seatbox_timing",
        "description": "Return multi-stage latency telemetry (capture, TurboJPEG encode, execution, actions/min).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "seatbox_run_chunk",
        "description": "Execute a multi-step local FastActor micro-plan (click, click_many, fill_many, type_text, hotkey, key, drag, draw_path, hold_and_track, watch_trigger, hold_key, scroll, wait_settle, annotate) using 18ms in-process FastOCR -> local Vulkan KV-cached VLM fallback, CAP_DIFF settle, self-masked Glass HUD overlay, and Review Pause safety guard.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {"type": "object"},
                    "minItems": 1,
                    "description": "Ordered list of ActorStep dicts (e.g. {kind:'click_many', targets:[...]}, {kind:'fill_many', fields:[[label, val], ...]}, {kind:'drag', target:'A', drag_to:'B'}, {kind:'wait_settle'}).",
                },
                "window": {
                    "type": "string",
                    "description": "Optional Hyprland window title/class substring to auto-scope region capture.",
                },
                "region": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "Optional default [x, y, w, h] screen pixel region for steps without a per-step region.",
                },
                "overlay": {"type": "boolean", "default": True},
                "safety_mode": {"type": "string", "enum": ["block", "countdown_cancel"], "default": "block"},
                "approval_token": {"type": "string", "description": "One-time approval token issued out-of-band via an in-process Seatbox UI (command_bar/pip_cockpit) or authorized host controller holding the approval store (never returned to MCP callers)."},
                "takeover_policy": {
                    "type": "string",
                    "enum": ["mouse_and_keyboard", "keyboard_only", "off"],
                    "default": "mouse_and_keyboard",
                },
                "verify_effects": {"type": "boolean", "default": True},
                "use_fast_ocr": {"type": "boolean", "default": True},
                "pointing_url": {"type": "string"},
                "pointing_model": {"type": "string"},
                "planner_model": {
                    "type": "string",
                    "description": "Optional live model override when transport is 'live-gemini' or 'live-openai'.",
                },
                "planner_api_key": {
                    "type": "string",
                    "description": "Optional explicit API key override for live transports; omit to use endpoint-bound env credentials.",
                },
                "max_duration_s": {
                    "type": "number",
                    "minimum": 1,
                    "maximum": 600,
                    "default": 240,
                    "description": "Maximum duration in seconds for a live WebSocket session (1..600).",
                },
                "transport": {
                    "type": "string",
                    "enum": ["http", "live-gemini", "live-openai"],
                    "default": "http",
                    "description": "Execution transport ('http' runs local FastActor chunk; 'live-gemini' / 'live-openai' routes through LiveOmniSession).",
                },
                "profile": {
                    "type": "string",
                    "enum": ["desktop", "realtime"],
                    "default": "desktop",
                    "description": "Execution profile ('desktop' for concise real-world desktop control; 'realtime' for 60-FPS real-time controllers).",
                },
                "live_url": {
                    "type": "string",
                    "default": "",
                    "description": "Optional WebSocket URL override when transport is 'live-gemini' or 'live-openai'.",
                },
                "seat_id": {"type": "string"},
            },
            "required": ["steps"],
        },
    },
    {
        "name": "seatbox_annotate",
        "description": "Render or clear live native Wayland Glass HUD overlay elements (status pill, neon bounding box, Glass sticky-note card, agent cursor) that automatically self-mask during screen capture.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["card", "box", "status", "cursor", "clear", "clear_boxes", "clear_cards", "hide", "show"],
                },
                "text": {"type": "string", "default": ""},
                "state": {"type": "string", "enum": ["working", "review", "paused", "done", "error"], "default": "working"},
                "color": {"type": "string", "enum": ["cyan", "red", "green", "amber"], "default": "cyan"},
                "rect": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "[x, y, w, h] for card or [x1, y1, x2, y2] for box.",
                },
                "point": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "[x, y] screen pixel coordinates for cursor.",
                },
                "seat_id": {"type": "string"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "seatbox_do",
        "description": "Execute a natural-language desktop instruction through Tier-0 <1ms instant grammar (scroll, tabs, hotkeys, click, drag, fill, focus, repeat — 0 LLM calls) or Tier-1 split-brain ChunkPlanner, supporting live, dry_run (Glass HUD preview, 0 clicks), and guide (Glass HUD explanation cards, 0 clicks) modes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "instruction": {"type": "string"},
                "mode": {"type": "string", "enum": ["live", "dry_run", "guide"], "default": "live"},
                "window": {"type": "string"},
                "region": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 4,
                    "maxItems": 4,
                },
                "overlay": {"type": "boolean", "default": True},
                "safety_mode": {"type": "string", "enum": ["block", "countdown_cancel"], "default": "block"},
                "approval_token": {"type": "string", "description": "One-time approval token issued out-of-band via an in-process Seatbox UI (command_bar/pip_cockpit) or authorized host controller holding the approval store (never returned to MCP callers)."},
                "takeover_policy": {
                    "type": "string",
                    "enum": ["mouse_and_keyboard", "keyboard_only", "off"],
                    "default": "mouse_and_keyboard",
                },
                "verify_effects": {"type": "boolean", "default": True},
                "planner_cli": {"type": "string", "enum": ["auto", "claude", "codex", "opencode", "agy", "off"]},
                "planner_url": {"type": "string"},
                "planner_model": {"type": "string"},
                "planner_api_key": {"type": "string"},
                "pointing_url": {"type": "string"},
                "pointing_model": {"type": "string"},
                "transport": {
                    "type": "string",
                    "enum": ["http", "live-gemini", "live-openai"],
                    "default": "http",
                    "description": "Planner transport ('http' uses ChunkPlanner; 'live-gemini' / 'live-openai' streams through LiveOmniSession).",
                },
                "profile": {
                    "type": "string",
                    "enum": ["desktop", "realtime"],
                    "default": "desktop",
                    "description": "Execution profile ('desktop' for concise real-world desktop control; 'realtime' for 60-FPS real-time controllers).",
                },
                "live_url": {
                    "type": "string",
                    "default": "",
                    "description": "Optional WebSocket URL override when transport is 'live-gemini' or 'live-openai'.",
                },
                "max_duration_s": {
                    "type": "number",
                    "minimum": 1,
                    "maximum": 600,
                    "default": 240,
                    "description": "Maximum duration in seconds for a live WebSocket session (1..600).",
                },
                "max_rounds": {"type": "integer", "default": 4},
                "seat_id": {"type": "string"},
            },
            "required": ["instruction"],
        },
    },
]


_TOOL_BY_NAME: dict[str, dict[str, Any]] = {t["name"]: t for t in TOOLS}


def _json_type_matches(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return type(value) is int
    if expected == "number":
        return type(value) in (int, float) and math.isfinite(float(value))
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return True


def validate_tool_args(name: str, args: Any) -> tuple[bool, str]:
    """Validate MCP tool arguments against the frozen TOOLS inputSchema (Contract v3)."""
    canonical = "seatbox_ax" if name == "seatbox_ax_state" else name
    tool = _TOOL_BY_NAME.get(canonical)
    if tool is None:
        return True, ""
    if not isinstance(args, dict):
        return False, "arguments must be a JSON object"
    schema = tool.get("inputSchema") or {}
    props = schema.get("properties") or {}
    for req in schema.get("required") or []:
        if req not in args or args[req] is None:
            return False, f"missing required argument '{req}'"
    for key, val in args.items():
        if val is None or key not in props:
            continue
        spec = props[key]
        expected_type = spec.get("type")
        if expected_type and not _json_type_matches(val, expected_type):
            return False, f"argument '{key}' must be of type {expected_type}"
        if "enum" in spec and val not in spec["enum"]:
            return False, f"argument '{key}' must be one of {spec['enum']}"
        if expected_type in ("number", "integer"):
            if "minimum" in spec and float(val) < float(spec["minimum"]):
                return False, f"argument '{key}' must be >= {spec['minimum']}"
            if "maximum" in spec and float(val) > float(spec["maximum"]):
                return False, f"argument '{key}' must be <= {spec['maximum']}"
        if expected_type == "array":
            if "minItems" in spec and len(val) < int(spec["minItems"]):
                return False, f"argument '{key}' requires at least {spec['minItems']} items"
            if "maxItems" in spec and len(val) > int(spec["maxItems"]):
                return False, f"argument '{key}' accepts at most {spec['maxItems']} items"
            item_type = (spec.get("items") or {}).get("type")
            if item_type and any(not _json_type_matches(it, item_type) for it in val):
                return False, f"argument '{key}' items must be of type {item_type}"
    return True, ""


def _scrub_mcp_error(text: Any) -> str:
    return redact_sensitive_text(scrub_secrets(str(text or "")))


def _scrub_mcp_obj(obj: Any) -> Any:
    """Recursively scrub secrets and PII from string keys and leaves inside MCP response payloads."""
    if isinstance(obj, str):
        return _scrub_mcp_error(obj)
    if isinstance(obj, dict):
        return {(_scrub_mcp_error(k) if isinstance(k, str) else k): _scrub_mcp_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub_mcp_obj(v) for v in obj]
    if isinstance(obj, tuple):
        return [_scrub_mcp_obj(v) for v in obj]
    return obj


_HEADLESS_RECOVERY_HINT_SUFFIX = (
    "(headless MCP callers must obtain approval via an in-process Seatbox UI "
    "such as command_bar/pip_cockpit or an authorized out-of-band host controller "
    "holding the approval store)."
)


_EMBEDDED_APPROVAL_TOKEN_RE = re.compile(r"skv_apv_[A-Za-z0-9_-]{8,}")


def _sanitize_mcp_review_prompt(rp: Any) -> Any:
    """Strip live approval tokens before returning Review Pause payloads to MCP LLM callers."""
    if not isinstance(rp, dict):
        return rp
    cleaned = _strip_approval_tokens(rp)
    cleaned["approval_required"] = True
    cleaned["resume_hint"] = (
        f"Blocked awaiting out-of-band human approval for "
        f"'{rp.get('action_type', 'action')}' on '{rp.get('target', '')}' "
        f"{_HEADLESS_RECOVERY_HINT_SUFFIX}"
    )
    return cleaned


def _strip_approval_tokens(obj: Any) -> Any:
    """Recursively strip `approval_token` keys and embedded token strings in MCP JSON responses."""
    if isinstance(obj, str):
        return _EMBEDDED_APPROVAL_TOKEN_RE.sub("[REDACTED_APPROVAL_TOKEN]", obj)
    if isinstance(obj, dict):
        had_token = "approval_token" in obj
        is_review = obj.get("status") == "review_required" or (
            had_token and bool(obj.get("action_type") or obj.get("target") or obj.get("approval_required"))
        )
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k == "approval_token":
                continue
            clean_k = _EMBEDDED_APPROVAL_TOKEN_RE.sub("[REDACTED_APPROVAL_TOKEN]", k) if isinstance(k, str) else k
            out[clean_k] = _strip_approval_tokens(v)
        if had_token:
            out["token_redacted"] = True
        if is_review:
            out["approval_required"] = True
            out["resume_hint"] = (
                f"Blocked awaiting out-of-band human approval for "
                f"'{out.get('action_type', 'action')}' on '{out.get('target', '')}' "
                f"{_HEADLESS_RECOVERY_HINT_SUFFIX}"
            )
        return out
    if isinstance(obj, list):
        return [_strip_approval_tokens(item) for item in obj]
    if isinstance(obj, tuple):
        return [_strip_approval_tokens(item) for item in obj]
    return obj
