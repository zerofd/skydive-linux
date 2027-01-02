# Seatbox API contract

This reference describes the MCP, HTTP, WebSocket, and CLI interfaces. MCP batches retain v2 fields and include additional receipt fields. Router and job receipts use contract version 3.

## 1. Status Vocabulary & Receipt Contract

### Statuses
- `verified` — independent oracle / readback / predicate confirmed the intended state.
- `executed_unverified` — OS inputs were delivered without an independent post-condition predicate.
- `blocked` — preflight / policy / `observation_id` / `HUMAN_HOLD` / lock prevented side effects (`0` OS mutations).
- `interrupted` — `InputGuard` detected human pointer drift, focus steal, or keyboard takeover and released held inputs.
- `failed` — preflight validation, malformed arguments, or execution error.
- `timed_out` — bounded wait / settle / capture deadline exceeded.
- `absent` — target element, procedure, or `seat_id` does not exist.
- `ambiguous` — multiple matching targets found; halted with `0` clicks/writes.
- `protected` — password / secret / 2FA field refused without reading or mutating.
- `unsupported` — adapter or capability does not support the requested operation.
- `unavailable` — dependency, endpoint, compositor, or memory headroom unavailable.
- `unverified` — post-dispatch irreversible or readback check did not confirm convergence.
- `resumed` / `saved` / `ready` / `stopped` — lifecycle state transitions.

### Additive v3 Receipt Fields
Every `ActionRouter`, `ProcedureRunner`, `SeatboxAgent`, and `seatbox_batch` receipt includes:
- `ok` (`bool`)
- `status` (`string`)
- `verified` (`bool`)
- `route` (`string`: `ipc_cli | browser_cdp | atspi_direct | visual_tracked | visual_pointed | vlm_fallback | procedure | batch | none`)
- `observation_in` / `observation_out` (`string`)
- `predicate` (`string`)
- `planner_calls` (`int`)
- `image_bytes` (`int`)
- `elapsed_ms` (`float`)

### Backward-Compatible v2 Shims
- Omitting `seat_id` routes to `"host"`.
- Omitting `observation_id` remains accepted on `seatbox_batch` and `seatbox_set_value`.
- Legacy MCP alias `seatbox_ax_state` continues routing to `seatbox_ax`.
- `seatbox_batch` preserves `contract_version: "2"`, `failed_step`, `completed_prefix`, `skipped_suffix`, `rolled_back: false` alongside additive v3 receipt keys.

---

## 2. MCP Tool Catalog (`seatbox.mcp_server.TOOLS` — 22 Tools)

| Tool | Required Args | Properties & Defaults |
|---|---|---|
| `seatbox_snapshot` | — | `scale` (`0.6667`), `quality` (`82`), `crop` (`[x,y,w,h]`), `coord_space` (`"normalized"`\|`"screen"`), `include_ax` (`false`), `disable_diff` (`false`), `seat_id` |
| `seatbox_batch` | `actions` | `actions` (`array<object>`), `observation_id`, `coord_space` (`"normalized"`), `cursor_speed` (`"fast"`), `settle_ms` (`50` visual / `0` quiet), `snapshot_after` (`true`), `include_ax` (`false`), `seat_id` |
| `seatbox_windows` | — | *(none)* |
| `seatbox_focus` | — | `window_class`, `title`, `address`, `workspace` |
| `seatbox_ax` | — | `app`, `disable_diff` (`false`), `seat_id` |
| `seatbox_run_subtask` | `goal` | `goal`, `model` (`""` -> `SEATBOX_MODEL` or `gpt-4o-mini`), `api_base` (`""`), `api_key` (`""`), `include_ax` (`false`), `max_turns` (`15`) |
| `seatbox_set_value` | `value` | `value`, `target`, `element_id`, `app`, `observation_id`, `seat_id` |
| `seatbox_resume` | `observation_id` | `observation_id`, `seat_id` |
| `seatbox_baton_pause` | `reason` | `reason` (`login`\|`2fa`\|`captcha`\|`kyc`\|`approval`), `note` (`""`), `seat_id` |
| `seatbox_baton_resume` | `observation_id` | `observation_id`, `seat_id` |
| `seatbox_seat_create` | — | `width` (`1920`), `height` (`1080`), `scale` (`1.0`), `transform` (`"normal"`), `enable_atspi` (`true`), `seat_id` |
| `seatbox_seat_list` | — | *(none)* |
| `seatbox_seat_close` | `seat_id` | `seat_id` |
| `seatbox_dom` | — | `cdp_url`, `seat_id`, `max_elements` (`120`), `max_chars` (`4000`), `include_hidden` (`false`) |
| `seatbox_locate` | `description` | `description`, `window`, `crop` (`[x,y,w,h]`), `corroborate` (`false`), `provider` (`"auto"`\|`"local_ocr"`\|`"vlm"`), `observation_id`, `seat_id` |
| `seatbox_procedure_list` | — | `store_path` |
| `seatbox_procedure_save` | `procedure` | `procedure` (`object`), `store_path` |
| `seatbox_procedure_run` | `name`, `current_app_class`, `current_app_version` | `name`, `params` (`{}`), `current_app_class`, `current_app_version`, `cdp_url`, `app`, `seat_id`, `store_path` |
| `seatbox_timing` | — | *(none)* |
| `seatbox_run_chunk` | `steps` | `steps` (`array<object>`), `window`, `region` (`[x,y,w,h]`), `overlay` (`true`), `safety_mode` (`"block"`\|`"countdown_cancel"`), `approval_token`, `takeover_policy` (`"mouse_and_keyboard"`\|`"keyboard_only"`\|`"off"`), `verify_effects` (`true`), `use_fast_ocr` (`true`), `pointing_url`, `pointing_model`, `planner_model`, `planner_api_key`, `max_duration_s` (`240`), `transport` (`"http"`\|`"live-gemini"`\|`"live-openai"`), `profile` (`"desktop"`\|`"realtime"`), `live_url` (`""`), `seat_id` |
| `seatbox_annotate` | `action` | `action` (`card`\|`box`\|`status`\|`cursor`\|`clear`\|`clear_boxes`\|`clear_cards`\|`hide`\|`show`), `text` (`""`), `state` (`working`\|`review`\|`paused`\|`done`\|`error`), `color` (`cyan`\|`red`\|`green`\|`amber`), `rect`, `point`, `seat_id` |
| `seatbox_do` | `instruction` | `instruction`, `mode` (`"live"`\|`"dry_run"`\|`"guide"`), `window`, `region` (`[x,y,w,h]`), `overlay` (`true`), `safety_mode` (`"block"`\|`"countdown_cancel"`), `approval_token`, `takeover_policy` (`"mouse_and_keyboard"`\|`"keyboard_only"`\|`"off"`), `verify_effects` (`true`), `planner_cli` (`"auto"`\|`"claude"`\|`"codex"`\|`"opencode"`\|`"agy"`\|`"off"`), `planner_url`, `planner_model`, `planner_api_key`, `pointing_url`, `pointing_model`, `transport` (`"http"`\|`"live-gemini"`\|`"live-openai"`), `profile` (`"desktop"`\|`"realtime"`), `live_url` (`""`), `max_duration_s` (`240`), `max_rounds` (`4`), `seat_id` |

### MCP Error Codes
- JSON-RPC `-32700`: malformed JSON line.
- JSON-RPC `-32601`: unknown JSON-RPC method.
- `isError: true`: unknown MCP tool name (`Unknown tool: <name>`).
- Structured tool JSON `{"ok": false, "status": "failed", "error": "invalid_arguments:..."}`: missing required arg, wrong JSON type, invalid enum, or out-of-range array length.
- Structured tool JSON `{"ok": false, "status": "absent", "error": "seat_not_found:<seat_id>"}`: nonexistent `seat_id`.

---

## 3. HTTP / WebSocket API (`seatbox.server.create_app()`)

| Route | Methods | Purpose |
|---|---|---|
| `/health` | `GET` | Liveness, auth requirement status (`auth_required`), active output dimensions, and timing summary (requires bearer auth when `--auth-token` is set) |
| `/frame.jpg` | `GET` | Capture JPEG frame (optional `seat_id`); returns `X-Seat-Id`, `X-Observation-Id`, `X-Frame-Id`, `X-Generation` (and legacy `X-Frame-Gen`), `X-Frame-Hash` |
| `/ax` | `GET` | Active-window scoped AT-SPI2 accessibility tree snapshot/diff (optional `seat_id`) |
| `/batch` | `POST` | Preflight + fail-fast batch execution (`actions`, optional `observation_id`, `coord_space`, `cursor_speed`, `snapshot_after`, `seat_id`) |
| `/resume` | `POST` | Clear `InputGuard` human-takeover lockout against a fresh `observation_id` (optional `seat_id`) |
| `/baton/status` | `GET` | Inspect `BatonController` state (`ACTIVE_AGENT` \| `HUMAN_HOLD` \| `RESUMING`; optional `seat_id`) |
| `/baton/pause` | `POST` | Pause mutations for `login`/`2fa`/`captcha`/`kyc`/`approval`, release inputs, advance fence (optional `seat_id`) |
| `/baton/resume` | `POST` | Resume from `HUMAN_HOLD` with a fresh post-human `observation_id` (optional `seat_id`) |
| `/seats` | `GET`, `POST` | List or acquire bounded isolated Sway seats via `SwarmSeatHub` (`max_seats`, RAM guard, strict `SeatConfig` validation) |
| `/seats/{seat_id}` | `DELETE` | Release and tear down an isolated seat and its bound runtime |
| `/ws` | `WebSocket` | Low-latency streaming `action` / `snapshot` protocol (optional `seat_id`; strict JSON rejecting `NaN`/`Infinity`, enforcing auth & origin allowlist) |

---

## 4. CLI Subcommands (`seatbox --help`)

- `seatbox doctor [--json]` — Report capture, input, and optional capabilities. Exits `1` when full control is unavailable.
- `seatbox bench` — Steady-state Wayland capture, Hyprland IPC, and SSE parser benchmark.
- `seatbox cap <out>` — Single screenshot capture with cursor overlay.
- `seatbox ax [--app <name>]` — Active-window scoped AT-SPI2 dump.
- `seatbox run "<goal>"` — Streaming vision-action agent loop.
- `seatbox mcp` — Stdio JSON-RPC MCP server.
- `seatbox serve [--host 127.0.0.1] [--port 8799] [--ring] [--allow-remote --auth-token ...]` — HTTP/WS + `SwarmSeatHub` daemon.
- `seatbox win {cap,act,fit}` — Window-scoped capture, dry-run/guarded actions, and floating fit.
- `seatbox proc {list,run,compile}` — List, replay (`0` VLM calls), or compile parameterized procedures.
- `seatbox grounder {status,start,stop}` — Manage the local Vulkan `llama-server` GUI grounder (`:11480`).
- `seatbox chunk <steps_json>` — Run a `FastActor` micro-plan locally with optional `--window`, `--region`, and Glass HUD overlay.
- `seatbox abort` — Trigger an instant `$XDG_RUNTIME_DIR/seatbox-abort` override (bindable to a Hyprland hotkey).
- `seatbox do "<instruction>" [--profile desktop|realtime] [--mode live|dry_run|guide]` — Execute any command via `<1 ms` local grammar (0 LLM calls) or split-brain `ChunkPlanner`.
- `seatbox bar [--profile desktop|realtime] [--mode live|dry_run|guide]` — Launch the floating dark-glass Wayland command & mid-flight steering bar.
- `seatbox pip <wayland_display>... [--width 640] [--height 440] [--fps 30.0]` — Open interactive Multi-Seat PiP Cockpit streaming one or more isolated headless Sway seats.
- `seatbox desktop [--offline-demo] [--show-models] [--export-html PATH] [--profile desktop|realtime] [--mode live|dry_run|guide]` — Unified Seatbox desktop overlay, offline demo & model setup.
- `seatbox connect {claude-code,codex,opencode,cursor,antigravity,all} [--dry-run] [--config-path PATH]` — Register seatbox stdio MCP server in a coding agent host config.
- `seatbox control {abort,pause,resume,steer,status,toggle-bar,toggle-pip} [--text "..."]` — Send sub-1 ms command over private Seatbox control socket (for Hyprland binds).
- `seatbox install-hypr-binds [--apply] [--config PATH]` — Print (or with `--apply`, install) Hyprland instant-abort & toggle keybinds.
- `seatbox providers {list,models}` — Inspect detected CLIs, API presets, and saved profiles (`list`), or refresh chat models from an OpenAI-compatible base URL (`models <base_url> [--api-key-env ENV]`).
- `seatbox voice {status}` — Show local STT (`faster-whisper` / HTTP Whisper), capture, and TTS readiness.
- `seatbox sessions {list,search,resume}` — List recent sessions (`list [--limit 20]`), BM25 search past session turns (`search <query> [--limit 8]`), or show the latest session handoff preview (`resume`).
- `seatbox memory {list,search,export}` — List saved UI facts (`list [--app CLASS]`), BM25 search facts (`search <query> [--app CLASS] [--limit 12]`), or export Markdown snapshots (`export [--out-dir DIR]`).
- `seatbox models {list,install,verify,remove}` — Manage SHA-256-verified local Apache-2.0 GGUF grounder packs (`install|verify|remove <profile>`).
- `seatbox bench-compare [--providers codex,agy,opencode] [--live]` — Benchmark Core Kernel token savings, warm BYOS turns, and local grounder latency.
