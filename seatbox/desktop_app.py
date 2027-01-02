"""Unified Door 1 Desktop App core: honest model-tier setup, Try Offline verified demo, local Whisper PTT, and receipt UX.

Provides:
- `probe_model_connections()`: honest capability/tier/cost/destination disclosure (never silently
  auto-traps users on a tiny 2B/4B local VLM expecting frontier-model performance).
- `LocalWhisperPTT`: optional local push-to-talk client against `127.0.0.1:8093` (degrades cleanly
  to typing when Whisper is absent).
- `run_try_offline_demo()`: zero-account, zero-network, zero-model synthetic CSV -> local draft ->
  mid-task date correction -> independent reopen verification -> copy export exercise.
- `format_receipt_status()`: strict honest mapping (`verified` -> "Verified"; `completed_unverified`
  -> "Needs verification"; exit code 0 alone never claims verified completion).
- `render_desktop_cockpit_html()`: ui-craft compliant Midnight Teal & Sand unified overlay view.
"""
from __future__ import annotations

import csv
import html
import os
import shutil
import socket
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

DEFAULT_WHISPER_URL = "http://127.0.0.1:8093"


@dataclass(frozen=True)
class ModelConnectionOption:
    id: str
    title: str
    billing: str  # "free_offline" | "subscription" | "api_metered" | "local_hardware" | "external_agent"
    destination: str
    tier: str  # "offline" | "frontier" | "budget" | "small_local" | "external"
    ready: bool
    status_label: str
    capabilities: tuple[str, ...]
    limitations: str
    action_label: str
    grounder_reachable: bool = False
    ollama_reachable: bool = False


def _tcp_reachable(url: str, timeout_s: float = 0.2) -> bool:
    try:
        parsed = urlparse(url if "://" in url else f"http://{url}")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def probe_model_connections(
    *,
    env: dict[str, str] | None = None,
    grounder_url: str | None = None,
    ollama_url: str = "http://127.0.0.1:11434",
) -> list[ModelConnectionOption]:
    """Return honest connection options with explicit tier, cost, destination, and local-VLM caveats."""
    e = os.environ if env is None else env
    g_url = (grounder_url or e.get("SEATBOX_GROUNDER_URL") or "http://127.0.0.1:11480").strip()
    local_vlm_up = _tcp_reachable(g_url)
    ollama_up = _tcp_reachable(ollama_url)
    if local_vlm_up and ollama_up:
        local_status_label = "Local vision grounder and Ollama reachable"
    elif local_vlm_up:
        local_status_label = "Local vision grounder reachable (Ollama offline)"
    elif ollama_up:
        local_status_label = "Ollama reachable, local vision grounder offline"
    else:
        local_status_label = "No local model server running"

    codex_bin = shutil.which("codex")
    claude_bin = shutil.which("claude")
    opencode_bin = shutil.which("opencode")
    cli_found = [n for n, b in (("codex", codex_bin), ("claude", claude_bin), ("opencode", opencode_bin)) if b]

    has_api = bool(
        e.get("SEATBOX_API_KEY")
        or e.get("OPENAI_API_KEY")
        or e.get("GEMINI_API_KEY")
        or e.get("ANTHROPIC_API_KEY")
    )

    options: list[ModelConnectionOption] = [
        ModelConnectionOption(
            id="try_offline",
            title="Try offline example",
            billing="free_offline",
            destination="Local private desktop only (zero network)",
            tier="offline",
            ready=True,
            status_label="Ready now",
            capabilities=("private_desktop", "live_correction", "verified_readback"),
            limitations="Scripted offline exercise — graded separately from model-driven tasks.",
            action_label="Run offline example",
        ),
        ModelConnectionOption(
            id="byos_subscription",
            title="Sign in with existing subscription (Codex / Claude / OpenCode)",
            billing="subscription",
            destination="Provider managed by your local CLI sign-in",
            tier="frontier",
            ready=bool(cli_found),
            status_label=f"Detected: {', '.join(cli_found)}" if cli_found else "Not installed",
            capabilities=("planning", "vision", "steering", "multi_step"),
            limitations="Experimental route until live sign-in & tool-confinement probe passes; uses your subscription quota.",
            action_label="Connect subscription" if cli_found else "Install Codex or Claude CLI",
        ),
        ModelConnectionOption(
            id="api_key",
            title="Use an API key (OpenAI / Gemini / Anthropic)",
            billing="api_metered",
            destination="Selected remote API endpoint (spend-capped)",
            tier="frontier",
            ready=has_api,
            status_label="API key configured" if has_api else "Needs API key",
            capabilities=("planning", "vision", "live_realtime", "steering"),
            limitations="Metered API billing; Seatbox enforces your spend cap and asks consent before the first remote test.",
            action_label="Configure API key",
        ),
        ModelConnectionOption(
            id="local_model",
            title="Run locally (Qwen-VL / Ollama)",
            billing="local_hardware",
            destination="127.0.0.1 (stays on this machine, £0)",
            tier="small_local",
            ready=bool(local_vlm_up),
            status_label=local_status_label,
            capabilities=("grounding", "local_ocr", "simple_forms"),
            limitations=(
                "Honest notice: small local 2B–4B VLMs are fast for element grounding, "
                "but are NOT equivalent to frontier planners for complex multi-app reasoning. "
                "Pair with structured DOM/AT-SPI or a frontier planner for unfamiliar workflows."
            ),
            action_label="Use local model",
            grounder_reachable=local_vlm_up,
            ollama_reachable=ollama_up,
        ),
        ModelConnectionOption(
            id="existing_agent_mcp",
            title="Use an existing agent via MCP",
            billing="external_agent",
            destination="Your external MCP client",
            tier="external",
            ready=True,
            status_label="MCP server available",
            capabilities=("private_seat", "dom_cdp", "atspi", "baton_pass"),
            limitations="External client owns planning; Seatbox enforces isolated seats and action receipts.",
            action_label="Preview MCP config",
        ),
    ]
    return options


def format_receipt_status(receipt: dict[str, Any]) -> dict[str, str]:
    """Return honest human-facing badge and explanation; exit code 0 alone NEVER claims Verified."""
    status = str(receipt.get("status") or "").strip().lower()
    verified = bool(receipt.get("verified", False))
    if status == "verified" and verified:
        return {
            "badge": "Verified",
            "tone": "ok",
            "detail": "Independent post-action check confirmed persisted state.",
        }
    if status in ("blocked_safety", "review_required"):
        return {
            "badge": "Awaiting approval",
            "tone": "warn",
            "detail": "Paused before consequential action; confirm or deny to continue.",
        }
    if status in ("aborted", "interrupted", "user_takeover", "blocked"):
        return {
            "badge": "Paused",
            "tone": "warn",
            "detail": "Stopped cleanly and released all held inputs.",
        }
    if status in ("failed", "error"):
        return {
            "badge": "Failed",
            "tone": "danger",
            "detail": str(receipt.get("error") or "Action did not complete."),
        }
    # completed_unverified, executed_unverified, ok, completed without verified=True
    return {
        "badge": "Needs verification",
        "tone": "warn",
        "detail": "Actions ran, but an independent readback check has not verified the final result.",
    }


class LocalWhisperPTT:
    """Optional local push-to-talk speech-to-text client against `127.0.0.1:8093`."""

    def __init__(self, base_url: str | None = None, *, timeout_s: float = 5.0) -> None:
        self.base_url = (base_url or os.environ.get("SEATBOX_WHISPER_URL") or DEFAULT_WHISPER_URL).strip().rstrip("/")
        self.timeout_s = max(0.5, float(timeout_s))

    def is_available(self, *, timeout_s: float = 0.2) -> bool:
        return _tcp_reachable(self.base_url, timeout_s=timeout_s)

    async def transcribe_wav(
        self,
        wav_bytes: bytes,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """Post recorded WAV bytes to the local Whisper HTTP endpoint (127.0.0.1:8093)."""
        if not wav_bytes:
            return {"ok": False, "text": "", "error": "empty_audio"}
        own = client is None
        http = client or httpx.AsyncClient(timeout=self.timeout_s)
        try:
            for path in ("/inference", "/v1/audio/transcriptions"):
                try:
                    resp = await http.post(
                        f"{self.base_url}{path}",
                        files={"file": ("ptt.wav", wav_bytes, "audio/wav")},
                        data={"response_format": "json"},
                    )
                except httpx.HTTPError as exc:
                    return {"ok": False, "text": "", "error": f"whisper_unreachable:{type(exc).__name__}:{exc}"}
                if resp.status_code == 404:
                    continue
                if resp.status_code >= 400:
                    return {"ok": False, "text": "", "error": f"whisper_http_{resp.status_code}"}
                try:
                    data = resp.json()
                    txt = str(data.get("text") or "").strip()
                except ValueError:
                    txt = resp.text.strip()
                return {"ok": True, "text": txt, "endpoint": f"{self.base_url}{path}"}
            return {"ok": False, "text": "", "error": "whisper_endpoint_not_found"}
        finally:
            if own:
                await http.aclose()


@dataclass
class OfflineDemoReceipt:
    ok: bool
    verified: bool
    status: str  # "verified" | "failed"
    graded_separately_from_model: bool = True
    network_calls: int = 0
    model_calls: int = 0
    source_csv: str = ""
    draft_path: str = ""
    exported_copy_path: str = ""
    original_date: str = ""
    corrected_date: str = ""
    preserved_user_edit: str = ""
    unresolved_fields: list[str] = field(default_factory=list)
    persisted_values: dict[str, str] = field(default_factory=dict)
    sent_externally: bool = False
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_try_offline_demo(
    workspace_dir: str | Path | None = None,
    *,
    corrected_date: str = "2026-01-22",
    user_note: str = "Reviewed by user: keep net-14 terms",
) -> OfflineDemoReceipt:
    """Run the zero-account, zero-network Try Offline exercise end-to-end with independent readback verification.

    Steps:
    1. Write a synthetic source CSV (no personal data, no external traffic).
    2. Draft a local output document leaving missing fields explicitly `[UNRESOLVED]` (never guessed).
    3. Pause mid-task for a user correction (date change) and preserve an intervening user edit.
    4. Reopen the saved draft independently from disk to verify every persisted field.
    5. Export a clean copy without mutating the source file or sending anything externally.
    """
    base = Path(workspace_dir) if workspace_dir is not None else Path(tempfile.mkdtemp(prefix="seatbox-offline-demo-"))
    base.mkdir(parents=True, exist_ok=True)
    source_csv = base / "synthetic_source.csv"
    draft_path = base / "draft_invoice.txt"
    export_path = base / "draft_invoice_copy.txt"

    # 1. Synthetic source CSV (note missing PO Number -> must stay unresolved)
    with source_csv.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=["field", "value"])
        writer.writeheader()
        writer.writerow({"field": "Client", "value": "Northwind Workshop Ltd"})
        writer.writerow({"field": "Due Date", "value": "2026-01-15"})
        writer.writerow({"field": "Amount GBP", "value": "420.00"})
        writer.writerow({"field": "PO Number", "value": ""})

    # Read back source CSV
    parsed: dict[str, str] = {}
    with source_csv.open("r", encoding="utf-8", newline="") as fp:
        for row in csv.DictReader(fp):
            parsed[str(row["field"]).strip()] = str(row["value"]).strip()

    orig_date = parsed.get("Due Date", "")
    unresolved = [k for k, v in parsed.items() if not v]

    # 2. Initial draft + simulated user edit preserved across mid-task correction
    initial_lines = [
        f"Client: {parsed['Client']}",
        f"Due Date: {orig_date}",
        f"Amount GBP: {parsed['Amount GBP']}",
        "PO Number: [UNRESOLVED]",
        f"User Note: {user_note}",
        "Status: DRAFT (NOT SENT)",
    ]
    draft_path.write_text("\n".join(initial_lines) + "\n", encoding="utf-8")

    # 3. Apply mid-task date correction while preserving user note & unresolved PO Number
    cur_lines = draft_path.read_text(encoding="utf-8").splitlines()
    updated_lines = [
        f"Due Date: {corrected_date}" if ln.startswith("Due Date:") else ln
        for ln in cur_lines
    ]
    draft_path.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")

    # 4. Independent reopen & parse verification
    reopened: dict[str, str] = {}
    for ln in draft_path.read_text(encoding="utf-8").splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            reopened[k.strip()] = v.strip()

    checks_ok = (
        reopened.get("Client") == "Northwind Workshop Ltd"
        and reopened.get("Due Date") == corrected_date
        and reopened.get("Amount GBP") == "420.00"
        and reopened.get("PO Number") == "[UNRESOLVED]"
        and reopened.get("User Note") == user_note
        and reopened.get("Status") == "DRAFT (NOT SENT)"
    )

    # 5. Export copy only if independent verification succeeded
    if checks_ok:
        shutil.copyfile(draft_path, export_path)

    return OfflineDemoReceipt(
        ok=checks_ok,
        verified=checks_ok,
        status="verified" if checks_ok else "failed",
        source_csv=str(source_csv),
        draft_path=str(draft_path),
        exported_copy_path=str(export_path) if checks_ok else "",
        original_date=orig_date,
        corrected_date=corrected_date,
        preserved_user_edit=user_note,
        unresolved_fields=unresolved,
        persisted_values=reopened,
        sent_externally=False,
        error="" if checks_ok else "independent_readback_mismatch",
    )


def render_desktop_cockpit_html(
    *,
    seat_label: str = "Private Seat · Ready",
    active_mode: str = "do_it",
    receipt: dict[str, Any] | None = None,
    options: list[ModelConnectionOption] | None = None,
    whisper_ready: bool = False,
    pip_data_uri: str = "",
) -> str:
    """Render the unified Door 1 floating overlay & PiP cockpit in ui-craft Midnight Teal & Sand."""
    opts = options if options is not None else probe_model_connections()
    rec = format_receipt_status(receipt or {"status": "completed_unverified", "verified": False})
    mode_labels = (
        ("show_me", "Show me"),
        ("do_it", "Do it"),
        ("pause_here", "Pause here"),
    )
    mode_btns = "\n".join(
        f'<button type="button" class="seg-btn{" active" if m_id == active_mode else ""}" '
        f'aria-pressed="{"true" if m_id == active_mode else "false"}">{html.escape(lbl)}</button>'
        for m_id, lbl in mode_labels
    )

    model_rows: list[str] = []
    for opt in opts:
        tone = "ready" if opt.ready else "muted"
        model_rows.append(
            f'<div class="conn-row">'
            f'  <div class="conn-main">'
            f'    <div class="conn-head">'
            f'      <span class="conn-title">{html.escape(opt.title)}</span>'
            f'      <span class="conn-state {tone}">{html.escape(opt.status_label)}</span>'
            f'    </div>'
            f'    <p class="conn-meta">{html.escape(opt.destination)}</p>'
            f'    <p class="conn-limit">{html.escape(opt.limitations)}</p>'
            f'  </div>'
            f'  <button type="button" class="btn-secondary">{html.escape(opt.action_label)}</button>'
            f'</div>'
        )

    ptt_label = "Hold to talk (Whisper)" if whisper_ready else "Voice unavailable (typing active)"
    ptt_disabled = "" if whisper_ready else " disabled"
    pip_block = (
        f'<img src="{pip_data_uri}" alt="Private desktop live preview" class="pip-img" />'
        if pip_data_uri
        else (
            '<div class="pip-placeholder">'
            '  <div class="pip-window-bar"><span>Private Seat · Isolated Wayland</span><span>1280×720 · 60 FPS</span></div>'
            '  <div class="pip-canvas-copy">'
            '    <p class="pip-heading">Your main desktop stays untouched</p>'
            '    <p class="pip-sub">Click preview to take over manually. Press Esc or Stop Run at any time to halt immediately.</p>'
            '  </div>'
            '</div>'
        )
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Seatbox Seatbox — Floating Desktop Overlay</title>
<style>
  :root {{
    --bg-canvas: #0A1317;
    --bg-surface: #111E24;
    --bg-raised: #192A32;
    --border-hairline: #243A45;
    --ink-primary: #EAF1F4;
    --ink-secondary: #A6BDC8;
    --accent: #3EC6B8;
    --accent-ink: #071316;
    --warn-bg: #261B12;
    --warn-ink: #F7C6A1;
    --warn-border: #D9864C;
    --danger-bg: #2B1519;
    --danger-ink: #F9C5C7;
    --danger-border: #E56B6F;
    --ok-bg: #112924;
    --ok-ink: #7CEAD9;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    background: var(--bg-canvas);
    color: var(--ink-primary);
    font-family: Inter, system-ui, -apple-system, sans-serif;
    font-size: 14px;
    line-height: 1.5;
  }}
  .cockpit {{
    max-width: 720px;
    margin: 0 auto;
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 12px;
    overflow: hidden;
  }}
  .topbar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 16px;
    border-bottom: 1px solid var(--border-hairline);
  }}
  .brand {{
    display: flex;
    align-items: baseline;
    gap: 12px;
  }}
  .brand h1 {{
    margin: 0;
    font-size: 16px;
    font-weight: 500;
    line-height: 1.2;
    letter-spacing: -0.015em;
  }}
  .seat-meta {{
    color: var(--ink-secondary);
    font-size: 12px;
    font-variant-numeric: tabular-nums;
  }}
  .top-actions {{
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .seg-group {{
    display: inline-flex;
    background: var(--bg-canvas);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    padding: 4px;
    gap: 4px;
  }}
  .seg-btn {{
    min-height: 36px;
    padding: 4px 12px;
    border: 1px solid transparent;
    border-radius: 6px;
    background: transparent;
    color: var(--ink-secondary);
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
  }}
  .seg-btn:hover {{
    color: var(--ink-primary);
    background: var(--bg-raised);
  }}
  .seg-btn.active {{
    background: var(--bg-raised);
    color: var(--accent);
    border-color: var(--border-hairline);
  }}
  .seg-btn:focus-visible, button:focus-visible, input:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }}
  .btn-stop {{
    min-height: 44px;
    padding: 8px 16px;
    border-radius: 8px;
    border: 1px solid var(--danger-border);
    background: var(--danger-bg);
    color: var(--danger-ink);
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
  }}
  .btn-stop:hover {{
    background: #3B1C22;
  }}
  .btn-primary {{
    min-height: 44px;
    padding: 8px 20px;
    border-radius: 8px;
    border: 1px solid var(--accent);
    background: var(--accent);
    color: var(--accent-ink);
    font-size: 14px;
    font-weight: 500;
    cursor: pointer;
  }}
  .btn-primary:hover {{
    background: #55D6C9;
  }}
  .btn-secondary {{
    min-height: 44px;
    padding: 8px 16px;
    border-radius: 8px;
    border: 1px solid var(--border-hairline);
    background: var(--bg-raised);
    color: var(--ink-primary);
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
    white-space: nowrap;
  }}
  .btn-secondary:hover {{
    border-color: var(--accent);
    background: #203640;
  }}
  .btn-secondary:disabled {{
    opacity: 0.55;
    cursor: not-allowed;
  }}
  .composer {{
    padding: 16px;
    border-bottom: 1px solid var(--border-hairline);
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .field-label {{
    font-size: 12px;
    font-weight: 500;
    color: var(--ink-secondary);
  }}
  .composer-row {{
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .cmd-input {{
    flex: 1 1 280px;
    min-height: 44px;
    padding: 8px 12px;
    border-radius: 8px;
    border: 1px solid var(--border-hairline);
    background: var(--bg-raised);
    color: var(--ink-primary);
    font-size: 14px;
  }}
  .cmd-input::placeholder {{
    color: var(--ink-secondary);
  }}
  .pip-section {{
    padding: 16px;
    border-bottom: 1px solid var(--border-hairline);
  }}
  .pip-placeholder {{
    background: var(--bg-canvas);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    overflow: hidden;
  }}
  .pip-window-bar {{
    display: flex;
    justify-content: space-between;
    padding: 8px 12px;
    background: #0F1A20;
    border-bottom: 1px solid var(--border-hairline);
    color: var(--ink-secondary);
    font-size: 12px;
    font-variant-numeric: tabular-nums;
  }}
  .pip-canvas-copy {{
    padding: 24px 16px;
  }}
  .pip-heading {{
    margin: 0 0 8px 0;
    font-size: 15px;
    font-weight: 500;
    color: var(--ink-primary);
  }}
  .pip-sub {{
    margin: 0;
    max-width: 60ch;
    color: var(--ink-secondary);
    font-size: 13px;
  }}
  .pip-img {{
    display: block;
    width: 100%;
    height: auto;
    border-radius: 8px;
    border: 1px solid var(--border-hairline);
  }}
  .receipt-bar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 16px;
    border-bottom: 1px solid var(--border-hairline);
    background: var(--bg-canvas);
  }}
  .receipt-status {{
    display: inline-block;
    align-self: flex-start;
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 500;
  }}
  .receipt-status.ok {{
    background: var(--ok-bg);
    color: var(--ok-ink);
  }}
  .receipt-status.warn {{
    background: var(--warn-bg);
    color: var(--warn-ink);
    border: 1px solid var(--warn-border);
  }}
  .receipt-status.danger {{
    background: var(--danger-bg);
    color: var(--danger-ink);
    border: 1px solid var(--danger-border);
  }}
  .receipt-detail {{
    color: var(--ink-secondary);
    font-size: 13px;
    flex: 1;
  }}
  .connections {{
    padding: 16px;
  }}
  .section-title {{
    margin: 0 0 12px 0;
    font-size: 14px;
    font-weight: 500;
    color: var(--ink-primary);
  }}
  .conn-row {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 16px;
    padding: 12px 0;
    border-top: 1px solid var(--border-hairline);
  }}
  .conn-main {{
    flex: 1;
    min-width: 0;
  }}
  .conn-head {{
    display: flex;
    align-items: baseline;
    gap: 12px;
    flex-wrap: wrap;
  }}
  .conn-title {{
    font-size: 14px;
    font-weight: 500;
    color: var(--ink-primary);
  }}
  .conn-state {{
    font-size: 12px;
    color: var(--ink-secondary);
  }}
  .conn-state.ready {{
    color: var(--accent);
  }}
  .conn-meta {{
    margin: 4px 0 0 0;
    font-size: 12px;
    color: var(--ink-secondary);
  }}
  .conn-limit {{
    margin: 4px 0 0 0;
    font-size: 12px;
    color: var(--ink-secondary);
    max-width: 62ch;
  }}
  @media (max-width: 560px) {{
    body {{ padding: 12px; }}
    .topbar, .conn-row, .receipt-bar {{ flex-direction: column; align-items: stretch; }}
  }}
  @media (prefers-reduced-motion: reduce) {{
    * {{ transition: none !important; animation: none !important; }}
  }}
</style>
</head>
<body>
  <main class="cockpit" role="main" aria-label="Seatbox Seatbox Desktop Cockpit">
    <header class="topbar">
      <div class="brand">
        <h1>Seatbox Seatbox</h1>
        <span class="seat-meta">{html.escape(seat_label)} · Ctrl+Space</span>
      </div>
      <div class="top-actions">
        <div class="seg-group" role="group" aria-label="Execution mode">
          {mode_btns}
        </div>
        <button type="button" class="btn-stop">Stop run</button>
      </div>
    </header>

    <section class="composer" aria-label="Task command and live steering">
      <label class="field-label" for="task-prompt">Task or live mid-flight correction</label>
      <div class="composer-row">
        <input id="task-prompt" class="cmd-input" type="text" placeholder="Describe a task, or steer mid-run (e.g. change due date to 22 Jan)" />
        <button type="button" class="btn-secondary"{ptt_disabled}>{html.escape(ptt_label)}</button>
        <button type="button" class="btn-primary">Run task</button>
      </div>
    </section>

    <section class="pip-section" aria-label="Private desktop preview">
      {pip_block}
    </section>

    <section class="receipt-bar" aria-label="Verification status">
      <span class="receipt-status {html.escape(rec['tone'])}">{html.escape(rec['badge'])}</span>
      <span class="receipt-detail">{html.escape(rec['detail'])}</span>
      <button type="button" class="btn-secondary">Take over</button>
    </section>

    <section class="connections" aria-label="Model connections and offline demo">
      <h2 class="section-title">Model connection &amp; privacy</h2>
      {"".join(model_rows)}
    </section>
  </main>
</body>
</html>
"""
