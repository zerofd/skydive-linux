"""One-command stdio MCP host registration (`seatbox connect <host>`)."""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from .fs_safety import atomic_write_text

SUPPORTED_HOSTS: tuple[str, ...] = ("claude-code", "codex", "opencode", "cursor", "antigravity")


def resolve_seatbox_command() -> tuple[str, list[str]]:
    """Return `(command, args)` that reliably invokes `seatbox mcp`."""
    exe = shutil.which("seatbox")
    if exe:
        return exe, ["mcp"]
    return sys.executable, ["-m", "seatbox.cli", "mcp"]


def default_host_config_path(host: str, *, home: Path | None = None) -> Path:
    h = home or Path.home()
    if host == "claude-code":
        return h / ".claude.json"
    if host == "codex":
        return h / ".codex" / "config.toml"
    if host == "opencode":
        return h / ".config" / "opencode" / "opencode.json"
    if host == "cursor":
        return h / ".cursor" / "mcp.json"
    if host == "antigravity":
        return h / ".gemini" / "antigravity" / "mcp_config.json"
    raise ValueError(f"Unsupported host: {host!r}. Supported: {', '.join(SUPPORTED_HOSTS)}")


def build_host_snippet(host: str, *, command: str | None = None, args: list[str] | None = None) -> dict[str, Any] | str:
    cmd, default_args = resolve_seatbox_command()
    eff_cmd = command or cmd
    eff_args = list(args) if args is not None else default_args
    if host == "codex":
        args_toml = ", ".join(json.dumps(a) for a in eff_args)
        return (
            "[mcp_servers.seatbox]\n"
            f"command = {json.dumps(eff_cmd)}\n"
            f"args = [{args_toml}]\n"
        )
    if host == "opencode":
        return {"type": "local", "command": [eff_cmd, *eff_args], "enabled": True}
    return {"command": eff_cmd, "args": eff_args}


def _merge_toml_mcp_block(existing: str, block: str) -> str:
    section_re = re.compile(r"(?ms)^\[mcp_servers\.seatbox\]\s*\n.*?(?=^\[|\Z)")
    if section_re.search(existing):
        updated = section_re.sub(block.rstrip() + "\n", existing, count=1)
        return updated if updated.endswith("\n") else updated + "\n"
    sep = "" if (not existing or existing.endswith("\n\n")) else ("\n" if existing.endswith("\n") else "\n\n")
    return existing + sep + block


def connect_host(
    host: str,
    *,
    config_path: Path | None = None,
    home: Path | None = None,
    command: str | None = None,
    args: list[str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Register `seatbox mcp` in the host's config without touching existing providers/keys."""
    if host not in SUPPORTED_HOSTS:
        raise ValueError(f"Unsupported host: {host!r}. Choose one of: {', '.join(SUPPORTED_HOSTS)}")
    target = config_path or default_host_config_path(host, home=home)
    snippet = build_host_snippet(host, command=command, args=args)

    if host == "codex":
        existing = target.read_text(encoding="utf-8") if target.is_file() else ""
        merged_txt = _merge_toml_mcp_block(existing, str(snippet))
        if not dry_run:
            atomic_write_text(target, merged_txt, encoding="utf-8", mode=0o600)
        return {
            "ok": True,
            "host": host,
            "config_path": str(target),
            "format": "toml",
            "dry_run": dry_run,
            "entry": snippet,
        }

    data: dict[str, Any] = {}
    if target.is_file():
        raw = target.read_text(encoding="utf-8").strip()
        if raw:
            try:
                loaded = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON in {target}: {exc}") from exc
            if not isinstance(loaded, dict):
                raise ValueError(f"Expected JSON object in {target}")
            data = loaded
    top_key = "mcp" if host == "opencode" else "mcpServers"
    section = data.get(top_key)
    if not isinstance(section, dict):
        section = {}
        data[top_key] = section
    section["seatbox"] = snippet
    rendered = json.dumps(data, indent=2) + "\n"
    if not dry_run:
        atomic_write_text(target, rendered, encoding="utf-8", mode=0o600)
    return {
        "ok": True,
        "host": host,
        "config_path": str(target),
        "format": "json",
        "section": top_key,
        "dry_run": dry_run,
        "entry": snippet,
    }
