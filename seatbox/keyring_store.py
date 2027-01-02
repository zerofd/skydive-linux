"""Linux Secret Service keyring wrapper using `secret-tool`.

Passes secret values on stdin only (never in process argv, config JSON, or logs).
Degrades cleanly when no keyring daemon or `secret-tool` binary is available.
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass

SERVICE_NAME = "seatbox"
_KEYRING_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    subprocess.SubprocessError,
    ValueError,
    TypeError,
)


@dataclass(frozen=True)
class KeyringResult:
    ok: bool
    value: str = ""
    error: str = ""


def secret_tool_available() -> bool:
    return bool(shutil.which("secret-tool"))


def set_secret(provider: str, account: str, secret: str, *, runner=subprocess.run) -> KeyringResult:
    """Store an API key in the OS keyring via stdin (never argv)."""
    p = str(provider or "").strip().lower()
    a = str(account or "default").strip()
    if not p or not secret:
        return KeyringResult(ok=False, error="missing_provider_or_secret")
    tool = shutil.which("secret-tool")
    if not tool:
        return KeyringResult(ok=False, error="secret_tool_unavailable")
    cmd = [
        tool,
        "store",
        f"--label=Seatbox ({p}/{a})",
        "service",
        SERVICE_NAME,
        "provider",
        p,
        "account",
        a,
    ]
    try:
        proc = runner(cmd, input=secret.encode("utf-8"), capture_output=True, timeout=5.0, check=False)
    except _KEYRING_ERRORS as exc:
        return KeyringResult(ok=False, error=f"keyring_error:{type(exc).__name__}")
    if proc.returncode != 0:
        return KeyringResult(ok=False, error="keyring_store_failed")
    return KeyringResult(ok=True)


def get_secret(provider: str, account: str = "default", *, runner=subprocess.run) -> KeyringResult:
    p = str(provider or "").strip().lower()
    a = str(account or "default").strip()
    if not p:
        return KeyringResult(ok=False, error="missing_provider")
    tool = shutil.which("secret-tool")
    if not tool:
        return KeyringResult(ok=False, error="secret_tool_unavailable")
    cmd = [tool, "lookup", "service", SERVICE_NAME, "provider", p, "account", a]
    try:
        proc = runner(cmd, capture_output=True, timeout=5.0, check=False)
    except _KEYRING_ERRORS as exc:
        return KeyringResult(ok=False, error=f"keyring_error:{type(exc).__name__}")
    if proc.returncode != 0:
        return KeyringResult(ok=False, error="secret_not_found")
    val = proc.stdout.decode("utf-8", errors="replace").rstrip("\r\n")
    return KeyringResult(ok=bool(val), value=val, error="" if val else "secret_not_found")


def delete_secret(provider: str, account: str = "default", *, runner=subprocess.run) -> KeyringResult:
    p = str(provider or "").strip().lower()
    a = str(account or "default").strip()
    if not p:
        return KeyringResult(ok=False, error="missing_provider")
    tool = shutil.which("secret-tool")
    if not tool:
        return KeyringResult(ok=False, error="secret_tool_unavailable")
    cmd = [tool, "clear", "service", SERVICE_NAME, "provider", p, "account", a]
    try:
        proc = runner(cmd, capture_output=True, timeout=5.0, check=False)
    except _KEYRING_ERRORS as exc:
        return KeyringResult(ok=False, error=f"keyring_error:{type(exc).__name__}")
    return KeyringResult(ok=proc.returncode == 0, error="" if proc.returncode == 0 else "keyring_clear_failed")
