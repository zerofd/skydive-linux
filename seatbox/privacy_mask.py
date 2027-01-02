"""Visual privacy redaction for protected password / 2FA fields before VLM image egress (T0038).

Fast-path invariant:
  - When no protected bounding boxes exist, returns the original JPEG bytes untouched
    with 0 PIL decode/encode cost.
  - When protected nodes with valid bounds exist, paints solid (0, 0, 0) black boxes over
    those exact regions (mapped from logical display coordinates into JPEG image space).
"""
from __future__ import annotations

import io
import re
from collections.abc import Iterable
from typing import Any


class PrivacyRedactionError(RuntimeError):
    """Raised when required privacy redaction cannot be guaranteed (fail-closed)."""


_SENSITIVE_TEXT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"([?&](?:api_?key|key|token|access_token|secret|password|passwd)=)[^&#\s]+", re.IGNORECASE), r"\1REDACTED"),
    (re.compile(r"\b(Bearer\s+)[A-Za-z0-9._\-]{8,}", re.IGNORECASE), r"\1REDACTED"),
    (re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_\-]{12,}\b"), "sk-REDACTED"),
    (re.compile(r"(?<![A-Za-z0-9])(sk|rk)_live_[A-Za-z0-9]{16,}\b"), r"\1_live_REDACTED"),
    (re.compile(r"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{16,}\b"), "hf_REDACTED"),
    (re.compile(r"(?<![A-Za-z0-9_\-])eyJ[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]{6,}\b"), "eyJ.REDACTED.JWT"),
    (re.compile(r"(\b[a-zA-Z][a-zA-Z0-9+.\-]*://)([^/\s:@?#]*:[^/\s@?#]+)(@)"), r"\1REDACTED\3"),
    (re.compile(r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_\-]{20,}\b"), "AIzaREDACTED"),
    (re.compile(r"(?<![A-Za-z0-9])(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), "gh-REDACTED"),
    (re.compile(r"(?<![A-Za-z0-9])github_pat_[A-Za-z0-9_]{20,}\b"), "gh-REDACTED"),
    (re.compile(r"(?<![A-Za-z0-9])glpat-[A-Za-z0-9._\-]{20,}\b"), "glpat-REDACTED"),
    (re.compile(r"(?<![A-Za-z0-9])xox[baprs]-[A-Za-z0-9\-]{16,}\b"), "xox-REDACTED"),
    (re.compile(r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "AKIAREDACTED"),
    (re.compile(r"""(?i)\b(AWS_SECRET_ACCESS_KEY['"]?\s*[=:]\s*['"]?)[A-Za-z0-9/+=_\-]{20,}"""), r"\1REDACTED"),
)


def redact_sensitive_text(text: str, *, extra_secrets: Iterable[str] = ()) -> str:
    """Scrub tokens, API keys, and query secrets from URLs, OCR, AX, clipboard, and typed-text logs."""
    out = str(text or "")
    if not out:
        return out
    for pat, repl in _SENSITIVE_TEXT_PATTERNS:
        out = pat.sub(repl, out)
    for sec in extra_secrets:
        s = str(sec or "")
        if len(s) >= 4:
            out = out.replace(s, "***")
    return out

try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]

_SENSITIVE_NAME_TOKENS: tuple[str, ...] = ("password", "passwd", "passcode", "2fa", "otp", "totp", "verification code")

# Default sensitive desktop window classes automatically redacted before OCR/VLM/MCP (DeskDive #380)
DEFAULT_PRIVACY_BLOCKLIST: frozenset[str] = frozenset({
    "keepassxc",
    "1password",
    "bitwarden",
    "enpass",
    "gopass",
    "seahorse",
    "gnome-keyring",
    "pinentry",
    "pinentry-gtk",
    "pinentry-qt",
    "gcr-prompter",
    "polkit-gnome-authentication-agent-1",
    "hyprpolkitagent",
})


def extract_window_privacy_rects(
    clients: Iterable[dict[str, Any]],
    *,
    blocklist: Iterable[str] | None = None,
    allowlist: Iterable[str] | None = None,
    active_workspace_ids: set[int] | None = None,
) -> list[tuple[int, int, int, int]]:
    """Collect (x, y, w, h) rects of Hyprland windows that must be masked before OCR/VLM/MCP.

    - If `allowlist` is non-empty, every visible window whose class/title does NOT match
      any allowlist token is redacted (strict allowlist mode, DeskDive #380).
    - Otherwise, any visible window whose class/title matches `blocklist` (defaulting to
      password managers / polkit / pinentry prompts) is redacted.
    """
    import os

    if allowlist is None:
        env_allow = os.environ.get("SEATBOX_PRIVACY_ALLOWLIST", "").strip()
        allow_tokens = [t.strip().lower() for t in env_allow.split(",") if t.strip()]
    else:
        allow_tokens = [str(t).strip().lower() for t in allowlist if str(t).strip()]

    if blocklist is None:
        env_block = os.environ.get("SEATBOX_PRIVACY_BLOCKLIST", "").strip()
        extra_block = [t.strip().lower() for t in env_block.split(",") if t.strip()]
        block_tokens = set(DEFAULT_PRIVACY_BLOCKLIST) | set(extra_block)
    else:
        block_tokens = {str(t).strip().lower() for t in blocklist if str(t).strip()}

    rects: list[tuple[int, int, int, int]] = []
    for win in clients:
        if not isinstance(win, dict):
            continue
        if win.get("hidden") or not win.get("mapped", True):
            continue
        if active_workspace_ids is not None:
            ws_id = (win.get("workspace") or {}).get("id")
            if ws_id is not None and ws_id not in active_workspace_ids:
                continue
        cls_l = str(win.get("class") or "").strip().lower()
        title_l = str(win.get("title") or "").strip().lower()
        if not cls_l and not title_l:
            if not allow_tokens:
                continue
            redact = True
        elif allow_tokens:
            allowed = any((tok in cls_l or tok in title_l) for tok in allow_tokens)
            redact = not allowed
        else:
            redact = any((tok in cls_l or tok in title_l) for tok in block_tokens)
        if not redact:
            continue
        at = win.get("at") or [0, 0]
        sz = win.get("size") or [0, 0]
        if len(at) == 2 and len(sz) == 2:
            x, y, w, h = int(at[0]), int(at[1]), int(sz[0]), int(sz[1])
            if w > 0 and h > 0:
                rects.append((x, y, w, h))
    return rects


def extract_protected_rects(
    *,
    ax_nodes: Iterable[Any] = (),
    dom_elements: Iterable[dict[str, Any]] = (),
) -> list[tuple[int, int, int, int]]:
    """Collect logical (x, y, w, h) bounding boxes for password/protected/2FA fields."""
    rects: list[tuple[int, int, int, int]] = []
    for node in ax_nodes:
        role = str(getattr(node, "role", "") or "").strip().lower()
        states = {str(s).lower() for s in getattr(node, "states", [])}
        name_l = str(getattr(node, "name", "") or "").strip().lower()
        is_prot = (
            role == "password text"
            or "protected" in states
            or any(tok in name_l for tok in _SENSITIVE_NAME_TOKENS)
        )
        if not is_prot:
            continue
        if not getattr(node, "bounds_valid", True):
            continue
        b = getattr(node, "bounds", None)
        if isinstance(b, (tuple, list)) and len(b) == 4:
            x, y, w, h = (int(v) for v in b)
            if w > 0 and h > 0:
                rects.append((x, y, w, h))

    for el in dom_elements:
        if not isinstance(el, dict):
            continue
        if not el.get("protected"):
            continue
        b = el.get("bounds") or el.get("rect")
        if isinstance(b, (tuple, list)) and len(b) == 4:
            x, y, w, h = (int(v) for v in b)
            if w > 0 and h > 0:
                rects.append((x, y, w, h))
        elif isinstance(b, dict) and all(k in b for k in ("x", "y", "width", "height")):
            x, y, w, h = int(b["x"]), int(b["y"]), int(b["width"]), int(b["height"])
            if w > 0 and h > 0:
                rects.append((x, y, w, h))

    return rects


def mask_jpeg_regions(
    jpeg_bytes: bytes,
    rects: list[tuple[int, int, int, int]],
    *,
    src_size: tuple[int, int],
    crop_bbox: tuple[int, int, int, int] | None = None,
    quality: int = 82,
    pad_px: int = 2,
    fail_closed: bool = False,
) -> tuple[bytes, int]:
    """Paint solid black (0, 0, 0) boxes over protected rects on outbound JPEG bytes.

    Returns (possibly_masked_jpeg_bytes, masked_rect_count).
    Zero decode/encode overhead when `rects` is empty.
    When `fail_closed=True` and non-empty `rects` cannot be masked (e.g. PIL unavailable
    or corrupt JPEG), raises `PrivacyRedactionError` instead of leaking unmasked bytes.
    """
    if not rects or not jpeg_bytes:
        return jpeg_bytes, 0
    if Image is None or ImageDraw is None:
        if fail_closed:
            raise PrivacyRedactionError("pillow_unavailable_cannot_mask_protected_regions")
        return jpeg_bytes, 0

    src_w = max(1, int(src_size[0]))
    src_h = max(1, int(src_size[1]))

    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            rgb = im.convert("RGB")
    except Exception as exc:
        if fail_closed:
            raise PrivacyRedactionError(f"jpeg_decode_failed_during_mask:{type(exc).__name__}") from exc
        return jpeg_bytes, 0
    iw, ih = rgb.size

    if crop_bbox is not None:
        cx, cy, cw, ch = (int(v) for v in crop_bbox)
        cw = max(1, cw)
        ch = max(1, ch)
        sx = iw / float(cw)
        sy = ih / float(ch)
        ox, oy = cx, cy
    else:
        sx = iw / float(src_w)
        sy = ih / float(src_h)
        ox, oy = 0, 0

    draw = ImageDraw.Draw(rgb)
    masked = 0
    for rx, ry, rw, rh in rects:
        x1 = int((rx - ox) * sx) - pad_px
        y1 = int((ry - oy) * sy) - pad_px
        x2 = int((rx - ox + rw) * sx) + pad_px
        y2 = int((ry - oy + rh) * sy) + pad_px
        if x2 <= 0 or y2 <= 0 or x1 >= iw or y1 >= ih:
            continue
        x1 = max(0, min(iw - 1, x1))
        y1 = max(0, min(ih - 1, y1))
        x2 = max(x1, min(iw - 1, x2))
        y2 = max(y1, min(ih - 1, y2))
        draw.rectangle([x1, y1, x2, y2], fill=(0, 0, 0))
        masked += 1

    if masked == 0:
        return jpeg_bytes, 0

    out = io.BytesIO()
    rgb.save(out, format="JPEG", quality=int(quality), subsampling=0)
    return out.getvalue(), masked


def mask_outbound_jpeg(
    jpeg_bytes: bytes,
    *,
    src_size: tuple[int, int],
    hypr: Any = None,
    ax_nodes: Iterable[Any] = (),
    policy: Any = None,
    crop_bbox: tuple[int, int, int, int] | None = None,
    quality: int = 82,
    fail_closed: bool = True,
) -> tuple[bytes, int]:
    """Apply window and protected-field privacy masking on outbound JPEG egress.

    Respects `policy.mask_protected_regions` (defaults to True when `policy` is None)
    and always enforces masking when `SEATBOX_PRIVACY_ALLOWLIST` or
    `SEATBOX_PRIVACY_REQUIRED` is set. Raises `PrivacyRedactionError` when masking
    is required and window scanning or JPEG redaction cannot succeed.
    """
    import os

    if not jpeg_bytes:
        return jpeg_bytes, 0
    explicit_strict = (
        bool(os.environ.get("SEATBOX_PRIVACY_ALLOWLIST", "").strip())
        or os.environ.get("SEATBOX_PRIVACY_REQUIRED", "").strip().lower() in ("1", "true", "yes")
    )
    policy_mask = policy is None or bool(getattr(policy, "mask_protected_regions", True))
    if not policy_mask and not explicit_strict:
        return jpeg_bytes, 0

    rects: list[tuple[int, int, int, int]] = []
    had_window_provider = False
    if hypr is not None and bool(getattr(hypr, "available", False)):
        clients_fn = getattr(hypr, "clients", None)
        if callable(clients_fn):
            had_window_provider = True
            try:
                active_ws: set[int] = set()
                monitors_fn = getattr(hypr, "monitors", None)
                if callable(monitors_fn):
                    for m in monitors_fn() or ():
                        ws_id = (m.get("activeWorkspace") or {}).get("id")
                        if ws_id is not None:
                            active_ws.add(int(ws_id))
                rects.extend(
                    extract_window_privacy_rects(
                        clients_fn() or (),
                        active_workspace_ids=active_ws or None,
                    )
                )
            except Exception as exc:
                if fail_closed or explicit_strict:
                    raise PrivacyRedactionError(f"hypr_privacy_scan_failed:{type(exc).__name__}") from exc
        elif explicit_strict:
            raise PrivacyRedactionError("hypr_clients_unavailable_for_privacy_mask")

    if not had_window_provider and explicit_strict:
        raise PrivacyRedactionError("privacy_mask_required_but_no_window_scanner_available")

    if ax_nodes:
        rects.extend(extract_protected_rects(ax_nodes=ax_nodes))
    if not rects:
        return jpeg_bytes, 0
    return mask_jpeg_regions(
        jpeg_bytes,
        rects,
        src_size=src_size,
        crop_bbox=crop_bbox,
        quality=quality,
        fail_closed=fail_closed or explicit_strict,
    )
