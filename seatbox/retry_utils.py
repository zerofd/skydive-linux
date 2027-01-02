"""Shared HTTP/provider retry, Retry-After parsing, and cooldown helpers."""
from __future__ import annotations

import email.utils
import math
import random
import re
from datetime import datetime, timezone

DEFAULT_COOLDOWN_MIN_S = 8.0
DEFAULT_COOLDOWN_MAX_S = 30.0
DEFAULT_RETRY_AFTER_MAX_S = 300.0
DEFAULT_COOLDOWN_FALLBACK_S = 12.0
DEFAULT_TRANSIENT_COOLDOWN_S = 8.0
DEFAULT_WAIT_MIN_S = 0.5
DEFAULT_WAIT_MAX_S = 15.0

_SHARED_MODEL_COOLDOWNS: dict[str, float] = {}


def get_shared_model_cooldowns() -> dict[str, float]:
    """Return the process-wide model cooldown registry shared across planners and warm pools."""
    return _SHARED_MODEL_COOLDOWNS


def reset_shared_model_cooldowns() -> None:
    """Clear the process-wide model cooldown registry (useful for isolated tests)."""
    _SHARED_MODEL_COOLDOWNS.clear()


def clamp_transient_cooldown(parsed_retry_after: float | None = None) -> float:
    """Compute a bounded cooldown duration in seconds after transient 5xx responses."""
    if parsed_retry_after is not None:
        return min(DEFAULT_COOLDOWN_MAX_S, max(DEFAULT_TRANSIENT_COOLDOWN_S, parsed_retry_after))
    return DEFAULT_TRANSIENT_COOLDOWN_S

_RATE_LIMIT_STATUS_RE = re.compile(r"\b(?:http\s*429|status(?:\s+code)?\s*[:=]?\s*429|error\s*429)\b")


def parse_retry_after(header_value: str | None) -> float | None:
    """Parse HTTP Retry-After header as delta-seconds or RFC 7231 HTTP-date."""
    raw = str(header_value or "").strip()
    if not raw:
        return None
    try:
        secs = float(raw)
        if secs < 0 or not math.isfinite(secs):
            return None
        return secs
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def jittered_backoff(base_s: float, *, low: float = 0.75, high: float = 1.25) -> float:
    """Apply bounded uniform multiplicative jitter to a backoff delay."""
    return max(0.0, float(base_s) * random.uniform(low, high))


def clamp_rate_limit_cooldown(
    parsed_retry_after: float | None,
    *,
    min_s: float = DEFAULT_COOLDOWN_MIN_S,
    max_s: float = DEFAULT_COOLDOWN_MAX_S,
) -> float:
    """Compute a bounded model cooldown duration in seconds after HTTP 429.

    Callers honoring an explicit server-sent ``Retry-After`` header can pass
    ``max_s=DEFAULT_RETRY_AFTER_MAX_S`` while keeping the default 30 s cap for
    backwards compatibility.
    """
    eff_min = max(0.0, float(min_s))
    eff_max = max(eff_min, float(max_s))
    if parsed_retry_after is not None and math.isfinite(parsed_retry_after):
        return min(eff_max, max(eff_min, float(parsed_retry_after)))
    return DEFAULT_COOLDOWN_FALLBACK_S


def compute_rate_limit_wait(
    parsed_retry_after: float | None,
    attempt_idx: int,
    *,
    base_s: float = 1.5,
    max_s: float = DEFAULT_WAIT_MAX_S,
) -> float:
    """Compute bounded jittered retry wait duration from Retry-After or exponential backoff."""
    if parsed_retry_after is not None:
        return min(max_s, max(DEFAULT_WAIT_MIN_S, jittered_backoff(parsed_retry_after, low=1.0, high=1.15)))
    return min(10.0, jittered_backoff(base_s * (2 ** max(0, attempt_idx))))


def extract_rate_limit_retry_after(exc: BaseException) -> tuple[bool, float | None]:
    """Detect HTTP 429 / rate-limit errors and extract optional Retry-After delay."""
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    headers = getattr(resp, "headers", None)
    retry_after_hdr = None
    if headers is not None and hasattr(headers, "get"):
        retry_after_hdr = headers.get("retry-after") or headers.get("Retry-After")
    if status == 429:
        return True, parse_retry_after(retry_after_hdr)
    msg = str(exc).lower()
    if _RATE_LIMIT_STATUS_RE.search(msg) or any(
        tok in msg for tok in ("rate limit", "rate_limit", "too many requests")
    ):
        return True, parse_retry_after(retry_after_hdr)
    return False, None


_REASONING_HINT_RE = re.compile(r"reasoning_effort|reasoning\s+effort", re.IGNORECASE)
_JSON_MODE_HINT_RE = re.compile(
    r"response_format|json_object|json_mode|structured\s+output", re.IGNORECASE
)
_GENERIC_PARAM_ERROR_RE = re.compile(
    r"unsupported\s+param(?:eter)?|unknown\s+(?:param(?:eter)?|field|argument)|"
    r"unrecognized\s+(?:request\s+)?(?:param(?:eter)?|field|argument)|"
    r"unexpected\s+(?:param(?:eter)?|field|argument|keyword)|"
    r"extra\s+(?:field|input|parameter|forbidden)|extra_forbidden|"
    r"additional\s+properties|invalid\s+param(?:eter)?|not\s+permitted|"
    r"does\s+not\s+support\s+(?:param(?:eter)?|field)",
    re.IGNORECASE,
)
_OTHER_NAMED_PARAM_RE = re.compile(
    r"(?:unsupported\s+param(?:eter)?|unknown\s+(?:param(?:eter)?|field|argument)|"
    r"unrecognized\s+(?:request\s+)?(?:param(?:eter)?|field|argument)|"
    r"unexpected\s+(?:param(?:eter)?|field|argument|keyword)|"
    r"extra_forbidden|invalid\s+param(?:eter)?|additional\s+properties(?:\s+are\s+not\s+allowed)?)"
    r"\s*[:=]\s*['\"]?([a-zA-Z_][a-zA-Z0-9_.-]*)",
    re.IGNORECASE,
)
_ALLOWED_GENERIC_PARAM_NAMES: frozenset[str] = frozenset({
    "reasoning_effort",
    "response_format",
    "json_object",
    "json_mode",
})
_NON_PARAM_400_RE = re.compile(
    r"invalid\s+image|image\s+(?:url|format|decode|size|too\s+large)|context\s+length|"
    r"maximum\s+context|too\s+many\s+tokens|token\s+limit|content\s+policy|safety|"
    r"quota|billing|rate\s+limit|unauthorized|api\s+key|unknown\s+model|model\s+not\s+found",
    re.IGNORECASE,
)


def strip_optional_param_on_400(
    payload: dict[str, object],
    cap_entry: dict[str, bool],
    error_text: str = "",
) -> str | None:
    """Strip one unsupported optional LLM param (`reasoning_effort` or `response_format`) on HTTP 400.

    Uses a strict allowlist: strips only when the 400 body explicitly names `reasoning_effort`,
    `response_format`/`json_object`, or a generic parameter-rejection error that does NOT name
    an unrelated parameter (e.g. ``"unsupported parameter: temperature"``) or non-parameter error
    (invalid image, context length, auth, billing, unknown model). Empty-body or unrelated generic
    HTTP 400s (e.g. ``"bad request"``) never poison capabilities.
    """
    if "reasoning_effort" not in payload and "response_format" not in payload:
        return None
    err = str(error_text or "").strip()
    if not err:
        return None
    names_re = bool(_REASONING_HINT_RE.search(err))
    names_jm = bool(_JSON_MODE_HINT_RE.search(err))
    if _NON_PARAM_400_RE.search(err) and not (names_re or names_jm):
        return None
    if not (names_re or names_jm):
        if not _GENERIC_PARAM_ERROR_RE.search(err):
            return None
        named_other = _OTHER_NAMED_PARAM_RE.findall(err)
        if any(tok.lower() not in _ALLOWED_GENERIC_PARAM_NAMES for tok in named_other):
            return None
    if names_jm and not names_re and "response_format" in payload:
        payload.pop("response_format", None)
        cap_entry["json_mode"] = False
        return "json_mode"
    if names_re and not names_jm and "reasoning_effort" in payload:
        payload.pop("reasoning_effort", None)
        cap_entry["reasoning_effort"] = False
        return "reasoning_effort"
    if "reasoning_effort" in payload:
        payload.pop("reasoning_effort", None)
        cap_entry["reasoning_effort"] = False
        return "reasoning_effort"
    if "response_format" in payload:
        payload.pop("response_format", None)
        cap_entry["json_mode"] = False
        return "json_mode"
    return None
