"""Lifecycle helper for local Vulkan llama-server GUI grounder (:11480)."""
from __future__ import annotations

import atexit
import ctypes
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

_log = logging.getLogger(__name__)
_PR_SET_PDEATHSIG = 1
_MANAGED_PROCS: list[subprocess.Popen[bytes]] = []


def _linux_set_pdeathsig() -> None:
    """Ask the kernel to terminate llama-server if the parent Seatbox process dies."""
    if sys.platform != "linux":
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)
    except (OSError, AttributeError, ctypes.ArgumentError, ValueError) as exc:
        _log.debug("prctl PR_SET_PDEATHSIG unavailable: %s", exc)


def _cleanup_managed_procs() -> None:
    for proc in list(_MANAGED_PROCS):
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except (OSError, subprocess.SubprocessError) as exc:
                _log.debug("grounder terminate failed, killing: %s", exc)
                try:
                    proc.kill()
                except OSError as kill_exc:
                    _log.debug("grounder kill failed: %s", kill_exc)
    _MANAGED_PROCS.clear()


atexit.register(_cleanup_managed_procs)

def _default_models_dir() -> Path:
    override = os.environ.get("SEATBOX_MODELS_DIR", "").strip()
    if override:
        return Path(override)
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "seatbox" / "models"


_MODELS_DIR = _default_models_dir()
DEFAULT_LLAMA_BIN = "llama-server"
DEFAULT_MODEL_PATH = str(_MODELS_DIR / "Qwen3VL-2B-Instruct-Q4_K_M.gguf")
DEFAULT_MMPROJ_PATH = str(_MODELS_DIR / "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf")
DEFAULT_4B_MODEL_PATH = str(_MODELS_DIR / "Qwen3VL-4B-Instruct-Q4_K_M.gguf")
DEFAULT_4B_MMPROJ_PATH = str(_MODELS_DIR / "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 11480
DEFAULT_ALIAS = "qwen3-vl:2b-instruct"
DEFAULT_IDLE_TTL_S = 300.0

# Model-agnostic grounder profiles so open Apache-2.0 sub-1B/2B/4B GGUFs swap in cleanly.
GROUNDER_PROFILES: dict[str, dict[str, Any]] = {
    "qwen3vl-2b": {
        "alias": "qwen3-vl:2b-instruct",
        "model": DEFAULT_MODEL_PATH,
        "mmproj": DEFAULT_MMPROJ_PATH,
        "coord_scale": 1000.0,
        "image_max_tokens": 512,
        "crop_size": 0,
    },
    "qwen3vl-4b": {
        "alias": "qwen3-vl:4b-instruct",
        "model": DEFAULT_4B_MODEL_PATH,
        "mmproj": DEFAULT_4B_MMPROJ_PATH,
        "coord_scale": 1000.0,
        "image_max_tokens": 512,
        "crop_size": 0,
    },
    "dive-vision-0.8b": {
        "alias": "dive-vision:0.8b",
        "model": str(_MODELS_DIR / "dive-vision-0.8b-Q4_K_M.gguf"),
        "mmproj": str(_MODELS_DIR / "dive-vision-0.8b.mmproj-Q8_0.gguf"),
        "coord_scale": 1000.0,
        "image_max_tokens": 256,
        "crop_size": 384,
        "license": "Apache-2.0",
    },
    "showui-2b": {
        "alias": "showui:2b",
        "model": str(_MODELS_DIR / "ShowUI-2B-Q4_K_M.gguf"),
        "mmproj": str(_MODELS_DIR / "mmproj-ShowUI-2B-Q8_0.gguf"),
        "coord_scale": 1.0,
        "image_max_tokens": 512,
        "crop_size": 0,
        "license": "Apache-2.0",
    },
}

_PAIR_RE = re.compile(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]|\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")
_DIVE_RIL_CLICK_RE = re.compile(r"(?:click|dbl|rclick|annotate)!\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)")
_DIVE_RIL_BARE_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)")
_DIVE_VERB_PREFIX_RE = re.compile(r"^[ \t]*[a-z_][a-z0-9_]*!", re.IGNORECASE)


def _parse_dive_ril_point(raw_text: str) -> tuple[float, float] | None:
    """Strictly parse a Dive-Vision RIL click/annotate coordinate or bare `x,y` in `0..1000`."""
    m = _DIVE_RIL_CLICK_RE.fullmatch(raw_text) or _DIVE_RIL_BARE_RE.fullmatch(raw_text)
    if not m:
        return None
    rx, ry = float(m.group(1)), float(m.group(2))
    if not (0.0 <= rx <= 1000.0 and 0.0 <= ry <= 1000.0):
        return None
    return (round(rx / 1000.0, 5), round(ry / 1000.0, 5))


def parse_grounder_point(raw_text: str, *, profile: str = "qwen3vl-2b") -> tuple[float, float] | None:
    """Parse a grounder response into normalized `[0, 1]` `(x, y)` coordinates."""
    txt = str(raw_text or "").strip()
    if not txt:
        return None
    prof_key = str(profile or "").strip().lower()
    spec = GROUNDER_PROFILES.get(prof_key, GROUNDER_PROFILES["qwen3vl-2b"])
    default_scale = float(spec.get("coord_scale") or 1000.0)

    if prof_key == "dive-vision-0.8b":
        has_guillemet = "«" in txt or "»" in txt
        if has_guillemet:
            if not (txt.startswith("«") and txt.endswith("»")):
                return None
            inner = txt[1:-1].strip()
            if "«" in inner or "»" in inner:
                return None
            return _parse_dive_ril_point(inner)
        if _DIVE_VERB_PREFIX_RE.match(txt) or _DIVE_RIL_BARE_RE.fullmatch(txt):
            return _parse_dive_ril_point(txt)
        if "!" in txt and not (txt.startswith("{") and txt.endswith("}")):
            return None

    x: float | None = None
    y: float | None = None
    start = txt.find("{")
    end = txt.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(txt[start : end + 1])
            if isinstance(obj, dict):
                if obj.get("found") is False:
                    return None
                pt = obj.get("point")
                if isinstance(pt, (list, tuple)) and len(pt) == 2:
                    x, y = float(pt[0]), float(pt[1])
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    if x is None or y is None:
        m = _PAIR_RE.search(txt)
        if not m:
            return None
        gx = m.group(1) if m.group(1) is not None else m.group(3)
        gy = m.group(2) if m.group(2) is not None else m.group(4)
        x, y = float(gx), float(gy)

    if max(abs(x), abs(y)) <= 1.05:
        nx, ny = x, y
    else:
        scale = default_scale if default_scale > 1.5 else 1000.0
        nx, ny = x / scale, y / scale
    if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
        return None
    return (round(nx, 5), round(ny, 5))

COORDINATE_GBNF_GRAMMAR = r"""
root   ::= "{" ws "\"found\"" ws ":" ws bool ws ("," ws "\"point\"" ws ":" ws "[" ws num ws "," ws num ws "]")? ws "}"
bool   ::= "true" | "false"
num    ::= [0-9]+ ("." [0-9]+)?
ws     ::= [ \t\n]*
""".strip()

_IDLE_LOCK_STATE: dict[int, dict[str, Any]] = {}


def default_pid_file(port: int = DEFAULT_PORT) -> Path:
    return Path(os.environ.get("XDG_RUNTIME_DIR", f"/tmp/seatbox-run-{os.getuid()}")) / f"seatbox-grounder-{port}.pid"


def default_activity_file(port: int = DEFAULT_PORT) -> Path:
    return Path(os.environ.get("XDG_RUNTIME_DIR", f"/tmp/seatbox-run-{os.getuid()}")) / f"seatbox-grounder-{port}.last"


def touch_grounder_activity(port: int = DEFAULT_PORT) -> float:
    """Record grounder usage timestamp so the idle-TTL watchdog keeps VRAM alive while active."""
    now = time.time()
    p = default_activity_file(port)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"{now:.3f}\n", encoding="utf-8")
    except OSError:
        pass
    st = _IDLE_LOCK_STATE.setdefault(port, {})
    st["last_active"] = now
    return now


def last_grounder_activity(port: int = DEFAULT_PORT) -> float:
    st = _IDLE_LOCK_STATE.get(port)
    if st and isinstance(st.get("last_active"), (int, float)):
        return float(st["last_active"])
    try:
        raw = default_activity_file(port).read_text(encoding="utf-8").strip()
        return float(raw)
    except (OSError, ValueError):
        return 0.0


def reap_idle_grounder(*, port: int = DEFAULT_PORT, idle_ttl_s: float = DEFAULT_IDLE_TTL_S, now: float | None = None) -> dict[str, Any]:
    """Stop managed grounder if it has been idle longer than `idle_ttl_s` to release GPU VRAM."""
    if idle_ttl_s <= 0:
        return {"ok": True, "reaped": False, "reason": "ttl_disabled"}
    last_ts = last_grounder_activity(port)
    if last_ts <= 0:
        return {"ok": True, "reaped": False, "reason": "no_activity_timestamp"}
    cur_ts = time.time() if now is None else float(now)
    idle_s = max(0.0, cur_ts - last_ts)
    if idle_s < idle_ttl_s:
        return {"ok": True, "reaped": False, "idle_s": round(idle_s, 1), "idle_ttl_s": idle_ttl_s}
    res = stop_grounder(port=port)
    res["reaped"] = bool(res.get("stopped"))
    res["idle_s"] = round(idle_s, 1)
    return res


def start_idle_watchdog(*, port: int = DEFAULT_PORT, idle_ttl_s: float = DEFAULT_IDLE_TTL_S, check_interval_s: float = 15.0) -> None:
    """Spawn a single daemon thread per port that releases RX 6600 VRAM after `idle_ttl_s` idle."""
    import threading

    if idle_ttl_s <= 0:
        return
    st = _IDLE_LOCK_STATE.setdefault(port, {})
    st["idle_ttl_s"] = float(idle_ttl_s)
    existing = st.get("thread")
    if isinstance(existing, threading.Thread) and existing.is_alive():
        return

    def _watch() -> None:
        while True:
            time.sleep(max(1.0, float(check_interval_s)))
            ttl = float(_IDLE_LOCK_STATE.get(port, {}).get("idle_ttl_s", idle_ttl_s))
            pid = _read_pid(default_pid_file(port))
            if pid is None or not _pid_alive(pid):
                break
            res = reap_idle_grounder(port=port, idle_ttl_s=ttl)
            if res.get("reaped"):
                break

    t = threading.Thread(target=_watch, name=f"seatbox-grounder-ttl-{port}", daemon=True)
    st["thread"] = t
    t.start()


def _read_pid(pid_file: Path) -> int | None:
    try:
        raw = pid_file.read_text(encoding="utf-8").strip()
        return int(raw) if raw.isdigit() else None
    except OSError:
        return None


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def grounder_health(url: str = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}", timeout_s: float = 1.5) -> dict[str, Any]:
    """Return live health status of the local llama-server grounding endpoint."""
    base = url.rstrip("/")
    if base.endswith("/v1/chat/completions"):
        base = base[: -len("/v1/chat/completions")]
    try:
        resp = httpx.get(f"{base}/health", timeout=timeout_s, trust_env=False)
        ok = resp.status_code == 200 and resp.json().get("status") == "ok"
        return {"ok": ok, "url": base, "status_code": resp.status_code}
    except (httpx.HTTPError, OSError, ValueError, TypeError, AttributeError) as exc:
        return {"ok": False, "url": base, "error": str(exc)}


def resolve_grounder_paths(*, model_tier: str = "2b", profile: str = "") -> dict[str, str]:
    llama_bin = os.environ.get("SEATBOX_LLAMA_SERVER") or (
        DEFAULT_LLAMA_BIN if Path(DEFAULT_LLAMA_BIN).is_file() else (shutil.which("llama-server") or "")
    )
    models_root = _default_models_dir()
    prof_name = str(profile or os.environ.get("SEATBOX_GROUNDER_PROFILE") or "").strip().lower()
    if prof_name in GROUNDER_PROFILES:
        spec = GROUNDER_PROFILES[prof_name]
        model_default = Path(str(spec["model"]))
        mmproj_default = Path(str(spec["mmproj"]))
        # Honor dynamic SEATBOX_MODELS_DIR (flat or <profile>/ layout from model_manager.py).
        for cand in (models_root / model_default.name, models_root / prof_name / model_default.name):
            if cand.is_file():
                model_default = cand
                break
        for cand in (models_root / mmproj_default.name, models_root / prof_name / mmproj_default.name):
            if cand.is_file():
                mmproj_default = cand
                break
        model = os.environ.get("SEATBOX_GROUNDER_MODEL_PATH") or str(model_default)
        mmproj = os.environ.get("SEATBOX_GROUNDER_MMPROJ_PATH") or str(mmproj_default)
        return {"llama_bin": llama_bin, "model": model, "mmproj": mmproj, "tier": prof_name, "alias": str(spec["alias"])}
    tier = str(model_tier or os.environ.get("SEATBOX_GROUNDER_TIER", "2b")).strip().lower()
    tier_profile = "qwen3vl-4b" if tier == "4b" else "qwen3vl-2b"
    base_model = Path(DEFAULT_4B_MODEL_PATH if tier == "4b" else DEFAULT_MODEL_PATH)
    base_mmproj = Path(DEFAULT_4B_MMPROJ_PATH if tier == "4b" else DEFAULT_MMPROJ_PATH)
    model_default = base_model
    mmproj_default = base_mmproj
    # Honor dynamic SEATBOX_MODELS_DIR (flat or <profile>/ layout from model_manager.py).
    for cand in (models_root / base_model.name, models_root / tier_profile / base_model.name):
        if cand.is_file():
            model_default = cand
            break
    for cand in (models_root / base_mmproj.name, models_root / tier_profile / base_mmproj.name):
        if cand.is_file():
            mmproj_default = cand
            break
    model = os.environ.get("SEATBOX_GROUNDER_MODEL_PATH") or str(model_default)
    mmproj = os.environ.get("SEATBOX_GROUNDER_MMPROJ_PATH") or str(mmproj_default)
    alias = "qwen3-vl:4b-instruct" if tier == "4b" else DEFAULT_ALIAS
    return {"llama_bin": llama_bin, "model": model, "mmproj": mmproj, "tier": tier, "alias": alias}


def ensure_grounder_running(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    image_max_tokens: int | None = None,
    ctx_size: int = 4096,
    parallel: int = 2,
    wait_timeout_s: float = 20.0,
    model_tier: str = "2b",
    profile: str = "",
    idle_ttl_s: float = DEFAULT_IDLE_TTL_S,
) -> dict[str, Any]:
    """Start local Vulkan llama-server on :11480 if not already healthy, with idle VRAM auto-release."""
    base = f"http://{host}:{port}"
    cur = grounder_health(base)
    if cur["ok"]:
        touch_grounder_activity(port)
        if idle_ttl_s > 0:
            start_idle_watchdog(port=port, idle_ttl_s=idle_ttl_s)
        return {"ok": True, "already_running": True, "url": base, "idle_ttl_s": idle_ttl_s}

    prof_req = str(profile or "").strip().lower()
    if prof_req and prof_req not in GROUNDER_PROFILES:
        return {"ok": False, "error": f"unknown_profile:{profile}"}

    paths = resolve_grounder_paths(model_tier=model_tier, profile=prof_req)
    for key in ("llama_bin", "model", "mmproj"):
        if not paths[key] or not Path(paths[key]).is_file():
            return {"ok": False, "error": f"missing_{key}:{paths[key]}"}

    pid_file = default_pid_file(port)
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    log_path = pid_file.parent / f"seatbox-grounder-{port}.log"
    eff_parallel = max(1, int(parallel))
    alias = paths.get("alias") or ("qwen3-vl:4b-instruct" if paths["tier"] == "4b" else DEFAULT_ALIAS)
    if image_max_tokens is None:
        prof_spec = GROUNDER_PROFILES.get(str(paths["tier"]).strip().lower())
        eff_image_max_tokens = int(prof_spec.get("image_max_tokens") or 512) if prof_spec else 512
    else:
        eff_image_max_tokens = int(image_max_tokens)
    cmd = [
        paths["llama_bin"],
        "--model", paths["model"],
        "--mmproj", paths["mmproj"],
        "--host", host,
        "--port", str(port),
        "--alias", alias,
        "--gpu-layers", "99",
        "--mmproj-offload",
        "--ctx-size", str(ctx_size),
        "--parallel", str(eff_parallel),
        "--flash-attn", "on",
        "--image-max-tokens", str(eff_image_max_tokens),
    ]
    with log_path.open("ab") as log_f:
        proc = subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            preexec_fn=_linux_set_pdeathsig if sys.platform == "linux" else None,
        )
    _MANAGED_PROCS.append(proc)
    pid_file.write_text(f"{proc.pid}\n", encoding="utf-8")

    deadline = time.monotonic() + wait_timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            pid_file.unlink(missing_ok=True)
            return {"ok": False, "error": f"llama_server_exited:{proc.returncode}", "log": str(log_path)}
        if grounder_health(base, timeout_s=0.8)["ok"]:
            touch_grounder_activity(port)
            if idle_ttl_s > 0:
                start_idle_watchdog(port=port, idle_ttl_s=idle_ttl_s)
            return {
                "ok": True,
                "already_running": False,
                "pid": proc.pid,
                "url": base,
                "tier": paths["tier"],
                "alias": alias,
                "idle_ttl_s": idle_ttl_s,
                "log": str(log_path),
            }
        time.sleep(0.35)
    return {"ok": False, "error": "grounder_start_timeout", "pid": proc.pid, "log": str(log_path)}


def stop_grounder(*, port: int = DEFAULT_PORT, timeout_s: float = 5.0) -> dict[str, Any]:
    """Stop the managed local llama-server grounder for `port`."""
    pid_file = default_pid_file(port)
    pid = _read_pid(pid_file)
    if pid is None:
        return {"ok": True, "stopped": False, "reason": "no_pid_file", "pid_file": str(pid_file)}
    if not _pid_alive(pid):
        pid_file.unlink(missing_ok=True)
        return {"ok": True, "stopped": False, "reason": "stale_pid", "pid": pid}
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError as exc:
        return {"ok": False, "stopped": False, "pid": pid, "error": str(exc)}
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            pid_file.unlink(missing_ok=True)
            return {"ok": True, "stopped": True, "pid": pid}
        time.sleep(0.1)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
    pid_file.unlink(missing_ok=True)
    return {"ok": True, "stopped": True, "forced": True, "pid": pid}
