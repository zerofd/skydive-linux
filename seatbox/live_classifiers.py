"""Lightweight frame resizing, cropping, and cue classifiers for LiveOmniSession."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import logging
import re
from typing import Any
from urllib.parse import parse_qsl, quote, urlsplit

from .live_protocols import _close_ws_bounded
from .timing import monotonic_s

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

_IMAGE_ERRORS: tuple[type[Exception], ...] = (OSError, ValueError, TypeError, SyntaxError)
try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore[assignment]
else:
    _IMAGE_ERRORS = (*_IMAGE_ERRORS, Image.DecompressionBombError)
_SCHEDULE_GRID_ERRORS: tuple[type[Exception], ...] = (*_IMAGE_ERRORS, IndexError)

_WS_ERRORS: tuple[type[Exception], ...] = (OSError, TimeoutError, RuntimeError, ValueError, TypeError, ImportError)
try:
    from websockets.exceptions import WebSocketException as _WebSocketException
except ImportError:
    pass
else:
    _WS_ERRORS = (_WebSocketException, *_WS_ERRORS)
_WS_CLASSIFY_ERRORS: tuple[type[Exception], ...] = (*_WS_ERRORS, KeyError, AttributeError)

_HTTP_ERRORS: tuple[type[Exception], ...] = (OSError, TimeoutError, RuntimeError, ValueError, TypeError, ImportError)
try:
    import httpx as _httpx
except ImportError:
    pass
else:
    _HTTP_ERRORS = (_httpx.HTTPError, *_HTTP_ERRORS)
_HTTP_CLASSIFY_ERRORS: tuple[type[Exception], ...] = (*_HTTP_ERRORS, KeyError, IndexError, AttributeError)

_log = logging.getLogger(__name__)

def _encode_rgb_to_jpeg(rgb: Any, *, max_width: int, quality: int) -> bytes:
    if Image is None:
        return b""
    im = Image.fromarray(rgb, mode="RGB")
    if max_width > 0 and im.width > max_width:
        nh = max(1, int(round(im.height * (max_width / float(im.width)))))
        im = im.resize((max_width, nh), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=max(10, min(95, int(quality))))
    return buf.getvalue()


def _resize_jpeg_if_needed(jpeg_bytes: bytes, *, max_width: int, quality: int) -> bytes:
    if not jpeg_bytes or Image is None or max_width <= 0:
        return jpeg_bytes
    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            if im.width <= max_width:
                return jpeg_bytes
            nh = max(1, int(round(im.height * (max_width / float(im.width)))))
            resized = im.convert("RGB").resize((max_width, nh), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        resized.save(buf, format="JPEG", quality=max(10, min(95, int(quality))))
        return buf.getvalue()
    except _IMAGE_ERRORS as exc:
        _log.debug("ignored fallback error in live_classifiers._resize_jpeg_if_needed: %s", exc)
        return jpeg_bytes


def _crop_jpeg_to_region(
    jpeg_bytes: bytes,
    region: tuple[int, int, int, int],
    *,
    src_size: tuple[int, int],
    quality: int,
) -> bytes | None:
    """Crop a full-screen JPEG to `region` (in `src_size` coordinates) so privacy masks align."""
    if not jpeg_bytes or Image is None:
        return None
    src_w, src_h = max(1, int(src_size[0])), max(1, int(src_size[1]))
    rx, ry, rw, rh = region
    if rw <= 0 or rh <= 0:
        return None
    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            iw, ih = im.size
            if iw <= 0 or ih <= 0:
                return None
            sx = iw / float(src_w)
            sy = ih / float(src_h)
            x1 = max(0, min(iw - 1, int(round(rx * sx))))
            y1 = max(0, min(ih - 1, int(round(ry * sy))))
            x2 = max(x1 + 1, min(iw, int(round((rx + rw) * sx))))
            y2 = max(y1 + 1, min(ih, int(round((ry + rh) * sy))))
            cropped = im.convert("RGB").crop((x1, y1, x2, y2))
        buf = io.BytesIO()
        cropped.save(buf, format="JPEG", quality=max(10, min(95, int(quality))))
        return buf.getvalue()
    except _IMAGE_ERRORS as exc:
        _log.debug("ignored fallback error in live_classifiers._crop_jpeg_to_region: %s", exc)
        return None


def _iter_safety_strings(step: Any) -> list[str]:
    """Collect all user/model-supplied string parameters on an ActorStep for pre-submit safety checks."""
    vals: list[str] = []

    def _add(v: Any) -> None:
        if isinstance(v, str):
            if v.strip():
                vals.append(v)
        elif isinstance(v, (list, tuple)):
            for item in v:
                _add(item)
        elif isinstance(v, dict):
            for dv in v.values():
                _add(dv)

    _add(getattr(step, "target", ""))
    _add(getattr(step, "targets", ()))
    for pair in getattr(step, "fields", ()) or ():
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            _add(pair[0])
            _add(pair[1])
    for pair in getattr(step, "drags", ()) or ():
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            _add(pair[0])
            _add(pair[1])
    _add(getattr(step, "drag_to", ""))
    _add(getattr(step, "text", ""))
    _add(getattr(step, "keys", ""))
    _add(getattr(step, "trigger_keys", ""))
    _add(getattr(step, "stop_keys", ""))
    _add(getattr(step, "reacquire_label", ""))
    _add(getattr(step, "cues", ()))
    return vals


def _downsample_for_motion(rgb: Any | None, jpeg_bytes: bytes) -> Any | None:
    if np is None:
        return None
    if rgb is not None:
        h, w = rgb.shape[:2]
        if h <= 0 or w <= 0:
            return None
        yi = np.linspace(0, h - 1, 48, dtype=np.intp)
        xi = np.linspace(0, w - 1, 64, dtype=np.intp)
        grid = np.asarray(rgb[np.ix_(yi, xi)], dtype=np.uint8)
        if grid.ndim == 2:
            grid = np.repeat(grid[:, :, None], 3, axis=2)
        elif grid.ndim == 3 and grid.shape[2] == 1:
            grid = np.repeat(grid, 3, axis=2)
        elif grid.ndim == 3 and grid.shape[2] > 3:
            grid = grid[:, :, :3]
        return grid
    if jpeg_bytes and Image is not None:
        try:
            with Image.open(io.BytesIO(jpeg_bytes)) as im:
                tiny = im.convert("RGB").resize((64, 48), Image.Resampling.BILINEAR)
                return np.asarray(tiny, dtype=np.uint8)
        except _IMAGE_ERRORS as exc:
            _log.debug("ignored fallback error in live_classifiers._downsample_for_motion: %s", exc)
            return None
    return None


def _looks_like_schedule_grid(jpeg: bytes) -> bool:
    """Fast (<1ms) pure-pixel check for a colored-header schedule grid with a corner orange submit button."""
    if not jpeg or np is None or Image is None:
        return False
    try:
        rgb = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))
        h, w = rgb.shape[:2]
        if h < 200 or w < 300:
            return False
        s_sub = rgb[int(h * 0.78) : int(h * 0.93), int(w * 0.76) : int(w * 0.92)]
        sr = s_sub[:, :, 0].astype(np.int16)
        sg = s_sub[:, :, 1].astype(np.int16)
        sb = s_sub[:, :, 2].astype(np.int16)
        if int(np.count_nonzero((sr > 215) & (sg > 130) & (sb < 90))) < 500:
            return False
        hdr = rgb[int(h * 0.25) : int(h * 0.37), int(w * 0.22) : int(w * 0.76)]
        hr = hdr[:, :, 0].astype(np.int16)
        hg = hdr[:, :, 1].astype(np.int16)
        hb = hdr[:, :, 2].astype(np.int16)
        hdr_amber = int(np.count_nonzero((hr > 215) & (hg > 140) & (hb < 95))) > 2200
        hdr_blue = int(np.count_nonzero((hb > 205) & ((hb - hr) > 60))) > 2200
        hdr_pink = int(np.count_nonzero((hr > 205) & (hb > 130) & (hg < 155))) > 2200
        return (int(hdr_amber) + int(hdr_blue) + int(hdr_pink)) >= 2
    except _SCHEDULE_GRID_ERRORS as exc:
        _log.debug("ignored fallback error in live_classifiers._looks_like_schedule_grid: %s", exc)
        return False


def _compute_motion_delta(prev_small: Any | None, cur_small: Any | None) -> float:
    if prev_small is None or cur_small is None or np is None:
        return 1.0
    if prev_small.shape != cur_small.shape:
        return 1.0
    diff = np.abs(cur_small.astype(np.int16) - prev_small.astype(np.int16))
    return float(np.mean(diff)) / 255.0


class _GeminiLiveCueClassifier:
    """Persistent lightweight Gemini Live WS tool-call classifier for reactive visual cue controllers."""

    def __init__(self, url: str, model: str, api_key: str) -> None:
        self._url = url
        self._model = str(model or "gemini-4-live").strip().removeprefix("models/")
        self._api_key = api_key
        self._ws: Any = None
        self._lock = asyncio.Lock()
        self._last_call_s: float = 0.0

    async def _ensure_ws(self) -> Any:
        if self._ws is not None:
            return self._ws
        import websockets

        existing_params = {k.lower() for k, _ in parse_qsl(urlsplit(self._url).query, keep_blank_values=True)}
        ws_url = (
            f"{self._url}{'&' if '?' in self._url else '?'}key={quote(self._api_key, safe='')}"
            if self._api_key and "key" not in existing_params
            else self._url
        )
        ws = await websockets.connect(ws_url, open_timeout=6.0, max_size=4 * 1024 * 1024)
        setup = {
            "setup": {
                "model": f"models/{self._model}",
                "generationConfig": {"responseModalities": ["AUDIO"]},
                "tools": [
                    {
                        "functionDeclarations": [
                            {
                                "name": "report_cue",
                                "description": "Report the single numbered button key matching the active visual cue right before countdown completion.",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "seen": {"type": "string"},
                                        "key": {"type": "string"},
                                    },
                                    "required": ["seen", "key"],
                                },
                            }
                        ]
                    }
                ],
            }
        }
        try:
            await ws.send(json.dumps(setup))
            await asyncio.wait_for(ws.recv(), timeout=5.0)
        except _WS_ERRORS:
            await _close_ws_bounded(ws, timeout=0.8)
            raise
        self._ws = ws
        return ws

    async def classify(self, jpeg_bytes: bytes, prompt: str) -> dict[str, Any] | None:
        if not jpeg_bytes:
            return None
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        async with self._lock:
            wait_s = 1.2 - (monotonic_s() - self._last_call_s)
            if wait_s > 0.0:
                await asyncio.sleep(wait_s)
            for attempt in range(2):
                try:
                    ws = await self._ensure_ws()
                    self._last_call_s = monotonic_s()
                    msg = {
                        "clientContent": {
                            "turns": [
                                {
                                    "role": "user",
                                    "parts": [
                                        {"inlineData": {"mimeType": "image/jpeg", "data": b64}},
                                        {"text": f"{prompt}\nCall report_cue IMMEDIATELY with your answer."},
                                    ],
                                }
                            ],
                            "turnComplete": True,
                        }
                    }
                    await ws.send(json.dumps(msg))
                    deadline = monotonic_s() + 3.2
                    while monotonic_s() < deadline:
                        rem = max(0.2, deadline - monotonic_s())
                        raw = await asyncio.wait_for(ws.recv(), timeout=rem)
                        data = json.loads(raw)
                        tc = data.get("toolCall")
                        if isinstance(tc, dict):
                            fcs = tc.get("functionCalls") or []
                            if fcs and isinstance(fcs[0], dict):
                                fc = fcs[0]
                                raw_args = fc.get("args")
                                args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
                                with contextlib.suppress(*_WS_ERRORS):
                                    await ws.send(
                                        json.dumps(
                                            {
                                                "toolResponse": {
                                                    "functionResponses": [
                                                        {
                                                            "id": str(fc.get("id") or ""),
                                                            "name": str(fc.get("name") or "report_cue"),
                                                            "response": {"ok": True},
                                                            "scheduling": "SILENT",
                                                        }
                                                    ]
                                                }
                                            }
                                        )
                                    )
                                return {"seen": str(args.get("seen") or ""), "key": str(args.get("key") or "")}
                    return None
                except _WS_CLASSIFY_ERRORS as exc:
                    _log.debug("Gemini Live cue classify failed in _GeminiLiveCueClassifier.classify: %s", exc)
                    await self.close()
                    if attempt == 1:
                        return None
                    await asyncio.sleep(0.25)
        return None

    async def close(self) -> None:
        ws = self._ws
        self._ws = None
        if ws is not None:
            await _close_ws_bounded(ws, timeout=0.8)


def _is_gemini_api_host(url: str) -> bool:
    """Return True iff *url* targets the exact `generativelanguage.googleapis.com` host."""
    try:
        host = (urlsplit(str(url or "").strip()).hostname or "").lower()
    except ValueError:
        return False
    return host == "generativelanguage.googleapis.com"


def normalize_openai_chat_url(base_url: str) -> str:
    """Normalize an OpenAI-compatible base URL into a `/chat/completions` endpoint without doubling `/v1`."""
    from urllib.parse import urlunsplit

    raw = str(base_url or "").strip()
    if not raw:
        return ""
    parsed = urlsplit(raw)
    path = parsed.path.rstrip("/")
    pl = path.lower()
    if pl.endswith("/chat/completions"):
        new_path = path
    elif pl.endswith("/v1") or pl.endswith("/v1beta/openai"):
        new_path = f"{path}/chat/completions"
    elif re.search(r"(/v1)+$", pl):
        new_path = f"{re.sub(r'(/v1)+$', '/v1', path, flags=re.IGNORECASE)}/chat/completions"
    else:
        new_path = f"{path}/v1/chat/completions"
    # Collapse accidental duplicated /v1/v1 segments right before /chat/completions.
    new_path = re.sub(r"(/v1){2,}(?=/chat/completions$)", "/v1", new_path, flags=re.IGNORECASE)
    return urlunsplit((parsed.scheme, parsed.netloc, new_path, parsed.query, ""))


_CACHE_PROMPT_HINT_RE = re.compile(r"cache_prompt|cache\s+prompt", re.IGNORECASE)
_SHARED_CLASSIFIER_CAPABILITIES: dict[tuple[str, str], dict[str, bool]] = {}


class _OpenAICompatCueClassifier:
    """Lightweight OpenAI-compatible local VLM cue classifier (zero cloud quota)."""

    def __init__(self, base_url: str, model: str = "local", api_key: str = "") -> None:
        self._endpoint = normalize_openai_chat_url(base_url)
        self._model = str(model or "local").strip()
        self._api_key = str(api_key or "")
        self._client: Any = None
        self._lock = asyncio.Lock()
        self._capabilities: dict[tuple[str, str], dict[str, bool]] = _SHARED_CLASSIFIER_CAPABILITIES

    async def _ensure_client(self) -> Any:
        if self._client is None:
            import httpx

            self._client = httpx.AsyncClient(timeout=4.5, trust_env=False)
        return self._client

    async def classify(self, jpeg_bytes: bytes, prompt: str) -> dict[str, Any] | None:
        if not jpeg_bytes:
            return None
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        cap_entry = self._capabilities.setdefault((self._endpoint, self._model), {"cache_prompt": True})
        payload: dict[str, Any] = {
            "model": self._model,
            "temperature": 0.0,
            "max_tokens": 36,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        if cap_entry.get("cache_prompt", True):
            payload["cache_prompt"] = True
        async with self._lock:
            try:
                client = await self._ensure_client()
                resp = None
                for _attempt in range(2):
                    resp = await client.post(self._endpoint, json=payload, headers=headers)
                    if resp.status_code == 400 and "cache_prompt" in payload:
                        err_text = str(getattr(resp, "text", "") or "")
                        if _CACHE_PROMPT_HINT_RE.search(err_text):
                            payload.pop("cache_prompt", None)
                            cap_entry["cache_prompt"] = False
                            continue
                    break
                if resp is None or resp.status_code != 200:
                    logging.getLogger(__name__).warning(
                        "Cue classifier HTTP %s from %s",
                        resp.status_code if resp is not None else "none",
                        self._endpoint,
                    )
                    return None
                data = resp.json()
                txt = str(data["choices"][0]["message"]["content"] or "").strip()
                m = re.search(r"\{.*?\}", txt, re.DOTALL)
                if m:
                    parsed = json.loads(m.group(0))
                    if isinstance(parsed, dict):
                        k = parsed.get("key")
                        return {
                            "seen": str(parsed.get("seen") or ""),
                            "key": "" if k is None else str(k).strip().lower(),
                        }
                # Support independent multi-cue YES/NO checklists (e.g. "1. NO\n2. YES\n...")
                yes_hits = re.findall(r"(?m)^\s*([1-9])\s*[.):-].*?\byes\b", txt, re.IGNORECASE)
                if yes_hits:
                    return {"seen": txt[:80], "key": yes_hits[0], "keys": yes_hits}
                # Support ultra-fast single-digit/single-key responses (~240ms on local Vulkan VLM)
                mk = re.search(r"\b([1-9])\b", txt)
                if mk:
                    return {"seen": txt[:24], "key": mk.group(1)}
                return None
            except _HTTP_CLASSIFY_ERRORS as exc:
                _log.debug("Cue classifier call failed (%s): %s", self._endpoint, exc)
                return None

    async def close(self) -> None:
        client = self._client
        self._client = None
        if client is not None:
            with contextlib.suppress(*_HTTP_ERRORS):
                await client.aclose()


