"""Persistent HTTP vision transport for Chat Completions and optional SSE streams."""
from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

import httpx

_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.DOTALL | re.IGNORECASE)


def _is_gemini_openai_url(url: str) -> bool:
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    path = (parsed.path or "").lower()
    return host == "generativelanguage.googleapis.com" and "/openai/" in path


def _openai_to_gemini_request(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
) -> tuple[str, dict[str, str], dict[str, Any]]:
    """Translate an OpenAI chat-completions payload to Google's native REST generateContent API.

    Preserves multi-turn contents, inline image/audio data URIs, JSON mode, and low-latency
    thinkingLevel control without exposing credentials in the URL.
    """
    model = str(payload.get("model") or "").strip().removeprefix("models/")
    parsed = urlsplit(url)
    scheme = parsed.scheme or "https"
    netloc = parsed.netloc or "generativelanguage.googleapis.com"
    native_url = f"{scheme}://{netloc}/v1beta/models/{model}:generateContent"

    native_headers: dict[str, str] = {"Content-Type": "application/json"}
    for k, v in (headers or {}).items():
        kl = k.lower()
        if kl == "authorization":
            token = str(v).strip()
            if token.lower().startswith("bearer "):
                token = token[7:].strip()
            if token:
                native_headers["x-goog-api-key"] = token
        elif kl != "content-type":
            native_headers[k] = v

    system_parts: list[dict[str, Any]] = []
    contents: list[dict[str, Any]] = []
    for msg in payload.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").lower()
        raw_content = msg.get("content")
        parts: list[dict[str, Any]] = []
        if isinstance(raw_content, str):
            if raw_content:
                parts.append({"text": raw_content})
        elif isinstance(raw_content, list):
            for item in raw_content:
                if not isinstance(item, dict):
                    continue
                itype = item.get("type")
                if itype == "text":
                    txt = str(item.get("text") or "")
                    if txt:
                        parts.append({"text": txt})
                elif itype == "image_url":
                    uri = str((item.get("image_url") or {}).get("url") or "")
                    m = _DATA_URI_RE.match(uri)
                    if m:
                        parts.append({"inlineData": {"mimeType": m.group(1), "data": m.group(2)}})
                elif itype == "input_audio":
                    ia = item.get("input_audio") or {}
                    b64 = str(ia.get("data") or "")
                    fmt = str(ia.get("format") or "wav").lower()
                    if b64:
                        mime = "audio/wav" if fmt == "wav" else f"audio/{fmt}"
                        parts.append({"inlineData": {"mimeType": mime, "data": b64}})
        if not parts:
            continue
        if role == "system":
            system_parts.extend(parts)
        else:
            g_role = "model" if role == "assistant" else "user"
            if contents and contents[-1]["role"] == g_role:
                contents[-1]["parts"].extend(parts)
            else:
                contents.append({"role": g_role, "parts": parts})

    gen_cfg: dict[str, Any] = {}
    if payload.get("temperature") is not None:
        gen_cfg["temperature"] = float(payload["temperature"])
    max_toks = payload.get("max_tokens")
    if max_toks is not None:
        # Gemini 3+/4+/robotics counts thought tokens inside maxOutputTokens; ensure enough headroom for JSON.
        gen_cfg["maxOutputTokens"] = max(int(max_toks), 2048) if any(s in model for s in ("gemini-3", "gemini-4", "gemini-robotics")) else int(max_toks)
    rf = payload.get("response_format")
    if isinstance(rf, dict) and rf.get("type") == "json_object":
        gen_cfg["responseMimeType"] = "application/json"

    eff = payload.get("reasoning_effort")
    if any(s in model for s in ("gemini-3", "gemini-4", "gemini-robotics")):
        lvl_map = {"none": "minimal", "minimal": "minimal", "low": "low", "medium": "medium", "high": "high"}
        lvl = lvl_map.get(str(eff or "minimal").strip().lower(), "minimal")
        gen_cfg["thinkingConfig"] = {"thinkingLevel": lvl}
    elif eff in ("none", "minimal") and "2.5" in model and "pro" not in model:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

    native_payload: dict[str, Any] = {"contents": contents, "generationConfig": gen_cfg}
    if system_parts:
        native_payload["systemInstruction"] = {"parts": system_parts}
    return native_url, native_headers, native_payload


def _gemini_to_openai_response(model: str, data: dict[str, Any]) -> dict[str, Any]:
    """Convert a native Gemini generateContent JSON response into OpenAI chat-completions shape."""
    text_parts: list[str] = []
    candidates = data.get("candidates")
    if isinstance(candidates, list) and candidates:
        raw_cand = candidates[0]
        cand: dict[str, Any] = raw_cand if isinstance(raw_cand, dict) else {}
        raw_content = cand.get("content")
        content: dict[str, Any] = raw_content if isinstance(raw_content, dict) else {}
        for part in content.get("parts") or []:
            if isinstance(part, dict) and not part.get("thought") and isinstance(part.get("text"), str):
                text_parts.append(part["text"])
    raw_usage_meta = data.get("usageMetadata")
    usage_meta: dict[str, Any] = raw_usage_meta if isinstance(raw_usage_meta, dict) else {}
    ptoks = int(usage_meta.get("promptTokenCount") or 0)
    ctoks = int(usage_meta.get("cachedContentTokenCount") or 0)
    otoks = int(usage_meta.get("candidatesTokenCount") or 0)
    return {
        "model": str(data.get("modelVersion") or model),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(text_parts)}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": ptoks,
            "completion_tokens": otoks,
            "total_tokens": ptoks + otoks,
            "prompt_tokens_details": {"cached_tokens": ctoks},
        },
    }


def _is_anthropic_url(url: str) -> bool:
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    return host == "api.anthropic.com" or parsed.path.lower().endswith("/messages")


def _openai_to_anthropic_request(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
) -> tuple[str, dict[str, str], dict[str, Any]]:
    """Translate an OpenAI chat-completions payload into Anthropic Messages API shape."""
    parsed = urlsplit(url)
    scheme = parsed.scheme or "https"
    netloc = parsed.netloc or "api.anthropic.com"
    native_url = f"{scheme}://{netloc}/v1/messages"

    native_headers: dict[str, str] = {
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01",
    }
    for k, v in (headers or {}).items():
        kl = k.lower()
        if kl == "authorization":
            tok = str(v).strip()
            if tok.lower().startswith("bearer "):
                tok = tok[7:].strip()
            if tok:
                native_headers["x-api-key"] = tok
        elif kl != "content-type":
            native_headers[k] = v

    system_blocks: list[str] = []
    messages: list[dict[str, Any]] = []
    for msg in payload.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").lower()
        raw_content = msg.get("content")
        blocks: list[dict[str, Any]] = []
        if isinstance(raw_content, str):
            if raw_content:
                blocks.append({"type": "text", "text": raw_content})
        elif isinstance(raw_content, list):
            for item in raw_content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "text" and item.get("text"):
                    blocks.append({"type": "text", "text": str(item["text"])})
                elif item.get("type") == "image_url":
                    uri = str((item.get("image_url") or {}).get("url") or "")
                    m = _DATA_URI_RE.match(uri)
                    if m:
                        blocks.append({
                            "type": "image",
                            "source": {"type": "base64", "media_type": m.group(1), "data": m.group(2)},
                        })
        if not blocks:
            continue
        if role == "system":
            system_blocks.extend(b["text"] for b in blocks if b["type"] == "text")
        else:
            a_role = "assistant" if role == "assistant" else "user"
            if messages and messages[-1]["role"] == a_role:
                messages[-1]["content"].extend(blocks)
            else:
                messages.append({"role": a_role, "content": blocks})

    eff = str(payload.get("reasoning_effort") or "").strip().lower()
    raw_max = payload.get("max_tokens")
    max_tokens = int(raw_max) if raw_max is not None else (512 if eff in ("none", "minimal", "low") else 1024)
    if eff in ("none", "minimal"):
        max_tokens = min(max_tokens, 512)

    native_payload: dict[str, Any] = {
        "model": str(payload.get("model") or ""),
        "max_tokens": max(64, max_tokens),
        "messages": messages,
    }
    if system_blocks:
        native_payload["system"] = "\n\n".join(system_blocks)
    if payload.get("temperature") is not None:
        native_payload["temperature"] = float(payload["temperature"])
    return native_url, native_headers, native_payload


def _anthropic_to_openai_response(model: str, data: dict[str, Any]) -> dict[str, Any]:
    """Convert an Anthropic Messages response into OpenAI chat-completions shape."""
    texts = [
        str(b.get("text") or "")
        for b in (data.get("content") or [])
        if isinstance(b, dict) and b.get("type") == "text"
    ]
    raw_usage = data.get("usage")
    usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    return {
        "model": str(data.get("model") or model),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(texts)}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": in_tok, "completion_tokens": out_tok, "total_tokens": in_tok + out_tok},
    }


def pooled_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        trust_env=False, timeout=httpx.Timeout(45, connect=4),
        limits=httpx.Limits(max_connections=4, max_keepalive_connections=4, keepalive_expiry=90),
    )


async def _read_stream(resp: httpx.Response, first: Callable[[], None]) -> dict[str, Any]:
    """Consume through the terminal event so a truncated action never executes."""
    result: dict[str, Any] = {}
    parts: list[str] = []
    finished = False
    size = 0
    async for line in resp.aiter_lines():
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if body == "[DONE]":
            finished = True
            continue
        if not body:
            continue
        packet = json.loads(body)
        if packet.get("error"):
            raise ValueError("planner stream error")
        for k in ("model", "usage"):
            if packet.get(k):
                result[k] = packet[k]
        for choice in packet.get("choices") or []:
            if choice.get("index", 0) != 0:
                continue
            if choice.get("finish_reason") == "stop":
                finished = True
            elif choice.get("finish_reason"):
                raise ValueError("incomplete planner response")
            fragment = (choice.get("delta") or choice.get("message") or {}).get("content")
            if isinstance(fragment, str) and fragment:
                if not parts:
                    first()
                size += len(fragment)
                if size > 256_000:
                    raise ValueError("oversized planner response")
                parts.append(fragment)
    if not finished or not parts:
        raise ValueError("truncated planner stream")
    result["choices"] = [{"message": {"content": "".join(parts)}}]
    return result


class VisionTransport:
    """No credentials, prompts, screenshots or generated text are put in metrics."""

    def __init__(self, *, stream: bool = False, timeout_s: float = 60.0) -> None:
        self.stream = stream
        self.timeout_s = timeout_s
        self._last_connection: object | None = None
        self.last: dict[str, Any] = {}

    async def send(
        self, http: httpx.AsyncClient, url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> tuple[httpx.Response, dict[str, Any]]:
        start = time.perf_counter()
        stats: dict[str, Any] = {"transport": "sse" if self.stream else "http"}
        self.last = stats

        def elapsed() -> float:
            return round((time.perf_counter() - start) * 1000, 2)

        def first() -> None:
            stats["first_content_ms"] = elapsed()

        try:
            async with asyncio.timeout(self.timeout_s):
                if _is_gemini_openai_url(url):
                    g_url, g_headers, g_payload = _openai_to_gemini_request(url, headers, payload)
                    resp = await http.post(g_url, headers=g_headers, json=g_payload, timeout=self.timeout_s)
                    # Some Gemini 3.7+/3.8 models reject thinkingLevel="minimal" with HTTP 400; retry once at "low".
                    tc = (g_payload.get("generationConfig") or {}).get("thinkingConfig")
                    if resp.status_code == 400 and isinstance(tc, dict) and tc.get("thinkingLevel") == "minimal":
                        err_low = resp.text.lower()
                        if "thinkinglevel" in err_low or "thinking" in err_low or "minimal" in err_low:
                            tc["thinkingLevel"] = "low"
                            resp = await http.post(g_url, headers=g_headers, json=g_payload, timeout=self.timeout_s)
                    stats["transport"] = "gemini_native"
                    if resp.is_error:
                        data = {}
                    else:
                        try:
                            raw_g = resp.json()
                        except (ValueError, json.JSONDecodeError) as exc:
                            raise ValueError("invalid_json_response") from exc
                        data = _gemini_to_openai_response(str(payload.get("model") or ""), raw_g)
                elif _is_anthropic_url(url):
                    a_url, a_headers, a_payload = _openai_to_anthropic_request(url, headers, payload)
                    resp = await http.post(a_url, headers=a_headers, json=a_payload, timeout=self.timeout_s)
                    stats["transport"] = "anthropic_native"
                    if resp.is_error:
                        data = {}
                    else:
                        try:
                            raw_a = resp.json()
                        except (ValueError, json.JSONDecodeError) as exc:
                            raise ValueError("invalid_json_response") from exc
                        data = _anthropic_to_openai_response(str(payload.get("model") or ""), raw_a)
                elif self.stream:
                    async with http.stream("POST", url, headers=headers, json={**payload, "stream": True},
                                           timeout=self.timeout_s) as resp:
                        if resp.is_error:
                            await resp.aread()
                            data = {}
                        elif "text/event-stream" in resp.headers.get("content-type", "").lower():
                            data = await _read_stream(resp, first)
                        else:
                            await resp.aread()
                            try:
                                data = resp.json()
                            except (ValueError, json.JSONDecodeError) as exc:
                                raise ValueError("invalid_json_response") from exc
                            stats["transport"] = "http"
                else:
                    resp = await http.post(url, headers=headers, json=payload, timeout=self.timeout_s)
                    if resp.is_error:
                        data = {}
                    else:
                        try:
                            data = resp.json()
                        except (ValueError, json.JSONDecodeError) as exc:
                            raise ValueError("invalid_json_response") from exc
            conn = resp.extensions.get("network_stream")
            stats["connection_reused"] = conn is not None and conn is self._last_connection
            self._last_connection = conn
            stats["status"] = resp.status_code
            stats["model"] = str(data.get("model") or "")[:100]
            return resp, data
        finally:
            stats["request_ms"] = elapsed()


class ThinkingStallError(RuntimeError):
    """Raised when a model streams thought tokens beyond budget with 0 action tokens under effort='none'."""


class ThinkingStallGuard:
    """Circuit breaker catching providers that ignore `effort: none` and stall in reasoning."""

    def __init__(self, *, effort: str = "low", max_thinking_ms: float = 1500.0) -> None:
        self.effort = str(effort or "low").strip().lower()
        self.max_thinking_ms = max(100.0, float(max_thinking_ms))
        self.thought_started_s: float = 0.0
        self.thinking_ms: float = 0.0
        self.thinking_chars: int = 0
        self.saw_text: bool = False
        self.stalled: bool = False

    def observe(self, kind: str, text: str, *, now_s: float | None = None) -> bool:
        """Record a delta. Returns True if ThinkingStall circuit breaker tripped."""
        t = time.monotonic() if now_s is None else float(now_s)
        if not text:
            return self.stalled
        if kind == "text":
            self.saw_text = True
            return False
        if kind == "thought":
            if self.thought_started_s == 0.0:
                self.thought_started_s = t
            self.thinking_chars += len(text)
            self.thinking_ms = round((t - self.thought_started_s) * 1000.0, 2)
            if (
                self.effort in ("none", "off", "minimal")
                and not self.saw_text
                and self.thinking_ms >= self.max_thinking_ms
            ):
                self.stalled = True
                return True
        return self.stalled


def build_anthropic_nothink_payload(
    *,
    model: str,
    system: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 320,
    prefill_steps_first: bool = True,
) -> dict[str, Any]:
    """Build an Anthropic Messages payload with thinking hard-disabled and optional `{\"steps\":[` prefill."""
    out_msgs = list(messages)
    if prefill_steps_first:
        out_msgs.append({"role": "assistant", "content": '{"steps":['})
    return {
        "model": model,
        "system": system,
        "messages": out_msgs,
        "max_tokens": max(64, int(max_tokens)),
        "thinking": {"type": "disabled"},
    }


class OpenAIResponsesWSClient:
    """Persistent duplex WebSocket client for `wss://api.openai.com/v1/responses` with delta chaining.

    Sends `previous_response_id` on subsequent turns so only the new screen/turn delta travels over
    the wire, enforces `reasoning: {"effort": "none"}` when requested, and caps `max_output_tokens`.
    """

    DEFAULT_URL = "wss://api.openai.com/v1/responses"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gpt-5.4-mini",
        url: str = DEFAULT_URL,
        effort: str = "none",
        max_output_tokens: int = 320,
        timeout_s: float = 30.0,
        connect_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.url = url
        self.effort = effort
        self.max_output_tokens = max(64, int(max_output_tokens))
        self.timeout_s = float(timeout_s)
        self._connect_fn = connect_fn
        self._ws: Any = None
        self.previous_response_id: str | None = None

    async def connect(self) -> None:
        if self._ws is not None:
            return
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "OpenAI-Beta": "responses=v1",
        }
        if self._connect_fn is not None:
            self._ws = await self._connect_fn(self.url, additional_headers=headers)
            return
        import websockets

        self._ws = await websockets.connect(
            self.url,
            additional_headers=headers,
            max_size=16 * 1024 * 1024,
            ping_interval=20.0,
        )

    async def send_turn(
        self,
        input_items: list[dict[str, Any]],
        *,
        instructions: str = "",
        effort: str | None = None,
        max_output_tokens: int | None = None,
        reset_chain: bool = False,
        on_text_delta: Callable[[str], Any] | None = None,
        on_thought_delta: Callable[[str], Any] | None = None,
    ) -> dict[str, Any]:
        if reset_chain:
            self.previous_response_id = None
        await self.connect()
        assert self._ws is not None

        eff = effort if effort is not None else self.effort
        req_body: dict[str, Any] = {
            "model": self.model,
            "input": input_items,
            "max_output_tokens": int(max_output_tokens or self.max_output_tokens),
            "reasoning": {"effort": eff},
        }
        if instructions and not self.previous_response_id:
            req_body["instructions"] = instructions
        if self.previous_response_id:
            req_body["previous_response_id"] = self.previous_response_id

        t0 = time.perf_counter()
        await self._ws.send(json.dumps({"type": "response.create", "response": req_body}))

        text_parts: list[str] = []
        thought_parts: list[str] = []
        guard = ThinkingStallGuard(effort=eff)
        usage: dict[str, Any] = {}
        resp_id = ""
        first_ms = 0.0

        async with asyncio.timeout(self.timeout_s):
            while True:
                raw = await self._ws.recv()
                ev = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
                if not isinstance(ev, dict):
                    continue
                etype = str(ev.get("type") or "")
                if etype == "response.output_text.delta":
                    delta = str(ev.get("delta") or "")
                    if delta:
                        if first_ms == 0.0:
                            first_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        guard.observe("text", delta)
                        text_parts.append(delta)
                        if on_text_delta is not None:
                            r = on_text_delta(delta)
                            if asyncio.iscoroutine(r):
                                await r
                elif etype in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
                    delta = str(ev.get("delta") or "")
                    if delta:
                        thought_parts.append(delta)
                        if on_thought_delta is not None:
                            r = on_thought_delta(delta)
                            if asyncio.iscoroutine(r):
                                await r
                        if guard.observe("thought", delta):
                            raise ThinkingStallError(
                                f"ThinkingStall: {guard.thinking_ms:.0f}ms thought with 0 text under effort={eff!r}"
                            )
                elif etype == "response.completed":
                    raw_robj = ev.get("response")
                    robj: dict[str, Any] = raw_robj if isinstance(raw_robj, dict) else {}
                    resp_id = str(robj.get("id") or "")
                    if resp_id:
                        self.previous_response_id = resp_id
                    if isinstance(robj.get("usage"), dict):
                        usage = robj["usage"]
                    break
                elif etype in ("error", "response.failed"):
                    err = ev.get("error") or (ev.get("response") or {}).get("error") or ev
                    raise RuntimeError(f"OpenAI WS Responses error: {err}")

        return {
            "id": resp_id,
            "text": "".join(text_parts),
            "thought": "".join(thought_parts),
            "first_token_ms": first_ms,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "thinking_ms": guard.thinking_ms,
            "usage": usage,
            "previous_response_id": self.previous_response_id,
        }

    async def close(self) -> None:
        if self._ws is not None:
            try:
                await self._ws.close()
            finally:
                self._ws = None

