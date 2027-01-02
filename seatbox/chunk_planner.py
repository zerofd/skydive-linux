"""Split-brain ChunkPlanner: Tier-0 1ms instant grammar -> Tier-1 FastActor multi-step chunks (live | dry_run | guide)."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import tempfile as tempfile  # re-exported for monkeypatch compatibility
import time
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

from ._chunk_planner_backends import plan_chunk_with_cli, plan_chunk_with_llm
from ._chunk_planner_memory import (
    apply_memory_updates,
    collect_audio_context,
    collect_context_digest,
    format_working_memory,
    has_fresh_pending_visual_recall,
    infer_app_class,
    pop_transient_strip,
    prepare_visual_memory_payload,
    recent_speech_onsets,
    render_app_memory_block,
)
from .fast_actor import ActorRunResult, ActorStep, FastActor
from .instant_commands import InstantCommandRouter, describe_plan
from .planner_parsing import (
    DoResult,
    TieredPlannerRouter as TieredPlannerRouter,
    _compact_prefix_history as _compact_prefix_history,
    _extract_json_object,
    _extract_text_from_content,
    _parse_steps_list,
    detect_cli_planner,
    draw_coordinate_grid as draw_coordinate_grid,
    extract_prompt_cache_usage as extract_prompt_cache_usage,
    extract_usage_tokens as extract_usage_tokens,
    prune_prefix_messages,
)
from .planner_transport import (
    ThinkingStallError as ThinkingStallError,
    ThinkingStallGuard as ThinkingStallGuard,
    VisionTransport,
    pooled_client,
)
from .pointing import normalize_pointing_url
from .policy import is_loopback_host, resolve_api_key, validate_api_endpoint
from .prompt_registry import PromptProfile, build_desktop_system_prompt
from .retry_utils import (
    clamp_rate_limit_cooldown as clamp_rate_limit_cooldown,
    clamp_transient_cooldown,
    compute_rate_limit_wait as compute_rate_limit_wait,
    get_shared_model_cooldowns,
    jittered_backoff as _jittered_backoff,  # noqa: F401
    parse_retry_after as _parse_retry_after,  # noqa: F401
)
from .safety_guard import ActionSafetyGuard, wrap_untrusted_screen_text
from .streaming_parser import StepsFirstActionParser as StepsFirstActionParser
from .timing import monotonic_ms
from .visual_memory import VisualMemoryBank, normalize_key as normalize_key
from .visual_stream import VisualEventStream, compose_keyframe_strip as compose_keyframe_strip
from .warm_providers import (
    WARM_PROVIDER_ORDER as WARM_PROVIDER_ORDER,
    TurnDelta as TurnDelta,
    WarmProviderPool,
    WarmTurnRequest as WarmTurnRequest,
    get_warm_provider_pool as get_warm_provider_pool,
)

_log = logging.getLogger(__name__)

_SHARED_MODEL_CAPABILITIES: dict[tuple[str, str], dict[str, bool]] = {}


def get_shared_model_capabilities() -> dict[tuple[str, str], dict[str, bool]]:
    """Return the process-wide model capability registry shared across ChunkPlanner instances."""
    return _SHARED_MODEL_CAPABILITIES


def reset_shared_model_capabilities() -> None:
    """Clear the process-wide model capability registry (useful for isolated tests)."""
    _SHARED_MODEL_CAPABILITIES.clear()


def _wrap_untrusted_text(text: str) -> str:
    """Quarantine untrusted screen/AX/OCR/window text inside delimiters, escaping tag breakouts."""
    if not text:
        return ""
    return wrap_untrusted_screen_text(str(text))


def _drop_last_empty_turn(messages: list[dict[str, Any]] | None) -> None:
    """Remove a trailing empty assistant turn (and its user prompt) to avoid in-context repetition lock-in."""
    if not messages:
        return
    if messages[-1].get("role") == "assistant":
        messages.pop()
        if messages and messages[-1].get("role") == "user":
            messages.pop()



class ChunkPlanner:
    """Combines 1ms InstantCommandRouter + Split-Brain LLM chunk planning + FastActor execution.

    Modes:
    - `live`: executes inputs through `FastActor` + `ActionSafetyGuard` + Glass HUD overlay.
    - `dry_run`: resolves and highlights target boxes on the Glass HUD overlay, posts ZERO OS inputs.
    - `guide`: highlights targets and draws Glass HUD explanation cards, refuses ALL OS mutations.
    """

    def __init__(
        self,
        client: Any,
        *,
        overlay: Any = None,
        safety: ActionSafetyGuard | None = None,
        planner_url: str | None = None,
        planner_api_key: str | None = None,
        allowed_api_hosts: tuple[str, ...] | None = None,
        planner_model: str | None = None,
        planner_cli: str | None = None,
        pointing_url: str | None = None,
        pointing_model: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        use_fast_ocr: bool = True,
        takeover_policy: str = "mouse_and_keyboard",
        verify_effects: bool = False,
        privacy_masking: bool = True,
        conversation_mode: str = "prefix_cache",
        max_in_prefix_images: int = 2,
        max_prefix_turns: int = 12,
        smart_reflect: bool = True,
        context_digest_fn: Any = None,
        audio_context_fn: Any = None,
        coordinate_grid: bool | str = "auto",
        enable_visual_stream: bool = False,
        guard_session_chrome: bool = True,
        realtime: bool = False,
        stream_http: bool = False,
        request_timeout_s: float | None = None,
        trace_fn: Any = None,
        audio_source: Any = None,
        reasoning_effort: str | None = None,
        json_mode: bool | None = None,
        planner_fallback_models: tuple[str, ...] | list[str] = (),
        visual_memory_max_items: int = 12,
        profile: Literal["desktop", "realtime"] | None = None,
        prompt_profile: PromptProfile | Literal["legacy"] = "auto",
        capabilities: tuple[str, ...] | list[str] | None = None,
        warm_cli: bool | None = None,
        cli_isolation: bool = True,
        codex_fast: bool | None = None,
        warm_pool: WarmProviderPool | None = None,
        thought_speculator: Any = None,
        app_memory: Any | None = None,
        session_store: Any | None = None,
        session_id: str = "",
        profile_store: Any | None = None,
        profile_name: str = "",
        ephemeral: bool = False,
        max_consecutive_empty_turns: int = 5,
    ) -> None:
        self.client = client
        self.overlay = overlay
        self.safety = safety or ActionSafetyGuard(review_mode="block")
        self.planner_url = planner_url or os.environ.get("SEATBOX_API_BASE") or os.environ.get("OPENAI_API_BASE") or ""
        self.allowed_api_hosts: tuple[str, ...] | None = allowed_api_hosts
        if planner_api_key is not None:
            self.planner_api_key = planner_api_key
        else:
            resolved_key = resolve_api_key(self.planner_url)
            self.planner_api_key = "" if resolved_key == "local" else resolved_key
        self.planner_model = planner_model or os.environ.get("SEATBOX_MODEL") or ""
        self.planner_fallback_models: tuple[str, ...] = tuple(
            str(m).strip() for m in (planner_fallback_models or ()) if str(m).strip()
        )
        self.planner_cli = planner_cli if planner_cli is not None else os.environ.get("SEATBOX_PLANNER_CLI", "off")
        self.prompt_profile: str = str(prompt_profile or "auto")
        if profile in ("desktop", "realtime"):
            self.profile: Literal["desktop", "realtime"] = profile
        elif realtime or self.prompt_profile == "realtime-bench":
            self.profile = "realtime"
        else:
            self.profile = "desktop"
        if capabilities is not None:
            self.capabilities: tuple[str, ...] = tuple(str(c).strip() for c in capabilities if str(c).strip())
        elif self.profile == "realtime":
            self.capabilities = ("screen", "audio", "input")
        else:
            self.capabilities = ("screen", "input", "ax", "cdp")
        self.transport_kind: str = "cli" if str(self.planner_cli).strip().lower() not in ("", "off", "none", "false", "0") else "http"
        self.warm_cli: bool = (
            bool(warm_cli)
            if warm_cli is not None
            else os.environ.get("SEATBOX_WARM_CLI", "1").strip() not in ("0", "false", "no", "off")
        )
        self.cli_isolation: bool = bool(cli_isolation)
        self.codex_fast: bool = (
            bool(codex_fast)
            if codex_fast is not None
            else os.environ.get("SEATBOX_CODEX_FAST", "").strip() in ("1", "true", "yes")
        )
        self._warm_pool: WarmProviderPool | None = warm_pool
        self.thought_speculator = thought_speculator
        self.ephemeral: bool = bool(ephemeral) or os.environ.get("SEATBOX_EPHEMERAL", "").strip() in ("1", "true", "yes")
        self.app_memory = None if self.ephemeral else app_memory
        self.session_store = None if self.ephemeral else session_store
        self.session_id: str = str(session_id or "").strip()
        self.profile_store = profile_store
        self.profile_name: str = str(profile_name or "").strip()
        self._last_warm_meta: dict[str, Any] = {}
        self.pointing_url = pointing_url
        self.pointing_model = pointing_model
        self._http_client = http_client
        self._session: httpx.AsyncClient | None = None
        self.realtime = realtime
        self.reasoning_effort = ("adaptive" if realtime else None) if reasoning_effort is None else reasoning_effort
        self.json_mode = bool(realtime) if json_mode is None else bool(json_mode)
        self._supports_reasoning_effort = True
        self._supports_json_mode = True
        self._last_capability_key: tuple[str, str] | None = None
        self._model_capabilities: dict[tuple[str, str], dict[str, bool]] = get_shared_model_capabilities()
        self._model_cooldowns: dict[str, float] = get_shared_model_cooldowns()
        self.max_consecutive_empty_turns = max(2, int(max_consecutive_empty_turns))
        self._empty_retry_level: int = 0
        self._last_completion_tokens: int = 0
        self.transport = VisionTransport(stream=stream_http, timeout_s=request_timeout_s or (7.5 if realtime else 60))
        self.trace_fn = trace_fn
        self.audio_source = audio_source
        self._cancel = asyncio.Event()
        self._use_fast_ocr = use_fast_ocr
        self.conversation_mode = conversation_mode if conversation_mode in ("prefix_cache", "single_turn") else "prefix_cache"
        self.max_in_prefix_images = max(1, int(max_in_prefix_images))
        self.max_prefix_turns = max(2, int(max_prefix_turns))
        self.smart_reflect = bool(smart_reflect)
        self.context_digest_fn = context_digest_fn
        self.audio_context_fn = audio_context_fn or getattr(audio_source, "recent_transcript", None)
        self.coordinate_grid = coordinate_grid
        self.enable_visual_stream = bool(enable_visual_stream)
        self.guard_session_chrome = bool(guard_session_chrome)
        self._visual_stream: VisualEventStream | None = None
        self.working_memory: dict[str, Any] = {}
        self.visual_memory: VisualMemoryBank = VisualMemoryBank(max_items=visual_memory_max_items)
        self._pending_visual_recall: list[str] | None = None
        self._last_delivered_recall_keys: tuple[str, ...] = ()
        self._last_ungridded_jpeg: bytes = b""
        self._memory_goal: str = ""
        self._seen_audio_lines: set[str] = set()
        self.last_telemetry: dict[str, Any] = {}
        self.instant = InstantCommandRouter()
        self.actor = FastActor(
            client,
            overlay=overlay,
            safety=self.safety,
            pointing_url=pointing_url,
            pointing_model=pointing_model,
            http_client=http_client,
            use_fast_ocr=use_fast_ocr,
            takeover_policy=takeover_policy,
            verify_effects=verify_effects,
            privacy_masking=privacy_masking,
            guard_session_chrome=guard_session_chrome,
            audio_source=audio_source,
            classifier_fn=self._quick_classify_image,
        )

    def _resolve_system_prompt(self, *, goal: str, mode: str, digest: str) -> tuple[str, list[str]]:
        if self.prompt_profile == "legacy":
            from .prompt_profiles_arena import CHUNK_SYSTEM_PROMPT, LIVE_PROMPT, REACTION_PROMPT

            return (LIVE_PROMPT if self.realtime else CHUNK_SYSTEM_PROMPT) + REACTION_PROMPT, ["legacy"]
        win_title = ""
        hypr = getattr(self.client, "hypr", None)
        if hypr is not None and getattr(hypr, "available", False):
            with contextlib.suppress(Exception):
                aw = hypr.active_window()
                if isinstance(aw, dict):
                    win_title = f"{aw.get('class', '')} {aw.get('title', '')}".strip()
        if self.prompt_profile == "realtime-bench":
            eff_profile: PromptProfile = "realtime-bench"
        elif self.profile == "desktop":
            eff_profile = "desktop"
        else:
            eff_profile = "auto"
        safe_win_title = _wrap_untrusted_text(win_title) if win_title else ""
        return build_desktop_system_prompt(
            goal=goal,
            window_title=safe_win_title,
            digest=digest,
            mode=mode,
            profile=eff_profile,
            realtime=(self.prompt_profile == "realtime-bench" and self.realtime),
        )

    async def _handle_thought_speculation(self, chunk: str, digest: str) -> None:
        spec = self.thought_speculator
        if spec is None or not chunk:
            return
        hints = spec.push_thought(chunk, digest=digest)
        for h in hints:
            if getattr(h, "kind", "") == "pre_glide" and self.overlay is not None:
                with contextlib.suppress(Exception):
                    await self.overlay.cursor(float(h.x), float(h.y))

    async def aclose(self) -> None:
        if self._warm_pool is not None:
            await self._warm_pool.close_all()
        if self._session is not None:
            await self._session.aclose()
            self._session = None

    async def _quick_classify_image(self, jpeg_bytes: bytes, prompt: str) -> dict[str, Any] | None:
        """Fast single-frame semantic JSON classification for async reactive cue controllers."""
        endpoint = normalize_pointing_url(self.planner_url) if self.planner_url else ""
        if not endpoint or not jpeg_bytes:
            return None
        ep_ok, _ep_err = validate_api_endpoint(endpoint, self.allowed_api_hosts)
        if not ep_ok:
            return None
        parsed_ep = urlparse(endpoint)
        ep_host = (parsed_ep.hostname or "").lower()
        if self.planner_api_key and parsed_ep.scheme.lower() == "http" and not is_loopback_host(ep_host):
            return None
        http = self._session or self._http_client
        if http is None:
            return None
        now_t = time.monotonic()
        model_chain = [self.planner_model or "qwen3-vl:2b-instruct"] + [
            m for m in self.planner_fallback_models if m != self.planner_model
        ]
        ready = [m for m in model_chain if self._model_cooldowns.get(m, 0.0) <= now_t]
        ordered = ready if ready else model_chain
        img_uri = "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode("ascii")
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.planner_api_key:
            headers["Authorization"] = f"Bearer {self.planner_api_key}"
        for attempt_i, m in enumerate(ordered[:4]):
            cap_entry = self._model_capabilities.setdefault(
                (endpoint, m), {"reasoning_effort": True, "json_mode": True}
            )
            payload: dict[str, Any] = {
                "model": m,
                "temperature": 0.0,
                "max_tokens": 128,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": img_uri}},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
            }
            if cap_entry["reasoning_effort"]:
                payload["reasoning_effort"] = "none"
            if cap_entry["json_mode"]:
                payload["response_format"] = {"type": "json_object"}
            try:
                resp = None
                data: dict[str, Any] = {}
                for _strip_try in range(3):
                    resp, data = await asyncio.wait_for(
                        self.transport.send(http, endpoint, headers, payload),
                        timeout=3.0,
                    )
                    if resp.status_code == 400:
                        from .retry_utils import strip_optional_param_on_400

                        stripped_cap = strip_optional_param_on_400(payload, cap_entry, getattr(resp, "text", ""))
                        if stripped_cap is not None:
                            continue
                    break
                if resp is None:
                    continue
                if resp.status_code == 429:
                    self._model_cooldowns[m] = time.monotonic() + clamp_rate_limit_cooldown(
                        _parse_retry_after(resp.headers.get("retry-after"))
                    )
                    continue
                if resp.status_code in (500, 502, 503, 504):
                    self._model_cooldowns[m] = time.monotonic() + clamp_transient_cooldown(
                        _parse_retry_after(resp.headers.get("retry-after"))
                    )
                    if attempt_i < 2:
                        await asyncio.sleep(0.08)
                    continue
                if resp.is_error:
                    continue
                raw = _extract_text_from_content(data["choices"][0]["message"]["content"])
                return _extract_json_object(raw)
            except Exception as exc:
                _log.debug("ignored fallback error in chunk_planner._quick_classify_image: %s", exc)
                continue
        return None

    async def __aenter__(self) -> ChunkPlanner:
        """Keep a shared connection pool warm across execute calls and actor chunks."""
        if self._session is not None:
            raise RuntimeError("Planner session already open")
        self._session = self._http_client or pooled_client()
        self.actor._http_client = self._session
        # Pre-warm TLS connection to planner origin so Turn 1 never pays a cold handshake stall
        if self.planner_url and self._http_client is None:
            try:
                from urllib.parse import urlsplit

                parts = urlsplit(str(self.planner_url))
                if parts.scheme in ("http", "https") and parts.netloc:
                    await asyncio.wait_for(self._session.head(f"{parts.scheme}://{parts.netloc}/"), timeout=1.5)
            except Exception as exc:
                _log.debug("ignored fallback error in chunk_planner.__aenter__: %s", exc)
                pass
        return self

    async def __aexit__(self, *exc: object) -> None:
        session, self._session = self._session, None
        self.actor._http_client = self._http_client
        if session is not None and session is not self._http_client:
            await session.aclose()

    def _trace(self, event: str, **values: Any) -> None:
        if self.trace_fn is not None:
            self.trace_fn({"event": event, "at_ms": round(monotonic_ms(), 2), **values})

    def reset_memory(self) -> None:
        """Clear pinned structured working memory and pinned visual episodic memory."""
        self.working_memory.clear()
        self.visual_memory.clear()
        self._pending_visual_recall = None
        self._last_delivered_recall_keys = ()
        self._last_ungridded_jpeg = b""
        self._memory_goal = ""
        self._seen_audio_lines.clear()

    def _apply_memory_updates(
        self,
        plan_obj: dict[str, Any],
        *,
        source_jpeg: bytes | None = None,
    ) -> None:
        """Apply optional memory_set / memory_delete / memory_pin_crop / memory_recall updates."""
        apply_memory_updates(self, plan_obj, source_jpeg=source_jpeg)

    def _has_fresh_pending_visual_recall(self) -> bool:
        """True only when pending recall resolves to pinned items different from the previous turn's sheet."""
        return has_fresh_pending_visual_recall(self)

    def _format_working_memory(self) -> str:
        return format_working_memory(self)

    def _prepare_visual_memory_payload(self) -> tuple[bytes, str]:
        """Return (recall_sheet_jpeg, description_lines) for active/requested pinned visual crops."""
        return prepare_visual_memory_payload(self)

    def _recent_speech_onsets(self) -> list[tuple[float, float, str]]:
        """Return recent (perf_mono_ms, age_s, text) tuples from audio_source for audio-visual alignment."""
        return recent_speech_onsets(self)

    def _pop_transient_strip(
        self,
        current_jpeg: bytes,
        *,
        speech_onsets: list[tuple[float, float, str]] | None = None,
    ) -> tuple[bytes, list[tuple[int, float, str]]]:
        return pop_transient_strip(self, current_jpeg, speech_onsets=speech_onsets)

    def steer(self, message: str) -> None:
        self.actor.steer(message)

    def abort(self) -> None:
        self._cancel.set()
        self.actor.abort()

    async def _preview_steps_without_acting(
        self,
        steps: list[ActorStep],
        *,
        mode: str,
        reply: str,
        region: tuple[int, int, int, int] | None,
        http: httpx.AsyncClient,
        hover_clear_timeout_s: float = 0.0,
    ) -> tuple[int, int, int, list[list[float]], list[list[float]]]:
        """Locate targets and draw Glass HUD highlights/arrows/cards with ZERO mouse/keyboard mutations."""
        targets: list[str] = []
        for st in steps:
            if st.kind in ("click", "select_option", "track_object") and st.target and st.target.strip().lower() not in ("@auto", "auto"):
                targets.append(st.target)
            elif st.kind == "click_many":
                targets.extend(st.targets)
            elif st.kind in ("fill_many", "fill_cells"):
                targets.extend(lbl for lbl, _ in st.fields)
            elif st.kind == "drag":
                if st.target:
                    targets.append(st.target)
                if st.drag_to:
                    targets.append(st.drag_to)
            elif st.kind == "drag_many":
                for src_lbl, dst_lbl in st.drags:
                    targets.extend([src_lbl, dst_lbl])
            elif st.kind == "annotate" and self.overlay is not None and st.card_rect is not None:
                await self.overlay.card(*st.card_rect, st.text)

        ocr_hits = 0
        vlm_calls = 0
        kv_hits = 0
        drawn_boxes: list[list[float]] = []
        drawn_arrows: list[list[float]] = []
        if targets:
            jpeg = await self.actor._capture_masked(region=region)
            res_list, ocr_hits, vlm_calls, kv_hits = await self.actor._locate_batch(
                jpeg, targets, http, region=region,
            )
            if self.overlay is not None:
                color = "amber" if mode == "dry_run" else "cyan"
                first_box: tuple[float, float, float, float] | None = None
                for lbl, r in zip(targets, res_list, strict=True):
                    if r is not None and r.status == "found":
                        sbox = self.actor._bbox_to_screen(r.bbox, region)
                        if sbox is not None:
                            drawn_boxes.append([sbox[0], sbox[1], sbox[2], sbox[3]])
                            if first_box is None:
                                first_box = sbox
                            prefix = "DRY-RUN" if mode == "dry_run" else "GUIDE"
                            await self.overlay.box(*sbox, color=color, label=f"{prefix}: {lbl}")
                        if r.point is not None:
                            sx, sy = self.actor._norm_to_screen(r.point, region)
                            await self.overlay.cursor(sx, sy)
                if mode == "guide" and first_box is not None:
                    cx = max(20.0, min(self.actor.display_size[0] - 360.0, first_box[2] + 36.0))
                    cy = max(60.0, min(self.actor.display_size[1] - 120.0, first_box[1]))
                    if reply:
                        await self.overlay.card(cx, cy, 340, 92, reply)
                    # OpenAI-Seatbox-style directional pointer arrow from callout to target box
                    ax1 = cx - 6.0 if cx > first_box[2] else cx + 346.0
                    ay1 = cy + 28.0
                    ax2 = first_box[2] + 4.0 if cx > first_box[2] else first_box[0] - 4.0
                    ay2 = 0.5 * (first_box[1] + first_box[3])
                    drawn_arrows.append([ax1, ay1, ax2, ay2])
                    if hasattr(self.overlay, "arrow"):
                        await self.overlay.arrow(ax1, ay1, ax2, ay2, color="white")

        if self.overlay is not None:
            label = f"Dry-run ({len(steps)} steps, 0 clicks)" if mode == "dry_run" else f"Guide: {reply or 'highlighted'}"
            await self.overlay.status("done", label)

        # Guide-mode hover-to-clear ergonomics (DeskDive #211): clear boxes once user points inside a box
        if mode == "guide" and hover_clear_timeout_s > 0 and drawn_boxes and self.overlay is not None:
            await self.watch_guide_hover_clear(drawn_boxes, timeout_s=hover_clear_timeout_s)

        return ocr_hits, vlm_calls, kv_hits, drawn_boxes, drawn_arrows

    async def watch_guide_hover_clear(
        self,
        boxes: list[list[float]],
        *,
        timeout_s: float = 8.0,
        poll_interval_s: float = 0.08,
    ) -> bool:
        """Auto-clear guide overlay once the user moves their pointer inside any highlighted box (DeskDive #211)."""
        hypr = getattr(self.client, "hypr", None)
        if not boxes or self.overlay is None or hypr is None or not getattr(hypr, "available", False):
            return False
        deadline = asyncio.get_running_loop().time() + max(0.1, float(timeout_s))
        while asyncio.get_running_loop().time() < deadline:
            if self.actor._check_external_abort():
                await self.overlay.clear()
                return True
            pos = hypr.cursor_pos()
            if pos is not None:
                px, py = float(pos[0]), float(pos[1])
                if any(b[0] <= px <= b[2] and b[1] <= py <= b[3] for b in boxes):
                    await self.overlay.clear()
                    return True
            await asyncio.sleep(max(0.02, poll_interval_s))
        return False

    async def _collect_context_digest(self, region: tuple[int, int, int, int] | None) -> str:
        """Optionally collect compact structured CDP/AT-SPI context for the planner (capped to 1800 chars)."""
        return await collect_context_digest(self, region)

    async def _collect_audio_context(self) -> str:
        """Optionally collect recent live desktop/seat audio transcript (capped to 1200 chars)."""
        return await collect_audio_context(self)

    def _render_app_memory_block(self, goal: str, *, digest: str = "") -> str:
        """Render optional bounded AppMemoryStore hint block (<250 tokens)."""
        return render_app_memory_block(self, goal, digest=digest)

    @staticmethod
    def _infer_app_class(digest: str) -> str:
        return infer_app_class(digest)

    async def _plan_chunk_with_cli(
        self,
        cli_name: str,
        cli_path: str,
        goal: str,
        *,
        mode: str,
        region: tuple[int, int, int, int] | None,
        history: list[str],
        digest: str = "",
        reflection_hint: str = "",
    ) -> tuple[dict[str, Any] | None, str, bool]:
        """Zero-API-key planner delegating to local authenticated claude/codex/opencode/agy CLI (DeskDive #307)."""
        return await plan_chunk_with_cli(
            self, cli_name, cli_path, goal,
            mode=mode, region=region, history=history,
            digest=digest, reflection_hint=reflection_hint,
        )

    async def _plan_chunk_with_llm(
        self,
        goal: str,
        *,
        mode: str,
        region: tuple[int, int, int, int] | None,
        history: list[str],
        http: httpx.AsyncClient,
        messages: list[dict[str, Any]] | None = None,
        round_num: int = 1,
        last_feedback: str = "",
        reflection_hint: str = "",
    ) -> tuple[dict[str, Any] | None, str, str, int, int, bool]:
        return await plan_chunk_with_llm(
            self, goal,
            mode=mode, region=region, history=history, http=http,
            messages=messages, round_num=round_num,
            last_feedback=last_feedback, reflection_hint=reflection_hint,
            detect_cli_planner_fn=detect_cli_planner,
            prune_prefix_messages_fn=prune_prefix_messages,
            turn1_checklist="",
        )

    async def execute(
        self,
        instruction: str,
        *,
        mode: str = "live",  # "live" | "dry_run" | "guide"
        region: tuple[int, int, int, int] | None = None,
        max_rounds: int = 16,
        hover_clear_timeout_s: float = 0.0,
    ) -> DoResult:
        """Execute any natural-language instruction via Tier-0 1ms grammar -> Tier-1 Split-Brain ChunkPlanner."""
        t0 = monotonic_ms()
        eff_mode = mode if mode in ("live", "dry_run", "guide") else "live"
        self._cancel.clear()
        own_http = self._session is None and self._http_client is None
        http = self._session or self._http_client or pooled_client()
        self.actor._http_client = http
        try:
            # Tier 0: <1 ms deterministic instant command grammar (ZERO LLM calls, £0)
            plan = self.instant.parse(instruction, region=region)
            if plan.matched:
                described = describe_plan(plan)
                if eff_mode in ("dry_run", "guide"):
                    ocr_h, vlm_c, kv_h, g_boxes, g_arrows = await self._preview_steps_without_acting(
                        plan.steps, mode=eff_mode, reply=plan.summary, region=region, http=http,
                        hover_clear_timeout_s=hover_clear_timeout_s,
                    )
                    return DoResult(
                        ok=True,
                        status="dry_run" if eff_mode == "dry_run" else "guided",
                        mode=eff_mode,
                        route="instant_local",
                        reply=plan.summary,
                        total_ms=round(monotonic_ms() - t0, 2),
                        planner_calls=0,
                        clicks_executed=0,
                        fast_ocr_hits=ocr_h,
                        vlm_calls=vlm_c,
                        kv_cache_hits=kv_h,
                        conversation_mode=self.conversation_mode,
                        planned_steps=described,
                        guide_boxes=g_boxes,
                        guide_arrows=g_arrows,
                    )

                if plan.focus_target:
                    hypr = getattr(self.client, "hypr", None)
                    if hypr is not None and hypr.available:
                        win = hypr.find_window(window=plan.focus_target)
                        if not win:
                            return DoResult(
                                ok=False,
                                status="error",
                                mode=eff_mode,
                                route="instant_local",
                                error=f"window_not_found:{plan.focus_target}",
                                total_ms=round(monotonic_ms() - t0, 2),
                                conversation_mode=self.conversation_mode,
                                planned_steps=described,
                            )
                        hypr.focus_window(address=win.get("address"))
                        if self.overlay is not None:
                            await self.overlay.status("done", f"Focused {win.get('class') or plan.focus_target}")
                        return DoResult(
                            ok=True,
                            status="completed",
                            mode=eff_mode,
                            route="instant_local",
                            reply=f"Focused {win.get('title') or plan.focus_target}",
                            total_ms=round(monotonic_ms() - t0, 2),
                            conversation_mode=self.conversation_mode,
                            planned_steps=described,
                        )
                    return DoResult(
                        ok=False,
                        status="unavailable",
                        mode=eff_mode,
                        route="instant_local",
                        error="hyprland_ipc_unavailable",
                        total_ms=round(monotonic_ms() - t0, 2),
                        conversation_mode=self.conversation_mode,
                        planned_steps=described,
                    )

                res: ActorRunResult = await self.actor.run_chunk(plan.steps)
                return DoResult(
                    ok=res.ok,
                    status=res.status,
                    mode=eff_mode,
                    route="instant_local",
                    reply=plan.summary,
                    total_ms=round(monotonic_ms() - t0, 2),
                    planner_calls=0,
                    clicks_executed=res.clicks_executed,
                    fast_ocr_hits=res.fast_ocr_hits,
                    vlm_calls=res.vlm_calls,
                    kv_cache_hits=res.kv_cache_hits,
                    conversation_mode=self.conversation_mode,
                    planned_steps=described,
                    review_prompt=res.review_prompt,
                    takeover=res.takeover,
                    effect_warnings=res.effect_warnings,
                )

            # Tier 1: Split-brain multi-step chunk planner (prefix_cache rolling context + smart reflection)
            if self._memory_goal and self._memory_goal != instruction:
                self.reset_memory()
            self._memory_goal = instruction
            self.actor._active_goal = instruction

            if self.enable_visual_stream and hasattr(self.client, "capture"):
                self._visual_stream = VisualEventStream(
                    self.client,
                    overlay=self.overlay,
                    region=self.actor._resolve_effective_region(region),
                    mask_fn=self.actor._apply_privacy_mask,
                )
                await self._visual_stream.start()

            history: list[str] = []
            conv_messages: list[dict[str, Any]] = []
            total_clicks = 0
            total_ocr = 0
            total_vlm = 0
            total_kv = 0
            total_ptoks = 0
            total_ctoks = 0
            total_out_toks = 0
            planner_calls = 0
            rounds_exec = 0
            reflect_triggers = 0
            transient_strips = 0
            stall_count = 0
            consecutive_empty_turns = 0
            total_empty_turns = 0
            self._empty_retry_level = 0
            last_step_sig = ""
            last_feedback = ""
            pending_reflect = ""
            all_planned: list[dict[str, Any]] = []
            all_warnings: list[dict[str, Any]] = []
            last_reply = ""
            route_used = "chunk_planner"

            def _hit_rate() -> float:
                return round(total_ctoks / total_ptoks, 4) if total_ptoks > 0 else 0.0

            def _sync_telemetry() -> None:
                self.last_telemetry = {
                    "route": route_used,
                    "planner_calls": planner_calls,
                    "rounds_executed": rounds_exec,
                    "clicks_executed": total_clicks,
                    "fast_ocr_hits": total_ocr,
                    "vlm_calls": total_vlm,
                    "kv_cache_hits": total_kv,
                    "prompt_tokens": total_ptoks,
                    "cached_prompt_tokens": total_ctoks,
                    "completion_tokens": total_out_toks,
                    "kv_cache_hit_rate": _hit_rate(),
                    "reflection_triggers": reflect_triggers,
                    "consecutive_empty_turns": consecutive_empty_turns,
                    "total_empty_turns": total_empty_turns,
                    "transient_strips_attached": transient_strips,
                    "working_memory_keys": len(self.working_memory),
                    "visual_memory_keys": len(self.visual_memory),
                    "conversation_mode": self.conversation_mode,
                    "planned_steps_count": len(all_planned),
                }

            for rnd in range(1, max(1, max_rounds) + 1):
                rounds_exec = rnd
                if self.overlay is not None:
                    await self.overlay.status("working", f"Planning chunk {rnd}: {instruction[:48]}")
                if self._visual_stream is not None:
                    self._visual_stream.resume()
                turn_start = monotonic_ms()
                plan_obj, err, route_used, ptoks, ctoks, had_strip = await self._plan_chunk_with_llm(
                    instruction,
                    mode=eff_mode,
                    region=region,
                    history=history,
                    http=http,
                    messages=conv_messages if self.conversation_mode == "prefix_cache" else None,
                    round_num=rnd,
                    last_feedback=last_feedback,
                    reflection_hint=pending_reflect,
                )
                pending_reflect = ""
                planner_calls += 1
                total_ptoks += ptoks
                total_ctoks += ctoks
                total_out_toks += int(self._last_completion_tokens)
                if had_strip:
                    transient_strips += 1
                _sync_telemetry()
                _plan_raw_steps_cand = (plan_obj or {}).get("steps")
                _plan_raw_steps: list[Any] = _plan_raw_steps_cand if isinstance(_plan_raw_steps_cand, list) else []
                _plan_done = bool((plan_obj or {}).get("done")) if plan_obj is not None else False
                _parsed_steps_for_trace: list[ActorStep] | None = None
                _parse_failed_for_trace = False
                if plan_obj is not None:
                    try:
                        _parsed_steps_for_trace = _parse_steps_list(_plan_raw_steps, region)
                    except (TypeError, ValueError, OverflowError):
                        _parsed_steps_for_trace = []
                        _parse_failed_for_trace = True
                _empty_steps_norm = _parsed_steps_for_trace is not None and len(_parsed_steps_for_trace) == 0
                _is_empty_nondone = (_empty_steps_norm and not _plan_done) or _parse_failed_for_trace
                self._trace("plan", latency_ms=round(monotonic_ms() - turn_start, 2),
                            round=rnd, route=route_used, ok=plan_obj is not None,
                            done=_plan_done, empty_steps=_empty_steps_norm,
                            completion_tokens=total_out_toks,
                            consecutive_empty_turns=(
                                consecutive_empty_turns + 1 if (_is_empty_nondone and not self.realtime) else 0
                            ),
                            total_empty_turns=(
                                total_empty_turns + 1 if (_is_empty_nondone and not self.realtime) else total_empty_turns
                            ),
                            kinds=[str(s.get("kind", "")) for s in _plan_raw_steps if isinstance(s, dict)])
                if self._cancel.is_set():
                    return DoResult(ok=False, status="aborted", mode=eff_mode, route=route_used,
                                    total_ms=round(monotonic_ms() - t0, 2))
                if plan_obj is None:
                    return DoResult(
                        ok=False,
                        status="unavailable" if err.startswith("no_planner_configured") else "error",
                        mode=eff_mode,
                        route=route_used,
                        total_ms=round(monotonic_ms() - t0, 2),
                        planner_calls=planner_calls,
                        clicks_executed=total_clicks,
                        fast_ocr_hits=total_ocr,
                        vlm_calls=total_vlm,
                        kv_cache_hits=total_kv,
                        conversation_mode=self.conversation_mode,
                        rounds_executed=rounds_exec,
                        prompt_tokens=total_ptoks,
                        cached_prompt_tokens=total_ctoks,
                        completion_tokens=total_out_toks,
                        kv_cache_hit_rate=_hit_rate(),
                        warm_cli_hit=bool(self._last_warm_meta.get("warm_cli_hit", False)),
                        compaction_rollover_ms=float(self._last_warm_meta.get("compaction_rollover_ms", 0.0)),
                        thinking_ms=float(self._last_warm_meta.get("thinking_ms", 0.0)),
                        first_action_ms=float(self._last_warm_meta.get("first_action_ms", 0.0)),
                        prompt_addenda=list(self._last_warm_meta.get("prompt_addenda") or []),
                        reflection_triggers=reflect_triggers,
                        transient_strips_attached=transient_strips,
                        working_memory=dict(self.working_memory),
                        planned_steps=all_planned,
                        effect_warnings=all_warnings,
                        error=err,
                    )

                self._apply_memory_updates(plan_obj, source_jpeg=self._last_ungridded_jpeg)
                _sync_telemetry()
                last_reply = str(plan_obj.get("reply") or "")
                raw_steps_cand = plan_obj.get("steps")
                raw_steps: list[Any] = raw_steps_cand if isinstance(raw_steps_cand, list) else []
                try:
                    steps = _parse_steps_list(raw_steps, region)
                except (TypeError, ValueError, OverflowError):
                    if not self.realtime:
                        consecutive_empty_turns += 1
                        total_empty_turns += 1
                        self._empty_retry_level = consecutive_empty_turns
                        reflect_triggers += 1
                        _drop_last_empty_turn(conv_messages)
                        _sync_telemetry()
                        if consecutive_empty_turns >= self.max_consecutive_empty_turns:
                            err_msg = (
                                f"empty_plan_loop: {consecutive_empty_turns} consecutive invalid/empty turns "
                                f"(total_empty={total_empty_turns})"
                            )
                            if self.overlay is not None:
                                await self.overlay.status("error", err_msg)
                            return DoResult(
                                ok=False,
                                status="empty_plan_loop",
                                error=err_msg,
                                mode=eff_mode,
                                route=route_used,
                                reply=last_reply,
                                total_ms=round(monotonic_ms() - t0, 2),
                                planner_calls=planner_calls,
                                clicks_executed=total_clicks,
                                fast_ocr_hits=total_ocr,
                                vlm_calls=total_vlm,
                                kv_cache_hits=total_kv,
                                conversation_mode=self.conversation_mode,
                                rounds_executed=rounds_exec,
                                prompt_tokens=total_ptoks,
                                cached_prompt_tokens=total_ctoks,
                                completion_tokens=total_out_toks,
                                kv_cache_hit_rate=_hit_rate(),
                                reflection_triggers=reflect_triggers,
                                transient_strips_attached=transient_strips,
                                working_memory=dict(self.working_memory),
                                planned_steps=all_planned,
                                effect_warnings=all_warnings,
                                profile=self.profile,
                            )
                        pending_reflect = (
                            "Previous turn had invalid action fields. Return valid JSON steps "
                            "with numeric coordinates and required parameters."
                        )
                    last_feedback = "Invalid action fields. Check numeric types and required parameters."
                    continue
                all_planned.extend(s for s in raw_steps if isinstance(s, dict))

                only_wait_settle = bool(steps) and all(s.kind == "wait_settle" for s in steps)
                if bool(plan_obj.get("done")) or (steps and not only_wait_settle):
                    consecutive_empty_turns = 0
                    self._empty_retry_level = 0
                    _sync_telemetry()

                if bool(plan_obj.get("done")) and not steps:
                    if self.overlay is not None:
                        await self.overlay.status("done", last_reply or "Done")
                    return DoResult(
                        ok=True,
                        status="completed" if eff_mode == "live" else ("dry_run" if eff_mode == "dry_run" else "guided"),
                        mode=eff_mode,
                        route=route_used,
                        reply=last_reply,
                        total_ms=round(monotonic_ms() - t0, 2),
                        planner_calls=planner_calls,
                        clicks_executed=total_clicks,
                        fast_ocr_hits=total_ocr,
                        vlm_calls=total_vlm,
                        kv_cache_hits=total_kv,
                        conversation_mode=self.conversation_mode,
                        rounds_executed=rounds_exec,
                        prompt_tokens=total_ptoks,
                        cached_prompt_tokens=total_ctoks,
                        completion_tokens=total_out_toks,
                        kv_cache_hit_rate=_hit_rate(),
                        warm_cli_hit=bool(self._last_warm_meta.get("warm_cli_hit", False)),
                        compaction_rollover_ms=float(self._last_warm_meta.get("compaction_rollover_ms", 0.0)),
                        thinking_ms=float(self._last_warm_meta.get("thinking_ms", 0.0)),
                        first_action_ms=float(self._last_warm_meta.get("first_action_ms", 0.0)),
                        prompt_addenda=list(self._last_warm_meta.get("prompt_addenda") or []),
                        reflection_triggers=reflect_triggers,
                        transient_strips_attached=transient_strips,
                        working_memory=dict(self.working_memory),
                        planned_steps=all_planned,
                        effect_warnings=all_warnings,
                    )

                if eff_mode in ("dry_run", "guide"):
                    ocr_h, vlm_c, kv_h, g_boxes, g_arrows = await self._preview_steps_without_acting(
                        steps, mode=eff_mode, reply=last_reply, region=region, http=http,
                        hover_clear_timeout_s=hover_clear_timeout_s,
                    )
                    total_ocr += ocr_h
                    total_vlm += vlm_c
                    total_kv += kv_h
                    return DoResult(
                        ok=True,
                        status="dry_run" if eff_mode == "dry_run" else "guided",
                        mode=eff_mode,
                        route=route_used,
                        reply=last_reply,
                        total_ms=round(monotonic_ms() - t0, 2),
                        planner_calls=planner_calls,
                        clicks_executed=0,
                        fast_ocr_hits=total_ocr,
                        vlm_calls=total_vlm,
                        kv_cache_hits=total_kv,
                        conversation_mode=self.conversation_mode,
                        rounds_executed=rounds_exec,
                        prompt_tokens=total_ptoks,
                        cached_prompt_tokens=total_ctoks,
                        completion_tokens=total_out_toks,
                        kv_cache_hit_rate=_hit_rate(),
                        warm_cli_hit=bool(self._last_warm_meta.get("warm_cli_hit", False)),
                        compaction_rollover_ms=float(self._last_warm_meta.get("compaction_rollover_ms", 0.0)),
                        thinking_ms=float(self._last_warm_meta.get("thinking_ms", 0.0)),
                        first_action_ms=float(self._last_warm_meta.get("first_action_ms", 0.0)),
                        prompt_addenda=list(self._last_warm_meta.get("prompt_addenda") or []),
                        reflection_triggers=reflect_triggers,
                        transient_strips_attached=transient_strips,
                        working_memory=dict(self.working_memory),
                        planned_steps=all_planned,
                        guide_boxes=g_boxes,
                        guide_arrows=g_arrows,
                    )

                if not steps and not bool(plan_obj.get("done")) and not self.realtime and not self._has_fresh_pending_visual_recall():
                    consecutive_empty_turns += 1
                    total_empty_turns += 1
                    self._empty_retry_level = consecutive_empty_turns
                    stall_count += 1
                    reflect_triggers += 1
                    _drop_last_empty_turn(conv_messages)
                    _sync_telemetry()
                    last_feedback = (
                        f"status=empty_plan, clicks=0 (empty turn #{consecutive_empty_turns}/"
                        f"{self.max_consecutive_empty_turns} with done=false)"
                    )
                    history.append(f"Round {rnd} {last_feedback}")
                    if consecutive_empty_turns >= self.max_consecutive_empty_turns:
                        err_msg = (
                            f"empty_plan_loop: {consecutive_empty_turns} consecutive empty non-done turns "
                            f"(total_empty={total_empty_turns})"
                        )
                        if self.overlay is not None:
                            await self.overlay.status("error", err_msg)
                        return DoResult(
                            ok=False,
                            status="empty_plan_loop",
                            error=err_msg,
                            mode=eff_mode,
                            route=route_used,
                            reply=last_reply,
                            total_ms=round(monotonic_ms() - t0, 2),
                            planner_calls=planner_calls,
                            clicks_executed=total_clicks,
                            fast_ocr_hits=total_ocr,
                            vlm_calls=total_vlm,
                            kv_cache_hits=total_kv,
                            conversation_mode=self.conversation_mode,
                            rounds_executed=rounds_exec,
                            prompt_tokens=total_ptoks,
                            cached_prompt_tokens=total_ctoks,
                            completion_tokens=total_out_toks,
                            kv_cache_hit_rate=_hit_rate(),
                            warm_cli_hit=bool(self._last_warm_meta.get("warm_cli_hit", False)),
                            compaction_rollover_ms=float(self._last_warm_meta.get("compaction_rollover_ms", 0.0)),
                            thinking_ms=float(self._last_warm_meta.get("thinking_ms", 0.0)),
                            first_action_ms=float(self._last_warm_meta.get("first_action_ms", 0.0)),
                            prompt_addenda=list(self._last_warm_meta.get("prompt_addenda") or []),
                            reflection_triggers=reflect_triggers,
                            transient_strips_attached=transient_strips,
                            working_memory=dict(self.working_memory),
                            planned_steps=all_planned,
                            effect_warnings=all_warnings,
                            profile=self.profile,
                            transport=self.transport_kind,
                            capabilities=list(self.capabilities),
                        )
                    if consecutive_empty_turns == 1:
                        pending_reflect = (
                            "Your previous turn returned zero actions (empty 'steps' array) with done=false. "
                            'Return valid JSON matching {"steps":[{"kind":"click","target":"<label or @xy:X,Y>"}],'
                            '"done":false,"reply":"short reason"} using one or more of: '
                            "click, fill_many, select_option, scroll, hotkey, wait_settle; "
                            'or return {"steps":[],"done":true,"reply":"<verification evidence>"} if complete.'
                        )
                    else:
                        pending_reflect = (
                            f"Escalation (consecutive empty turn {consecutive_empty_turns}): "
                            "Your last replies had empty 'steps' arrays with done=false. "
                            'Do NOT return an empty list again. Emit at least one concrete step right now '
                            '(e.g. {"kind":"scroll","scroll_dy":450} or clicking the next visible control), '
                            'or set "done":true ONLY with concrete verification evidence.'
                        )
                    continue

                if not steps and self.realtime and not bool(plan_obj.get("done")) and not self._has_fresh_pending_visual_recall():
                    # Event-driven wait on no-op turns: avoid tight-loop API polling during animations/transitions/partner turns.
                    base_vis = self._visual_stream.events_recorded if self._visual_stream is not None else 0
                    base_aud = (
                        len([e for e in self.audio_source.speech_since(0) if not getattr(e, "partial", False)])
                        if self.audio_source is not None and hasattr(self.audio_source, "speech_since")
                        else 0
                    )
                    wait_start = time.monotonic()
                    min_wait_end = wait_start + 1.2
                    wait_end = wait_start + 6.0
                    while time.monotonic() < wait_end and not self._cancel.is_set():
                        if time.monotonic() >= min_wait_end:
                            if self._visual_stream is not None and (self._visual_stream.events_recorded - base_vis) >= 4:
                                break
                            if (
                                self.audio_source is not None
                                and hasattr(self.audio_source, "speech_since")
                                and len([e for e in self.audio_source.speech_since(0) if not getattr(e, "partial", False)]) > base_aud
                            ):
                                break
                        await asyncio.sleep(0.08)

                if self._visual_stream is not None:
                    self._visual_stream.pause()
                try:
                    run_res = await self.actor.run_chunk(steps)
                finally:
                    if self._visual_stream is not None:
                        self._visual_stream.resume()
                total_clicks += run_res.clicks_executed
                if run_res.clicks_executed > 0 and run_res.status == "completed" and not bool(plan_obj.get("done")):
                    # Give compositor/browser >=1 frame to render UI transitions (e.g. dismissing Start modal)
                    await asyncio.sleep(0.065)
                self._trace("actions", status=run_res.status, clicks=run_res.clicks_executed,
                            steps=[{"kind": o.kind, "elapsed_ms": o.elapsed_ms, "status": o.status,
                                    "metrics": {k: v for k, v in o.detail.items() if isinstance(v, (int, float))}}
                                   for o in run_res.steps])
                total_ocr += run_res.fast_ocr_hits
                total_vlm += run_res.vlm_calls
                total_kv += run_res.kv_cache_hits
                all_warnings.extend(run_res.effect_warnings)
                _sync_telemetry()

                if run_res.status in ("blocked_safety", "aborted", "user_takeover"):
                    return DoResult(
                        ok=False,
                        status=run_res.status,
                        mode=eff_mode,
                        route=route_used,
                        reply=last_reply,
                        total_ms=round(monotonic_ms() - t0, 2),
                        planner_calls=planner_calls,
                        clicks_executed=total_clicks,
                        fast_ocr_hits=total_ocr,
                        vlm_calls=total_vlm,
                        kv_cache_hits=total_kv,
                        conversation_mode=self.conversation_mode,
                        rounds_executed=rounds_exec,
                        prompt_tokens=total_ptoks,
                        cached_prompt_tokens=total_ctoks,
                        completion_tokens=total_out_toks,
                        kv_cache_hit_rate=_hit_rate(),
                        warm_cli_hit=bool(self._last_warm_meta.get("warm_cli_hit", False)),
                        compaction_rollover_ms=float(self._last_warm_meta.get("compaction_rollover_ms", 0.0)),
                        thinking_ms=float(self._last_warm_meta.get("thinking_ms", 0.0)),
                        first_action_ms=float(self._last_warm_meta.get("first_action_ms", 0.0)),
                        prompt_addenda=list(self._last_warm_meta.get("prompt_addenda") or []),
                        reflection_triggers=reflect_triggers,
                        transient_strips_attached=transient_strips,
                        working_memory=dict(self.working_memory),
                        planned_steps=all_planned,
                        review_prompt=run_res.review_prompt,
                        takeover=run_res.takeover,
                        effect_warnings=all_warnings,
                    )
                if run_res.status == "steered":
                    last_feedback = f"Steered by user: {run_res.steering_message}"
                    history.append(f"Round {rnd} steered by user: {run_res.steering_message}")
                    instruction = run_res.steering_message
                    self.actor._active_goal = instruction
                    stall_count = 0
                    continue
                if run_res.ok and bool(plan_obj.get("done")):
                    return DoResult(
                        ok=True,
                        status="completed",
                        mode=eff_mode,
                        route=route_used,
                        reply=last_reply,
                        total_ms=round(monotonic_ms() - t0, 2),
                        planner_calls=planner_calls,
                        clicks_executed=total_clicks,
                        fast_ocr_hits=total_ocr,
                        vlm_calls=total_vlm,
                        kv_cache_hits=total_kv,
                        conversation_mode=self.conversation_mode,
                        rounds_executed=rounds_exec,
                        prompt_tokens=total_ptoks,
                        cached_prompt_tokens=total_ctoks,
                        completion_tokens=total_out_toks,
                        kv_cache_hit_rate=_hit_rate(),
                        warm_cli_hit=bool(self._last_warm_meta.get("warm_cli_hit", False)),
                        compaction_rollover_ms=float(self._last_warm_meta.get("compaction_rollover_ms", 0.0)),
                        thinking_ms=float(self._last_warm_meta.get("thinking_ms", 0.0)),
                        first_action_ms=float(self._last_warm_meta.get("first_action_ms", 0.0)),
                        prompt_addenda=list(self._last_warm_meta.get("prompt_addenda") or []),
                        reflection_triggers=reflect_triggers,
                        transient_strips_attached=transient_strips,
                        working_memory=dict(self.working_memory),
                        planned_steps=all_planned,
                        effect_warnings=all_warnings,
                    )

                # Track stalls for smart reflection without false-triggering on scroll/key steps (MiniSeatbox #100)
                step_sig = json.dumps(raw_steps, sort_keys=True)
                nav_only = bool(steps) and all(st.kind in ("scroll", "key", "hotkey", "wait_settle") for st in steps)
                not_found_targets = [
                    str(o.detail.get("target") or "")
                    for o in run_res.steps
                    if o.status == "not_found"
                ]
                blocked_chrome = [
                    str(o.detail.get("chrome_control") or o.detail.get("target") or "")
                    for o in run_res.steps
                    if o.status == "blocked_chrome"
                ]
                had_problem = (
                    run_res.status == "escalate_planner"
                    or bool(run_res.effect_warnings)
                    or (not nav_only and step_sig == last_step_sig)
                )
                last_step_sig = step_sig
                if had_problem:
                    stall_count += 1
                else:
                    stall_count = 0

                fb_bits = [f"status={run_res.status}", f"clicks={run_res.clicks_executed}"]
                if run_res.steps and run_res.steps[-1].status != "ok":
                    fb_bits.append(f"last action={run_res.steps[-1].kind}:{run_res.steps[-1].status}")
                if not_found_targets:
                    fb_bits.append(f"not_found={not_found_targets}")
                if blocked_chrome:
                    fb_bits.append(
                        f"blocked_chrome_control={blocked_chrome} (do NOT click header/audio/exit chrome unless explicitly asked)"
                    )
                if run_res.effect_warnings:
                    fb_bits.append(f"warnings={len(run_res.effect_warnings)} (no visual change)")
                last_feedback = ", ".join(fb_bits)
                reply_snip = f" reply={last_reply[:600]!r}" if last_reply else ""
                history.append(f"Round {rnd} {last_feedback}{reply_snip}")

                if self.smart_reflect and stall_count >= 2:
                    reflect_triggers += 1
                    pending_reflect = (
                        f"Two consecutive rounds stalled ({last_feedback}). "
                        "Re-read the current screen carefully and pick a different action, scroll, hotkey, or exact visible label."
                    )
                    stall_count = 0

            return DoResult(
                ok=False,
                status="max_rounds",
                error=f"reached max_rounds={max_rounds} without done=true",
                mode=eff_mode,
                route=route_used,
                reply=last_reply,
                total_ms=round(monotonic_ms() - t0, 2),
                planner_calls=planner_calls,
                clicks_executed=total_clicks,
                fast_ocr_hits=total_ocr,
                vlm_calls=total_vlm,
                kv_cache_hits=total_kv,
                conversation_mode=self.conversation_mode,
                rounds_executed=rounds_exec,
                prompt_tokens=total_ptoks,
                cached_prompt_tokens=total_ctoks,
                completion_tokens=total_out_toks,
                kv_cache_hit_rate=_hit_rate(),
                reflection_triggers=reflect_triggers,
                transient_strips_attached=transient_strips,
                working_memory=dict(self.working_memory),
                planned_steps=all_planned,
                effect_warnings=all_warnings,
                profile=self.profile,
                transport=self.transport_kind,
                capabilities=list(self.capabilities),
            )
        finally:
            self._last_ungridded_jpeg = b""
            self._empty_retry_level = 0
            if self._visual_stream is not None:
                with contextlib.suppress(Exception):
                    await self._visual_stream.stop()
                self._visual_stream = None
            if own_http:
                self.actor._http_client = None
                await http.aclose()


def __getattr__(name: str) -> Any:
    # Lazily expose legacy Arena prompt constants so importing chunk_planner never loads Arena prompts.
    if name == "_TURN1_STRATEGY_CHECKLIST":
        from .prompt_profiles_arena import TURN1_STRATEGY_CHECKLIST

        return TURN1_STRATEGY_CHECKLIST
    if name in ("CHUNK_SYSTEM_PROMPT", "LIVE_PROMPT", "REACTION_PROMPT"):
        from . import prompt_profiles_arena

        return getattr(prompt_profiles_arena, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
