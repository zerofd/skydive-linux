"""CLI and HTTP/LLM chunk-planning backend helpers for ChunkPlanner."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable
from urllib.parse import urlparse

import httpx

from .planner_parsing import (
    _compact_prefix_history,
    _extract_json_object,
    _extract_text_from_content,
    detect_cli_planner,
    draw_coordinate_grid,
    extract_usage_tokens,
    prune_prefix_messages,
)
from .planner_transport import ThinkingStallError, ThinkingStallGuard
from .pointing import normalize_pointing_url
from .policy import is_loopback_host, validate_api_endpoint
from .retry_utils import (
    clamp_rate_limit_cooldown,
    clamp_transient_cooldown,
    compute_rate_limit_wait,
    jittered_backoff as _jittered_backoff,
    parse_retry_after as _parse_retry_after,
)
from .safety_guard import wrap_untrusted_screen_text
from .streaming_parser import StepsFirstActionParser
from .timing import monotonic_ms
from .warm_providers import (
    WARM_PROVIDER_ORDER,
    TurnDelta,
    WarmTurnRequest,
    get_warm_provider_pool,
)

if TYPE_CHECKING:
    from .chunk_planner import ChunkPlanner

_log = logging.getLogger(__name__)


def _wrap_untrusted_text(text: str) -> str:
    if not text:
        return ""
    return wrap_untrusted_screen_text(str(text))


async def plan_chunk_with_cli(
    planner: ChunkPlanner,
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
    raw_jpeg = await planner.actor._capture_masked(region=region)
    planner._last_ungridded_jpeg = raw_jpeg
    strip_jpeg, _strip_meta = planner._pop_transient_strip(raw_jpeg, speech_onsets=planner._recent_speech_onsets())
    recall_jpeg, visual_mem_txt = planner._prepare_visual_memory_payload()
    use_grid = (
        planner.coordinate_grid is True
        or (planner.coordinate_grid == "auto" and planner.context_digest_fn is None)
    )
    jpeg = draw_coordinate_grid(raw_jpeg) if use_grid else raw_jpeg
    hist_txt = "\n".join(f"- {h}" for h in history[-8:]) if history else "(none)"
    img_path = ""
    strip_path = ""
    recall_path = ""
    try:
        with tempfile.NamedTemporaryFile(prefix="seatbox-plan-", suffix=".jpg", delete=False) as tf:
            img_path = tf.name
            tf.write(jpeg)
        if strip_jpeg:
            with tempfile.NamedTemporaryFile(prefix="seatbox-strip-", suffix=".jpg", delete=False) as sf:
                strip_path = sf.name
                sf.write(strip_jpeg)
        if recall_jpeg:
            with tempfile.NamedTemporaryFile(prefix="seatbox-recall-", suffix=".jpg", delete=False) as rf:
                recall_path = rf.name
                rf.write(recall_jpeg)
        mem_txt = planner._format_working_memory()
        system_prompt, addenda_names = planner._resolve_system_prompt(goal=goal, mode=mode, digest=digest)
        turn_parts = [
            f"Mode: {mode}\nGoal: {goal}",
            f"Previous rounds:\n{_wrap_untrusted_text(hist_txt) if hist_txt and hist_txt != '(none)' else '(none)'}",
        ]
        if mem_txt:
            turn_parts.append(_wrap_untrusted_text(mem_txt))
        if visual_mem_txt:
            wrapped_vmem = _wrap_untrusted_text(visual_mem_txt)
            if recall_path:
                turn_parts.append(f"[Pinned Visual Memory] (contact sheet path: {recall_path}):\n{wrapped_vmem}")
            else:
                turn_parts.append(f"[Pinned Visual Memory]:\n{wrapped_vmem}")
        if strip_path:
            turn_parts.append(
                f"Recent transient screen changes strip path: {strip_path}\n"
                "(Shows brief flash reveals/overlays captured T-X.Xs before the current screen while the previous turn ran.)"
            )
        if digest:
            turn_parts.append(f"Structured UI digest:\n{_wrap_untrusted_text(digest)}")
        app_mem_txt = planner._render_app_memory_block(goal, digest=digest)
        if app_mem_txt:
            turn_parts.append(_wrap_untrusted_text(app_mem_txt))
        if reflection_hint:
            turn_parts.append(f"Reflection note: {_wrap_untrusted_text(reflection_hint)}")
        turn_parts.append("Inspect the attached screenshot(s) and return ONLY the JSON object.")

        # Phase 1: Warm persistent BYOS CLI session (0ms cold start, cli_isolation, streaming deltas, token/turn rollover)
        can_use_warm = (
            planner.warm_cli
            and cli_name in WARM_PROVIDER_ORDER
            and (planner._warm_pool is not None or (bool(cli_path) and Path(cli_path).is_file()))
        )
        if can_use_warm:
            try:
                pool = planner._warm_pool or get_warm_provider_pool(isolated=planner.cli_isolation)
                if planner.session_store is not None and pool.session_store is None:
                    pool.session_store = planner.session_store
                if planner.profile_store is not None and pool.profile_store is None:
                    pool.profile_store = planner.profile_store
                if planner.profile_name:
                    pool.set_profile(planner.profile_name)
                img_list = [p for p in (img_path, strip_path, recall_path) if p]
                steps_parser = StepsFirstActionParser()
                stall_guard = ThinkingStallGuard(effort=str(planner.reasoning_effort or "low"))
                t_turn = monotonic_ms()
                first_action_ms = 0.0

                async def _on_delta(delta: TurnDelta) -> None:
                    nonlocal first_action_ms
                    if delta.kind == "thought":
                        if planner.thought_speculator is not None:
                            await planner._handle_thought_speculation(delta.text, digest)
                        if stall_guard.observe("thought", delta.text):
                            await pool.cancel_active(cli_name)
                            raise ThinkingStallError(
                                f"ThinkingStall ({stall_guard.thinking_ms:.0f}ms) on {cli_name}"
                            )
                    else:
                        stall_guard.observe("text", delta.text)
                        emitted = steps_parser.feed(delta.text)
                        if emitted and first_action_ms == 0.0:
                            first_action_ms = round(monotonic_ms() - t_turn, 2)

                warm_res = await pool.send_turn(
                    cli_name,
                    WarmTurnRequest(
                        prompt="\n\n".join(turn_parts),
                        system_prompt=system_prompt,
                        image_paths=img_list,
                        model=planner.planner_model,
                        effort=str(planner.reasoning_effort or "low"),
                        new_session=(not history),
                        codex_fast=planner.codex_fast,
                        timeout_s=60.0,
                    ),
                    executable=cli_path,
                    on_delta=_on_delta,
                    turn_summary_hint=goal[:120],
                    session_id=planner.session_id or None,
                    goal_hint=goal[:200],
                )
                planner._last_warm_meta = {
                    "warm_cli_hit": warm_res.warm_session_hit,
                    "compaction_rollover_ms": warm_res.rollover_ms,
                    "thinking_ms": warm_res.thinking_ms,
                    "first_action_ms": first_action_ms or warm_res.first_token_ms,
                    "prompt_addenda": addenda_names,
                    "context_ratio": warm_res.context_ratio,
                    "context_used_tokens": warm_res.context_used_tokens,
                    "context_window_tokens": warm_res.context_window_tokens,
                }
                parsed = _extract_json_object(warm_res.text)
                if parsed is not None:
                    return parsed, "", bool(strip_jpeg)
            except ThinkingStallError as exc:
                return None, f"thinking_stall:{cli_name}:{exc}", bool(strip_jpeg)
            except Exception as exc:
                _log.debug("ignored fallback error in chunk_planner.cli_stream: %s", exc)
                # Cleanly fall back to legacy one-shot CLI invocation if warm transport unavailable
                pass

        parts = [
            system_prompt,
            f"Screen screenshot path: {img_path}",
            *turn_parts,
        ]
        prompt = "\n\n".join(parts)
        fallback_cmd: list[str] | None = None
        if cli_name == "claude":
            cmd = [cli_path, "-p", prompt, "--output-format", "text"]
        elif cli_name == "codex":
            img_args = ["-i", img_path]
            if strip_path:
                img_args += ["-i", strip_path]
            if recall_path:
                img_args += ["-i", recall_path]
            fallback_cmd = [
                cli_path,
                "exec",
                "--skip-git-repo-check",
                "--ephemeral",
                "-s",
                "read-only",
                *img_args,
                "--",
                prompt,
            ]
            cmd = [
                cli_path,
                "exec",
                "--skip-git-repo-check",
                "--ephemeral",
                "-s",
                "read-only",
                *img_args,
                "--ignore-user-config",
                "--ignore-rules",
                "--effort",
                "low",
                "--no-read-memories",
                "--no-subagents",
                "--disable",
                "hooks",
                "--web-search",
                "disabled",
                "-C",
                str(Path(img_path).parent),
                "--",
                prompt,
            ]
        elif cli_name == "agy":
            cmd = [
                cli_path,
                "-p",
                prompt,
                "--output-format",
                "text",
                "--effort",
                "low",
                "--disable-slash-commands",
                "--add-dir",
                str(Path(img_path).parent),
            ]
        else:
            cmd = [cli_path, "run", prompt]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=60.0)
        raw = stdout.decode("utf-8", errors="replace").strip()
        err_raw = stderr.decode("utf-8", errors="replace").strip()
        if proc.returncode != 0 and not raw and fallback_cmd is not None and "unexpected argument" in err_raw.lower():
            proc = await asyncio.create_subprocess_exec(
                *fallback_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=60.0)
            raw = stdout.decode("utf-8", errors="replace").strip()
            err_raw = stderr.decode("utf-8", errors="replace").strip()
        if proc.returncode != 0 and not raw:
            err_s = err_raw[:160]
            return None, f"cli_planner_failed:{cli_name}:{err_s}", bool(strip_jpeg)
        parsed = _extract_json_object(raw)
        if parsed is None:
            return None, f"cli_planner_invalid_json:{cli_name}:{raw[:120]}", bool(strip_jpeg)
        return parsed, "", bool(strip_jpeg)
    except Exception as exc:
        return None, f"cli_planner_error:{cli_name}:{type(exc).__name__}:{exc}", bool(strip_jpeg)
    finally:
        for p in (img_path, strip_path, recall_path):
            if p:
                with contextlib.suppress(OSError):
                    os.unlink(p)


async def plan_chunk_with_llm(
    planner: ChunkPlanner,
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
    detect_cli_planner_fn: Callable[[str], tuple[str, str] | None] | None = None,
    prune_prefix_messages_fn: Callable[..., list[dict[str, Any]]] | None = None,
    turn1_checklist: str = "",
) -> tuple[dict[str, Any] | None, str, str, int, int, bool]:
    detect_fn = detect_cli_planner_fn or detect_cli_planner
    prune_fn = prune_prefix_messages_fn or prune_prefix_messages
    digest = await planner._collect_context_digest(region)
    dsp = getattr(planner.audio_source, "dsp", None)
    if dsp is not None:
        digest = (digest + "\n" + dsp.summary()).strip()
    audio_txt = await planner._collect_audio_context()
    if audio_txt:
        all_lines = [ln.strip() for ln in audio_txt.splitlines() if ln.strip()]
        new_lines = [ln for ln in all_lines if ln not in planner._seen_audio_lines]
        planner._seen_audio_lines.update(all_lines)
        if len(planner._seen_audio_lines) > 256:
            planner._seen_audio_lines = set(all_lines)
        if new_lines:
            audio_block = (
                "[NEW SPOKEN INSTRUCTION — ACT IMMEDIATELY]:\n"
                + "\n".join(new_lines)
                + "\n[Live Audio Transcript]:\n"
                + audio_txt
            )
        else:
            audio_block = f"[Live Audio Transcript]:\n{audio_txt}"
        digest = f"{digest}\n{audio_block}".strip() if digest else audio_block
    endpoint = normalize_pointing_url(planner.planner_url) if planner.planner_url else ""
    if not endpoint:
        cli_hit = detect_fn(planner.planner_cli)
        if cli_hit is not None:
            obj, err, had_strip = await planner._plan_chunk_with_cli(
                cli_hit[0], cli_hit[1], goal,
                mode=mode, region=region, history=history,
                digest=digest, reflection_hint=reflection_hint,
            )
            return obj, err, "cli_planner", 0, 0, had_strip
        return None, "no_planner_configured: set SEATBOX_API_BASE + SEATBOX_MODEL or SEATBOX_PLANNER_CLI=auto", "chunk_planner", 0, 0, False
    model = planner.planner_model or "qwen3-vl:2b-instruct"
    raw_jpeg = await planner.actor._capture_masked(region=region)
    planner._last_ungridded_jpeg = raw_jpeg
    speech_onsets = planner._recent_speech_onsets()
    strip_jpeg, strip_meta = planner._pop_transient_strip(raw_jpeg, speech_onsets=speech_onsets)
    recall_jpeg, visual_mem_txt = planner._prepare_visual_memory_payload()
    planner._trace("observation", jpeg=raw_jpeg, strip=strip_jpeg)
    if strip_meta and speech_onsets:
        # Align each recent utterance with the nearest numbered tile in the attached strip
        align_lines: list[str] = []
        for _ts, age_s, txt in speech_onsets[-4:]:
            best_idx, best_age, _tag = min(strip_meta, key=lambda m: abs(m[1] - age_s))
            if abs(best_age - age_s) <= 4.5:
                align_lines.append(f'T-{age_s:.1f}s (onset at strip #{best_idx}): "{txt}"')
        if align_lines:
            align_block = "[Audio-Visual Timeline Alignment]:\n" + "\n".join(align_lines)
            digest = f"{digest}\n{align_block}".strip() if digest else align_block
    use_grid = (
        planner.coordinate_grid is True
        or (planner.coordinate_grid == "auto" and planner.context_digest_fn is None)
    )
    jpeg = draw_coordinate_grid(raw_jpeg) if use_grid else raw_jpeg
    img_uri = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    strip_uri = (
        "data:image/jpeg;base64," + base64.b64encode(strip_jpeg).decode("ascii")
        if strip_jpeg
        else ""
    )
    recall_uri = (
        "data:image/jpeg;base64," + base64.b64encode(recall_jpeg).decode("ascii")
        if recall_jpeg
        else ""
    )
    recall_img_num = 3 if strip_uri else 2
    ep_ok, ep_err = validate_api_endpoint(endpoint, getattr(planner, "allowed_api_hosts", None))
    if not ep_ok:
        return None, ep_err, "chunk_planner", 0, 0, False
    parsed_ep = urlparse(endpoint)
    ep_host = (parsed_ep.hostname or "").lower()
    if planner.planner_api_key and parsed_ep.scheme.lower() == "http" and not is_loopback_host(ep_host):
        return None, f"insecure_api_endpoint_with_key:{ep_host}", "chunk_planner", 0, 0, False
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if planner.planner_api_key:
        headers["Authorization"] = f"Bearer {planner.planner_api_key}"

    mem_txt = planner._format_working_memory()
    app_mem_txt = planner._render_app_memory_block(goal, digest=digest)
    if app_mem_txt:
        mem_txt = f"{mem_txt}\n\n{app_mem_txt}".strip() if mem_txt else app_mem_txt
    system, addenda_names = planner._resolve_system_prompt(goal=goal, mode=mode, digest=digest)
    planner._last_warm_meta["prompt_addenda"] = addenda_names
    use_prefix = planner.conversation_mode == "prefix_cache" and messages is not None
    appended_user = False
    if use_prefix:
        assert messages is not None
        if not messages:
            messages.append({"role": "system", "content": system})
        turn_lines = [f"Round {round_num} | Mode: {mode}"]
        has_prior_user = any(m.get("role") == "user" for m in messages)
        if round_num == 1 or not has_prior_user:
            turn_lines.append(f"Goal: {goal}")
            if planner.prompt_profile == "realtime-bench":
                if not turn1_checklist:
                    from .prompt_profiles_arena import TURN1_STRATEGY_CHECKLIST

                    turn1_checklist = TURN1_STRATEGY_CHECKLIST
                turn_lines.append(turn1_checklist)
        if mem_txt:
            turn_lines.append(_wrap_untrusted_text(mem_txt))
        if visual_mem_txt:
            wrapped_vmem = _wrap_untrusted_text(visual_mem_txt)
            if recall_uri:
                turn_lines.append(
                    f"[Pinned Visual Memory] (contact sheet attached as image {recall_img_num}):\n{wrapped_vmem}"
                )
            else:
                turn_lines.append(f"[Pinned Visual Memory]:\n{wrapped_vmem}")
        if last_feedback:
            turn_lines.append(f"Previous round outcome: {_wrap_untrusted_text(last_feedback)}")
        if strip_uri:
            turn_lines.append(
                "[Transient screen changes strip attached as image 2: shows brief flash reveals/overlays that appeared T-X.Xs before the current screenshot.]"
            )
        if digest:
            turn_lines.append(f"Structured UI digest:\n{_wrap_untrusted_text(digest)}")
        if reflection_hint:
            turn_lines.append(f"[Reflect] {_wrap_untrusted_text(reflection_hint)}")
        if planner._empty_retry_level >= 2:
            turn_lines.append(
                'REQUIRED: Return JSON with at least 1 concrete step object in "steps" '
                '(e.g. {"steps":[{"kind":"scroll","scroll_dy":450}],"done":false,"reply":"scrolling to inspect"}) '
                'OR set "done":true ONLY if every goal requirement is verified complete on screen.'
            )
        turn_lines.append("Return ONLY valid JSON for the next chunk.")
        user_content: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": img_uri}}]
        if strip_uri:
            user_content.append({"type": "image_url", "image_url": {"url": strip_uri}})
        if recall_uri:
            user_content.append({"type": "image_url", "image_url": {"url": recall_uri}})
        user_content.append({"type": "text", "text": "\n".join(turn_lines)})
        messages.append({"role": "user", "content": user_content})
        appended_user = True
        outbound_messages = prune_fn(
            messages,
            max_in_prefix_images=planner.max_in_prefix_images,
            max_prefix_turns=planner.max_prefix_turns,
        )
    else:
        hist_txt = "\n".join(f"- {h}" for h in history[-4:]) if history else "(none)"
        parts = [
            f"Mode: {mode}",
            f"Goal: {goal}",
            f"Previous rounds:\n{_wrap_untrusted_text(hist_txt) if history else '(none)'}",
        ]
        if mem_txt:
            parts.append(_wrap_untrusted_text(mem_txt))
        if visual_mem_txt:
            wrapped_vmem = _wrap_untrusted_text(visual_mem_txt)
            if recall_uri:
                parts.append(
                    f"[Pinned Visual Memory] (contact sheet attached as image {recall_img_num}):\n{wrapped_vmem}"
                )
            else:
                parts.append(f"[Pinned Visual Memory]:\n{wrapped_vmem}")
        if strip_uri:
            parts.append(
                "[Transient screen changes strip attached as image 2: shows brief flash reveals/overlays captured T-X.Xs before the current screen.]"
            )
        if digest:
            parts.append(f"Structured UI digest:\n{_wrap_untrusted_text(digest)}")
        if reflection_hint:
            parts.append(f"[Reflect] {_wrap_untrusted_text(reflection_hint)}")
        if planner._empty_retry_level >= 2:
            parts.append(
                'REQUIRED: Return JSON with at least 1 concrete step object in "steps" '
                '(e.g. {"steps":[{"kind":"scroll","scroll_dy":450}],"done":false,"reply":"scrolling to inspect"}) '
                'OR set "done":true ONLY if every goal requirement is verified complete on screen.'
            )
        parts.append("Return JSON now.")
        st_content: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": img_uri}}]
        if strip_uri:
            st_content.append({"type": "image_url", "image_url": {"url": strip_uri}})
        if recall_uri:
            st_content.append({"type": "image_url", "image_url": {"url": recall_uri}})
        st_content.append({"type": "text", "text": "\n".join(parts)})
        outbound_messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": st_content},
        ]

    def _rollback_dangling_user() -> None:
        nonlocal appended_user
        if appended_user and messages is not None and messages and messages[-1].get("role") == "user":
            messages.pop()
            appended_user = False

    total_ptoks = 0
    total_ctoks = 0
    planner._last_completion_tokens = 0
    recovered_400 = False
    now_t = time.monotonic()
    model_chain = [model] + [m for m in planner.planner_fallback_models if m != model]
    # Prefer models not currently in 429 cooldown, while keeping primary as final fallback
    ready_models = [m for m in model_chain if planner._model_cooldowns.get(m, 0.0) <= now_t]
    ordered_models = ready_models + [m for m in model_chain if m not in ready_models]
    eff_reasoning = planner.reasoning_effort
    if planner._empty_retry_level >= 2:
        # Avoid long thinking stalls when recovering from repeated empty-step turns
        eff_reasoning = "none"
    elif eff_reasoning == "adaptive":
        eff_reasoning = "low" if (round_num <= 1 or bool(reflection_hint)) else "none"
    use_json_mode = planner.json_mode or planner._empty_retry_level >= 1
    for attempt in range(2):
        model_idx = 0
        payload: dict[str, Any] = {
            "model": ordered_models[0],
            "temperature": 0.0,
            "max_tokens": 1024 if planner.realtime else 4096,
            "messages": outbound_messages,
        }
        cap_map: dict[tuple[str, str], dict[str, bool]] = getattr(planner, "_model_capabilities", {})
        if not hasattr(planner, "_model_capabilities"):
            planner._model_capabilities = cap_map

        def _load_model_caps(model_name: str) -> tuple[bool, bool]:
            ck = (endpoint, model_name)
            entry = cap_map.setdefault(ck, {"reasoning_effort": True, "json_mode": True})
            planner._last_capability_key = ck
            planner._supports_reasoning_effort = entry["reasoning_effort"]
            planner._supports_json_mode = entry["json_mode"]
            return entry["reasoning_effort"], entry["json_mode"]

        sup_re, sup_jm = _load_model_caps(ordered_models[0])
        if eff_reasoning and sup_re:
            payload["reasoning_effort"] = eff_reasoning
        if use_json_mode and sup_jm:
            payload["response_format"] = {"type": "json_object"}
        try:
            resp: httpx.Response | None = None
            for http_try in range(5):
                try:
                    resp, data = await planner.transport.send(http, endpoint, headers, payload)
                finally:
                    planner._trace("request", **planner.transport.last)
                if resp.status_code in (429, 502, 503, 504) and http_try < 4:
                    parsed_ra = _parse_retry_after(resp.headers.get("retry-after"))
                    if resp.status_code == 429:
                        planner._model_cooldowns[payload["model"]] = time.monotonic() + clamp_rate_limit_cooldown(parsed_ra)
                    elif resp.status_code in (502, 503, 504):
                        planner._model_cooldowns[payload["model"]] = time.monotonic() + clamp_transient_cooldown(parsed_ra)
                    if model_idx + 1 < len(ordered_models):
                        model_idx += 1
                        next_model = ordered_models[model_idx]
                        payload["model"] = next_model
                        fb_re, fb_jm = _load_model_caps(next_model)
                        if eff_reasoning and fb_re:
                            payload["reasoning_effort"] = eff_reasoning
                        else:
                            payload.pop("reasoning_effort", None)
                        if use_json_mode and fb_jm:
                            payload["response_format"] = {"type": "json_object"}
                        else:
                            payload.pop("response_format", None)
                        continue
                    if planner.realtime:
                        if resp.status_code == 429:
                            # Allow 1 brief jittered retry for short/unspecified 429; fail fast on long Retry-After
                            if http_try >= 1 or (parsed_ra is not None and parsed_ra > 2.0):
                                resp.raise_for_status()
                            base_rt = min(0.8, max(0.05, parsed_ra)) if parsed_ra is not None else 0.25
                            await asyncio.sleep(_jittered_backoff(base_rt))
                            continue
                        if http_try >= 1:
                            resp.raise_for_status()
                        await asyncio.sleep(_jittered_backoff(0.35))
                        continue
                    await asyncio.sleep(compute_rate_limit_wait(parsed_ra, http_try, base_s=1.5))
                    continue
                if resp.status_code == 400:
                    from .retry_utils import strip_optional_param_on_400

                    # Strip optional params one at a time so rejecting reasoning_effort
                    # does not silently disable json_object recovery.
                    cur_entry = cap_map.setdefault((endpoint, payload["model"]), {"reasoning_effort": True, "json_mode": True})
                    stripped_cap = strip_optional_param_on_400(payload, cur_entry, getattr(resp, "text", ""))
                    if stripped_cap == "reasoning_effort":
                        planner._supports_reasoning_effort = False
                        continue
                    if stripped_cap == "json_mode":
                        planner._supports_json_mode = False
                        continue
                if (
                    resp.status_code == 400
                    and not recovered_400
                    and use_prefix
                    and messages is not None
                    and len(outbound_messages) > 2
                ):
                    # Upstream rejected long/multimodal prefix -> compact aggressively and retry once
                    recovered_400 = True
                    outbound_messages = prune_fn(
                        messages,
                        max_in_prefix_images=1,
                        max_prefix_turns=3,
                        flatten_text_only=True,
                    )
                    payload["messages"] = outbound_messages
                    continue
                resp.raise_for_status()
                break
            assert resp is not None
            resp.raise_for_status()
            ptoks, ctoks, out_toks = extract_usage_tokens(data)
            total_ptoks += ptoks
            total_ctoks += ctoks
            planner._last_completion_tokens += out_toks
            raw = _extract_text_from_content(data["choices"][0]["message"]["content"])
            parsed = _extract_json_object(raw)
            if parsed is not None:
                if use_prefix and messages is not None:
                    messages.append({"role": "assistant", "content": raw})
                    appended_user = False
                    _compact_prefix_history(messages, max_in_prefix_images=planner.max_in_prefix_images)
                return parsed, "", "chunk_planner", total_ptoks, total_ctoks, bool(strip_jpeg)
            # Resilient 1-retry repair on malformed JSON (MiniSeatbox #95)
            if attempt == 0:
                repair_msgs = list(outbound_messages) + [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": 'Your reply was not valid JSON. Return ONLY a JSON object with keys "done", "reply", and "steps".',
                    },
                ]
                outbound_messages = repair_msgs
                continue
            _rollback_dangling_user()
            return None, f"planner_invalid_json:{raw[:120]}", "chunk_planner", total_ptoks, total_ctoks, bool(strip_jpeg)
        except asyncio.CancelledError:
            _rollback_dangling_user()
            raise
        except Exception as exc:
            _rollback_dangling_user()
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else ""
            return None, f"planner_error:{type(exc).__name__}:{status}", "chunk_planner", total_ptoks, total_ctoks, bool(strip_jpeg)
    _rollback_dangling_user()
    return None, "planner_invalid_json:empty", "chunk_planner", total_ptoks, total_ctoks, bool(strip_jpeg)
