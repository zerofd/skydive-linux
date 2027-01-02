#!/usr/bin/env python3
"""Replay reference actions and negative controls against the Linux desktop task harness."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from seatbox.rl_env import FAILURE_TAXONOMY, RLTaskSpec, SeatboxRLEnv
from seatbox.rl_tasks import build_default_task_catalog
from seatbox.timing import monotonic_ms


def _p95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    ordered = sorted(vals)
    idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return float(ordered[idx])


async def _run_policy_episode(
    env: SeatboxRLEnv,
    task: RLTaskSpec,
    policy_name: str,
) -> dict[str, Any]:
    """Execute one real episode under the named policy and grade strictly via out-of-band verify()."""
    t0 = monotonic_ms()
    await env.reset(task.task_id)

    step_overheads: list[float] = []
    total_step_times: list[float] = []
    steps_taken = 0

    replay = policy_name == "seatbox-semantic-v3" or (
        policy_name == "atspi-terminal-ablation" and not (task.needs_browser or task.needs_office)
    )
    if replay:
        actions = task.reference_actions
    elif policy_name == "atspi-terminal-ablation":
        actions = [{"type": "finish"}]
    elif policy_name == "blind-pixel-unverified":
        actions = [{"type": "click", "x": 640, "y": 360}, {"type": "finish"}]
    else:
        raise ValueError(f"Unknown replay check {policy_name!r}")

    claimed_success = replay or policy_name == "blind-pixel-unverified"
    for action in actions:
        step = await env.step(action)
        steps_taken += 1
        step_overheads.append(float(step.info["env_step_ms"]))
        total_step_times.append(float(step.info["total_step_ms"]))
        if replay and action.get("type") != "finish" and not step.info.get("ok"):
            claimed_success = False
            break
        if step.done:
            break

    vr = await env.verify()
    wall_ms = round(monotonic_ms() - t0, 2)
    false_completion = bool(claimed_success and not vr.passed)

    return {
        "task_id": task.task_id,
        "category": task.category,
        "policy": policy_name,
        "passed": vr.passed,
        "reward": vr.reward,
        "claimed_success": claimed_success,
        "false_completion": false_completion,
        "failure_category": vr.failure_category if not vr.passed else "",
        "oracle_detail": vr.oracle_detail,
        "steps": steps_taken,
        "wall_ms": wall_ms,
        "env_step_overheads_ms": step_overheads,
        "total_step_times_ms": total_step_times,
    }


async def run_scorecard(
    *,
    policies: list[str],
    task_ids: list[str] | None = None,
    episode_timeout_s: float = 45.0,
    capture_on_step: bool = False,
) -> dict[str, Any]:
    catalog = build_default_task_catalog()
    selected_ids = task_ids if task_ids else sorted(catalog.keys())
    if not policies:
        raise ValueError("Select at least one replay check")
    orphan_pids: set[int] = set()

    check_summaries: list[dict[str, Any]] = []
    all_episodes: list[dict[str, Any]] = []

    for policy in policies:
        env = SeatboxRLEnv(tasks=catalog, capture_on_step=capture_on_step)
        episodes: list[dict[str, Any]] = []
        try:
            for tid in selected_ids:
                t_ep0 = monotonic_ms()
                try:
                    ep = await asyncio.wait_for(
                        _run_policy_episode(env, catalog[tid], policy),
                        timeout=episode_timeout_s,
                    )
                except TimeoutError:
                    ep = {
                        "task_id": tid,
                        "category": catalog[tid].category,
                        "policy": policy,
                        "passed": False,
                        "reward": 0.0,
                        "claimed_success": False,
                        "false_completion": False,
                        "failure_category": "timeout",
                        "oracle_detail": f"episode_timeout:{episode_timeout_s}s",
                        "steps": 0,
                        "wall_ms": round(monotonic_ms() - t_ep0, 2),
                        "env_step_overheads_ms": [],
                        "total_step_times_ms": [],
                    }
                episodes.append(ep)
                all_episodes.append(ep)
        finally:
            await env.close()
            orphan_pids.update(env.alive_spawned_pids())

        total = len(episodes)
        passed = sum(1 for e in episodes if e["passed"])
        claimed = sum(1 for e in episodes if e["claimed_success"])
        false_c = sum(1 for e in episodes if e["false_completion"])
        walls = [float(e["wall_ms"]) for e in episodes]
        env_steps = [ms for e in episodes for ms in e["env_step_overheads_ms"]]
        total_steps = [ms for e in episodes for ms in e.get("total_step_times_ms", [])]
        tax = {k: 0 for k in FAILURE_TAXONOMY}
        for e in episodes:
            fc = e["failure_category"]
            if fc:
                tax[fc] = tax.get(fc, 0) + 1

        by_cat: dict[str, dict[str, int]] = {}
        for e in episodes:
            c = e["category"]
            by_cat.setdefault(c, {"passed": 0, "total": 0})
            by_cat[c]["total"] += 1
            if e["passed"]:
                by_cat[c]["passed"] += 1

        kind_map = {
            "seatbox-semantic-v3": "scripted_oracle_replay",
            "atspi-terminal-ablation": "terminal_gtk_subset_replay",
            "blind-pixel-unverified": "blind_click_negative_control",
        }
        check_summaries.append({
            "check": policy,
            "policy_kind": kind_map.get(policy, "unknown"),
            "total_tasks": total,
            "passed": passed,
            "completion_rate": round(passed / max(1, total), 4),
            "claimed_success": claimed,
            "false_completions": false_c,
            "false_completion_rate": round(false_c / max(1, claimed), 4),
            "wall_p50_ms": round(statistics.median(walls), 2) if walls else 0.0,
            "wall_p95_ms": round(_p95(walls), 2) if walls else 0.0,
            "env_step_p50_ms": round(statistics.median(env_steps), 3) if env_steps else 0.0,
            "env_step_p95_ms": round(_p95(env_steps), 3) if env_steps else 0.0,
            "total_step_p50_ms": round(statistics.median(total_steps), 2) if total_steps else 0.0,
            "total_step_p95_ms": round(_p95(total_steps), 2) if total_steps else 0.0,
            "failure_taxonomy": tax,
            "by_category": by_cat,
        })

    orphan_sway = len(orphan_pids)
    return {
        "schema_version": "3",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": "SeatboxRLEnv (headless Sway + real Linux apps + out-of-band verifiers)",
        "evaluation_type": "scripted_oracle_replay_sanity_check",
        "live_vlm_evaluated": False,
        "capture_on_step": capture_on_step,
        "simulated_only": False,
        "task_count": len(selected_ids),
        "task_ids": selected_ids,
        "orphan_sway_pids": orphan_sway,
        "checks": check_summaries,
        "episodes": all_episodes,
    }


def render_scorecard_markdown(data: dict[str, Any]) -> str:
    cap_mode = "enabled (real Wayland screencopy + hash per step)" if data.get("capture_on_step") else "disabled (dispatch overhead only)"
    lines = [
        "# Seatbox desktop task replay",
        "",
        f"- **Generated (UTC):** `{data['generated_at_utc']}`",
        f"- **Environment:** `{data['environment']}`",
        f"- **Evaluation Type:** `{data.get('evaluation_type', 'scripted_oracle_replay_sanity_check')}` (**no live VLM evaluated**)",
        f"- **`capture_on_step`:** `{cap_mode}`",
        f"- **Tasks Evaluated:** `{data['task_count']}` real Linux tasks (Terminal/SQLite, Chromium CDP, GTK4, LibreOffice/Cross-App)",
        f"- **Orphan Sway PIDs:** `{data['orphan_sway_pids']}`",
        "",
        "The checks use reference actions, a terminal and GTK4 subset replay, and a blind-click negative control. Application state determines completion.",
        "",
        "## Scripted Harness & Verifier Sanity Check",
        "",
        "| Harness Entry | Kind | Oracle Verified | False Completion Rate | Wall p50 (ms) | Wall p95 (ms) | Env Overhead p50/p95 (ms) | Total Step p50/p95 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in data["checks"]:
        lines.append(
            f"| `{m['check']}` | `{m.get('policy_kind', 'scripted')}` | "
            f"**{m['passed']}/{m['total_tasks']} ({m['completion_rate'] * 100:.1f}%)** | "
            f"{m['false_completions']}/{m['claimed_success']} ({m['false_completion_rate'] * 100:.1f}%) | "
            f"{m['wall_p50_ms']:.1f} | {m['wall_p95_ms']:.1f} | "
            f"{m['env_step_p50_ms']:.3f} / {m['env_step_p95_ms']:.3f} | "
            f"{m.get('total_step_p50_ms', 0.0):.2f} / {m.get('total_step_p95_ms', 0.0):.2f} |"
        )
    lines.extend(["", "## Failure Taxonomy Breakdown", ""])
    for m in data["checks"]:
        nonzero = {k: v for k, v in m["failure_taxonomy"].items() if v > 0}
        lines.append(f"- **`{m['check']}`:** `{nonzero or {'none': 0}}` — by category: `{m['by_category']}`")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run reproducible RL harness oracle-replay sanity check over real headless Sway Linux tasks.")
    ap.add_argument(
        "--policies",
        default="seatbox-semantic-v3,atspi-terminal-ablation,blind-pixel-unverified",
        help="Comma-separated list of scripted harness checks to evaluate.",
    )
    ap.add_argument("--tasks", default="", help="Optional comma-separated subset of task IDs (default: all 24).")
    ap.add_argument("--episode-timeout-s", type=float, default=45.0, help="Per-episode timeout in seconds (default 45.0).")
    ap.add_argument("--capture-on-step", action="store_true", help="Capture a real Wayland frame on every step to measure true obs+step latency.")
    ap.add_argument("--out", default="", help="Optional Markdown scorecard path.")
    ap.add_argument("--json-out", default="", help="Optional JSON scorecard path.")
    args = ap.parse_args(argv)
    if not math.isfinite(args.episode_timeout_s) or args.episode_timeout_s <= 0:
        ap.error("--episode-timeout-s must be finite and positive")

    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    if not policies:
        ap.error("--policies must select at least one replay check")
    task_ids = [t.strip() for t in args.tasks.split(",") if t.strip()] or None

    data = asyncio.run(
        run_scorecard(
            policies=policies,
            task_ids=task_ids,
            episode_timeout_s=args.episode_timeout_s,
            capture_on_step=args.capture_on_step,
        )
    )
    md = render_scorecard_markdown(data)

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(md)
    if any(ep["failure_category"] == "timeout" for ep in data["episodes"]):
        return 1
    for check in data["checks"]:
        if check["check"] == "seatbox-semantic-v3" and check["passed"] != check["total_tasks"]:
            return 1
        if check["check"] == "blind-pixel-unverified" and check["false_completions"] != check["total_tasks"]:
            return 1
        if check["check"] == "atspi-terminal-ablation" and check["false_completions"]:
            return 1
    return int(data["orphan_sway_pids"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
