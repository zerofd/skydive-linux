"""T0054: Tests for Harbor/OSWorld-style SeatboxRLEnv, 24 real Linux tasks, <15ms env-step overhead, and multi-policy scorecard."""
from __future__ import annotations

import shutil
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from bench_rl_scorecard import render_scorecard_markdown, run_scorecard
from seatbox.rl_env import SeatboxRLEnv
from seatbox.rl_tasks import build_default_task_catalog
from seatbox.seat_apps import find_chromium_binary


HAS_RL_DEPS = bool(
    shutil.which("sway")
    and shutil.which("dbus-run-session")
    and find_chromium_binary()
    and (shutil.which("soffice") or shutil.which("libreoffice"))
)


def test_rl_task_catalog_has_24_real_tasks_across_4_linux_app_categories():
    catalog = build_default_task_catalog()
    assert len(catalog) >= 20
    assert len(catalog) == 24
    cats: dict[str, int] = {}
    for spec in catalog.values():
        cats[spec.category] = cats.get(spec.category, 0) + 1
        assert spec.instruction
        assert callable(spec.setup_fn) and callable(spec.verify_fn)
    assert cats == {
        "terminal_sqlite": 6,
        "browser": 6,
        "gtk4": 6,
        "office_cross_app": 6,
    }


@pytest.mark.integration
@pytest.mark.skipif(not HAS_RL_DEPS, reason="sway/dbus/chromium/libreoffice not installed")
@pytest.mark.asyncio
async def test_rl_env_reset_step_verify_all_4_app_families_and_under_15ms_env_overhead():
    """Runs real Terminal/SQLite, Browser CDP, live GTK4, and LibreOffice tasks through reset()/step()/verify() with <15ms env-step overhead."""
    env = SeatboxRLEnv(capture_on_step=False)
    try:
        # 1. Measure pure env-step dispatch overhead over 10 real native Wayland pings + noops
        obs = await env.reset("RL-02")
        assert obs.task_id == "RL-02" and obs.seat_id
        for _ in range(5):
            sr = await env.step({"type": "wl_ping"})
            assert sr.info["ok"] is True
        # Execute real SQLite task RL-02
        for act in env.tasks["RL-02"].reference_actions:
            await env.step(act)
        v02 = await env.verify()
        assert v02.passed is True and v02.reward == 1.0, v02

        # 2. Real Browser CDP task (RL-08 Shadow DOM)
        await env.reset("RL-08")
        for act in env.tasks["RL-08"].reference_actions:
            await env.step(act)
        v08 = await env.verify()
        assert v08.passed is True and v08.reward == 1.0, v08

        # 3. Real live GTK4 -> SQLite task (RL-18)
        await env.reset("RL-18")
        for act in env.tasks["RL-18"].reference_actions:
            await env.step(act)
        v18 = await env.verify()
        assert v18.passed is True and v18.reward == 1.0, v18

        # 4. Real LibreOffice Calc CSV -> ODS conversion task (RL-19)
        await env.reset("RL-19")
        for act in env.tasks["RL-19"].reference_actions:
            await env.step(act)
        v19 = await env.verify()
        assert v19.passed is True and v19.reward == 1.0, v19

        median_overhead_ms = statistics.median(env.step_overheads_ms)
        assert median_overhead_ms < 15.0, f"Median RL env-step overhead {median_overhead_ms:.3f}ms >= 15ms"
    finally:
        await env.close()

    assert len(env.alive_spawned_pids()) == 0


@pytest.mark.integration
@pytest.mark.skipif(not shutil.which("sway"), reason="sway not installed")
@pytest.mark.asyncio
async def test_rl_env_negative_wrong_action_returns_zero_reward_and_oracle_mismatch(tmp_path):
    """Negative: deliberately wrong SQLite action yields passed=False, reward=0.0, failure_category='oracle_mismatch'."""
    env = SeatboxRLEnv(capture_on_step=False)
    try:
        observation = await env.reset("RL-03")
        workspace = Path(observation.workspace_dir)
        with TemporaryDirectory(prefix=f"{workspace.name}-", dir=workspace.parent) as adjacent:
            outside_database = Path(adjacent) / "orders.db"
            blocked = await env.step({"type": "sqlite_exec", "db": str(outside_database), "sql": "SELECT 1"})
            assert blocked.info["status"] == "blocked"
            assert not outside_database.exists()
        await env.reset("RL-03")
        # Deliberately mutate wrong order ORD-405 instead of ORD-404!
        sr1 = await env.step({"type": "sqlite_exec", "db": "orders.db", "sql": "UPDATE orders SET status='SHIPPED' WHERE id='ORD-405';"})
        sr2 = await env.step({"type": "finish"})
        assert sr1.info["ok"] is True and sr2.done is True

        vr = await env.verify()
        assert vr.passed is False
        assert vr.reward == 0.0
        assert vr.failure_category == "oracle_mismatch"

        (tmp_path / "rl_neg.log").write_text(
            f"Task: RL-03 (wrong sibling mutation)\n"
            f"verify(): passed={vr.passed} reward={vr.reward} failure_category={vr.failure_category!r} detail={vr.oracle_detail}\n",
            encoding="utf-8",
        )
    finally:
        await env.close()

    assert len(env.alive_spawned_pids()) == 0


@pytest.mark.integration
@pytest.mark.skipif(not HAS_RL_DEPS, reason="sway/dbus/chromium/libreoffice not installed")
@pytest.mark.asyncio
async def test_rl_scorecard_multi_policy_smoke():
    """Compare replay completion and false claims against application state."""
    subset = ["RL-01", "RL-07", "RL-13", "RL-19"]
    data = await run_scorecard(
        policies=["seatbox-semantic-v3", "atspi-terminal-ablation", "blind-pixel-unverified"],
        task_ids=subset,
    )
    assert data["evaluation_type"] == "scripted_oracle_replay_sanity_check"
    assert data["live_vlm_evaluated"] is False
    assert data["simulated_only"] is False
    assert data["orphan_sway_pids"] == 0
    by_p = {m["check"]: m for m in data["checks"]}
    assert by_p["seatbox-semantic-v3"]["completion_rate"] == 1.0
    assert by_p["seatbox-semantic-v3"]["false_completion_rate"] == 0.0
    assert by_p["seatbox-semantic-v3"]["env_step_p50_ms"] < 15.0
    assert by_p["atspi-terminal-ablation"]["completion_rate"] == 0.5
    assert by_p["atspi-terminal-ablation"]["false_completion_rate"] == 0.0
    assert by_p["blind-pixel-unverified"]["completion_rate"] == 0.0
    assert by_p["blind-pixel-unverified"]["false_completion_rate"] == 1.0
    assert by_p["blind-pixel-unverified"]["failure_taxonomy"]["oracle_mismatch"] == 4
    md = render_scorecard_markdown(data)
    assert "seatbox-semantic-v3" in md and "Failure Taxonomy" in md and "no live VLM evaluated" in md
