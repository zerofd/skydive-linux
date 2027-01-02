"""T0039 tests: Multi-Agent Swarm Seat Hub (max_seats=2, SIGKILL crash reaper, FIFO reallocation, RAM guard, /seats REST)."""
from __future__ import annotations

import asyncio
import os
import shutil
import signal
import time
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from seatbox.hub import SwarmSeatHub
from seatbox.seat import SeatConfig
from seatbox.server import create_app

HAS_SWAY = bool(shutil.which("sway"))


@pytest.mark.integration
@pytest.mark.skipif(not HAS_SWAY, reason="sway not installed")
@pytest.mark.asyncio
async def test_swarm_hub_enforces_max_seats_reaps_sigkilled_seat_and_reallocates_plus_rest():
    """Positive: 2 concurrent seats ready, Client 3 gets busy, SIGKILL Seat 1 reaped <2s & reallocated to Client 3, + /seats REST."""
    hub = SwarmSeatHub(max_seats=2, idle_ttl_s=60.0, min_free_mb=128.0, reap_interval_s=0.15)
    await hub.start_reaper()
    try:
        # 1. Two concurrent agents acquire slots 1 & 2 cleanly
        r1, r2 = await asyncio.gather(
            hub.acquire_seat("agent-1", config=SeatConfig(seat_id=f"hub-s1-{os.getpid()}", width=800, height=600, enable_atspi=False)),
            hub.acquire_seat("agent-2", config=SeatConfig(seat_id=f"hub-s2-{os.getpid()}", width=800, height=600, enable_atspi=False)),
        )
        assert r1["ok"] is True and r1["status"] == "ready", r1
        assert r2["ok"] is True and r2["status"] == "ready", r2
        h1 = r1["handle"]
        s1_dir = h1.runtime_dir
        assert s1_dir.exists()

        # 2. Client 3 requests a seat while pool is full -> receives status=='busy'!
        r3_busy = await hub.acquire_seat("agent-3", config=SeatConfig(seat_id=f"hub-s3-{os.getpid()}", width=800, height=600, enable_atspi=False))
        assert r3_busy["ok"] is False and r3_busy["status"] == "busy"

        # 3. SIGKILL Seat 1's Sway process mid-run -> background reaper MUST reap it within <2 s & free slot!
        assert h1._sway_proc is not None
        t_kill = time.monotonic()
        os.kill(h1._sway_proc.pid, signal.SIGKILL)

        # Client 3 waits with FIFO wait_timeout_s=2.0 -> automatically receives reclaimed slot!
        r3_ok = await hub.acquire_seat(
            "agent-3",
            config=SeatConfig(seat_id=f"hub-s3-{os.getpid()}", width=800, height=600, enable_atspi=False),
            wait_timeout_s=2.0,
        )
        reap_s = time.monotonic() - t_kill
        assert r3_ok["ok"] is True and r3_ok["status"] == "ready", r3_ok
        assert reap_s < 2.0, f"Crash reap + reallocation took too long: {reap_s:.2f}s"
        assert not s1_dir.exists(), f"Crashed seat runtime_dir was not cleaned up: {s1_dir}"

        listing = await hub.list_seats()
        assert listing["active_seats"] == 2
        assert listing["reaped_count"] >= 1
    finally:
        await hub.close_all()

    assert len(hub.alive_spawned_pids()) == 0, "Orphan Sway PIDs leaked after hub.close_all()"

    # 4. Authenticated /seats REST endpoints in server.py
    rest_hub = SwarmSeatHub(max_seats=1, min_free_mb=128.0, reap_interval_s=0.2)
    app = create_app(enable_ring=False, auth_token="HUB_TEST_SECRET", hub=rest_hub)
    with patch("seatbox.native_client.NativeWaylandClient.start", new=AsyncMock(return_value={"ok": True, "w": 1280, "h": 720})), \
         patch("seatbox.native_client.NativeWaylandClient.close", new=AsyncMock(return_value=None)), \
         patch("seatbox.runtime.DesktopSessionOwner.try_acquire", return_value=True), \
         patch("seatbox.runtime.DesktopSessionOwner.release", return_value=None):
        with TestClient(app) as tc:
            # Unauthenticated -> 401
            assert tc.get("/seats").status_code == 401
            assert tc.post("/seats", json={"owner_id": "x"}).status_code == 401

            hdr = {"Authorization": "Bearer HUB_TEST_SECRET"}
            c_resp = tc.post("/seats", json={"owner_id": "rest-agent", "width": 800, "height": 600, "enable_atspi": False}, headers=hdr)
            assert c_resp.status_code == 200
            cdata = c_resp.json()
            assert cdata["ok"] is True and cdata["status"] == "ready"
            sid = cdata["seat_id"]

            g_resp = tc.get("/seats", headers=hdr)
            assert g_resp.status_code == 200 and g_resp.json()["active_seats"] == 1

            d_resp = tc.delete(f"/seats/{sid}", headers=hdr)
            assert d_resp.status_code == 200 and d_resp.json()["status"] == "stopped"
            assert tc.get("/seats", headers=hdr).json()["active_seats"] == 0

    assert len(rest_hub.alive_spawned_pids()) == 0


@pytest.mark.asyncio
async def test_swarm_hub_negative_insufficient_memory_refuses_without_spawning_sway():
    """Negative: MemAvailable < min_free_mb refuses cleanly with status=='unavailable', error=='insufficient_memory' & 0 Sway spawns."""
    spawn_calls = 0

    class _CountingSeatManager:
        def create(self, *_a, **_kw):
            nonlocal spawn_calls
            spawn_calls += 1
            raise AssertionError("SeatManager.create must NOT be called under insufficient memory!")

        def stop(self, *_a, **_kw):
            return {"ok": True}

    hub = SwarmSeatHub(
        seat_manager=_CountingSeatManager(),  # type: ignore[arg-type]
        max_seats=2,
        min_free_mb=1024.0,
        mem_provider=lambda: 312.5,
    )
    res = await hub.acquire_seat("agent-oom")
    assert res["ok"] is False
    assert res["status"] == "unavailable"
    assert res["error"] == "insufficient_memory"
    assert res["mem_available_mb"] == 312.5
    assert spawn_calls == 0  # Zero Sway spawned!
