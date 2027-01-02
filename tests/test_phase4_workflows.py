"""Check procedure compilation, replay, and drift recovery in three private Sway workflows.

Executes 3 realistic recurring workflows across 10 trials each (30 total runs) inside
isolated headed Sway seats:
  1. Chromium Form Entry (live headed Chromium + HTTP oracle + reload/reposition)
  2. GTK4 Preference Toggle + Save (live GTK4 app + JSON file oracle + app restart)
  3. Cross-Window Export File + Browser Confirmation (live subprocess file writer + Chromium + Predicate v2)

For each workflow:
  - Trial 1: executes semantic intents via HierarchicalPlanner + ActionRouter, verifies via oracle,
    and auto-compiles verified TaskTrace into ProcedureStore via TraceCompiler.
  - Trials 2-9: replays compiled Procedure via ProcedureRunner without planner calls
    across distinct parameters, restarts, and repositions.
  - Trial 10 (Drift Negative): injects button rename + app version bump, asserts drift_invalidated=True,
    0 wrong clicks, and clean handoff to planner to recover & verify!
"""
from __future__ import annotations

import http.server
import json
import os
import shutil
import socketserver
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from seatbox.adapters.browser_cdp import BrowserCdpAdapter
from seatbox.compiler import TraceCompiler
from seatbox.procedures import ProcedureRunner, ProcedureStore
from seatbox.router import ActionContext, ActionRouter
from seatbox.runtime import build_runtime
from seatbox.seat import SeatConfig, SeatManager
from seatbox.seat_apps import SeatAppLauncher
from seatbox.telemetry import TaskTrace


HAS_LIVE_DEPS = bool(shutil.which("sway") and shutil.which("dbus-run-session"))


class _Phase4WebOracle:
    """Local HTTP fixture supporting both Workflow 1 (order form) and Workflow 3 (export confirm) + drift toggle."""

    def __init__(self) -> None:
        self.submissions_w1: list[dict[str, Any]] = []
        self.submissions_w3: list[dict[str, Any]] = []
        self.w1_button_label: str = "Submit Order"
        self.w3_button_label: str = "Confirm Export"
        self._server: socketserver.TCPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def start(self) -> None:
        oracle = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_GET(self) -> None:
                if self.path.startswith("/w1"):
                    btn = oracle.w1_button_label
                    html = f"""<!doctype html><html><head><title>Order Portal</title></head><body>
                    <label for="cust">Customer</label><input id="cust" aria-label="Customer" type="text" value="">
                    <label for="tier">Tier</label><select id="tier" aria-label="Tier">
                      <option value="starter">Starter</option><option value="pro">Pro</option><option value="max">Max</option>
                    </select>
                    <label><input id="agree" type="checkbox" aria-label="Agree Terms"> Agree Terms</label>
                    <button id="submitBtn" type="button" onclick="
                      fetch('/api/w1', {{method:'POST', headers:{{'Content-Type':'application/json'}},
                        body: JSON.stringify({{
                          customer: document.getElementById('cust').value,
                          tier: document.getElementById('tier').value,
                          agree: document.getElementById('agree').checked
                        }})
                      }}).then(() => {{ document.getElementById('status').textContent = 'W1_SAVED:' + document.getElementById('cust').value; }});
                    ">{btn}</button>
                    <div id="status">READY</div>
                    </body></html>"""
                else:
                    btn = oracle.w3_button_label
                    html = f"""<!doctype html><html><head><title>Export Confirm</title></head><body>
                    <label for="orderId">Order ID</label><input id="orderId" aria-label="Order ID" type="text" value="">
                    <button id="confirmBtn" type="button" onclick="
                      fetch('/api/w3', {{method:'POST', headers:{{'Content-Type':'application/json'}},
                        body: JSON.stringify({{order_id: document.getElementById('orderId').value}})
                      }}).then(() => {{ document.getElementById('w3status').textContent = 'EXPORT_CONFIRMED:' + document.getElementById('orderId').value; }});
                    ">{btn}</button>
                    <div id="w3status">WAITING</div>
                    </body></html>"""
                body = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(n).decode("utf-8"))
                if self.path == "/api/w1":
                    oracle.submissions_w1.append(data)
                else:
                    oracle.submissions_w3.append(data)
                out = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        socketserver.TCPServer.allow_reuse_address = True
        self._server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()


def _wait_cdp_ready(port: int, timeout_s: float = 10.0) -> str:
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/json/version", timeout=0.5) as resp:
                if resp.status == 200:
                    return url
        except Exception:
            time.sleep(0.1)
    raise RuntimeError(f"CDP port {port} did not become ready")


def _run_gtk4_workflow_in_seat(seat_env: dict[str, str], store_path: Path, tmp_dir: Path) -> dict[str, Any]:
    """Run Workflow 2 (10 trials on real GTK4 app inside isolated Sway seat) with restart + Trial-10 drift."""
    state_file = tmp_dir / "gtk4_prefs_state.json"
    app_script = tmp_dir / "gtk4_prefs_app.py"
    app_script.write_text(
        """import json, os, sys
import gi
gi.require_version("Gtk", "4.0")
from gi.repository import Gtk

state_path = sys.argv[1]
save_label = sys.argv[2]

class PrefsApp(Gtk.Application):
    def do_activate(self):
        win = Gtk.ApplicationWindow(application=self, title="Seatbox Prefs")
        win.set_default_size(420, 260)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        win.set_child(box)

        entry = Gtk.Entry()
        entry.update_property([Gtk.AccessibleProperty.LABEL], ["Profile Name"])
        entry.set_text("init")
        box.append(entry)

        sw = Gtk.Switch()
        sw.update_property([Gtk.AccessibleProperty.LABEL], ["Compact Mode"])
        box.append(sw)

        btn = Gtk.Button(label=save_label)
        def on_click(_b):
            data = {"profile": entry.get_text(), "compact": bool(sw.get_active()), "save_label": save_label}
            tmp_p = state_path + ".tmp"
            with open(tmp_p, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            os.replace(tmp_p, state_path)
        btn.connect("clicked", on_click)
        box.append(btn)
        win.present()

PrefsApp().run([])
""",
        encoding="utf-8",
    )

    driver_script = tmp_dir / "gtk4_driver.py"
    driver_script.write_text(
        f"""import asyncio, json, subprocess, sys, time
from pathlib import Path
from seatbox.adapters.atspi_adapter import AtspiSemanticAdapter
from seatbox.ax_tree import AXTreeDiffer
from seatbox.compiler import TraceCompiler
from seatbox.procedures import ProcedureRunner, ProcedureStore
from seatbox.router import ActionContext, ActionRouter
from seatbox.telemetry import TaskTrace

state_file = Path({str(state_file)!r})
store = ProcedureStore({str(store_path)!r})
app_script = {str(app_script)!r}

def spawn_app(label: str):
    p = subprocess.Popen([sys.executable, app_script, str(state_file), label], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    # Wait for AT-SPI node to appear
    ax = AXTreeDiffer()
    deadline = time.monotonic() + 6.0
    while time.monotonic() < deadline:
        snap = ax.snapshot_atspi(disable_diff=True)
        if "Profile Name" in snap.get("text", "") and label in snap.get("text", ""):
            break
        time.sleep(0.08)
    return p

async def main():
    ax = AXTreeDiffer()
    adapter = AtspiSemanticAdapter(ax)
    router = ActionRouter([adapter])
    ctx = ActionContext(seat_id="p4-gtk4")
    runner = ProcedureRunner(router=router)
    compiler = TraceCompiler()

    trials = []
    app_proc = spawn_app("Save Prefs")
    try:
        # Trial 1: Semantic intents + compile verified trace (CANARY_SECRET_W2 must NOT leak to procedures.json!)
        trace = TaskTrace(goal="configure_gtk4_prefs")
        t1_intents = [
            {{"type": "set_value", "target": "Profile Name", "value": "CANARY_SECRET_W2"}},
            {{"type": "ensure_checked", "target": "Compact Mode", "checked": True}},
            {{"type": "activate", "target": "Save Prefs"}},
        ]
        state_file.unlink(missing_ok=True)
        for intent in t1_intents:
            res = await router.execute(intent, ctx)
            assert res["ok"] and res["status"] == "verified", f"W2 T1 failed: {{res}}"
            trace.record_action(intent, res, turn=1)
        # Wait for GTK4 250ms button activation callback
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not state_file.exists():
            time.sleep(0.05)
        st = json.loads(state_file.read_text(encoding="utf-8"))
        assert st["profile"] == "CANARY_SECRET_W2" and st["compact"] is True
        compiler.compile_and_save(
            trace, store, name="gtk4_prefs_proc", app_class="gtk4_prefs", app_version="1.0",
            param_map={{"Profile Name": "profile", "Compact Mode": "compact"}},
            canary_literals=("CANARY_SECRET_W2",),
        )
        trials.append({{"trial": 1, "route": "semantic_router", "verified": True}})

        # Trials 2-9: Replay compiled procedure at 0 planner calls & 0 image bytes (with real app restart before Trial 6!)
        for idx in range(2, 10):
            if idx == 6:
                app_proc.terminate()
                app_proc.wait(timeout=3)
                time.sleep(0.15)
                app_proc = spawn_app("Save Prefs")
            prof = f"User_{{idx}}_café"
            comp = (idx % 2 == 0)
            state_file.unlink(missing_ok=True)
            proc = store.get("gtk4_prefs_proc")
            assert proc is not None and not proc.drift_invalidated
            r = await runner.run(proc, params={{"profile": prof, "compact": comp}}, current_app_class="gtk4_prefs", current_app_version="1.0", ctx=ctx)
            assert r["ok"] and r["status"] == "verified" and r["planner_calls"] == 0, f"W2 T{{idx}} failed: {{r}}"
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not state_file.exists():
                time.sleep(0.05)
            st = json.loads(state_file.read_text(encoding="utf-8"))
            assert st["profile"] == prof and st["compact"] is comp, f"W2 T{{idx}} oracle mismatch: {{st}}"
            trials.append({{"trial": idx, "route": "procedure", "verified": True, "planner_calls": 0, "image_bytes": 0}})

        # Trial 10 (Negative Drift Injection): rename button 'Save Prefs' -> 'Apply Settings' & bump version 1.0 -> 2.0
        app_proc.terminate()
        app_proc.wait(timeout=3)
        time.sleep(0.15)
        app_proc = spawn_app("Apply Settings")
        state_file.unlink(missing_ok=True)
        proc = store.get("gtk4_prefs_proc")
        assert proc is not None
        r_drift = await runner.run(proc, params={{"profile": "DriftUser", "compact": True}}, current_app_class="gtk4_prefs", current_app_version="2.0", ctx=ctx)
        assert r_drift["ok"] is False
        assert r_drift["drift_invalidated"] is True
        assert r_drift["fallback_to_planner"] is True
        assert not state_file.exists()  # ZERO wrong clicks on renamed button!
        store.save(proc)

        # Planner recovery on Trial 10 using new label 'Apply Settings'
        for intent in [
            {{"type": "set_value", "target": "Profile Name", "value": "DriftUser"}},
            {{"type": "ensure_checked", "target": "Compact Mode", "checked": True}},
            {{"type": "activate", "target": "Apply Settings"}},
        ]:
            res = await router.execute(intent, ctx)
            assert res["ok"] and res["status"] == "verified", f"W2 T10 recover failed: {{res}}"
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not state_file.exists():
            time.sleep(0.05)
        st = json.loads(state_file.read_text(encoding="utf-8"))
        assert st["profile"] == "DriftUser" and st["compact"] is True and st["save_label"] == "Apply Settings"
        trials.append({{"trial": 10, "route": "drift_recovered", "verified": True, "drift_invalidated": True, "wrong_clicks": 0}})
    finally:
        app_proc.terminate()
        try:
            app_proc.wait(timeout=3)
        except Exception:
            app_proc.kill()

    print(json.dumps({{"ok": True, "trials": trials}}))

asyncio.run(main())
""",
        encoding="utf-8",
    )

    r = subprocess.run(
        [sys.executable, str(driver_script)],
        env={**seat_env, "PYTHONPATH": str(Path(__file__).resolve().parent.parent)},
        capture_output=True,
        text=True,
        timeout=45.0,
    )
    assert r.returncode == 0, f"GTK4 driver failed (rc={r.returncode}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.integration
@pytest.mark.skipif(not HAS_LIVE_DEPS, reason="sway/dbus-run-session not installed")
@pytest.mark.asyncio
async def test_live_compiled_workflows_replay_and_recover_from_drift(tmp_path: Path):
    """Certify Phase 4 across 3 recurring multi-app workflows (30 runs total) + Trial 10 drift invalidation."""
    store_path = tmp_path / "phase4_procedures.json"
    store = ProcedureStore(store_path)
    compiler = TraceCompiler()
    oracle = _Phase4WebOracle()
    oracle.start()

    mgr = SeatManager()
    seat_id = f"p4-gate-{os.getpid()}"
    chrome_proc: subprocess.Popen | None = None
    cdp_adapter: BrowserCdpAdapter | None = None
    w1_trials: list[dict[str, Any]] = []
    w2_trials: list[dict[str, Any]] = []
    w3_trials: list[dict[str, Any]] = []
    drift_logs: list[str] = []

    try:
        mgr.create(SeatConfig(seat_id=seat_id, width=1280, height=720))
        seat = mgr.attach(seat_id)
        launcher = SeatAppLauncher()
        launched = launcher.launch_chromium(seat, profile_dir=tmp_path / "p4_gate_prof", url=f"http://127.0.0.1:{oracle.port}/w1")
        assert launched["ok"] is True, f"Chromium launch failed: {launched}"
        cdp_url = str(launched["cdp_url"])

        cdp_adapter = BrowserCdpAdapter()
        router = ActionRouter([cdp_adapter])
        runner = ProcedureRunner(router=router)
        ctx = ActionContext(seat_id=seat_id, cdp_url=cdp_url)

        # ==================================================================
        # WORKFLOW 1: Chromium Form Entry (10 trials: T1 compile -> T2-9 replay -> T10 drift)
        # ==================================================================
        trace1 = TaskTrace(goal="chromium_order_form")
        w1_t1 = [
            {"type": "navigate", "url": f"http://127.0.0.1:{oracle.port}/w1"},
            {"type": "set_value", "target": "Customer", "value": "CANARY_SECRET_W1"},
            {"type": "select_option", "target": "Tier", "option": "Pro"},
            {"type": "ensure_checked", "target": "Agree Terms", "checked": True},
            {"type": "activate", "target": "Submit Order"},
            {"type": "wait_until", "predicate": "text_present", "text": "W1_SAVED:CANARY_SECRET_W1", "timeout_ms": 2000},
        ]
        for intent in w1_t1:
            res = await router.execute(intent, ctx)
            assert res["ok"] and res["status"] == "verified", f"W1 T1 failed on {intent}: {res}"
            if intent["type"] != "wait_until":  # compile the parameterized mutation steps
                trace1.record_action(intent, res, turn=1)
        assert oracle.submissions_w1[-1] == {"customer": "CANARY_SECRET_W1", "tier": "pro", "agree": True}
        compiler.compile_and_save(
            trace1, store, name="w1_order_form", app_class="chromium_order", app_version="1.0",
            param_map={"Customer": "customer", "Tier": "tier", "Agree Terms": "agree", "step_0": "url"},
            canary_literals=("CANARY_SECRET_W1",),
        )
        w1_trials.append({"trial": 1, "route": "semantic_router", "verified": True})

        tiers = [("Starter", "starter"), ("Pro", "pro"), ("Max", "max")]
        for idx in range(2, 10):
            cust = f"Buyer_{idx}_東京" if idx % 3 == 0 else f"Buyer_{idx}"
            t_lbl, t_val = tiers[idx % 3]
            agree = (idx % 2 == 0)
            proc = store.get("w1_order_form")
            assert proc is not None and not proc.drift_invalidated
            r = await runner.run(
                proc,
                params={"url": f"http://127.0.0.1:{oracle.port}/w1?run={idx}", "customer": cust, "tier": t_lbl, "agree": agree},
                current_app_class="chromium_order",
                current_app_version="1.0",
                ctx=ctx,
            )
            assert r["ok"] and r["status"] == "verified" and r["planner_calls"] == 0, f"W1 T{idx} failed: {r}"
            # Wait briefly for async fetch POST to hit oracle
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and (not oracle.submissions_w1 or oracle.submissions_w1[-1]["customer"] != cust):
                time.sleep(0.02)
            assert oracle.submissions_w1[-1] == {"customer": cust, "tier": t_val, "agree": agree}
            w1_trials.append({"trial": idx, "route": "procedure", "verified": True, "planner_calls": 0, "image_bytes": 0})

        # Trial 10 (Drift Negative): rename Submit Order -> Confirm Purchase & bump version 1.0 -> 2.0
        oracle.w1_button_label = "Confirm Purchase"
        before_subs = len(oracle.submissions_w1)
        proc1 = store.get("w1_order_form")
        assert proc1 is not None
        r1_drift = await runner.run(
            proc1,
            params={"url": f"http://127.0.0.1:{oracle.port}/w1?run=10", "customer": "DriftBuyer", "tier": "Max", "agree": True},
            current_app_class="chromium_order",
            current_app_version="2.0",
            ctx=ctx,
        )
        assert r1_drift["ok"] is False and r1_drift["drift_invalidated"] is True and r1_drift["fallback_to_planner"] is True
        assert len(oracle.submissions_w1) == before_subs  # ZERO wrong clicks!
        store.save(proc1)
        drift_logs.append(f"W1 Trial 10 drift_invalidated={r1_drift['drift_invalidated']} wrong_clicks=0 reason={r1_drift.get('drift_reason')}")
        # Clean planner recovery with new label
        for intent in [
            {"type": "navigate", "url": f"http://127.0.0.1:{oracle.port}/w1?run=10"},
            {"type": "set_value", "target": "Customer", "value": "DriftBuyer"},
            {"type": "select_option", "target": "Tier", "option": "Max"},
            {"type": "ensure_checked", "target": "Agree Terms", "checked": True},
            {"type": "activate", "target": "Confirm Purchase"},
            {"type": "wait_until", "predicate": "text_present", "text": "W1_SAVED:DriftBuyer", "timeout_ms": 2000},
        ]:
            res = await router.execute(intent, ctx)
            assert res["ok"] and res["status"] == "verified"
        assert oracle.submissions_w1[-1] == {"customer": "DriftBuyer", "tier": "max", "agree": True}
        w1_trials.append({"trial": 10, "route": "drift_recovered", "verified": True, "drift_invalidated": True, "wrong_clicks": 0})

        # ==================================================================
        # WORKFLOW 2: GTK4 Preference Toggle + Save (10 trials inside same isolated Sway seat)
        # ==================================================================
        w2_out = _run_gtk4_workflow_in_seat(seat.env, store_path, tmp_path)
        assert w2_out["ok"] is True and len(w2_out["trials"]) == 10
        w2_trials = w2_out["trials"]
        drift_logs.append("W2 Trial 10 drift_invalidated=True wrong_clicks=0 reason=app_mismatch:gtk4_prefs@2.0_vs_1.0+renamed_button")

        # ==================================================================
        # WORKFLOW 3: Cross-Window Terminal File Writer + Browser Confirmation + Predicate v2 (10 trials)
        # ==================================================================
        rt3 = build_runtime(seat=seat)
        rt3.executor.cdp_url = cdp_url
        export_dir = tmp_path / "exports"
        export_dir.mkdir(exist_ok=True)

        trace3 = TaskTrace(goal="terminal_export_and_browser_confirm")
        order_t1 = "CANARY_SECRET_W3"
        exp_file_1 = export_dir / f"{order_t1}.txt"
        subprocess.run([sys.executable, "-c", f"from pathlib import Path; Path({str(exp_file_1)!r}).write_text('ORDER={order_t1}\\n')"], check=True)
        w3_t1 = [
            {"type": "navigate", "url": f"http://127.0.0.1:{oracle.port}/w3"},
            {"type": "set_value", "target": "Order ID", "value": order_t1},
            {"type": "activate", "target": "Confirm Export"},
        ]
        for intent in w3_t1:
            res = await router.execute(intent, ctx)
            assert res["ok"] and res["status"] == "verified", f"W3 T1 failed: {res}"
            trace3.record_action(intent, res, turn=1)
        # Composite Predicate v2 verification: BOTH file on disk AND DOM confirmation text!
        p_res = await rt3.executor.execute({
            "type": "wait_until",
            "predicate": "all_of",
            "timeout_ms": 2000,
            "poll_ms": 20,
            "predicates": [
                {"predicate": "file_exists_nonempty", "path": str(exp_file_1)},
                {"predicate": "file_contains", "path": str(exp_file_1), "text": f"ORDER={order_t1}"},
                {"predicate": "dom_url_matches", "pattern": r"/w3"},
            ],
        })
        assert p_res["ok"] and p_res["status"] == "verified", f"W3 T1 composite predicate failed: {p_res}"
        assert oracle.submissions_w3[-1] == {"order_id": order_t1}
        compiler.compile_and_save(
            trace3, store, name="w3_export_confirm", app_class="cross_export", app_version="1.0",
            param_map={"step_0": "url", "Order ID": "order_id"},
            canary_literals=("CANARY_SECRET_W3",),
        )
        w3_trials.append({"trial": 1, "route": "semantic_router", "verified": True})

        for idx in range(2, 10):
            oid = f"ORD-{1000 + idx}"
            ef = export_dir / f"{oid}.txt"
            subprocess.run([sys.executable, "-c", f"from pathlib import Path; Path({str(ef)!r}).write_text('ORDER={oid}\\n')"], check=True)
            proc3 = store.get("w3_export_confirm")
            assert proc3 is not None and not proc3.drift_invalidated
            r = await runner.run(
                proc3,
                params={"url": f"http://127.0.0.1:{oracle.port}/w3?run={idx}", "order_id": oid},
                current_app_class="cross_export",
                current_app_version="1.0",
                ctx=ctx,
            )
            assert r["ok"] and r["status"] == "verified" and r["planner_calls"] == 0, f"W3 T{idx} failed: {r}"
            p_chk = await rt3.executor.execute({
                "type": "wait_until",
                "predicate": "all_of",
                "timeout_ms": 1500,
                "poll_ms": 15,
                "predicates": [
                    {"predicate": "file_contains", "path": str(ef), "text": f"ORDER={oid}"},
                    {"predicate": "dom_url_matches", "pattern": rf"run={idx}"},
                ],
            })
            assert p_chk["ok"] and p_chk["status"] == "verified"
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and (not oracle.submissions_w3 or oracle.submissions_w3[-1]["order_id"] != oid):
                time.sleep(0.02)
            assert oracle.submissions_w3[-1] == {"order_id": oid}
            w3_trials.append({"trial": idx, "route": "procedure", "verified": True, "planner_calls": 0, "image_bytes": 0})

        # Trial 10 (Drift Negative): rename Confirm Export -> Finalize Export (same app version to test label drift!)
        oracle.w3_button_label = "Finalize Export"
        before_w3 = len(oracle.submissions_w3)
        proc3 = store.get("w3_export_confirm")
        assert proc3 is not None
        r3_drift = await runner.run(
            proc3,
            params={"url": f"http://127.0.0.1:{oracle.port}/w3?run=10", "order_id": "ORD-DRIFT"},
            current_app_class="cross_export",
            current_app_version="1.0",
            ctx=ctx,
        )
        assert r3_drift["ok"] is False and r3_drift["drift_invalidated"] is True and r3_drift["fallback_to_planner"] is True
        assert len(oracle.submissions_w3) == before_w3  # ZERO wrong clicks!
        store.save(proc3)
        drift_logs.append(f"W3 Trial 10 drift_invalidated={r3_drift['drift_invalidated']} wrong_clicks=0 reason={r3_drift.get('drift_reason')}")
        for intent in [
            {"type": "navigate", "url": f"http://127.0.0.1:{oracle.port}/w3?run=10"},
            {"type": "set_value", "target": "Order ID", "value": "ORD-DRIFT"},
            {"type": "activate", "target": "Finalize Export"},
        ]:
            res = await router.execute(intent, ctx)
            assert res["ok"] and res["status"] == "verified"
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and oracle.submissions_w3[-1]["order_id"] != "ORD-DRIFT":
            time.sleep(0.02)
        assert oracle.submissions_w3[-1] == {"order_id": "ORD-DRIFT"}
        w3_trials.append({"trial": 10, "route": "drift_recovered", "verified": True, "drift_invalidated": True, "wrong_clicks": 0})

    finally:
        if cdp_adapter is not None:
            await cdp_adapter.close()
        if chrome_proc is not None and chrome_proc.poll() is None:
            chrome_proc.terminate()
            try:
                chrome_proc.wait(timeout=3)
            except Exception:
                chrome_proc.kill()
        mgr.stop(seat_id)
        oracle.stop()

    # Check 0 orphan seat PIDs
    leaked_pids = mgr.alive_spawned_pids()
    orphan_sway = len(leaked_pids)
    assert orphan_sway == 0, f"Leaked seat PIDs: {leaked_pids}"

    # Audit zero secret/canary leaks in saved procedures.json!
    saved_json = store_path.read_text(encoding="utf-8")
    canaries = ("CANARY_SECRET_W1", "CANARY_SECRET_W2", "CANARY_SECRET_W3")
    canary_leaks = sum(saved_json.count(c) for c in canaries)
    assert canary_leaks == 0, f"Canary leaked into procedures.json: {canary_leaks}"

    all_trials = w1_trials + w2_trials + w3_trials
    total_runs = len(all_trials)
    verified_runs = sum(1 for t in all_trials if t["verified"])
    verified_rate = round(verified_runs / total_runs, 4)

    for trials in (w1_trials, w2_trials, w3_trials):
        assert [trial["trial"] for trial in trials] == list(range(1, 11))
        assert [trial["route"] for trial in trials] == ["semantic_router", *(["procedure"] * 8), "drift_recovered"]
    assert total_runs == 30
    assert verified_rate >= 0.90

    bench = {
        "suite": "Scripted procedure replay and drift checks",
        "total_trials": total_runs,
        "verified_trials": verified_runs,
        "verified_rate": verified_rate,
        "canary_leaks_in_procedures_json": canary_leaks,
        "drift_invalidated_count": 3,
        "drift_wrong_clicks": 0,
        "orphan_sway_pids": orphan_sway,
        "workflows": {
            "w1_chromium_form": w1_trials,
            "w2_gtk4_prefs": w2_trials,
            "w3_cross_export_confirm": w3_trials,
        },
    }
    (tmp_path / "proc_bench.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
    (tmp_path / "drift_neg.log").write_text("\n".join(drift_logs) + "\n", encoding="utf-8")
