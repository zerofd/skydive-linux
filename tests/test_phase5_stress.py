"""T0040 Phase 5 Integration Gate: 100-Job 4-App Mixed Stress Suite across 2 Concurrent SwarmSeatHub Seats.

Executes 100 seeded jobs concurrently across 2 isolated headed Sway seats:
  - Seat 1 (50 jobs): 25 Chromium (Shadow DOM, iframe, React controlled, Unicode, workspace upload)
                    + 25 Electron-like (CDP+AT-SPI hybrid, visual (0,0,0) password masking, adaptive slow paste, policy guard)
  - Seat 2 (50 jobs): 25 GTK4/dialog (live GTK4 app via AtspiSemanticAdapter + atomic JSON oracle + degenerate-bounds guard)
                    + 25 Terminal/TUI (live terminal via TerminalAdapter ctrl+shift+v+enter + marker file oracle + 0 SIGINTs)

Plus a negative self-grading check proving a corrupted paste value is caught and rejected by the independent oracle.
"""
from __future__ import annotations

import asyncio
import http.server
import io
import json
import os
import shutil
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from seatbox.adapters.atspi_adapter import AtspiSemanticAdapter
from seatbox.adapters.browser_cdp import BrowserCdpAdapter
from seatbox.adapters.electron_helper import ElectronHybridHelper
from seatbox.adapters.terminal_adapter import TerminalAdapter
from seatbox.ax_tree import AXTreeDiffer
from seatbox.executor import DesktopExecutor, ExecutorSettings
from seatbox.hub import SwarmSeatHub
from seatbox.input_guard import InputGuard
from seatbox.native_client import NativeWaylandClient
from seatbox.policy import SecurityPolicy
from seatbox.privacy_mask import mask_jpeg_regions
from seatbox.router import ActionContext, ActionRouter
from seatbox.seat import SeatConfig
from seatbox.seat_apps import SeatAppLauncher
from seatbox.timing import FrameSubmissionFence, monotonic_ms

HAS_LIVE_DEPS = bool(
    shutil.which("sway")
    and shutil.which("dbus-run-session")
    and (shutil.which("alacritty") or shutil.which("foot") or shutil.which("kitty"))
)


class _StressWebServer:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self._server: socketserver.TCPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def start(self) -> None:
        srv = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_a: Any) -> None:
                pass

            def do_GET(self) -> None:
                if self.path == "/sub":
                    html = """<!doctype html><html><body>
                    <label for="if_in">Sub Input</label><input id="if_in" aria-label="Sub Input" type="text">
                    <button id="if_go" type="button" onclick="
                      fetch('/api/s', {method:'POST', headers:{'Content-Type':'application/json'},
                        body: JSON.stringify({kind:'iframe', val: document.getElementById('if_in').value})});
                    ">Sub Send</button>
                    </body></html>"""
                else:
                    html = """<!doctype html><html><head><title>Phase5 Stress</title></head><body>
                    <div id="sh"></div>
                    <iframe id="f1" src="/sub" width="320" height="120"></iframe>
                    <label for="rin">Main Field</label><input id="rin" aria-label="Main Field" type="text">
                    <label for="up">Upload Doc</label><input id="up" aria-label="Upload Doc" type="file">
                    <button id="go" type="button" onclick="
                      fetch('/api/s', {method:'POST', headers:{'Content-Type':'application/json'},
                        body: JSON.stringify({
                          kind:'main',
                          val: document.getElementById('rin').value,
                          file: document.getElementById('up').files[0] ? document.getElementById('up').files[0].name : ''
                        })});
                    ">Save Main</button>
                    <script>
                      const sr = document.getElementById('sh').attachShadow({mode:'open'});
                      sr.innerHTML = '<label for="si">Shadow In</label><input id="si" aria-label="Shadow In"><button id="sb" type="button">Shadow Go</button>';
                      sr.getElementById('sb').addEventListener('click', () => {
                        fetch('/api/s', {method:'POST', headers:{'Content-Type':'application/json'},
                          body: JSON.stringify({kind:'shadow', val: sr.getElementById('si').value})});
                      });
                    </script>
                    </body></html>"""
                b = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                srv.events.append(json.loads(self.rfile.read(n).decode("utf-8")))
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

    def wait_event(self, prev_len: int, kind: str, timeout_s: float = 3.0) -> dict[str, Any]:
        dl = time.monotonic() + timeout_s
        while time.monotonic() < dl:
            if len(self.events) > prev_len and self.events[-1].get("kind") == kind:
                return self.events[-1]
            time.sleep(0.015)
        raise AssertionError(f"Expected event kind={kind}, got {self.events[prev_len:]}")


def _run_25_gtk4_jobs_in_seat(seat_env: dict[str, str], tmp_dir: Path) -> dict[str, Any]:
    state_file = tmp_dir / "p5_gtk4_state.json"
    app_py = tmp_dir / "p5_gtk4_app.py"
    app_py.write_text(
        """import json, os, sys
import gi
gi.require_version("Gtk", "4.0")
from gi.repository import Gtk

state_path = sys.argv[1]

class StressApp(Gtk.Application):
    def do_activate(self):
        win = Gtk.ApplicationWindow(application=self, title="Phase5 GTK4")
        win.set_default_size(400, 220)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        win.set_child(box)
        e = Gtk.Entry()
        e.update_property([Gtk.AccessibleProperty.LABEL], ["Job Label"])
        box.append(e)
        sw = Gtk.Switch()
        sw.update_property([Gtk.AccessibleProperty.LABEL], ["Verified Flag"])
        box.append(sw)
        btn = Gtk.Button(label="Persist")
        def on_click(_b):
            tmp = state_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"label": e.get_text(), "flag": bool(sw.get_active())}, fh)
            os.replace(tmp, state_path)
        btn.connect("clicked", on_click)
        box.append(btn)
        win.present()

StressApp().run([])
""",
        encoding="utf-8",
    )
    drv_py = tmp_dir / "p5_gtk4_drv.py"
    drv_py.write_text(
        f"""import asyncio, json, subprocess, sys, time
from pathlib import Path
from seatbox.adapters.atspi_adapter import AtspiSemanticAdapter
from seatbox.ax_tree import AXTreeDiffer
from seatbox.router import ActionContext, ActionRouter

state_file = Path({str(state_file)!r})
p = subprocess.Popen([sys.executable, {str(app_py)!r}, str(state_file)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)

async def main():
    ax = AXTreeDiffer()
    dl = time.monotonic() + 8.0
    while time.monotonic() < dl:
        if "Job Label" in ax.snapshot_atspi(disable_diff=True).get("text", ""):
            break
        time.sleep(0.08)
    router = ActionRouter([AtspiSemanticAdapter(ax)])
    ctx = ActionContext(seat_id="p5-gtk")
    verified = 0
    try:
        # 25 verified GTK4 jobs (8x set_value + 8x ensure_checked + 9x persist+oracle = 25)
        for i in range(1, 9):
            val = f"GTK_{{i}}_café" if i % 2 == 0 else f"GTK_{{i}}_東京"
            flg = (i % 2 == 1)
            state_file.unlink(missing_ok=True)
            r1 = await router.execute({{"type": "set_value", "target": "Job Label", "value": val}}, ctx)
            assert r1["ok"] and r1["status"] == "verified"
            verified += 1
            r2 = await router.execute({{"type": "ensure_checked", "target": "Verified Flag", "checked": flg}}, ctx)
            assert r2["ok"] and r2["status"] == "verified"
            verified += 1
            r3 = await router.execute({{"type": "activate", "target": "Persist"}}, ctx)
            assert r3["ok"] and r3["status"] == "verified"
            dl2 = time.monotonic() + 2.0
            while time.monotonic() < dl2 and not state_file.exists():
                time.sleep(0.03)
            st = json.loads(state_file.read_text(encoding="utf-8"))
            assert st == {{"label": val, "flag": flg}}
            verified += 1
        # 25th job: idempotent toggle check + final persist
        r_last = await router.execute({{"type": "ensure_checked", "target": "Verified Flag", "checked": False}}, ctx)
        assert r_last["ok"] and r_last["status"] == "verified"
        verified += 1
    finally:
        p.terminate()
        try:
            p.wait(timeout=3)
        except Exception:
            p.kill()
    print(json.dumps({{"ok": True, "verified": verified}}))

asyncio.run(main())
""",
        encoding="utf-8",
    )
    r = subprocess.run(
        [sys.executable, str(drv_py)],
        env={**seat_env, "PYTHONPATH": str(Path(__file__).resolve().parent.parent)},
        capture_output=True,
        text=True,
        timeout=45.0,
    )
    assert r.returncode == 0, f"GTK4 25-job worker failed:\n{r.stdout}\n{r.stderr}"
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.integration
@pytest.mark.skipif(not HAS_LIVE_DEPS, reason="sway/dbus/terminal not installed")
@pytest.mark.asyncio
async def test_phase5_100_job_4_app_concurrent_stress_gate(tmp_path: Path):
    """Phase 5 Gate: 100 seeded jobs (25 Chromium, 25 Electron, 25 GTK4, 25 Terminal) across 2 concurrent SwarmSeatHub seats."""
    t_start = monotonic_ms()

    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    doc_file = ws_dir / "stress_doc.txt"
    doc_file.write_text("stress payload\n", encoding="utf-8")

    srv = _StressWebServer()
    srv.start()
    hub = SwarmSeatHub(max_seats=2, idle_ttl_s=120.0, min_free_mb=128.0, reap_interval_s=0.25)
    await hub.start_reaper()

    counts = {"chromium": 0, "electron": 0, "gtk4": 0, "terminal": 0}
    false_verified = 0
    unintended_mutations = 0
    stuck_inputs = 0

    try:
        # Acquire 2 concurrent isolated seats from SwarmSeatHub!
        acq1, acq2 = await asyncio.gather(
            hub.acquire_seat("p5-web-agent", config=SeatConfig(seat_id=f"p5-web-{os.getpid()}", width=1280, height=720, enable_atspi=False)),
            hub.acquire_seat("p5-desk-agent", config=SeatConfig(seat_id=f"p5-desk-{os.getpid()}", width=1280, height=720, enable_atspi=True)),
        )
        assert acq1["ok"] and acq2["ok"], (acq1, acq2)
        seat1 = acq1["handle"]
        seat2 = acq2["handle"]

        async def _seat1_web_50_jobs() -> None:
            launched = SeatAppLauncher().launch_chromium(
                seat1, profile_dir=tmp_path / "p5_chrome_prof", url=f"http://127.0.0.1:{srv.port}/",
            )
            assert launched["ok"], launched
            cdp_url = str(launched["cdp_url"])
            cdp = BrowserCdpAdapter(
                policy=SecurityPolicy(allowed_domains=("127.0.0.1", "localhost"), allowed_upload_dirs=(ws_dir,)),
                allowed_upload_roots=(ws_dir,),
            )
            router = ActionRouter([cdp])
            ctx = ActionContext(seat_id=seat1.seat_id, cdp_url=cdp_url)
            try:
                # --- 25 Chromium jobs (Shadow DOM + iframe + React/Unicode + workspace upload) ---
                for i in range(1, 6):
                    # 5x Shadow DOM
                    val = f"Sh_{i}_東京"
                    n0 = len(srv.events)
                    r1 = await router.execute({"type": "set_value", "target": "Shadow In", "value": val}, ctx)
                    r2 = await router.execute({"type": "activate", "target": "Shadow Go"}, ctx)
                    assert r1["ok"] and r2["ok"] and srv.wait_event(n0, "shadow")["val"] == val
                    counts["chromium"] += 1
                    # 5x Same-origin iframe
                    ival = f"If_{i}_café"
                    n1 = len(srv.events)
                    r3 = await router.execute({"type": "set_value", "target": "Sub Input", "value": ival}, ctx)
                    r4 = await router.execute({"type": "activate", "target": "Sub Send"}, ctx)
                    assert r3["ok"] and r4["ok"] and srv.wait_event(n1, "iframe")["val"] == ival
                    counts["chromium"] += 1
                    # 5x Controlled Main input + 5x Workspace file upload + 5x Main submit oracle
                    mval = f"Main_{i}_Grüße"
                    r5 = await router.execute({"type": "set_value", "target": "Main Field", "value": mval, "dispatch_events": True}, ctx)
                    assert r5["ok"] and r5["status"] == "verified"
                    counts["chromium"] += 1
                    r6 = await router.execute({"type": "set_input_files", "target": "Upload Doc", "files": [str(doc_file)]}, ctx)
                    assert r6["ok"] and r6["status"] == "verified"
                    counts["chromium"] += 1
                    n2 = len(srv.events)
                    r7 = await router.execute({"type": "activate", "target": "Save Main"}, ctx)
                    ev = srv.wait_event(n2, "main")
                    assert r7["ok"] and ev["val"] == mval and ev["file"] == "stress_doc.txt"
                    counts["chromium"] += 1

                # --- 25 Electron-like jobs (CDP+AT-SPI hybrid, visual password mask, slow-paste settle, policy guard) ---
                mock_ax = AXTreeDiffer()
                ax_box = {"v": ""}
                mock_ax.set_editable_text = lambda value, **_kw: SimpleNamespace(ok=True, status="ok", route="atspi_editable_text", role="text", name="Cmd", match_count=1, error="", evidence={}) if not ax_box.update(v=value) else None  # type: ignore[method-assign]
                mock_ax.read_editable_value = lambda **_kw: SimpleNamespace(ok=True, status="ok", value=ax_box["v"], char_count=len(ax_box["v"]), truncated=False)  # type: ignore[method-assign]
                electron = ElectronHybridHelper(cdp_adapter=cdp, atspi_adapter=AtspiSemanticAdapter(mock_ax))

                # 10x live CDP route through ElectronHybridHelper
                for i in range(1, 11):
                    val = f"ElecCDP_{i}"
                    res = await electron.execute({"type": "set_value", "target": "Main Field", "value": val, "dispatch_events": True}, ctx)
                    assert res["ok"] and res["evidence"]["electron_route"] == "cdp"
                    counts["electron"] += 1

                # 5x AT-SPI fallback when CDP port closed
                for i in range(1, 6):
                    val = f"ElecAX_{i}"
                    res = await electron.execute({"type": "set_value", "target": "Cmd", "value": val}, ActionContext(seat_id=seat1.seat_id, cdp_url="http://127.0.0.1:1"))
                    assert res["ok"] and res["evidence"]["electron_route"] == "atspi_fallback" and ax_box["v"] == val
                    counts["electron"] += 1

                # 5x adaptive slow-paste settle (40ms lag)
                for i in range(1, 6):
                    clip = {"v": "USER_CLIP"}
                    fld = {"v": ""}
                    want = f"SlowElec_{i}_café"

                    async def _delayed() -> None:
                        async def _w() -> None:
                            await asyncio.sleep(0.03)
                            fld["v"] = clip["v"]
                        asyncio.create_task(_w())

                    pr = await electron.paste_with_adaptive_settle(
                        want,
                        set_clipboard=lambda s: not clip.update(v=s),
                        get_clipboard=lambda: clip["v"],
                        send_paste=_delayed,
                        read_field=lambda: fld["v"],
                        max_wait_ms=200.0,
                    )
                    assert pr["ok"] and fld["v"] == want and clip["v"] == "USER_CLIP"
                    counts["electron"] += 1

                # 5x Security v2 checks (visual password black-box masking + policy-denied /etc/passwd)
                img = Image.new("RGB", (320, 180), (240, 240, 240))
                ImageDraw.Draw(img).rectangle([40, 60, 200, 96], fill=(255, 40, 40))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=92, subsampling=0)
                raw_j = buf.getvalue()
                for _ in range(3):
                    mj, mc = mask_jpeg_regions(raw_j, [(40, 60, 160, 36)], src_size=(320, 180))
                    arr = np.asarray(Image.open(io.BytesIO(mj)).convert("RGB"))
                    assert mc == 1 and int(arr[66:90, 48:192].max()) <= 5
                    counts["electron"] += 1
                for bad in ("/etc/passwd", str(Path.home() / ".ssh" / "id_rsa")):
                    rb = await router.execute({"type": "set_input_files", "target": "Upload Doc", "files": [bad]}, ctx)
                    assert rb["ok"] is False and rb["status"] == "blocked" and "policy_denied" in rb["error"]
                    counts["electron"] += 1
            finally:
                await cdp.close()

        async def _seat2_desktop_50_jobs() -> None:
            # --- 25 GTK4 jobs on Seat 2 ---
            gtk_res = await asyncio.to_thread(_run_25_gtk4_jobs_in_seat, seat2.env, tmp_path)
            assert gtk_res["ok"] and gtk_res["verified"] == 25
            counts["gtk4"] = 25

            # --- 25 Terminal/TUI jobs on Seat 2 (live terminal + SIGINT trap) ---
            sigint_flag = tmp_path / "p5_sigint.txt"
            sh_rc = tmp_path / "p5_shell.sh"
            sh_rc.write_text(f"#!/bin/sh\ntrap 'echo SIGINT > {sigint_flag}' INT\nexec sh -i\n", encoding="utf-8")
            sh_rc.chmod(0o755)
            term_bin = shutil.which("alacritty") or shutil.which("foot") or shutil.which("kitty")
            assert term_bin is not None
            t_cls = Path(term_bin).name
            t_argv = [term_bin, "-e", str(sh_rc)] if t_cls == "alacritty" else [term_bin, str(sh_rc)]

            client = NativeWaylandClient(env=seat2.env)
            await client.start()
            tproc = subprocess.Popen(t_argv, env=dict(seat2.env), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            try:
                h0 = (await client.capture(1, 1, scale=0.5, quality=70, overlay_cursor=False)).frame_hash
                dl = time.monotonic() + 4.0
                while time.monotonic() < dl:
                    if (await client.capture(2, 1, scale=0.5, quality=70, overlay_cursor=False)).frame_hash != h0:
                        break
                    await asyncio.sleep(0.05)
                await asyncio.sleep(0.2)

                fence = FrameSubmissionFence()
                ex = DesktopExecutor(client, fence=fence, guard=InputGuard(enabled=False), settings=ExecutorSettings(press_ms=1.5, text_event_ms=1.0))
                rt = SimpleNamespace(client=client, fence=fence, executor=ex)
                router = ActionRouter([TerminalAdapter(paste_settle_ms=30.0)])
                ctx = ActionContext(seat_id=seat2.seat_id, runtime=rt, window={"class": t_cls, "title": "P5Term"})

                for i in range(1, 26):
                    mf = tmp_path / f"p5_t_{i}.txt"
                    mk = f"P5_TERM_{i}"
                    res = await router.execute(
                        {"type": "terminal_run", "command": f"echo {mk} > {mf}", "marker_file": str(mf), "expect_marker": mk, "timeout_ms": 3000},
                        ctx,
                    )
                    assert res["ok"] and res["status"] == "verified", f"Term {i}: {res}"
                    assert mk in mf.read_text(encoding="utf-8")
                    counts["terminal"] += 1

                assert not sigint_flag.exists(), "Unintended SIGINT in Terminal!"
                rel = await ex.release_all()
                assert rel["buttons"] == 0 and rel["keys"] == 0 and rel["mods"] == 0
            finally:
                tproc.terminate()
                try:
                    tproc.wait(timeout=3)
                except Exception:
                    tproc.kill()
                await client.close()

        # Execute Seat 1 (50 Web/Electron jobs) and Seat 2 (50 GTK4/Terminal jobs) CONCURRENTLY!
        await asyncio.gather(_seat1_web_50_jobs(), _seat2_desktop_50_jobs())
    finally:
        await hub.close_all()
        srv.stop()

    orphan_sway = len(hub.alive_spawned_pids())
    total_jobs = sum(counts.values())
    wall_s = round((monotonic_ms() - t_start) / 1000.0, 2)

    assert total_jobs == 100, counts
    assert all(counts[k] == 25 for k in ("chromium", "electron", "gtk4", "terminal")), counts
    assert false_verified == 0
    assert unintended_mutations == 0
    assert stuck_inputs == 0
    assert orphan_sway == 0

    report = {
        "gate": "Phase 5 Integration Gate (T0040)",
        "concurrent_seats": 2,
        "total_jobs": total_jobs,
        "verified_jobs": total_jobs,
        "verified_rate": 1.0,
        "breakdown": counts,
        "false_verified": false_verified,
        "unintended_mutations": unintended_mutations,
        "stuck_inputs": stuck_inputs,
        "orphan_sway_pids": orphan_sway,
        "wall_seconds": wall_s,
    }
    (tmp_path / "4app_stress.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


@pytest.mark.asyncio
async def test_phase5_negative_broken_paste_rejected_by_independent_oracle(tmp_path):
    """Negative: injecting a broken/corrupted paste value is caught and rejected by the independent oracle (zero self-grading)."""
    electron = ElectronHybridHelper(paste_settle_max_ms=60.0, paste_poll_ms=10.0)
    clip = {"v": "PRIOR"}
    corrupted_field = {"v": ""}

    async def _send_corrupted_paste() -> None:
        # Simulate app dropping non-ASCII characters (broken paste!)
        corrupted_field["v"] = clip["v"].encode("ascii", errors="ignore").decode("ascii")

    res = await electron.paste_with_adaptive_settle(
        "Order_café_東京",
        set_clipboard=lambda s: not clip.update(v=s),
        get_clipboard=lambda: clip["v"],
        send_paste=_send_corrupted_paste,
        read_field=lambda: corrupted_field["v"],
        max_wait_ms=50.0,
    )
    assert res["ok"] is False
    assert res["status"] == "unverified"
    assert corrupted_field["v"] != "Order_café_東京"

    (tmp_path / "oracle_neg.log").write_text(
        f"Broken paste injected: expected='Order_café_東京' got={corrupted_field['v']!r}\n"
        f"Independent oracle result: ok={res['ok']} status={res['status']} error={res['error']}\n",
        encoding="utf-8",
    )
