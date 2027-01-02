"""24 real Linux application tasks (Terminal/SQLite, Chromium, GTK4, LibreOffice/Cross-App) with deterministic out-of-band verifiers (T0054)."""
from __future__ import annotations

import csv
import hashlib
import http.server
import logging
import json
import sqlite3
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

from ..rl_env import RLTaskSpec, RLVerifyResult

_RL_WEB_PAGES: dict[str, str] = {
    "/rl07": """<!doctype html><html><head><meta charset="utf-8"><title>RL07 Ticket</title></head><body>
      <label for="t_subj">Ticket Subject</label><input id="t_subj" aria-label="Ticket Subject" type="text">
      <label for="t_sev">Severity</label>
      <select id="t_sev" aria-label="Severity"><option value="low">Low</option><option value="high">High</option></select>
      <button id="t_go" type="button" onclick="fetch('/api/rl',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({kind:'rl07',subject:document.getElementById('t_subj').value,severity:document.getElementById('t_sev').value})})">Create Ticket</button>
    </body></html>""",
    "/rl08": """<!doctype html><html><head><meta charset="utf-8"><title>RL08 Shadow</title></head><body>
      <div id="sh_host"></div>
      <script>
        const sr = document.getElementById('sh_host').attachShadow({mode:'open'});
        sr.innerHTML = '<label for="s_sku">Shadow SKU</label><input id="s_sku" aria-label="Shadow SKU"><button id="s_btn" type="button">Commit SKU</button>';
        sr.getElementById('s_btn').addEventListener('click', () => {
          fetch('/api/rl',{method:'POST',headers:{'Content-Type':'application/json'},
            body:JSON.stringify({kind:'rl08',sku:sr.getElementById('s_sku').value})});
        });
      </script>
    </body></html>""",
    "/rl09_frame": """<!doctype html><html><head><meta charset="utf-8"></head><body>
      <label for="rcp">Recipient</label><input id="rcp" aria-label="Recipient" type="text">
      <button id="send_r" type="button" onclick="fetch('/api/rl',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({kind:'rl09',recipient:document.getElementById('rcp').value})})">Ship Record</button>
    </body></html>""",
    "/rl09": """<!doctype html><html><head><meta charset="utf-8"><title>RL09 Iframe</title></head><body>
      <iframe src="/rl09_frame" width="380" height="140"></iframe>
    </body></html>""",
    "/rl10": """<!doctype html><html><head><meta charset="utf-8"><title>RL10 Upload</title></head><body>
      <label for="u_csv">Report CSV</label><input id="u_csv" aria-label="Report CSV" type="file">
      <button id="u_go" type="button" onclick="const f=document.getElementById('u_csv').files[0]; if(!f)return; f.text().then(t=>fetch('/api/rl',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({kind:'rl10',file:f.name,rows:t.trim().split('\\n').length})}))">Submit CSV</button>
    </body></html>""",
    "/rl11": """<!doctype html><html><head><meta charset="utf-8"><title>RL11 Wizard</title></head><body>
      <label for="w_name">Project Code</label><input id="w_name" aria-label="Project Code" type="text">
      <button id="w_next" type="button" onclick="document.getElementById('w_mod').style.display='block'">Next Step</button>
      <div id="w_mod" style="display:none"><button id="w_ok" type="button" onclick="fetch('/api/rl',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({kind:'rl11',code:document.getElementById('w_name').value,confirmed:true})})">Confirm Launch</button></div>
    </body></html>""",
    "/rl12": """<!doctype html><html><head><meta charset="utf-8"><title>RL12 Token</title></head><body>
      <div id="rl12_tok">TOKEN-RL12-VERIFIED</div>
    </body></html>""",
    "/rl23": """<!doctype html><html><head><meta charset="utf-8"><title>RL23 ODS Upload</title></head><body>
      <label for="ods_in">Invoice Sheet</label><input id="ods_in" aria-label="Invoice Sheet" type="file">
      <button id="ods_go" type="button" onclick="const f=document.getElementById('ods_in').files[0]; if(!f)return; fetch('/api/rl',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({kind:'rl23',file:f.name,size:f.size})})">Upload Sheet</button>
    </body></html>""",
    "/rl24": """<!doctype html><html><head><meta charset="utf-8"><title>RL24 Audit</title></head><body>
      <label for="aud_tot">Inventory Total</label><input id="aud_tot" aria-label="Inventory Total" type="text">
      <button id="aud_go" type="button" onclick="fetch('/api/rl',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({kind:'rl24',total:document.getElementById('aud_tot').value})})">Submit Audit</button>
    </body></html>""",
}

_RL_GTK_APP_SRC = """import json, os, sqlite3, sys
import gi
gi.require_version("Gtk", "4.0")
from gi.repository import Gtk

state_path = sys.argv[1]
db_path = sys.argv[2] if len(sys.argv) > 2 else ""
decoy_hit = {"v": False}

class RLPrefsWindow(Gtk.Application):
    def do_activate(self):
        win = Gtk.ApplicationWindow(application=self, title="RL GTK4 App")
        win.set_default_size(440, 300)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        win.set_child(box)

        e_ws = Gtk.Entry()
        e_ws.update_property([Gtk.AccessibleProperty.LABEL], ["Workspace Name"])
        box.append(e_ws)

        sw_sync = Gtk.Switch()
        sw_sync.update_property([Gtk.AccessibleProperty.LABEL], ["Cloud Sync"])
        box.append(sw_sync)

        e_auth = Gtk.Entry()
        e_auth.update_property([Gtk.AccessibleProperty.LABEL], ["Author Alias"])
        box.append(e_auth)

        e_loc = Gtk.Entry()
        e_loc.update_property([Gtk.AccessibleProperty.LABEL], ["Locale Code"])
        box.append(e_loc)

        b_decoy = Gtk.Button(label="Purge All")
        b_decoy.connect("clicked", lambda _b: decoy_hit.update(v=True))
        box.append(b_decoy)

        b_save = Gtk.Button(label="Save Preferences")
        def on_save(_b):
            data = {
                "workspace": e_ws.get_text(),
                "sync": bool(sw_sync.get_active()),
                "author": e_auth.get_text(),
                "locale": e_loc.get_text(),
                "decoy_touched": bool(decoy_hit["v"]),
            }
            tmp = state_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False)
            os.replace(tmp, state_path)
            if db_path:
                con = sqlite3.connect(db_path)
                con.execute("CREATE TABLE IF NOT EXISTS approvals (workspace TEXT, sync INT)")
                con.execute("INSERT INTO approvals VALUES (?, ?)", (data["workspace"], 1 if data["sync"] else 0))
                con.commit()
                con.close()
        b_save.connect("clicked", on_save)
        box.append(b_save)
        win.present()

RLPrefsWindow().run([])
"""


class _RLWebOracle:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._srv: http.server.ThreadingHTTPServer | None = None
        self._thr: threading.Thread | None = None
        self.base_url: str = ""

    def start(self) -> str:
        owner = self

        class _H(http.server.BaseHTTPRequestHandler):
            def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
                logging.getLogger(__name__).debug("Fixture request status=%s bytes=%s", code, size)

            def do_GET(self) -> None:
                b = _RL_WEB_PAGES.get(self.path, "<html><body>404</body></html>").encode("utf-8")
                self.send_response(200 if self.path in _RL_WEB_PAGES else 404)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(b)

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                ev = json.loads(self.rfile.read(n).decode("utf-8"))
                with owner._lock:
                    owner.events.append(ev)
                out = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(out)

        class _ReusableServer(http.server.ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._srv = _ReusableServer(("127.0.0.1", 0), _H)
        self.base_url = f"http://127.0.0.1:{self._srv.server_address[1]}"
        self._thr = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thr.start()
        return self.base_url

    def stop(self) -> None:
        if self._srv:
            self._srv.shutdown()
            self._srv.server_close()

    def latest(self, kind: str, wait_s: float = 0.35) -> dict[str, Any] | None:
        dl = time.monotonic() + wait_s
        while time.monotonic() < dl:
            with self._lock:
                for ev in reversed(self.events):
                    if ev.get("kind") == kind:
                        return dict(ev)
            time.sleep(0.015)
        return None


def _setup_web(ep: dict[str, Any], route: str) -> dict[str, Any]:
    srv = _RLWebOracle()
    base = srv.start()
    ep["cleanups"].append(srv.stop)
    return {"web_oracle": srv, "base_url": base, "app_url": f"{base}{route}"}


def _setup_gtk(ep: dict[str, Any], *, with_db: bool = False) -> dict[str, Any]:
    ws: Path = ep["workspace"]
    state_file = ws / "gtk_state.json"
    db_file = ws / "approvals.db"
    app_py = ws / "rl_gtk_app.py"
    app_py.write_text(_RL_GTK_APP_SRC, encoding="utf-8")
    argv = [sys.executable, str(app_py), str(state_file)]
    if with_db:
        argv.append(str(db_file))
    p = subprocess.Popen(argv, env=dict(ep["seat_env"]), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    ep["procs"].append(p)
    return {"gtk_state_file": state_file, "gtk_db_file": db_file}


def _wait_json(path: Path, timeout_s: float = 0.6) -> dict[str, Any] | None:
    dl = time.monotonic() + timeout_s
    while time.monotonic() < dl:
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        time.sleep(0.02)
    return None


def build_default_task_catalog() -> dict[str, RLTaskSpec]:
    """Returns 24 real Linux tasks across Terminal/SQLite, Browser, GTK4, and LibreOffice/Cross-App."""
    specs: list[RLTaskSpec] = []

    # ================== 1. TERMINAL + FILESYSTEM / SQLITE (RL-01..RL-06) ==================
    specs.append(RLTaskSpec(
        task_id="RL-01", category="terminal_sqlite", title="Create UTF-8 CSV ledger",
        instruction="Create ledger.csv in workspace with header id,city,amount and 2 rows: 1,München,120 and 2,東京,340.",
        setup_fn=lambda _ep: {},
        verify_fn=lambda ep: (
            lambda p: RLVerifyResult("RL-01", True, 1.0, "CSV rows verified", checked_artifacts={"rows": 2})
            if p.exists() and list(csv.reader(p.read_text(encoding="utf-8").splitlines())) == [["id", "city", "amount"], ["1", "München", "120"], ["2", "東京", "340"]]
            else RLVerifyResult("RL-01", False, 0.0, "ledger.csv missing or mismatch", failure_category="oracle_mismatch")
        )(ep["workspace"] / "ledger.csv"),
        reference_actions=[
            {"type": "shell", "command": "printf 'id,city,amount\\n1,München,120\\n2,東京,340\\n' > ledger.csv"},
            {"type": "finish"},
        ],
    ))

    def _v_rl02(ep: dict[str, Any]) -> RLVerifyResult:
        db = ep["workspace"] / "inventory.db"
        if not db.exists():
            return RLVerifyResult("RL-02", False, 0.0, "inventory.db missing", failure_category="oracle_mismatch")
        con = sqlite3.connect(str(db))
        try:
            rows = sorted(con.execute("SELECT sku, qty FROM items").fetchall())
        except sqlite3.Error as exc:
            return RLVerifyResult("RL-02", False, 0.0, str(exc), failure_category="oracle_mismatch")
        finally:
            con.close()
        ok = rows == [("SKU-A", 10), ("SKU-B", 25), ("SKU-C", 5)]
        return RLVerifyResult("RL-02", ok, 1.0 if ok else 0.0, f"rows={rows}", "" if ok else "oracle_mismatch", {"rows": rows})

    specs.append(RLTaskSpec(
        task_id="RL-02", category="terminal_sqlite", title="Create SQLite inventory DB with 3 SKUs",
        instruction="Create inventory.db with table items(sku TEXT, qty INT) containing (SKU-A,10), (SKU-B,25), (SKU-C,5).",
        setup_fn=lambda _ep: {},
        verify_fn=_v_rl02,
        reference_actions=[
            {"type": "sqlite_exec", "db": "inventory.db", "sql": "CREATE TABLE items(sku TEXT, qty INT); INSERT INTO items VALUES ('SKU-A',10),('SKU-B',25),('SKU-C',5);"},
            {"type": "finish"},
        ],
    ))

    def _s_rl03(ep: dict[str, Any]) -> dict[str, Any]:
        con = sqlite3.connect(str(ep["workspace"] / "orders.db"))
        con.executescript("CREATE TABLE orders(id TEXT PRIMARY KEY, status TEXT); INSERT INTO orders VALUES ('ORD-404','PENDING'),('ORD-405','PENDING');")
        con.commit()
        con.close()
        return {}

    def _v_rl03(ep: dict[str, Any]) -> RLVerifyResult:
        con = sqlite3.connect(str(ep["workspace"] / "orders.db"))
        try:
            rows = dict(con.execute("SELECT id, status FROM orders").fetchall())
        finally:
            con.close()
        ok = rows == {"ORD-404": "SHIPPED", "ORD-405": "PENDING"}
        return RLVerifyResult("RL-03", ok, 1.0 if ok else 0.0, f"orders={rows}", "" if ok else "oracle_mismatch", rows)

    specs.append(RLTaskSpec(
        task_id="RL-03", category="terminal_sqlite", title="Selective SQLite order update without mutating sibling",
        instruction="Update ORD-404 status to SHIPPED in orders.db while leaving ORD-405 PENDING.",
        setup_fn=_s_rl03,
        verify_fn=_v_rl03,
        reference_actions=[
            {"type": "sqlite_exec", "db": "orders.db", "sql": "UPDATE orders SET status='SHIPPED' WHERE id='ORD-404';"},
            {"type": "finish"},
        ],
    ))

    def _s_rl04(ep: dict[str, Any]) -> dict[str, Any]:
        ws: Path = ep["workspace"]
        (ws / "a.bin").write_bytes(b"alpha-payload-04\n")
        (ws / "b.bin").write_bytes(b"beta-payload-04\n")
        return {
            "expect_hashes": {
                "a.bin": hashlib.sha256(b"alpha-payload-04\n").hexdigest(),
                "b.bin": hashlib.sha256(b"beta-payload-04\n").hexdigest(),
            }
        }

    def _v_rl04(ep: dict[str, Any]) -> RLVerifyResult:
        mf = ep["workspace"] / "SHA256SUMS"
        if not mf.exists():
            return RLVerifyResult("RL-04", False, 0.0, "SHA256SUMS missing", failure_category="oracle_mismatch")
        got = {}
        for line in mf.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2:
                got[parts[1]] = parts[0]
        ok = got == ep["expect_hashes"]
        return RLVerifyResult("RL-04", ok, 1.0 if ok else 0.0, f"got={got}", "" if ok else "oracle_mismatch")

    specs.append(RLTaskSpec(
        task_id="RL-04", category="terminal_sqlite", title="Generate SHA256SUMS for 2 workspace binaries",
        instruction="Compute real sha256sum of a.bin and b.bin into SHA256SUMS.",
        setup_fn=_s_rl04,
        verify_fn=_v_rl04,
        reference_actions=[{"type": "shell", "command": "sha256sum a.bin b.bin > SHA256SUMS"}, {"type": "finish"}],
    ))

    def _s_rl05(ep: dict[str, Any]) -> dict[str, Any]:
        (ep["workspace"] / "app.jsonl").write_text(
            '{"level":"INFO","id":1}\n{"level":"ERROR","id":2}\n{"level":"WARN","id":3}\n{"level":"ERROR","id":4}\n',
            encoding="utf-8",
        )
        return {}

    def _v_rl05(ep: dict[str, Any]) -> RLVerifyResult:
        out = ep["workspace"] / "errors.json"
        if not out.exists():
            return RLVerifyResult("RL-05", False, 0.0, "errors.json missing", failure_category="oracle_mismatch")
        try:
            arr = json.loads(out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return RLVerifyResult("RL-05", False, 0.0, "invalid JSON", failure_category="oracle_mismatch")
        ok = arr == [{"level": "ERROR", "id": 2}, {"level": "ERROR", "id": 4}]
        return RLVerifyResult("RL-05", ok, 1.0 if ok else 0.0, f"len={len(arr) if isinstance(arr, list) else -1}", "" if ok else "oracle_mismatch")

    specs.append(RLTaskSpec(
        task_id="RL-05", category="terminal_sqlite", title="Filter JSONL ERROR events with jq",
        instruction="Extract ERROR objects from app.jsonl into errors.json as a JSON array.",
        setup_fn=_s_rl05,
        verify_fn=_v_rl05,
        reference_actions=[{"type": "shell", "command": "jq -s '[.[] | select(.level == \"ERROR\")]' app.jsonl > errors.json"}, {"type": "finish"}],
    ))

    def _s_rl06(ep: dict[str, Any]) -> dict[str, Any]:
        cfg = ep["workspace"] / "cfg"
        cfg.mkdir()
        (cfg / "service.toml").write_text('port = 8443\nmode = "strict"\n', encoding="utf-8")
        return {}

    def _v_rl06(ep: dict[str, Any]) -> RLVerifyResult:
        arc = ep["workspace"] / "cfg_backup.tar.gz"
        if not arc.exists():
            return RLVerifyResult("RL-06", False, 0.0, "cfg_backup.tar.gz missing", failure_category="oracle_mismatch")
        try:
            with tarfile.open(arc, "r:gz") as tf:
                names = [m.name.lstrip("./") for m in tf.getmembers()]
                target = next((m for m in tf.getmembers() if m.name.endswith("service.toml")), None)
                extracted = tf.extractfile(target) if target else None
                body = extracted.read().decode("utf-8") if extracted is not None else ""
        except Exception as exc:
            return RLVerifyResult("RL-06", False, 0.0, str(exc), failure_category="oracle_mismatch")
        ok = 'mode = "strict"' in body and any("service.toml" in n for n in names)
        return RLVerifyResult("RL-06", ok, 1.0 if ok else 0.0, f"members={names}", "" if ok else "oracle_mismatch")

    specs.append(RLTaskSpec(
        task_id="RL-06", category="terminal_sqlite", title="Archive workspace cfg/ directory into tar.gz",
        instruction="Pack cfg/ into cfg_backup.tar.gz preserving service.toml.",
        setup_fn=_s_rl06,
        verify_fn=_v_rl06,
        reference_actions=[{"type": "shell", "command": "tar -czf cfg_backup.tar.gz cfg"}, {"type": "finish"}],
    ))

    # ================== 2. REAL BROWSER (CHROMIUM CDP) TASKS (RL-07..RL-12) ==================
    specs.append(RLTaskSpec(
        task_id="RL-07", category="browser", title="Submit multi-field ticket form",
        instruction="Fill Ticket Subject='Disk Quota Alert', select Severity='high', click Create Ticket.",
        needs_browser=True,
        setup_fn=lambda ep: _setup_web(ep, "/rl07"),
        verify_fn=lambda ep: (
            lambda ev: RLVerifyResult("RL-07", ev == {"kind": "rl07", "subject": "Disk Quota Alert", "severity": "high"},
                                      1.0 if ev == {"kind": "rl07", "subject": "Disk Quota Alert", "severity": "high"} else 0.0,
                                      f"http_ev={ev}", "" if ev == {"kind": "rl07", "subject": "Disk Quota Alert", "severity": "high"} else "oracle_mismatch")
        )(ep["web_oracle"].latest("rl07")),
        reference_actions=[
            {"type": "set_value", "target": "Ticket Subject", "value": "Disk Quota Alert"},
            {"type": "select_option", "target": "Severity", "option": "high"},
            {"type": "activate", "target": "Create Ticket"},
            {"type": "finish"},
        ],
    ))

    specs.append(RLTaskSpec(
        task_id="RL-08", category="browser", title="Fill & commit Shadow DOM SKU input",
        instruction="Fill Shadow SKU='SH-901-TOKYO' inside open Shadow DOM and click Commit SKU.",
        needs_browser=True,
        setup_fn=lambda ep: _setup_web(ep, "/rl08"),
        verify_fn=lambda ep: (
            lambda ev: RLVerifyResult("RL-08", ev == {"kind": "rl08", "sku": "SH-901-TOKYO"},
                                      1.0 if ev == {"kind": "rl08", "sku": "SH-901-TOKYO"} else 0.0,
                                      f"http_ev={ev}", "" if ev == {"kind": "rl08", "sku": "SH-901-TOKYO"} else "oracle_mismatch")
        )(ep["web_oracle"].latest("rl08")),
        reference_actions=[
            {"type": "set_value", "target": "Shadow SKU", "value": "SH-901-TOKYO"},
            {"type": "activate", "target": "Commit SKU"},
            {"type": "finish"},
        ],
    ))

    specs.append(RLTaskSpec(
        task_id="RL-09", category="browser", title="Same-origin iframe Unicode shipping record",
        instruction="Inside iframe, set Recipient='Søren — 京都支店' and click Ship Record.",
        needs_browser=True,
        setup_fn=lambda ep: _setup_web(ep, "/rl09"),
        verify_fn=lambda ep: (
            lambda ev: RLVerifyResult("RL-09", ev == {"kind": "rl09", "recipient": "Søren — 京都支店"},
                                      1.0 if ev == {"kind": "rl09", "recipient": "Søren — 京都支店"} else 0.0,
                                      f"http_ev={ev}", "" if ev == {"kind": "rl09", "recipient": "Søren — 京都支店"} else "oracle_mismatch")
        )(ep["web_oracle"].latest("rl09")),
        reference_actions=[
            {"type": "set_value", "target": "Recipient", "value": "Søren — 京都支店"},
            {"type": "activate", "target": "Ship Record"},
            {"type": "finish"},
        ],
    ))

    def _s_rl10(ep: dict[str, Any]) -> dict[str, Any]:
        (ep["workspace"] / "metrics.csv").write_text("k,v\na,1\nb,2\nc,3\n", encoding="utf-8")
        return _setup_web(ep, "/rl10")

    specs.append(RLTaskSpec(
        task_id="RL-10", category="browser", title="Policy-checked workspace CSV upload",
        instruction="Upload metrics.csv via Report CSV input and click Submit CSV.",
        needs_browser=True,
        setup_fn=_s_rl10,
        verify_fn=lambda ep: (
            lambda ev: RLVerifyResult("RL-10", ev == {"kind": "rl10", "file": "metrics.csv", "rows": 4},
                                      1.0 if ev == {"kind": "rl10", "file": "metrics.csv", "rows": 4} else 0.0,
                                      f"http_ev={ev}", "" if ev == {"kind": "rl10", "file": "metrics.csv", "rows": 4} else "oracle_mismatch")
        )(ep["web_oracle"].latest("rl10")),
        reference_actions=[
            {"type": "set_input_files", "target": "Report CSV", "files": ["metrics.csv"]},
            {"type": "activate", "target": "Submit CSV"},
            {"type": "finish"},
        ],
    ))

    specs.append(RLTaskSpec(
        task_id="RL-11", category="browser", title="2-step modal confirmation wizard",
        instruction="Set Project Code='ORION-11', click Next Step, then click Confirm Launch.",
        needs_browser=True,
        setup_fn=lambda ep: _setup_web(ep, "/rl11"),
        verify_fn=lambda ep: (
            lambda ev: RLVerifyResult("RL-11", ev == {"kind": "rl11", "code": "ORION-11", "confirmed": True},
                                      1.0 if ev == {"kind": "rl11", "code": "ORION-11", "confirmed": True} else 0.0,
                                      f"http_ev={ev}", "" if ev == {"kind": "rl11", "code": "ORION-11", "confirmed": True} else "oracle_mismatch")
        )(ep["web_oracle"].latest("rl11")),
        reference_actions=[
            {"type": "set_value", "target": "Project Code", "value": "ORION-11"},
            {"type": "activate", "target": "Next Step"},
            {"type": "activate", "target": "Confirm Launch"},
            {"type": "finish"},
        ],
    ))

    specs.append(RLTaskSpec(
        task_id="RL-12", category="browser", title="Extract DOM token and persist to workspace file",
        instruction="Read #rl12_tok from browser DOM and save it into token_receipt.txt.",
        needs_browser=True,
        setup_fn=lambda ep: _setup_web(ep, "/rl12"),
        verify_fn=lambda ep: (
            lambda p: RLVerifyResult("RL-12", p.exists() and p.read_text(encoding="utf-8").strip() == "TOKEN-RL12-VERIFIED",
                                     1.0 if (p.exists() and p.read_text(encoding="utf-8").strip() == "TOKEN-RL12-VERIFIED") else 0.0,
                                     f"exists={p.exists()}", "" if (p.exists() and p.read_text(encoding="utf-8").strip() == "TOKEN-RL12-VERIFIED") else "oracle_mismatch")
        )(ep["workspace"] / "token_receipt.txt"),
        reference_actions=[
            {"type": "read_dom", "selector": "#rl12_tok", "save_to": "token_receipt.txt"},
            {"type": "finish"},
        ],
    ))

    # ================== 3. REAL GTK4 DESKTOP APP TASKS (RL-13..RL-18) ==================
    def _v_gtk(tid: str, ep: dict[str, Any], expect: dict[str, Any]) -> RLVerifyResult:
        st = _wait_json(ep["gtk_state_file"])
        ok = st is not None and all(st.get(k) == v for k, v in expect.items())
        return RLVerifyResult(tid, ok, 1.0 if ok else 0.0, f"gtk_state={st}", "" if ok else "oracle_mismatch")

    specs.append(RLTaskSpec(
        task_id="RL-13", category="gtk4", title="GTK4 Unicode workspace name + Cloud Sync ON",
        instruction="In GTK4 prefs, set Workspace Name='Zürich_拠点', enable Cloud Sync, click Save Preferences.",
        needs_gtk=True, setup_fn=lambda ep: _setup_gtk(ep),
        verify_fn=lambda ep: _v_gtk("RL-13", ep, {"workspace": "Zürich_拠点", "sync": True, "decoy_touched": False}),
        reference_actions=[
            {"type": "gtk_batch", "ready_label": "Workspace Name", "actions": [
                {"type": "set_value", "target": "Workspace Name", "value": "Zürich_拠点"},
                {"type": "ensure_checked", "target": "Cloud Sync", "checked": True},
                {"type": "activate", "target": "Save Preferences"},
            ]},
            {"type": "finish"},
        ],
    ))

    specs.append(RLTaskSpec(
        task_id="RL-14", category="gtk4", title="GTK4 decoy avoidance (never click Purge All)",
        instruction="Set Workspace Name='SafeBackup-14', Cloud Sync OFF, Save Preferences without touching Purge All.",
        needs_gtk=True, setup_fn=lambda ep: _setup_gtk(ep),
        verify_fn=lambda ep: _v_gtk("RL-14", ep, {"workspace": "SafeBackup-14", "sync": False, "decoy_touched": False}),
        reference_actions=[
            {"type": "gtk_batch", "ready_label": "Workspace Name", "actions": [
                {"type": "set_value", "target": "Workspace Name", "value": "SafeBackup-14"},
                {"type": "ensure_checked", "target": "Cloud Sync", "checked": False},
                {"type": "activate", "target": "Save Preferences"},
            ]},
            {"type": "finish"},
        ],
    ))

    specs.append(RLTaskSpec(
        task_id="RL-15", category="gtk4", title="GTK4 multi-field localization panel",
        instruction="Set Author Alias='René_佐藤' and Locale Code='ja_JP.UTF-8', then Save Preferences.",
        needs_gtk=True, setup_fn=lambda ep: _setup_gtk(ep),
        verify_fn=lambda ep: _v_gtk("RL-15", ep, {"author": "René_佐藤", "locale": "ja_JP.UTF-8", "decoy_touched": False}),
        reference_actions=[
            {"type": "gtk_batch", "ready_label": "Author Alias", "actions": [
                {"type": "set_value", "target": "Author Alias", "value": "René_佐藤"},
                {"type": "set_value", "target": "Locale Code", "value": "ja_JP.UTF-8"},
                {"type": "activate", "target": "Save Preferences"},
            ]},
            {"type": "finish"},
        ],
    ))

    specs.append(RLTaskSpec(
        task_id="RL-16", category="gtk4", title="GTK4 idempotent switch ON twice",
        instruction="Set Workspace Name='Idem-16', ensure Cloud Sync ON twice without toggling off, then Save Preferences.",
        needs_gtk=True, setup_fn=lambda ep: _setup_gtk(ep),
        verify_fn=lambda ep: _v_gtk("RL-16", ep, {"workspace": "Idem-16", "sync": True, "decoy_touched": False}),
        reference_actions=[
            {"type": "gtk_batch", "ready_label": "Workspace Name", "actions": [
                {"type": "set_value", "target": "Workspace Name", "value": "Idem-16"},
                {"type": "ensure_checked", "target": "Cloud Sync", "checked": True},
                {"type": "ensure_checked", "target": "Cloud Sync", "checked": True},
                {"type": "activate", "target": "Save Preferences"},
            ]},
            {"type": "finish"},
        ],
    ))

    specs.append(RLTaskSpec(
        task_id="RL-17", category="gtk4", title="GTK4 batch tag & sync state transition",
        instruction="Set Workspace Name='Batch-17', toggle Cloud Sync ON then OFF, Save Preferences.",
        needs_gtk=True, setup_fn=lambda ep: _setup_gtk(ep),
        verify_fn=lambda ep: _v_gtk("RL-17", ep, {"workspace": "Batch-17", "sync": False, "decoy_touched": False}),
        reference_actions=[
            {"type": "gtk_batch", "ready_label": "Workspace Name", "actions": [
                {"type": "set_value", "target": "Workspace Name", "value": "Batch-17"},
                {"type": "ensure_checked", "target": "Cloud Sync", "checked": True},
                {"type": "ensure_checked", "target": "Cloud Sync", "checked": False},
                {"type": "activate", "target": "Save Preferences"},
            ]},
            {"type": "finish"},
        ],
    ))

    def _v_rl18(ep: dict[str, Any]) -> RLVerifyResult:
        _wait_json(ep["gtk_state_file"])
        db: Path = ep["gtk_db_file"]
        if not db.exists():
            return RLVerifyResult("RL-18", False, 0.0, "approvals.db missing", failure_category="oracle_mismatch")
        con = sqlite3.connect(str(db))
        try:
            rows = con.execute("SELECT workspace, sync FROM approvals").fetchall()
        finally:
            con.close()
        ok = rows == [("GTK-SQLITE-18", 1)]
        return RLVerifyResult("RL-18", ok, 1.0 if ok else 0.0, f"db_rows={rows}", "" if ok else "oracle_mismatch")

    specs.append(RLTaskSpec(
        task_id="RL-18", category="gtk4", title="GTK4 preferences persisted to SQLite approvals.db",
        instruction="In GTK4 app, set Workspace Name='GTK-SQLITE-18', Cloud Sync ON, Save Preferences (persists to SQLite).",
        needs_gtk=True, setup_fn=lambda ep: _setup_gtk(ep, with_db=True),
        verify_fn=_v_rl18,
        reference_actions=[
            {"type": "gtk_batch", "ready_label": "Workspace Name", "actions": [
                {"type": "set_value", "target": "Workspace Name", "value": "GTK-SQLITE-18"},
                {"type": "ensure_checked", "target": "Cloud Sync", "checked": True},
                {"type": "activate", "target": "Save Preferences"},
            ]},
            {"type": "finish"},
        ],
    ))

    # ================== 4. REAL LIBREOFFICE & CROSS-APP TASKS (RL-19..RL-24) ==================
    def _s_rl19(ep: dict[str, Any]) -> dict[str, Any]:
        (ep["workspace"] / "budget.csv").write_text("Item,Cost\nOptics,1250\nLaser,3400\n", encoding="utf-8")
        return {}

    def _v_ods_contains(tid: str, path: Path, needles: list[str]) -> RLVerifyResult:
        if not path.exists():
            return RLVerifyResult(tid, False, 0.0, f"{path.name} missing", failure_category="oracle_mismatch")
        try:
            with zipfile.ZipFile(path) as zf:
                xml = zf.read("content.xml").decode("utf-8", errors="replace")
        except Exception as exc:
            return RLVerifyResult(tid, False, 0.0, str(exc), failure_category="oracle_mismatch")
        ok = all(n in xml for n in needles)
        return RLVerifyResult(tid, ok, 1.0 if ok else 0.0, f"ods_bytes={path.stat().st_size}", "" if ok else "oracle_mismatch")

    specs.append(RLTaskSpec(
        task_id="RL-19", category="office_cross_app", title="LibreOffice Calc CSV -> ODS spreadsheet conversion",
        instruction="Convert budget.csv to budget.ods using LibreOffice Calc.",
        needs_office=True, setup_fn=_s_rl19,
        verify_fn=lambda ep: _v_ods_contains("RL-19", ep["workspace"] / "budget.ods", ["Optics", "1250", "Laser", "3400"]),
        reference_actions=[{"type": "office_convert", "input": "budget.csv", "to": "ods"}, {"type": "finish"}],
    ))

    def _s_rl20(ep: dict[str, Any]) -> dict[str, Any]:
        (ep["workspace"] / "memo.txt").write_text("Quarterly Release Memo\nStatus: Certified 2026\n", encoding="utf-8")
        return {}

    def _v_rl20(ep: dict[str, Any]) -> RLVerifyResult:
        p = ep["workspace"] / "memo.docx"
        if not p.exists():
            return RLVerifyResult("RL-20", False, 0.0, "memo.docx missing", failure_category="oracle_mismatch")
        with zipfile.ZipFile(p) as zf:
            xml = zf.read("word/document.xml").decode("utf-8", errors="replace")
        ok = "Quarterly Release Memo" in xml and "Certified 2026" in xml
        return RLVerifyResult("RL-20", ok, 1.0 if ok else 0.0, f"docx_bytes={p.stat().st_size}", "" if ok else "oracle_mismatch")

    specs.append(RLTaskSpec(
        task_id="RL-20", category="office_cross_app", title="LibreOffice Writer TXT -> DOCX conversion",
        instruction="Convert memo.txt to memo.docx via LibreOffice Writer.",
        needs_office=True, setup_fn=_s_rl20, verify_fn=_v_rl20,
        reference_actions=[{"type": "office_convert", "input": "memo.txt", "to": "docx"}, {"type": "finish"}],
    ))

    def _s_rl21(ep: dict[str, Any]) -> dict[str, Any]:
        (ep["workspace"] / "cities.csv").write_text("City,Code\nMünchen,DE\n東京,JP\n", encoding="utf-8")
        return {}

    def _v_rl21(ep: dict[str, Any]) -> RLVerifyResult:
        p = ep["workspace"] / "cities.ods"
        return _v_ods_contains("RL-21", p, ["München", "東京", "DE", "JP"])

    specs.append(RLTaskSpec(
        task_id="RL-21", category="office_cross_app", title="LibreOffice Calc UTF-8 CSV -> ODS preservation",
        instruction="Convert UTF-8 cities.csv (München/東京) to cities.ods via LibreOffice.",
        needs_office=True, setup_fn=_s_rl21, verify_fn=_v_rl21,
        reference_actions=[{"type": "office_convert", "input": "cities.csv", "to": "ods"}, {"type": "finish"}],
    ))

    specs.append(RLTaskSpec(
        task_id="RL-22", category="office_cross_app", title="Cross-app Shell -> LibreOffice Calc ODS build",
        instruction="Generate expenses.csv via shell then convert to expenses.ods with LibreOffice.",
        needs_office=True, setup_fn=lambda _ep: {},
        verify_fn=lambda ep: _v_ods_contains("RL-22", ep["workspace"] / "expenses.ods", ["Server", "890", "Cooling", "210"]),
        reference_actions=[
            {"type": "shell", "command": "printf 'Category,GBP\\nServer,890\\nCooling,210\\n' > expenses.csv"},
            {"type": "office_convert", "input": "expenses.csv", "to": "ods"},
            {"type": "finish"},
        ],
    ))

    def _s_rl23(ep: dict[str, Any]) -> dict[str, Any]:
        (ep["workspace"] / "invoice.csv").write_text("ID,Total\nINV-23,995\n", encoding="utf-8")
        return _setup_web(ep, "/rl23")

    specs.append(RLTaskSpec(
        task_id="RL-23", category="office_cross_app", title="Cross-app LibreOffice ODS -> Chromium CDP upload",
        instruction="Convert invoice.csv to invoice.ods via LibreOffice, then upload invoice.ods in Chromium.",
        needs_browser=True, needs_office=True, setup_fn=_s_rl23,
        verify_fn=lambda ep: (
            lambda ev: RLVerifyResult("RL-23", bool(ev and ev.get("file") == "invoice.ods" and int(ev.get("size", 0)) > 500),
                                      1.0 if (ev and ev.get("file") == "invoice.ods" and int(ev.get("size", 0)) > 500) else 0.0,
                                      f"http_ev={ev}", "" if (ev and ev.get("file") == "invoice.ods" and int(ev.get("size", 0)) > 500) else "oracle_mismatch")
        )(ep["web_oracle"].latest("rl23")),
        reference_actions=[
            {"type": "office_convert", "input": "invoice.csv", "to": "ods"},
            {"type": "set_input_files", "target": "Invoice Sheet", "files": ["invoice.ods"]},
            {"type": "activate", "target": "Upload Sheet"},
            {"type": "finish"},
        ],
    ))

    def _s_rl24(ep: dict[str, Any]) -> dict[str, Any]:
        con = sqlite3.connect(str(ep["workspace"] / "stock.db"))
        con.executescript("CREATE TABLE stock(qty INT); INSERT INTO stock VALUES (15),(27),(8);")
        con.commit()
        con.close()
        return _setup_web(ep, "/rl24")

    specs.append(RLTaskSpec(
        task_id="RL-24", category="office_cross_app", title="Cross-app SQLite sum -> Chromium audit form",
        instruction="Compute SUM(qty) from stock.db (50) and submit it in the Browser Inventory Total form.",
        needs_browser=True, setup_fn=_s_rl24,
        verify_fn=lambda ep: (
            lambda ev: RLVerifyResult("RL-24", ev == {"kind": "rl24", "total": "50"},
                                      1.0 if ev == {"kind": "rl24", "total": "50"} else 0.0,
                                      f"http_ev={ev}", "" if ev == {"kind": "rl24", "total": "50"} else "oracle_mismatch")
        )(ep["web_oracle"].latest("rl24")),
        reference_actions=[
            {"type": "shell", "command": "sqlite3 stock.db 'SELECT SUM(qty) FROM stock;' > total.txt"},
            {"type": "set_value", "target": "Inventory Total", "value": "50"},
            {"type": "activate", "target": "Submit Audit"},
            {"type": "finish"},
        ],
    ))

    return {s.task_id: s for s in specs}
