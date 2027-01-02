"""Regression tests for Agent C S+ fixes: native C Wayland/overlay, OverlayClient, Dockerfile, install-linux.sh."""
from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from seatbox.overlay import DEFAULT_ACK_TIMEOUT_S, OverlayClient

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_fake_overlay(tmp_path: Path, body: str) -> Path:
    script = tmp_path / "fake_overlay.py"
    script.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_overlay_default_ack_timeout_exceeds_c_roundtrip() -> None:
    # native/seatbox_overlay.c uses a 1000 ms bounded_roundtrip() for HIDE/SHOW.
    assert DEFAULT_ACK_TIMEOUT_S > 1.5
    oc = OverlayClient(binary="/nonexistent")
    assert oc.ack_timeout == DEFAULT_ACK_TIMEOUT_S


@pytest.mark.asyncio
async def test_overlay_hide_show_happy_path_updates_hidden(tmp_path: Path) -> None:
    fake = _write_fake_overlay(
        tmp_path,
        """
import sys
print("READY 1280 720", flush=True)
for line in sys.stdin:
    cmd = line.strip()
    if cmd == "HIDE":
        print("OK HIDE", flush=True)
    elif cmd == "SHOW":
        print("OK SHOW", flush=True)
    elif cmd == "QUIT":
        break
""",
    )
    oc = OverlayClient(binary=str(fake), ack_timeout=0.5)
    assert await oc.start() is True
    assert (oc.width, oc.height) == (1280, 720)
    await oc.hide()
    assert oc._hidden is True
    assert oc.running is True
    await oc.show()
    assert oc._hidden is False
    assert oc.running is True
    await oc.close()


@pytest.mark.asyncio
async def test_overlay_hide_timeout_resets_proc_and_does_not_flip_hidden(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fake = _write_fake_overlay(
        tmp_path,
        """
import sys, time
print("READY 800 600", flush=True)
for line in sys.stdin:
    cmd = line.strip()
    if cmd == "HIDE":
        time.sleep(5.0)
    elif cmd == "QUIT":
        break
""",
    )
    oc = OverlayClient(binary=str(fake), ack_timeout=0.15)
    assert await oc.start() is True
    with caplog.at_level("WARNING", logger="seatbox.overlay"):
        await oc.hide()
    assert oc._hidden is False
    assert oc.running is False
    assert any("timeout" in r.message.lower() for r in caplog.records)
    # Next start() launches cleanly with zero stale ACK desync.
    assert await oc.start() is True
    await oc.close()


@pytest.mark.asyncio
async def test_overlay_err_timeout_resets_proc_and_does_not_flip_hidden(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fake = _write_fake_overlay(
        tmp_path,
        """
import sys
print("READY 800 600", flush=True)
for line in sys.stdin:
    cmd = line.strip()
    if cmd == "HIDE":
        print("ERR TIMEOUT", flush=True)
    elif cmd == "QUIT":
        break
""",
    )
    oc = OverlayClient(binary=str(fake), ack_timeout=0.5)
    assert await oc.start() is True
    with caplog.at_level("WARNING", logger="seatbox.overlay"):
        await oc.hide()
    assert oc._hidden is False
    assert oc.running is False
    assert any("ERR TIMEOUT" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_overlay_eof_and_malformed_ack_reset_proc(tmp_path: Path) -> None:
    eof_bin = _write_fake_overlay(
        tmp_path,
        """
import sys
print("READY 640 480", flush=True)
sys.stdin.readline()
""",
    )
    oc = OverlayClient(binary=str(eof_bin), ack_timeout=0.5)
    assert await oc.start() is True
    await oc.hide()
    assert oc._hidden is False
    assert oc.running is False

    bad_bin = _write_fake_overlay(
        tmp_path,
        """
import sys
print("READY 640 480", flush=True)
for line in sys.stdin:
    cmd = line.strip()
    if cmd == "HIDE":
        print("OK HIDE", flush=True)
    elif cmd == "SHOW":
        print("OK HIDE", flush=True)  # stale mismatched ACK
    elif cmd == "QUIT":
        break
""",
    )
    oc2 = OverlayClient(binary=str(bad_bin), ack_timeout=0.5)
    assert await oc2.start() is True
    await oc2.hide()
    assert oc2._hidden is True
    await oc2.show()
    # Mismatched ACK must NOT flip _hidden to False and must reset the desynced subprocess.
    assert oc2._hidden is True
    assert oc2.running is False


@pytest.mark.asyncio
async def test_overlay_self_masked_failure_does_not_increment_depth(tmp_path: Path) -> None:
    fake = _write_fake_overlay(
        tmp_path,
        """
import sys
print("READY 640 480", flush=True)
for line in sys.stdin:
    if line.strip() == "HIDE":
        print("ERR TIMEOUT", flush=True)
""",
    )
    oc = OverlayClient(binary=str(fake), ack_timeout=0.5)
    assert await oc.start() is True
    async with oc.self_masked():
        assert oc._hidden is False
        assert oc._mask_depth == 0
    assert oc._hidden is False
    assert oc._mask_depth == 0
    assert oc.running is False


def test_native_c_sources_hardening_invariants() -> None:
    overlay_c = (REPO_ROOT / "native" / "seatbox_overlay.c").read_text(encoding="utf-8")
    wl_parts = [REPO_ROOT / "native" / "seatbox_wl.c", *sorted((REPO_ROOT / "native").glob("seatbox_wl_*.h"))]
    wl_c = "\n".join(p.read_text(encoding="utf-8") for p in wl_parts)
    makefile = (REPO_ROOT / "native" / "Makefile").read_text(encoding="utf-8")

    # seatbox_overlay.c: monotonic deadline, checked roundtrip, no redundant signal(), global cleanup,
    # checked flush helper, dynamic line buffer with ERR LINE_TOO_LONG.
    assert "CLOCK_MONOTONIC" in overlay_c
    assert "ERR TIMEOUT\\n" in overlay_c
    assert "ERR LINE_TOO_LONG\\n" in overlay_c
    assert "flush_or_warn(" in overlay_c
    assert "wl_display_flush(app->display)" not in overlay_c
    assert "wl_display_flush(app.display)" not in overlay_c
    assert "signal(SIGINT, handle_signal)" not in overlay_c
    assert "destroy_globals(" in overlay_c
    assert "if (bounded_roundtrip(app->display, 1000))" in overlay_c

    # seatbox_wl.c: getline(), max line guard, SEATBOX_XKB_LAYOUT, vkbd cleanup, flush_display() everywhere in main.
    assert "getline(&line, &line_cap, stdin)" in wl_c
    assert "fgets(line, sizeof(line), stdin)" not in wl_c
    assert "line_too_long" in wl_c
    assert "SEATBOX_XKB_LAYOUT" in wl_c
    assert "zwp_virtual_keyboard_v1_destroy(st->vkbd)" in wl_c
    assert "wl_display_flush(st.display)" not in wl_c

    # native/Makefile: overlay ASan target wired into make asan.
    assert "seatbox_overlay_asan:" in makefile
    assert "ASAN_TARGETS += seatbox_overlay_asan" in makefile


def test_dockerfile_builds_and_ships_seatbox_overlay() -> None:
    df = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "libcairo2-dev" in df
    assert "libcairo2" in df
    assert "COPY --from=builder /src/native/seatbox_overlay /usr/local/bin/seatbox_overlay" in df
    assert "SEATBOX_OVERLAY_BIN=/usr/local/bin/seatbox_overlay" in df


def test_install_linux_sh_checksum_and_path_checks(tmp_path: Path) -> None:
    script = REPO_ROOT / "scripts" / "install-linux.sh"

    # Syntax check
    syn = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert syn.returncode == 0, syn.stderr

    # Filename containing '..' inside the name (not a path segment) must be ALLOWED.
    good_file = tmp_path / "foo..bar"
    good_file.write_bytes(b"hello")
    good_hash = hashlib.sha256(b"hello").hexdigest()
    good_manifest = tmp_path / "SHA256SUMS.good"
    good_manifest.write_text(f"{good_hash}  foo..bar\n", encoding="utf-8")
    r_good = subprocess.run(
        ["bash", str(script), "--dry-run", "--with-dev", "--verify-sums", str(good_manifest)],
        capture_output=True,
        text=True,
    )
    assert r_good.returncode == 0, r_good.stderr + r_good.stdout
    assert "pytest pytest-asyncio ruff" in r_good.stdout

    # Spaces in manifest dir should be safely quoted in dry-run output.
    spaced_dir = tmp_path / "dir with space"
    spaced_dir.mkdir()
    (spaced_dir / "item.bin").write_bytes(b"ok")
    h_sp = hashlib.sha256(b"ok").hexdigest()
    sp_manifest = spaced_dir / "SHA256SUMS"
    sp_manifest.write_text(f"{h_sp}  item.bin\n", encoding="utf-8")
    r_sp = subprocess.run(
        ["bash", str(script), "--dry-run", "--verify-sums", str(sp_manifest)],
        capture_output=True,
        text=True,
    )
    assert r_sp.returncode == 0, r_sp.stderr + r_sp.stdout
    assert "dir\\ with\\ space" in r_sp.stdout or "'dir with space'" in r_sp.stdout

    # Actual '..' path segment traversal must be REJECTED.
    trav_manifest = tmp_path / "SHA256SUMS.trav"
    trav_manifest.write_text(f"{good_hash}  sub/../foo..bar\n", encoding="utf-8")
    r_trav = subprocess.run(
        ["bash", str(script), "--dry-run", "--verify-sums", str(trav_manifest)],
        capture_output=True,
        text=True,
    )
    assert r_trav.returncode != 0
    assert "Unsafe path" in r_trav.stderr

    # Symlink entries must be REJECTED.
    link_path = tmp_path / "sym_target"
    os.symlink(good_file, link_path)
    sym_manifest = tmp_path / "SHA256SUMS.sym"
    sym_manifest.write_text(f"{good_hash}  sym_target\n", encoding="utf-8")
    r_sym = subprocess.run(
        ["bash", str(script), "--dry-run", "--verify-sums", str(sym_manifest)],
        capture_output=True,
        text=True,
    )
    assert r_sym.returncode != 0
    assert "symlink" in r_sym.stderr.lower()


@pytest.mark.skipif(
    not (REPO_ROOT / "native" / "seatbox_wl_asan").is_file()
    or not (REPO_ROOT / "native" / "seatbox_overlay_asan").is_file(),
    reason="ASan binaries not built",
)
def test_asan_binaries_clean_eof_without_wayland() -> None:
    env = {k: v for k, v in os.environ.items() if k != "WAYLAND_DISPLAY"}
    for name in ("seatbox_wl_asan", "seatbox_overlay_asan"):
        proc = subprocess.run(
            [str(REPO_ROOT / "native" / name)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            env=env,
            timeout=5,
        )
        assert proc.returncode in (0, 1), f"{name}: rc={proc.returncode} stderr={proc.stderr}"
        combined = proc.stdout + proc.stderr
        for marker in ("AddressSanitizer", "LeakSanitizer", "UndefinedBehaviorSanitizer", "runtime error:"):
            assert marker not in combined, f"{name} sanitizer issue: {combined}"


@pytest.mark.skipif(shutil.which("sway") is None, reason="sway not installed")
def test_wl_getline_handles_long_line_without_splitting_live_sway() -> None:
    wl_bin = REPO_ROOT / "native" / "seatbox_wl_asan"
    if not wl_bin.is_file():
        pytest.skip("seatbox_wl_asan not built")
    env = dict(os.environ)
    env.update(
        {
            "WLR_BACKENDS": "headless",
            "WLR_RENDERER": "pixman",
            "WLR_LIBINPUT_NO_DEVICES": "1",
        }
    )
    # Run under headless sway if available; skip cleanly if sway fails to launch in sandbox.
    import json
    import tempfile
    import time

    with tempfile.TemporaryDirectory() as td:
        cfg = Path(td) / "sway.cfg"
        sock_flag = Path(td) / "disp"
        cfg.write_text(f"exec_always sh -c 'echo $WAYLAND_DISPLAY > {sock_flag}'\n", encoding="utf-8")
        sway = subprocess.Popen(
            ["sway", "-c", str(cfg)],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline and not sock_flag.exists():
                time.sleep(0.05)
            if not sock_flag.exists():
                pytest.skip("headless sway did not start")
            disp = sock_flag.read_text(encoding="utf-8").strip()
            wl_env = dict(env, WAYLAND_DISPLAY=disp, SEATBOX_XKB_LAYOUT="gb")
            payload = (
                "UNKNOWN_" + "x" * 700 + "\n"
                + "UNKNOWN_" + "y" * 70000 + "\n"
                + "PING\n"
                + "QUIT\n"
            )
            res = subprocess.run(
                [str(wl_bin)],
                input=payload,
                capture_output=True,
                text=True,
                env=wl_env,
                timeout=8,
            )
            lines = [json.loads(ln) for ln in res.stdout.strip().splitlines() if ln.strip()]
            assert len(lines) == 4, f"expected 4 responses (no splitting), got {lines}"
            assert lines[0] == {"ok": False, "error": "unknown_cmd"}
            assert lines[1] == {"ok": False, "error": "line_too_long"}
            assert lines[2]["ok"] is True and lines[2]["has_keyboard"] is True
            assert lines[3] == {"ok": True}
            assert "AddressSanitizer" not in res.stderr
            assert "LeakSanitizer" not in res.stderr
        finally:
            sway.terminate()
            try:
                sway.wait(timeout=2)
            except subprocess.TimeoutExpired:
                sway.kill()
