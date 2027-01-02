"""TDD tests for Phase 3 Task 1: Zero-copy SHM CAP_RAW capture and DRM GPU headless seats."""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import shutil
import signal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from seatbox.native_client import NativeWaylandClient, RawFrame
from seatbox.seat import SeatConfig, SeatManager, _build_seat_env, detect_drm_render_node
from seatbox.seat_apps import SeatAppLauncher
from seatbox.timing import FrameMeta, monotonic_ms


def _make_jpeg_bytes(width: int, height: int, color: tuple[int, int, int] = (20, 140, 220)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color)
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


class _FakeStdin:
    def __init__(self) -> None:
        self.written: list[bytes] = []

    def write(self, data: bytes) -> None:
        self.written.append(data)

    async def drain(self) -> None:
        return None


class _FakeProc:
    def __init__(self, stdout_lines: list[bytes], *, pid: int = 999999) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self.stdin = _FakeStdin()
        self._lines = list(stdout_lines)
        self.stdout = self
        self.stderr = None
        self.killed = False

    async def readline(self) -> bytes:
        if self._lines:
            return self._lines.pop(0)
        return b""

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


class _BlockingProc(_FakeProc):
    def __init__(self, *, pid: int) -> None:
        super().__init__([], pid=pid)
        self.read_started = asyncio.Event()
        self._gate = asyncio.Event()

    async def readline(self) -> bytes:
        self.read_started.set()
        await self._gate.wait()
        return b""


@pytest.mark.asyncio
async def test_capture_raw_fallback_decodes_rgb_and_preserves_dimensions():
    """Client without CAP_RAW falls back cleanly to capture(), caches support, and returns (H, W, 3) uint8 RawFrame."""
    w, h = 64, 48
    jpg = _make_jpeg_bytes(w, h, color=(200, 40, 60))

    client = NativeWaylandClient()
    client.proc = _FakeProc([
        json.dumps({"ok": False, "error": "ERR unknown command"}).encode("utf-8") + b"\n",
    ])  # type: ignore[assignment]

    fake_meta = FrameMeta(
        frame_id=1,
        generation=1,
        capture_epoch_ms=1700000000000,
        capture_mono_ms=12345.5,
        width=w,
        height=h,
        src_width=w,
        src_height=h,
        cap_ms=1.2,
        enc_ms=0.8,
        frame_hash="deadbeef",
        jpeg_bytes=jpg,
    )
    capture_mock = AsyncMock(return_value=fake_meta)
    client.capture = capture_mock  # type: ignore[method-assign]

    frame1 = await client.capture_raw(scale=0.5)
    assert isinstance(frame1, RawFrame)
    assert frame1.width == w
    assert frame1.height == h
    assert frame1.rgb.shape == (h, w, 3)
    assert frame1.rgb.dtype == np.uint8
    assert frame1.mono_ms == pytest.approx(12345.5)
    assert frame1.rgb.flags.owndata
    # Verify decoded RGB roughly matches the solid JPEG color (200, 40, 60)
    assert abs(int(frame1.rgb[h // 2, w // 2, 0]) - 200) <= 10
    assert abs(int(frame1.rgb[h // 2, w // 2, 1]) - 40) <= 10
    assert abs(int(frame1.rgb[h // 2, w // 2, 2]) - 60) <= 10
    assert capture_mock.await_count == 1
    assert len(client.proc.stdin.written) == 1  # sent CAP_RAW once

    # Second call uses cached unsupported flag -> no extra CAP_RAW roundtrip
    frame2 = await client.capture_raw(scale=0.5)
    assert frame2.rgb.shape == (h, w, 3)
    assert capture_mock.await_count == 2
    assert len(client.proc.stdin.written) == 1


@pytest.mark.asyncio
async def test_capture_raw_reads_shm_rgb_and_returns_owned_array():
    """CAP_RAW maps POSIX /dev/shm segment into an owned (H, W, 3) uint8 numpy array unaffected by later SHM mutation/unlink."""
    w, h = 32, 24
    expected = np.arange(h * w * 3, dtype=np.uint8).reshape((h, w, 3))
    shm_name = f"seatbox-raw-test-{os.getpid()}-read"
    shm_path = Path("/dev/shm") / shm_name

    try:
        shm_path.write_bytes(expected.tobytes())
        hdr = {
            "ok": True,
            "shm": f"/{shm_name}",
            "w": w,
            "h": h,
            "bytes": int(expected.nbytes),
            "ts_ms": 1700000000123,
        }
        client = NativeWaylandClient()
        client.proc = _FakeProc([json.dumps(hdr).encode("utf-8") + b"\n"])  # type: ignore[assignment]

        t_before = monotonic_ms()
        frame = await client.capture_raw(scale=1.0)
        t_after = monotonic_ms()

        assert isinstance(frame, RawFrame)
        assert frame.width == w
        assert frame.height == h
        assert frame.rgb.shape == (h, w, 3)
        assert frame.rgb.dtype == np.uint8
        assert t_before <= frame.mono_ms <= t_after
        assert np.array_equal(frame.rgb, expected)

        # Mutate and unlink SHM backing file; owned array must stay intact
        shm_path.write_bytes(bytes(expected.nbytes))
        shm_path.unlink()
        assert np.array_equal(frame.rgb, expected)
    finally:
        with contextlib.suppress(FileNotFoundError):
            shm_path.unlink()


@pytest.mark.asyncio
async def test_capture_raw_cancel_aborts_without_desync_or_shm_leak():
    """Cancelling mid-CAP_RAW or receiving malformed JSON aborts proc and unlinks any /dev/shm/seatbox-raw-* segment."""
    base_pid = 800000 + (os.getpid() % 100000)
    fake_pid = base_pid
    bad_pid = base_pid + 1
    shm_path = Path("/dev/shm") / f"seatbox-raw-{fake_pid}"
    bad_shm = Path("/dev/shm") / f"seatbox-raw-{bad_pid}"
    shm_path.write_bytes(b"\x01\x02\x03" * 16)

    client = NativeWaylandClient()
    blocking_proc = _BlockingProc(pid=fake_pid)
    client.proc = blocking_proc  # type: ignore[assignment]

    abort_called = False
    orig_abort = client._abort_proc

    async def _spy_abort() -> None:
        nonlocal abort_called
        abort_called = True
        await orig_abort()

    client._abort_proc = _spy_abort  # type: ignore[method-assign]

    try:
        task = asyncio.create_task(client.capture_raw(scale=1.0))
        await asyncio.wait_for(blocking_proc.read_started.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert abort_called is True
        assert blocking_proc.killed is True
        assert client.proc is None
        assert not shm_path.exists(), f"SHM leaked after cancel: {shm_path}"

        # Also verify malformed JSON aborts cleanly so pipe never desyncs
        bad_shm.write_bytes(b"\x00" * 16)
        bad_proc = _FakeProc([b"{not-valid-json\n"], pid=bad_pid)
        client.proc = bad_proc  # type: ignore[assignment]
        with pytest.raises(RuntimeError, match="desync"):
            await client.capture_raw(scale=1.0)
        assert bad_proc.killed is True
        assert client.proc is None
        assert not bad_shm.exists(), f"SHM leaked after JSONDecodeError: {bad_shm}"
    finally:
        with contextlib.suppress(FileNotFoundError):
            shm_path.unlink()
        with contextlib.suppress(FileNotFoundError):
            bad_shm.unlink()


@pytest.mark.asyncio
async def test_capture_raw_rejects_truncated_and_foreign_shm_and_aborts():
    """Truncated SHM or foreign/non-prefixed SHM names trigger _abort_proc() and raise without unlinking foreign files."""
    pid_tag = os.getpid()
    trunc_name = f"seatbox-raw-trunc-{pid_tag}"
    trunc_path = Path("/dev/shm") / trunc_name
    foreign_name = f"foreign-unrelated-{pid_tag}"
    foreign_path = Path("/dev/shm") / foreign_name

    try:
        # 1. Truncated SHM (header claims 16x16x3=768 bytes, file only has 10 bytes)
        trunc_path.write_bytes(b"\x00" * 10)
        trunc_hdr = {"ok": True, "shm": f"/{trunc_name}", "w": 16, "h": 16, "bytes": 768, "ts_ms": 1}
        client = NativeWaylandClient()
        proc1 = _FakeProc([json.dumps(trunc_hdr).encode("utf-8") + b"\n"], pid=910000 + (pid_tag % 50000))
        client.proc = proc1  # type: ignore[assignment]
        with pytest.raises(RuntimeError, match="raw SHM read failed"):
            await client.capture_raw(scale=1.0)
        assert proc1.killed is True
        assert client.proc is None
        assert not trunc_path.exists()

        # 2. Foreign SHM name (not seatbox-raw-*) must be rejected, abort proc, and NEVER unlink foreign file
        foreign_path.write_bytes(b"\x01" * 768)
        foreign_hdr = {"ok": True, "shm": f"/{foreign_name}", "w": 16, "h": 16, "bytes": 768, "ts_ms": 1}
        proc2 = _FakeProc([json.dumps(foreign_hdr).encode("utf-8") + b"\n"], pid=910001 + (pid_tag % 50000))
        client.proc = proc2  # type: ignore[assignment]
        with pytest.raises(RuntimeError, match="invalid CAP_RAW metadata"):
            await client.capture_raw(scale=1.0)
        assert proc2.killed is True
        assert client.proc is None
        assert foreign_path.exists(), "Foreign SHM file must never be unlinked"
    finally:
        with contextlib.suppress(FileNotFoundError):
            trunc_path.unlink()
        with contextlib.suppress(FileNotFoundError):
            foreign_path.unlink()


@pytest.mark.asyncio
async def test_capture_raw_transient_or_format_errors_do_not_latch_unsupported():
    """unsupported_shm_format and shm_alloc_failed must raise and NOT latch _cap_raw_unsupported."""
    for err_code in ("unsupported_shm_format", "shm_alloc_failed"):
        client = NativeWaylandClient()
        client.proc = _FakeProc([
            json.dumps({"ok": False, "error": err_code}).encode("utf-8") + b"\n",
        ])  # type: ignore[assignment]
        with pytest.raises(RuntimeError, match=err_code):
            await client.capture_raw(scale=1.0)
        assert client._cap_raw_unsupported is False


def test_gpu_flags_use_render_node_when_present_and_fallback_to_swiftshader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """GPU flags use hardware Vulkan/EGL when render node is present, SwiftShader when absent; SeatManager env respects use_gpu."""
    gpu_flags = SeatAppLauncher.chromium_gpu_flags("/dev/dri/renderD128")
    assert gpu_flags
    assert not any("swiftshader" in f.lower() for f in gpu_flags)
    assert any(
        tok in " ".join(gpu_flags).lower()
        for tok in ("vulkan", "egl", "gpu-rasterization")
    )

    sw_flags = SeatAppLauncher.chromium_gpu_flags(None)
    assert "--use-angle=swiftshader" in sw_flags
    assert SeatAppLauncher.chromium_gpu_flags("   ") == sw_flags

    # Verify SeatConfig defaults & DRM detection
    default_cfg = SeatConfig()
    assert default_cfg.use_gpu is True

    fake_node = tmp_path / "renderD128"
    fake_node.write_bytes(b"")
    os.chmod(fake_node, 0o600)

    # Accessible node with use_gpu=True -> sets WLR_RENDER_DRM_DEVICE
    detected = detect_drm_render_node(str(fake_node), use_gpu=True)
    assert detected == str(fake_node)
    env_gpu = _build_seat_env(tmp_path, render_node=detected)
    assert env_gpu.get("WLR_RENDER_DRM_DEVICE") == str(fake_node)

    # use_gpu=False -> omits WLR_RENDER_DRM_DEVICE even if host env had one
    monkeypatch.setenv("WLR_RENDER_DRM_DEVICE", str(fake_node))
    detected_off = detect_drm_render_node(str(fake_node), use_gpu=False)
    assert detected_off is None
    env_cpu = _build_seat_env(tmp_path, render_node=detected_off)
    assert "WLR_RENDER_DRM_DEVICE" not in env_cpu

    # Missing render node -> omits WLR_RENDER_DRM_DEVICE cleanly
    missing_node = str(tmp_path / "nonexistent-renderD129")
    assert detect_drm_render_node(missing_node, use_gpu=True) is None
    env_missing = _build_seat_env(tmp_path, render_node=detect_drm_render_node(missing_node, use_gpu=True))
    assert "WLR_RENDER_DRM_DEVICE" not in env_missing

    # Verify SeatManager.create passes WLR_RENDER_DRM_DEVICE into Sway's env when accessible & omits when disabled
    captured_envs: list[dict[str, str]] = []

    def _fake_popen(argv: list[str], **kwargs: Any) -> Any:
        captured_envs.append(dict(kwargs.get("env") or {}))
        proc = MagicMock()
        proc.pid = 424242
        proc.poll.return_value = 1
        proc.returncode = 1
        return proc

    fake_sway = tmp_path / "fake_sway"
    fake_sway.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    os.chmod(fake_sway, 0o755)

    mgr = SeatManager()
    with patch("seatbox.seat.subprocess.Popen", side_effect=_fake_popen), patch("seatbox.seat.shutil.which", return_value=None):
        mgr.create(SeatConfig(sway_bin=str(fake_sway), use_gpu=True, drm_render_node=str(fake_node), enable_atspi=False))
        assert captured_envs and captured_envs[-1].get("WLR_RENDER_DRM_DEVICE") == str(fake_node)

        captured_envs.clear()
        mgr.create(SeatConfig(sway_bin=str(fake_sway), use_gpu=False, drm_render_node=str(fake_node), enable_atspi=False))
        assert captured_envs and "WLR_RENDER_DRM_DEVICE" not in captured_envs[-1]

        captured_envs.clear()
        mgr.create(SeatConfig(sway_bin=str(fake_sway), use_gpu=True, drm_render_node=missing_node, enable_atspi=False))
        assert captured_envs and "WLR_RENDER_DRM_DEVICE" not in captured_envs[-1]


def test_launch_chromium_wires_gpu_flags_and_respects_disable_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """launch_chromium includes GPU flags with render node, SwiftShader without, and omits GPU flags when --disable-gpu is active."""
    from seatbox.seat import SeatHandle

    runtime_dir = tmp_path / "rt"
    runtime_dir.mkdir()
    (runtime_dir / "wayland-1").write_text("", encoding="utf-8")

    def _make_seat(render_node: str | None) -> SeatHandle:
        env = {"XDG_RUNTIME_DIR": str(runtime_dir), "WAYLAND_DISPLAY": "wayland-1"}
        if render_node:
            env["WLR_RENDER_DRM_DEVICE"] = render_node
        return SeatHandle(
            seat_id="seat_test",
            backend="sway_headless",
            wayland_display="wayland-1",
            dbus_address="",
            atspi_address="",
            swaysock="",
            runtime_dir=runtime_dir,
            owner_lock=runtime_dir / "owner.lock",
            env=env,
            output={"name": "HEADLESS-1", "w": 1280, "h": 720, "scale": 1.0, "transform": "normal"},
            boot_ms=10.0,
            drm_render_node=render_node,
        )

    launched_argvs: list[list[str]] = []

    def _fake_popen(argv: list[str], **kwargs: Any) -> Any:
        launched_argvs.append(list(argv))
        proc = MagicMock()
        proc.pid = 515151
        proc.poll.return_value = None
        return proc

    launcher = SeatAppLauncher()
    with (
        patch("seatbox.seat_apps.find_chromium_binary", return_value="/usr/bin/chromium"),
        patch("seatbox.seat_apps.subprocess.Popen", side_effect=_fake_popen),
        patch("seatbox.seat_apps._wait_cdp_version", return_value={"Browser": "Chromium/test"}),
    ):
        monkeypatch.delenv("SEATBOX_CHROMIUM_NO_SANDBOX", raising=False)

        # 1. With render node -> ANGLE/EGL hardware GPU flags, no SwiftShader or Vulkan canvas bug
        r_gpu = launcher.launch_chromium(_make_seat("/dev/dri/renderD128"), profile_dir=tmp_path / "p1")
        assert r_gpu["ok"] is True
        assert "--use-angle=gl-egl" in launched_argvs[-1]
        assert "--use-angle=vulkan" not in launched_argvs[-1]
        assert "--use-angle=swiftshader" not in launched_argvs[-1]

        # 2. Without render node -> SwiftShader fallback
        r_sw = launcher.launch_chromium(_make_seat(None), profile_dir=tmp_path / "p2")
        assert r_sw["ok"] is True
        assert "--use-angle=swiftshader" in launched_argvs[-1]
        assert "--use-angle=gl-egl" not in launched_argvs[-1]

        # 3. SEATBOX_CHROMIUM_NO_SANDBOX=1 injects --disable-gpu -> suppress GPU flags
        monkeypatch.setenv("SEATBOX_CHROMIUM_NO_SANDBOX", "1")
        r_ci = launcher.launch_chromium(_make_seat("/dev/dri/renderD128"), profile_dir=tmp_path / "p3")
        assert r_ci["ok"] is True
        assert "--disable-gpu" in launched_argvs[-1]
        assert "--use-angle=gl-egl" not in launched_argvs[-1]
        assert "--enable-gpu-rasterization" not in launched_argvs[-1]

        # 4. WLR_RENDERER=pixman falls back to SwiftShader even when drm_render_node is set
        #    (gl-egl loses 2D canvas context after initial draw under pixman).
        monkeypatch.delenv("SEATBOX_CHROMIUM_NO_SANDBOX", raising=False)
        pix_seat = _make_seat("/dev/dri/renderD128")
        pix_seat.env["WLR_RENDERER"] = "pixman"
        r_pix = launcher.launch_chromium(pix_seat, profile_dir=tmp_path / "p4")
        assert r_pix["ok"] is True
        assert "--use-angle=swiftshader" in launched_argvs[-1]
        assert "--use-angle=gl-egl" not in launched_argvs[-1]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_cap_raw_and_shm_unlink_under_sway():
    """Live headless Sway smoke: CAP_RAW produces valid RGB24 frames and unlinks SHM on close & SIGTERM."""
    if not shutil.which("sway"):
        pytest.skip("sway unavailable")

    mgr = SeatManager()
    res = mgr.create(SeatConfig(width=640, height=360, enable_atspi=False, use_gpu=True))
    assert res["ok"] is True, res
    seat = res["handle"]
    client = NativeWaylandClient(env=seat.env)
    shm_path: Path | None = None
    try:
        info = await client.start()
        assert info["ok"] is True
        assert client.proc is not None
        pid1 = client.proc.pid
        shm_path = Path("/dev/shm") / f"seatbox-raw-{pid1}"

        f1 = await client.capture_raw(scale=1.0)
        assert isinstance(f1, RawFrame)
        assert f1.width == 640 and f1.height == 360
        assert f1.rgb.shape == (360, 640, 3)
        assert f1.rgb.dtype == np.uint8
        assert shm_path.exists()

        f2 = await client.capture_raw(scale=0.5)
        assert f2.width == 320 and f2.height == 180
        assert f2.rgb.shape == (180, 320, 3)

        # Clean close unlinks SHM
        await client.close()
        assert not shm_path.exists(), f"SHM leaked after close: {shm_path}"

        # Restart and send SIGTERM directly -> signal handler must unlink SHM
        await client.start()
        assert client.proc is not None
        pid2 = client.proc.pid
        shm_path2 = Path("/dev/shm") / f"seatbox-raw-{pid2}"
        _ = await client.capture_raw(scale=1.0)
        assert shm_path2.exists()
        os.kill(pid2, signal.SIGTERM)
        await asyncio.wait_for(client.proc.wait(), timeout=2.0)
        assert not shm_path2.exists(), f"SHM leaked after SIGTERM: {shm_path2}"
    finally:
        await client.close()
        mgr.stop_all()
        if shm_path is not None:
            with contextlib.suppress(FileNotFoundError):
                shm_path.unlink()
