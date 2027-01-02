"""SHA-256-verified downloader and verifier for local Apache-2.0 GGUF grounder packs."""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import httpx


def default_models_dir() -> Path:
    override = os.environ.get("SEATBOX_MODELS_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")
    return base / "seatbox" / "models"


# Curated Apache-2.0 packs with pinned upstream LFS SHA-256 digests.
MODEL_PACKS: dict[str, dict[str, Any]] = {
    "dive-vision-0.8b": {
        "license": "Apache-2.0",
        "source": "https://huggingface.co/alisharjeell/dive-vision-0.8b-gguf",
        "approx_mb": 620,
        "files": [
            {
                "name": "dive-vision-0.8b-Q4_K_M.gguf",
                "url": "https://huggingface.co/alisharjeell/dive-vision-0.8b-gguf/resolve/main/dive-vision-0.8b-Q4_K_M.gguf",
                "sha256": "8c5473ac40cb8e18301ec347b6fadd922fba990cfc8057bc2a7e62ae0fa75c56",
                "bytes": 534707392,
            },
            {
                "name": "dive-vision-0.8b.mmproj-Q8_0.gguf",
                "url": "https://huggingface.co/alisharjeell/dive-vision-0.8b-gguf/resolve/main/dive-vision-0.8b.mmproj-Q8_0.gguf",
                "sha256": "833083ec46616f7ea99d37dde723c4ccfbb01912623f450ec91c9d37a7c15281",
                "bytes": 115923136,
            },
        ],
    },
    "qwen3vl-2b": {
        "license": "Apache-2.0",
        "source": "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF",
        "approx_mb": 1480,
        "files": [
            {
                "name": "Qwen3VL-2B-Instruct-Q4_K_M.gguf",
                "url": "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main/Qwen3VL-2B-Instruct-Q4_K_M.gguf",
                "sha256": "089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae",
                "bytes": 1107409952,
            },
            {
                "name": "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
                "url": "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
                "sha256": "f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82",
                "bytes": 445053216,
            },
        ],
    },
    "qwen3vl-4b": {
        "license": "Apache-2.0",
        "source": "https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF",
        "approx_mb": 2815,
        "files": [
            {
                "name": "Qwen3VL-4B-Instruct-Q4_K_M.gguf",
                "url": "https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/Qwen3VL-4B-Instruct-Q4_K_M.gguf",
                "sha256": "66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a",
                "bytes": 2497281664,
            },
            {
                "name": "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",
                "url": "https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",
                "sha256": "30ba2c7dd3127a4561b6cba9d13d0f711c91bdb38742e2f56d73c8cb596bd06d",
                "bytes": 453974304,
            },
        ],
    },
}


def sha256_file(path: Path, *, chunk_bytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        while True:
            buf = fp.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def pack_dir(profile: str, *, models_dir: Path | None = None) -> Path:
    return (models_dir or default_models_dir()) / profile


def list_packs(*, models_dir: Path | None = None) -> list[dict[str, Any]]:
    root = models_dir or default_models_dir()
    out: list[dict[str, Any]] = []
    for name, spec in MODEL_PACKS.items():
        pdir = root / name
        files_state = [
            {
                "name": f["name"],
                "present": (pdir / f["name"]).is_file(),
                "bytes": (pdir / f["name"]).stat().st_size if (pdir / f["name"]).is_file() else 0,
                "sha256_pinned": bool(f.get("sha256")),
            }
            for f in spec["files"]
        ]
        out.append({
            "profile": name,
            "license": spec["license"],
            "source": spec["source"],
            "approx_mb": spec["approx_mb"],
            "dir": str(pdir),
            "installed": all(fs["present"] for fs in files_state),
            "files": files_state,
        })
    return out


def install_pack(
    profile: str,
    *,
    models_dir: Path | None = None,
    manifest: dict[str, dict[str, Any]] | None = None,
    allow_unpinned: bool = False,
    http_client: httpx.Client | None = None,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Stream-download a model pack to temp files, verify SHA-256, and atomically rename into place."""
    reg = manifest if manifest is not None else MODEL_PACKS
    spec = reg.get(profile)
    if spec is None:
        return {"ok": False, "error": f"unknown_profile:{profile}"}

    pdir = pack_dir(profile, models_dir=models_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    owns_client = http_client is None
    client = http_client or httpx.Client(follow_redirects=True, timeout=timeout_s)
    try:
        for entry in spec["files"]:
            fname = str(entry["name"])
            url = str(entry["url"])
            expected_sha = str(entry.get("sha256") or "").strip().lower()
            if not expected_sha and not allow_unpinned:
                return {
                    "ok": False,
                    "error": f"unpinned_sha256:{profile}:{fname}",
                    "hint": "Pin the upstream SHA-256 in MODEL_PACKS or pass allow_unpinned=True.",
                }

            dest = pdir / fname
            tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{fname}.", suffix=".part", dir=str(pdir))
            tmp_path = Path(tmp_name)
            digest = hashlib.sha256()
            nbytes = 0
            try:
                with os.fdopen(tmp_fd, "wb") as fp, client.stream("GET", url) as resp:
                    if resp.status_code != 200:
                        raise RuntimeError(f"http_{resp.status_code}:{url}")
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        fp.write(chunk)
                        digest.update(chunk)
                        nbytes += len(chunk)
                actual_sha = digest.hexdigest()
                if expected_sha and actual_sha != expected_sha:
                    tmp_path.unlink(missing_ok=True)
                    return {
                        "ok": False,
                        "error": f"sha256_mismatch:{fname}",
                        "expected": expected_sha,
                        "actual": actual_sha,
                    }
                os.replace(tmp_path, dest)
                dest.chmod(0o644)
                results.append({"name": fname, "path": str(dest), "bytes": nbytes, "sha256": actual_sha})
            except Exception as exc:
                tmp_path.unlink(missing_ok=True)
                return {"ok": False, "error": f"download_failed:{fname}:{exc}"}
    finally:
        if owns_client:
            client.close()

    return {"ok": True, "profile": profile, "dir": str(pdir), "files": results}


def verify_pack(
    profile: str,
    *,
    models_dir: Path | None = None,
    manifest: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    reg = manifest if manifest is not None else MODEL_PACKS
    spec = reg.get(profile)
    if spec is None:
        return {"ok": False, "error": f"unknown_profile:{profile}"}
    pdir = pack_dir(profile, models_dir=models_dir)
    checks: list[dict[str, Any]] = []
    all_ok = True
    for entry in spec["files"]:
        fname = str(entry["name"])
        expected = str(entry.get("sha256") or "").strip().lower()
        fpath = pdir / fname
        if not fpath.is_file():
            all_ok = False
            checks.append({"name": fname, "ok": False, "reason": "missing"})
            continue
        actual = sha256_file(fpath)
        if expected and actual != expected:
            all_ok = False
            checks.append({"name": fname, "ok": False, "reason": "sha256_mismatch", "expected": expected, "actual": actual})
        else:
            checks.append({"name": fname, "ok": True, "sha256": actual, "bytes": fpath.stat().st_size, "pinned": bool(expected)})
    return {"ok": all_ok, "profile": profile, "dir": str(pdir), "files": checks}


def remove_pack(profile: str, *, models_dir: Path | None = None) -> dict[str, Any]:
    import re

    name = str(profile or "")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) or ".." in name:
        return {"ok": False, "profile": name, "error": "invalid_profile_name"}
    root = (models_dir or default_models_dir()).resolve()
    pdir = (root / name).resolve()
    if pdir.parent != root:
        return {"ok": False, "profile": name, "error": "path_escape_blocked"}
    if not pdir.exists():
        return {"ok": True, "profile": name, "removed": False}
    trash = root / ".removed"
    trash.mkdir(parents=True, exist_ok=True)
    dest = (trash / name).resolve()
    if dest.parent != trash.resolve():
        return {"ok": False, "profile": name, "error": "path_escape_blocked"}
    if dest.exists():
        shutil.rmtree(dest)
    shutil.move(str(pdir), str(dest))
    return {"ok": True, "profile": name, "removed": True, "archived_to": str(dest)}
