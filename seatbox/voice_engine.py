"""Optional built-in local voice stack (`seatbox[voice]`).

Design:
- Zero manual `:8093` server needed when `faster-whisper` is installed (`seatbox[voice]`).
- Falls back cleanly to an external HTTP Whisper endpoint (`127.0.0.1:8093`), or typing mode
  when neither is available.
- Zero-model instant multilingual command table (`en`, `es`, `fr`, `de`, `ar`, `zh`, `bn`, `ur`, `vi`)
  for stop/cancel/scroll without waiting for an LLM turn.
- Optional echo-gate + TTS status readout (`pocket-tts` or `piper` when installed).
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .desktop_app import DEFAULT_WHISPER_URL, LocalWhisperPTT

# Zero-model instant commands keyed by action name.
INSTANT_VOICE_COMMANDS: dict[str, tuple[str, ...]] = {
    "stop": (
        "stop", "cancel", "abort", "halt", "hold on", "freeze",
        "para", "detente", "arrête", "annule", "stopp", "abbrechen",
        "توقف", "إلغاء", "停止", "取消", "算了", "থামো", "روکو", "dừng lại", "hủy",
    ),
    "scroll_down": (
        "scroll down", "page down", "go down", "down",
        "baja", "desplaza abajo", "descends", "scroll runter",
        "انزل لتحت", "往下滑", "向下滚动", "নিচে নামো", "نیچے کرو", "cuộn xuống",
    ),
    "scroll_up": (
        "scroll up", "page up", "go up", "up",
        "sube", "remonte", "scroll hoch",
        "اطلع لفوق", "往上滑", "向上滚动", "উপরে ওঠো", "اوپر کرو", "cuộn lên",
    ),
    "close_tab": (
        "close tab", "cerrar pestaña", "ferme l'onglet", "tab schließen",
        "أغلق التبويب", "关闭标签页", "ট্যাব বন্ধ", "ٹیب بند", "đóng tab",
    ),
}

# Short directional/filler/ambiguous phrases must match the whole utterance only.
_EXACT_ONLY_PHRASES: frozenset[str] = frozenset({
    "down", "up", "hold on", "freeze", "para", "baja", "sube", "算了",
})

# Verb+direction phrases that appear naturally at the end of ordinary sentences
# (e.g. "prices go down", "sales go up") match exact or prefix only, not suffix.
_PREFIX_ONLY_MULTI_WORD: frozenset[str] = frozenset({
    "go down", "go up",
})

_PUNCT_RE = re.compile(r"[^\w\s\u0600-\u06FF\u0980-\u09FF\u4E00-\u9FFF]+", re.UNICODE)


def _normalize_phrase(text: str) -> str:
    norm = _PUNCT_RE.sub(" ", str(text or "").lower()).strip()
    return re.sub(r"\s+", " ", norm)


def match_instant_voice_command(text: str) -> str | None:
    """Return canonical instant action (`stop`, `scroll_down`, `scroll_up`, `close_tab`) or None."""
    norm = _normalize_phrase(text)
    if not norm:
        return None
    norm_no_polite = norm[7:] if norm.startswith("please ") else norm
    for action, phrases in INSTANT_VOICE_COMMANDS.items():
        for raw_phrase in phrases:
            phrase = _normalize_phrase(raw_phrase)
            if not phrase:
                continue
            if norm == phrase:
                return action
            if phrase in _EXACT_ONLY_PHRASES:
                continue
            if norm_no_polite == phrase or norm_no_polite.startswith(phrase + " "):
                return action
            if " " in phrase and phrase not in _PREFIX_ONLY_MULTI_WORD and norm_no_polite.endswith(" " + phrase):
                return action
    return None


def probe_voice_capabilities(*, whisper_url: str = DEFAULT_WHISPER_URL) -> dict[str, Any]:
    """Report installed local ASR, capture, and TTS capabilities (zero network/model load)."""
    fw_installed = bool(importlib.util.find_spec("faster_whisper"))
    onnx_installed = bool(importlib.util.find_spec("onnxruntime"))
    pw_rec = shutil.which("pw-record") or ""
    parec = shutil.which("parec") or ""
    piper = shutil.which("piper") or ""
    pocket_tts = bool(importlib.util.find_spec("pocket_tts"))
    http_ptt = LocalWhisperPTT(whisper_url).is_available()

    backend = "none"
    if fw_installed:
        backend = "faster_whisper_local"
    elif http_ptt:
        backend = "whisper_http"

    return {
        "backend": backend,
        "ready": bool((fw_installed or http_ptt) and (pw_rec or parec)),
        "faster_whisper_installed": fw_installed,
        "silero_onnx_ready": onnx_installed,
        "whisper_http_reachable": http_ptt,
        "whisper_http_url": whisper_url,
        "capture_bin": pw_rec or parec,
        "tts_backend": "pocket_tts" if pocket_tts else ("piper" if piper else "none"),
        "supported_languages": ["auto", "en", "es", "fr", "de", "ar", "zh", "bn", "ur", "vi"],
    }


@dataclass
class VoiceEngineConfig:
    model_size: str = "base"
    language: str = "auto"  # "auto" or ISO tag ("en", "ur", "bn", "ar", "zh", "fr", "vi", ...)
    compute_type: str = "int8"
    device: str = "cpu"
    whisper_url: str = DEFAULT_WHISPER_URL
    enable_tts: bool = False
    echo_gate_db: float = -38.0
    model_path: str = ""
    piper_sample_rate: int = 22050


class LocalVoiceEngine:
    """Self-contained STT + instant command matcher + echo-gated TTS hook."""

    def __init__(self, config: VoiceEngineConfig | None = None) -> None:
        self.config = config or VoiceEngineConfig()
        self._model: Any = None
        self._tts_active_until: float = 0.0

    def mark_tts_speaking(self, duration_s: float) -> None:
        self._tts_active_until = max(self._tts_active_until, time.monotonic() + max(0.0, float(duration_s)))

    def is_echo_gated(self, rms_db: float, *, now: float | None = None) -> bool:
        """Suppress mic frames during local TTS playback unless energy exceeds barge-in threshold."""
        t = time.monotonic() if now is None else float(now)
        if t >= self._tts_active_until:
            return False
        # Allow louder human barge-in (>10 dB above gate) to punch through TTS.
        return rms_db < (self.config.echo_gate_db + 10.0)

    def _load_faster_whisper(self) -> Any:
        if self._model is not None:
            return self._model
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        self._model = WhisperModel(
            self.config.model_size,
            device=self.config.device,
            compute_type=self.config.compute_type,
        )
        return self._model

    def transcribe_file(self, audio_path: str | Path) -> dict[str, Any]:
        """Transcribe WAV/PCM file using local `faster-whisper`, falling back to HTTP `:8093`."""
        path = Path(audio_path)
        if not path.is_file():
            return {"ok": False, "text": "", "error": "audio_file_missing"}
        if importlib.util.find_spec("faster_whisper"):
            try:
                model = self._load_faster_whisper()
                lang = None if self.config.language in ("", "auto") else self.config.language
                segments, info = model.transcribe(str(path), language=lang, vad_filter=True)
                text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
                instant = match_instant_voice_command(text)
                return {
                    "ok": True,
                    "backend": "faster_whisper_local",
                    "text": text,
                    "language": getattr(info, "language", self.config.language),
                    "instant_command": instant,
                }
            except Exception as exc:
                return {"ok": False, "text": "", "error": f"faster_whisper_error:{type(exc).__name__}:{exc}"}

        http_ptt = LocalWhisperPTT(self.config.whisper_url)
        if http_ptt.is_available():
            import asyncio

            wav_bytes = path.read_bytes()
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                res = asyncio.run(http_ptt.transcribe_wav(wav_bytes))
            else:
                return {"ok": False, "text": "", "error": "use_async_transcribe_file_inside_event_loop"}
            if res.get("ok"):
                res["backend"] = "whisper_http"
                res["instant_command"] = match_instant_voice_command(res.get("text", ""))
            return res
        return {"ok": False, "text": "", "error": "no_voice_backend_available"}

    def _resolve_piper_model(self) -> Path | None:
        raw = str(self.config.model_path or os.environ.get("SEATBOX_PIPER_MODEL") or "").strip()
        if not raw:
            return None
        path = Path(raw).expanduser()
        if path.suffix.lower() != ".onnx" or not path.is_file():
            return None
        return path

    @staticmethod
    def _read_piper_sample_rate(model_path: Path, default_sr: int = 22050) -> int:
        meta_path = Path(f"{model_path}.json")
        if meta_path.is_file():
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                sr = int((data.get("audio") or {}).get("sample_rate") or 0)
                if 8000 <= sr <= 96000:
                    return sr
            except (OSError, ValueError, TypeError):
                pass
        return int(default_sr)

    def speak(self, text: str) -> dict[str, Any]:
        """Optional short local status readout via `piper` piped to `pw-play`/`aplay` (no-op unless `enable_tts=True`)."""
        if not self.config.enable_tts:
            return {"ok": False, "skipped": True, "reason": "tts_disabled"}
        clean = str(text or "").strip()
        if not clean:
            return {"ok": False, "skipped": True, "reason": "empty_text"}
        piper = shutil.which("piper")
        player = shutil.which("pw-play") or shutil.which("aplay")
        if not (piper and player):
            return {"ok": False, "skipped": True, "reason": "tts_backend_unavailable"}
        model_path = self._resolve_piper_model()
        if model_path is None:
            return {
                "ok": False,
                "backend": "piper",
                "error": "piper_model_missing",
                "hint": "Set SEATBOX_PIPER_MODEL=/path/to/voice.onnx or VoiceEngineConfig(model_path='/path/to/voice.onnx').",
            }
        sample_rate = self._read_piper_sample_rate(model_path, self.config.piper_sample_rate)
        est_dur = max(0.6, min(8.0, len(clean) * 0.065))
        self.mark_tts_speaking(est_dur)
        try:
            p = subprocess.run(
                [piper, "-m", str(model_path), "--output-raw"],
                input=clean.encode("utf-8"),
                capture_output=True,
                timeout=10.0,
                check=False,
            )
            if p.returncode != 0 or not p.stdout:
                return {"ok": False, "backend": "piper", "bytes": len(p.stdout), "error": "piper_failed"}
            if Path(player).name == "pw-play":
                play_cmd = [
                    player,
                    "--raw",
                    "--rate",
                    str(sample_rate),
                    "--channels",
                    "1",
                    "--format",
                    "s16",
                    "-",
                ]
            else:
                play_cmd = [player, "-q", "-f", "S16_LE", "-r", str(sample_rate), "-c", "1"]
            pr = subprocess.run(play_cmd, input=p.stdout, capture_output=True, timeout=15.0, check=False)
            return {
                "ok": pr.returncode == 0,
                "backend": "piper",
                "player": Path(player).name,
                "model": str(model_path),
                "sample_rate": sample_rate,
                "bytes": len(p.stdout),
            }
        except Exception as exc:
            return {"ok": False, "error": f"tts_error:{type(exc).__name__}"}
