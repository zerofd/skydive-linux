"""Silent per-seat PipeWire/PulseAudio loopback capture + local faster-whisper live ASR.

Creates an isolated `module-null-sink` per Sway seat (`PULSE_SINK=<sink>`) so apps inside
the seat emit zero sound on host speakers while Seatbox transcribes spoken audio in real time
and injects it into ChunkPlanner via `audio_context_fn`.
"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import os
import re
import shutil
import subprocess
import threading
from collections import deque
from collections.abc import Callable
from typing import Any

from .seat_audio import PrivateAudio
from .speech_control import SpeechEvent, WordSpan
from .timing import monotonic_s

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

_log = logging.getLogger(__name__)
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_]+")
_SAMPLE_RATE = 16000
_CHUNK_SAMPLES = 320  # 20 ms @ 16 kHz
_CHUNK_BYTES = _CHUNK_SAMPLES * 2  # 640 bytes mono s16le
_CHUNK_DUR_S = _CHUNK_SAMPLES / float(_SAMPLE_RATE)  # 0.020 s

_MODEL_LOCK = threading.Lock()
_SHARED_MODELS: dict[tuple[str, str, str], Any] = {}


def _get_whisper_model(model_name: str, device: str, compute_type: str) -> Any:
    key = (model_name, device, compute_type)
    with _MODEL_LOCK:
        cached = _SHARED_MODELS.get(key)
        if cached is not None:
            return cached
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        try:
            model = WhisperModel(model_name, device=device, compute_type=compute_type, local_files_only=True)
        except (OSError, RuntimeError, ValueError, TypeError):
            model = WhisperModel(model_name, device=device, compute_type=compute_type)
        _SHARED_MODELS[key] = model
        return model


def audio_asr_available() -> dict[str, Any]:
    """Check whether silent PipeWire loopback + local faster-whisper ASR are available."""
    pactl = shutil.which("pactl") or ""
    parec = shutil.which("parec") or ""
    has_fw = False
    try:
        import faster_whisper  # noqa: F401
        has_fw = True
    except ImportError:
        has_fw = False
    private_server = all(shutil.which(cmd) for cmd in ("pipewire", "pipewire-pulse", "wireplumber"))
    return {
        "ok": bool(pactl and parec and has_fw and np is not None and private_server),
        "private_server": private_server,
        "pactl": bool(pactl),
        "parec": bool(parec),
        "faster_whisper": has_fw,
        "numpy": np is not None,
    }


class SeatAudioTranscriber:
    """Captures isolated silent seat audio via PipeWire null-sink and transcribes locally on CPU."""

    def __init__(
        self,
        seat_id: str,
        *,
        model_name: str = "base.en",
        device: str = "cpu",
        compute_type: str = "int8",
        rms_threshold: float = 0.008,
        silence_gap_s: float = 0.20,
        max_utterance_s: float = 2.6,
        min_utterance_s: float = 0.18,
        streaming_partial: bool = True,
        partial_interval_s: float = 0.35,
        graph: PrivateAudio | None = None,
        enable_dsp: bool = True,
        vad: Any = None,
        vad_threshold: float = 0.45,
        use_vad: bool = True,
    ) -> None:
        safe = _SAFE_ID_RE.sub("_", str(seat_id or "default")).strip("_")[:32] or "default"
        self.sink_name = f"seatbox_seat_{safe}"
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.rms_threshold = float(rms_threshold)
        self.silence_gap_s = float(silence_gap_s)
        self.max_utterance_s = float(max_utterance_s)
        self.min_utterance_s = float(min_utterance_s)
        self.streaming_partial = bool(streaming_partial)
        self.partial_interval_s = max(0.04, float(partial_interval_s))
        self.graph = graph or PrivateAudio()
        self._owns_graph = graph is None
        self.dsp = None
        if enable_dsp and np is not None:
            from .audio_dsp import AudioDSP

            self.dsp = AudioDSP()
        self.use_vad = bool(use_vad)
        self.vad_threshold = float(vad_threshold)
        self.vad = vad
        if self.vad is None and self.use_vad and np is not None:
            from .vad import VoiceActivityDetector

            self.vad = VoiceActivityDetector(sample_rate=_SAMPLE_RATE, energy_threshold=self.rms_threshold)
        self._pending: deque[tuple[float, Any, bool]] = deque(maxlen=6)
        self._ready = threading.Condition()
        self._decoder: threading.Thread | None = None
        self._speech: deque[SpeechEvent] = deque(maxlen=128)
        self._speech_seq = 0
        self.dropped_utterances = 0
        self.decode_errors = 0
        self.subscriber_errors = 0
        self.samples_captured = 0
        self._module_id: str = ""
        self._proc: subprocess.Popen[bytes] | None = None
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._buf_lock = threading.Lock()
        self._err_lock = threading.Lock()
        self._pcm_lock = threading.Lock()
        self._pcm_subscribers: dict[Callable[[bytes, float], Any], asyncio.AbstractEventLoop | None] = {}
        self._pcm_tasks: set[asyncio.Task[Any]] = set()
        self._ingest_lock = threading.Lock()
        self._pcm_remainder = bytearray()
        self._clock_anchor_s: float | None = None
        self._clock_samples = 0
        self._last_chunk_mono_s: float | None = None
        self._last_wall_s: float | None = None
        self._high_drift_chunks = 0
        self._onset_mono_s = 0.0
        self._speech_chunks: list[Any] = []
        self._speech_dur = 0.0
        self._silence_dur = 0.0
        self._last_partial_dur = 0.0
        self._lines: deque[tuple[float, str]] = deque(maxlen=64)
        self._partial_line: tuple[float, str] | None = None
        self._last_read_seq = 0
        self._t0 = monotonic_s()
        self._started = False
        self.utterances_transcribed = 0

    def _record_subscriber_error(self) -> None:
        with self._err_lock:
            self.subscriber_errors += 1

    def subscribe_pcm(
        self,
        cb: Callable[[bytes, float], Any],
        *,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        """Subscribe to exact 20 ms (640-byte, 320-sample @ 16 kHz) s16le PCM chunks."""
        target_loop = loop
        if target_loop is None:
            try:
                target_loop = asyncio.get_running_loop()
            except RuntimeError:
                target_loop = None
        with self._pcm_lock:
            self._pcm_subscribers[cb] = target_loop

    def unsubscribe_pcm(self, cb: Callable[[bytes, float], Any]) -> None:
        """Remove a previously registered PCM chunk callback."""
        with self._pcm_lock:
            self._pcm_subscribers.pop(cb, None)

    def _dispatch_pcm(self, chunk: bytes, end_mono_s: float) -> None:
        with self._pcm_lock:
            subs = tuple(self._pcm_subscribers.items())
        try:
            current_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None

        for cb, sub_loop in subs:
            try:
                res = cb(chunk, end_mono_s)
                if inspect.iscoroutine(res):
                    target_loop = (
                        sub_loop
                        if (sub_loop is not None and not sub_loop.is_closed())
                        else current_loop
                    )
                    if target_loop is not None and target_loop.is_running() and not target_loop.is_closed():
                        if target_loop is current_loop:
                            task = target_loop.create_task(res)
                            with self._pcm_lock:
                                self._pcm_tasks.add(task)

                            def _on_task_done(t: asyncio.Task[Any]) -> None:
                                with self._pcm_lock:
                                    self._pcm_tasks.discard(t)
                                if not t.cancelled() and t.exception() is not None:
                                    self._record_subscriber_error()

                            task.add_done_callback(_on_task_done)
                        else:
                            try:
                                fut = asyncio.run_coroutine_threadsafe(res, target_loop)
                            except (RuntimeError, ValueError, TypeError):
                                res.close()
                                self._record_subscriber_error()
                                continue

                            def _on_fut_done(f: Any) -> None:
                                try:
                                    f.result()
                                except Exception as exc:
                                    _log.debug("PCM subscriber callback failed in _dispatch_pcm._on_fut_done: %s", exc)
                                    self._record_subscriber_error()

                            fut.add_done_callback(_on_fut_done)
                    else:
                        res.close()
                        self._record_subscriber_error()
            except Exception as exc:
                _log.debug("PCM subscriber callback failed in _dispatch_pcm: %s", exc)
                self._record_subscriber_error()

    def _reset_ingest_state(self) -> None:
        with self._ingest_lock:
            self._pcm_remainder.clear()
            self._clock_anchor_s = None
            self._clock_samples = 0
            self._last_chunk_mono_s = None
            self._last_wall_s = None
            self._high_drift_chunks = 0
            self._onset_mono_s = 0.0
            self._speech_chunks.clear()
            self._speech_dur = 0.0
            self._silence_dur = 0.0
            self._last_partial_dur = 0.0
            if self.vad is not None and hasattr(self.vad, "reset"):
                self.vad.reset()

    @property
    def env_overrides(self) -> dict[str, str]:
        if not self._started:
            return {}
        env: dict[str, str] = {"PULSE_SINK": self.sink_name}
        return {"PULSE_SERVER": "unix:/dev/null", **self.graph.env, **env}

    def start(self) -> dict[str, Any]:
        if self._started:
            return {"ok": True, "sink_name": self.sink_name, "module_id": self._module_id}
        avail = audio_asr_available()
        if not avail["ok"]:
            return {"ok": False, "error": "audio_asr_unavailable", "detail": avail}
        try:
            # Preload WhisperModel once before audio starts streaming
            _get_whisper_model(self.model_name, self.device, self.compute_type)
            if self._owns_graph:
                self.graph.__enter__()
            if not self.graph.env.get("PULSE_SERVER"):
                raise RuntimeError("Missing private audio server")
            out = subprocess.check_output(
                [
                    "pactl",
                    "load-module",
                    "module-null-sink",
                    f"sink_name={self.sink_name}",
                    f"sink_properties=device.description=SeatboxSeat_{self.sink_name}",
                ],
                env={**os.environ, **self.graph.env},
                text=True,
                stderr=subprocess.PIPE,
                timeout=5.0,
            ).strip()
            self._module_id = out
            self.graph.check(self.sink_name)
        except (OSError, RuntimeError, ValueError, TypeError, ImportError, subprocess.SubprocessError) as exc:
            self.close()
            return {"ok": False, "error": f"null_sink_failed:{exc}"}

        try:
            self._proc = subprocess.Popen(
                [
                    "parec",
                    "-d",
                    f"{self.sink_name}.monitor",
                    "--format=s16le",
                    "--rate=16000",
                    "--channels=1",
                    "--latency-msec=20",
                ],
                env={**os.environ, **self.graph.env},
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except (OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
            self.close()
            return {"ok": False, "error": f"parec_failed:{exc}"}

        self._t0 = monotonic_s()
        self._reset_ingest_state()
        self._stop_ev.clear()
        self._started = True
        self._decoder = threading.Thread(target=self._decode_loop, name=f"asr-{self.sink_name}", daemon=True)
        self._decoder.start()
        self._thread = threading.Thread(target=self._capture_loop, name=f"audio-{self.sink_name}", daemon=True)
        self._thread.start()
        return {"ok": True, "sink_name": self.sink_name, "module_id": self._module_id}

    def _transcribe_samples(
        self,
        samples: Any,
        *,
        onset_mono_s: float | None = None,
        partial: bool = False,
    ) -> tuple[str, tuple[WordSpan, ...]]:
        min_dur = min(self.min_utterance_s, self.partial_interval_s) if partial else self.min_utterance_s
        if np is None or len(samples) < int(_SAMPLE_RATE * min_dur):
            return "", ()
        dur_s = len(samples) / float(_SAMPLE_RATE)
        # Bound token budget + disable temperature fallback retries to prevent 6s+ Whisper decode stalls on short clips.
        max_toks = max(24, min(96, int(dur_s * 18.0) + 16))
        model = _get_whisper_model(self.model_name, self.device, self.compute_type)
        with _MODEL_LOCK:
            try:
                segs, _info = model.transcribe(
                    samples,
                    language="en",
                    beam_size=1,
                    temperature=0.0,
                    max_new_tokens=max_toks,
                    without_timestamps=partial,
                    vad_filter=not partial,
                    condition_on_previous_text=False,
                    word_timestamps=not partial,
                )
            except TypeError:
                segs, _info = model.transcribe(
                    samples,
                    language="en",
                    beam_size=1,
                    vad_filter=not partial,
                    condition_on_previous_text=False,
                )
            seg_list = list(segs)
        parts: list[str] = []
        spans: list[WordSpan] = []
        base = 0.0 if onset_mono_s is None else float(onset_mono_s)
        for s in seg_list:
            seg_text = getattr(s, "text", None)
            if seg_text and str(seg_text).strip():
                parts.append(str(seg_text).strip())
            seg_words = getattr(s, "words", None)
            if seg_words:
                for w in seg_words:
                    token = str(getattr(w, "word", "") or "").strip()
                    if not token:
                        continue
                    w_start = float(getattr(w, "start", 0.0) or 0.0)
                    w_end = float(getattr(w, "end", w_start) or w_start)
                    if w_end < w_start:
                        w_end = w_start
                    spans.append(WordSpan(token, base + w_start, base + w_end))
        return " ".join(parts).strip(), tuple(spans)

    def _record_line(
        self,
        text: str,
        *,
        onset: float | None = None,
        words: tuple[WordSpan, ...] = (),
    ) -> None:
        cleaned = " ".join(text.split()).strip()
        if not cleaned:
            return
        now = monotonic_s()
        with self._buf_lock:
            self.utterances_transcribed += 1
            start = now if onset is None else onset
            self._lines.append((start, cleaned))
            self._speech_seq += 1
            self._speech.append(SpeechEvent(self._speech_seq, start, now, cleaned, False, tuple(words)))
            self._partial_line = None

    def _set_partial_line(
        self,
        text: str,
        *,
        onset: float | None = None,
        words: tuple[WordSpan, ...] = (),
    ) -> None:
        cleaned = " ".join(text.split()).strip()
        if not cleaned:
            return
        now = monotonic_s()
        with self._buf_lock:
            start = now if onset is None else onset
            self._partial_line = (start, cleaned)
            self._speech_seq += 1
            self._speech.append(SpeechEvent(self._speech_seq, start, now, cleaned, True, tuple(words)))

    def speech_since(self, seq: int = 0) -> list[SpeechEvent]:
        """Read without consuming other listeners' events, including partials."""
        with self._buf_lock:
            return [e for e in self._speech if e.seq > seq]

    def speech_activity(self) -> tuple[bool, float]:
        """Return (is_active_or_decoding, last_onset_mono_s) without mutating queues."""
        with self._ingest_lock:
            in_speech = bool(self._speech_chunks)
            onset_s = float(self._onset_mono_s)
        with self._ready:
            has_pending = bool(self._pending)
        return (in_speech or has_pending), onset_s

    def _enqueue(self, onset: float, samples: Any, *, partial: bool) -> None:
        with self._ready:
            # Drop all stale queued partials so the decoder never falls behind live speech.
            if self._pending:
                kept = deque((item for item in self._pending if not item[2]), maxlen=self._pending.maxlen)
                self._pending = kept
            if len(self._pending) == self._pending.maxlen:
                if partial:
                    return
                self.dropped_utterances += 1
            self._pending.append((onset, samples, partial))
            self._ready.notify()

    def _decode_loop(self) -> None:
        while not self._stop_ev.is_set():
            with self._ready:
                self._ready.wait_for(lambda: self._pending or self._stop_ev.is_set())
                if self._stop_ev.is_set():
                    return
                onset, samples, partial = self._pending.popleft()
            try:
                try:
                    res = self._transcribe_samples(samples, onset_mono_s=onset, partial=partial)
                except TypeError:
                    res = self._transcribe_samples(samples)
                if self._stop_ev.is_set():
                    return
                if isinstance(res, tuple):
                    text, words = res
                else:
                    text, words = str(res), ()
                if text:
                    record = self._set_partial_line if partial else self._record_line
                    record(text, onset=onset, words=words)
                elif not partial:
                    with self._buf_lock:
                        self._partial_line = None
            except (OSError, RuntimeError, ValueError, TypeError, LookupError, ImportError, AttributeError) as exc:
                _log.debug("audio decode failed in _decode_loop: %s", exc)
                self.decode_errors += 1

    def recent_events(self, *, window_s: float = 90.0) -> list[tuple[float, float, str]]:
        """Return timestamped (mono_ts, rel_s, text) utterances for cross-modal alignment."""
        now = monotonic_s()
        with self._buf_lock:
            return [
                (ts, round(ts - self._t0, 2), txt)
                for ts, txt in self._lines
                if (now - ts) <= window_s
            ]

    def pop_new_utterances(self, *, max_chars: int = 800) -> str:
        """Return only utterances transcribed since the last call to pop_new_utterances()."""
        with self._buf_lock:
            total = self.utterances_transcribed
            unread = total - self._last_read_seq
            if unread <= 0 or not self._lines:
                return ""
            take = min(unread, len(self._lines))
            recent = list(self._lines)[-take:]
            self._last_read_seq = total
        joined = "\n".join(f"[+{ts - self._t0:.1f}s] {txt}" for ts, txt in recent)
        return joined[-max_chars:] if len(joined) > max_chars else joined

    def _advance_sample_clock(
        self,
        chunk_wall_end_s: float,
        *,
        batch_chunks: int = 1,
    ) -> float:
        max_future_s = 0.015
        if self._clock_anchor_s is None:
            self._clock_anchor_s = chunk_wall_end_s - _CHUNK_DUR_S
            self._clock_samples = _CHUNK_SAMPLES
            end_mono_s = chunk_wall_end_s
            self._high_drift_chunks = 0
        else:
            self._clock_samples += _CHUNK_SAMPLES
            sample_end_s = self._clock_anchor_s + self._clock_samples / float(_SAMPLE_RATE)
            drift = chunk_wall_end_s - sample_end_s
            wall_gap = 0.0 if self._last_wall_s is None else (chunk_wall_end_s - self._last_wall_s)

            # Only count sustained real-time single-chunk drift toward forward re-anchoring;
            # never re-anchor forward on chunk 0 of a multi-chunk buffered stall burst.
            if batch_chunks == 1 and drift > 0.25 and wall_gap >= 0.015:
                self._high_drift_chunks += 1
            else:
                self._high_drift_chunks = 0

            if batch_chunks == 1 and self._high_drift_chunks >= 3:
                self._clock_anchor_s = chunk_wall_end_s - self._clock_samples / float(_SAMPLE_RATE)
                end_mono_s = chunk_wall_end_s
                self._high_drift_chunks = 0
            else:
                # During rapid pipe-burst drains (wall_gap < 5ms with positive drift),
                # keep pure sample spacing so burst chunks do not slew ahead of true time.
                if drift > 0.0 and wall_gap < 0.005:
                    correction = 0.0
                else:
                    correction = max(-0.002, min(0.002, drift * 0.15))
                self._clock_anchor_s += correction
                end_mono_s = sample_end_s + correction

            # Clamp future overshoot so startup bursts or buffered stalls never push
            # timestamps >20 ms ahead of monotonic wall time.
            if end_mono_s > chunk_wall_end_s + max_future_s:
                end_mono_s = chunk_wall_end_s + max_future_s
                self._clock_anchor_s = end_mono_s - self._clock_samples / float(_SAMPLE_RATE)

            if self._last_chunk_mono_s is not None and end_mono_s <= self._last_chunk_mono_s:
                end_mono_s = self._last_chunk_mono_s + 1e-6
                self._clock_anchor_s = end_mono_s - self._clock_samples / float(_SAMPLE_RATE)
        self._last_chunk_mono_s = end_mono_s
        self._last_wall_s = chunk_wall_end_s
        return end_mono_s

    def ingest_pcm(self, raw: bytes, *, recv_mono_s: float | None = None) -> int:
        """Ingest 16 kHz mono s16le PCM bytes, emitting exact 20 ms sample-clocked chunks."""
        if not raw:
            return 0
        wall_end_s = monotonic_s() if recv_mono_s is None else float(recv_mono_s)
        emitted: list[tuple[bytes, float]] = []
        with self._ingest_lock:
            self._pcm_remainder.extend(raw)
            n_chunks = len(self._pcm_remainder) // _CHUNK_BYTES
            if n_chunks <= 0:
                return 0
            total_bytes = n_chunks * _CHUNK_BYTES
            batch = bytes(self._pcm_remainder[:total_bytes])
            del self._pcm_remainder[:total_bytes]
            # Subtract trailing unemitted remainder duration so non-640-byte reads have zero sawtooth bias
            trailing_s = (len(self._pcm_remainder) / 2.0) / float(_SAMPLE_RATE)
            batch_wall_end_s = wall_end_s - trailing_s

            for i in range(n_chunks):
                chunk = batch[i * _CHUNK_BYTES : (i + 1) * _CHUNK_BYTES]
                chunk_wall_end = batch_wall_end_s - (n_chunks - 1 - i) * _CHUNK_DUR_S
                end_mono_s = self._advance_sample_clock(chunk_wall_end, batch_chunks=n_chunks)
                self.samples_captured += _CHUNK_SAMPLES
                emitted.append((chunk, end_mono_s))

                if np is None:
                    continue
                arr = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
                if self.dsp is not None:
                    self.dsp.feed(arr, end_time=end_mono_s)

                rms = float(np.sqrt(np.mean(arr * arr)))
                above_rms = rms >= self.rms_threshold
                if self.vad is not None and self.use_vad:
                    vad_is_onnx = getattr(self.vad, "backend", None) == "onnx"
                    if above_rms or self._speech_chunks or vad_is_onnx:
                        vad_prob = self.vad.is_speech(arr)
                    else:
                        vad_prob = 0.0
                    is_voice = above_rms and (vad_prob >= self.vad_threshold)
                else:
                    is_voice = above_rms

                if is_voice:
                    if not self._speech_chunks:
                        self._onset_mono_s = end_mono_s - _CHUNK_DUR_S
                    self._speech_chunks.append(arr)
                    self._speech_dur += _CHUNK_DUR_S
                    self._silence_dur = 0.0
                elif self._speech_chunks:
                    self._speech_chunks.append(arr)
                    self._speech_dur += _CHUNK_DUR_S
                    self._silence_dur += _CHUNK_DUR_S

                if (
                    self.streaming_partial
                    and self._speech_chunks
                    and (self._silence_dur + 1e-9) < self.silence_gap_s
                    and (self._speech_dur + 1e-9) < self.max_utterance_s
                    and (self._speech_dur - self._last_partial_dur + 1e-9) >= self.partial_interval_s
                ):
                    self._last_partial_dur = self._speech_dur
                    self._enqueue(self._onset_mono_s, np.concatenate(self._speech_chunks), partial=True)

                if self._speech_chunks and (
                    (self._silence_dur + 1e-9) >= self.silence_gap_s
                    or (self._speech_dur + 1e-9) >= self.max_utterance_s
                ):
                    hit_max = (
                        (self._speech_dur + 1e-9) >= self.max_utterance_s
                        and (self._silence_dur + 1e-9) < self.silence_gap_s
                    )
                    audio = np.concatenate(self._speech_chunks)
                    self._enqueue(self._onset_mono_s, audio, partial=False)
                    # Preserve 250ms tail overlap when splitting continuous speech mid-sentence
                    tail = audio[-4000:].copy() if (hit_max and len(audio) > 4000) else None
                    self._speech_chunks.clear()
                    if tail is not None:
                        self._speech_chunks.append(tail)
                        self._speech_dur = len(tail) / float(_SAMPLE_RATE)
                        self._onset_mono_s = end_mono_s - self._speech_dur
                    else:
                        self._speech_dur = 0.0
                        if self.vad is not None and hasattr(self.vad, "reset"):
                            self.vad.reset()
                    self._silence_dur = 0.0
                    self._last_partial_dur = 0.0

        for chunk, end_mono_s in emitted:
            self._dispatch_pcm(chunk, end_mono_s)
        return len(emitted)

    def _capture_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        stdout = self._proc.stdout
        while not self._stop_ev.is_set():
            raw = stdout.read(_CHUNK_BYTES)
            if not raw:
                break
            self.ingest_pcm(raw, recv_mono_s=monotonic_s())

    def recent_transcript(self, *, max_chars: int = 1200, window_s: float = 90.0) -> str:
        """Return recent spoken transcript lines within `window_s` seconds, capped to `max_chars`."""
        now = monotonic_s()
        with self._buf_lock:
            rows = [
                f"[+{ts - self._t0:.1f}s] {txt}"
                for ts, txt in self._lines
                if (now - ts) <= window_s
            ]
            if self._partial_line is not None and (now - self._partial_line[0]) <= 6.0:
                pts, ptxt = self._partial_line
                rows.append(f"[+{pts - self._t0:.1f}s live] {ptxt}")
        if not rows:
            return ""
        joined = "\n".join(rows)
        if len(joined) > max_chars:
            joined = joined[-max_chars:]
        return joined

    def close(self) -> None:
        self._stop_ev.set()
        with self._ready:
            self._pending.clear()
            self._ready.notify_all()
        if self._proc is not None:
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                self._proc.terminate()
                self._proc.wait(timeout=1.5)
            with contextlib.suppress(OSError):
                if self._proc.poll() is None:
                    self._proc.kill()
            self._proc = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._decoder is not None:
            self._decoder.join(timeout=3.0)
            self._decoder = None
        if self._module_id and self.graph.env.get("PULSE_SERVER"):
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                subprocess.run(
                    ["pactl", "unload-module", self._module_id],
                    env={**os.environ, **self.graph.env},
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3.0,
                    check=False,
                )
        self._module_id = ""
        if self._owns_graph:
            self.graph.close()
        self._started = False
