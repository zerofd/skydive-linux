"""Voice Activity Detection (VAD) with optional Silero-VAD ONNX and deterministic spectral fallback."""
from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

_log = logging.getLogger(__name__)

DEFAULT_VAD_ONNX = str(
    Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    / "seatbox"
    / "models"
    / "silero_vad.onnx"
)


class VoiceActivityDetector:
    """Computes speech probability in ``[0.0, 1.0]`` for 16 kHz (or 8 kHz) mono float32 PCM.

    If a Silero-VAD ONNX model exists at ``model_path``, ``SEATBOX_VAD_ONNX``, or
    ``$XDG_DATA_HOME/seatbox/models/silero_vad.onnx`` and ``onnxruntime`` is installed, uses
    the ONNX model on CPU. Pass ``model_path=""`` to explicitly force the spectral
    fallback. Otherwise uses a deterministic zero-dependency spectral-flatness +
    speech-band energy detector so it works cleanly offline everywhere.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        model_path: str | None = None,
        energy_threshold: float = 0.008,
    ) -> None:
        sr = int(sample_rate)
        if sr <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        self.sample_rate = sr
        self.energy_threshold = max(1e-5, float(energy_threshold))
        if model_path is None:
            self.model_path = os.environ.get("SEATBOX_VAD_ONNX") or DEFAULT_VAD_ONNX
        else:
            self.model_path = str(model_path)
        self.backend: str = "spectral"
        self._session: Any = None
        self._onnx_version: int = 0
        self._onnx_window: int = 512 if self.sample_rate >= 16000 else 256
        self._onnx_context_size: int = 64 if self.sample_rate >= 16000 else 32
        self._use_v5_context: bool = False
        self._sr_1d: bool = False
        self._state: np.ndarray | None = None
        self._h: np.ndarray | None = None
        self._c: np.ndarray | None = None
        self._context: np.ndarray | None = None
        self._onnx_buf: np.ndarray = np.zeros(0, dtype=np.float32)
        self._onnx_has_prob: bool = False
        self._last_onnx_prob: float = 0.0
        self._try_load_onnx()

    def _try_load_onnx(self) -> None:
        if not self.model_path or not os.path.isfile(self.model_path):
            return
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            session = ort.InferenceSession(
                self.model_path,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            inputs = {inp.name: inp for inp in session.get_inputs()}
            input_names = set(inputs.keys())
            if {"input", "state", "sr"}.issubset(input_names):
                self._onnx_version = 5
                raw_in_shape = getattr(inputs["input"], "shape", None)
                in_shape: tuple[Any, ...] = tuple(raw_in_shape) if isinstance(raw_in_shape, (list, tuple)) else ()
                # Silero v5 expects a 64-sample (32 at 8 kHz) leading context unless fixed to exact window size
                fixed_win = len(in_shape) >= 2 and in_shape[1] == self._onnx_window
                self._use_v5_context = not fixed_win
            elif {"input", "h", "c", "sr"}.issubset(input_names):
                self._onnx_version = 4
                self._use_v5_context = False
            else:
                return
            sr_shape = getattr(inputs["sr"], "shape", None) or ()
            self._sr_1d = len(sr_shape) == 1
            self._session = session
            self.backend = "onnx"
            self.reset()
        except Exception as exc:
            _log.debug("ONNX VAD unavailable, using spectral fallback: %s", exc)
            self._disable_onnx()

    def _disable_onnx(self) -> None:
        self._session = None
        self._onnx_version = 0
        self._use_v5_context = False
        self._sr_1d = False
        self.backend = "spectral"
        self._onnx_buf = np.zeros(0, dtype=np.float32)
        self._onnx_has_prob = False
        self._last_onnx_prob = 0.0
        self._state = None
        self._h = None
        self._c = None
        self._context = None

    def reset(self) -> None:
        """Reset internal recurrent VAD state between utterances."""
        self._onnx_buf = np.zeros(0, dtype=np.float32)
        self._onnx_has_prob = False
        self._last_onnx_prob = 0.0
        if self._onnx_version == 5:
            self._state = np.zeros((2, 1, 128), dtype=np.float32)
            self._context = (
                np.zeros((1, self._onnx_context_size), dtype=np.float32)
                if self._use_v5_context
                else None
            )
        elif self._onnx_version == 4:
            self._h = np.zeros((2, 1, 64), dtype=np.float32)
            self._c = np.zeros((2, 1, 64), dtype=np.float32)
            self._context = None

    def _onnx_prob(self, x: np.ndarray) -> float:
        assert self._session is not None
        self._onnx_buf = np.concatenate((self._onnx_buf, x)) if self._onnx_buf.size else x.copy()
        win = self._onnx_window
        if self._onnx_buf.size < win:
            # Never mutate recurrent hidden state on partial zero-padded chunks or double-feed samples
            if self._onnx_has_prob:
                return self._last_onnx_prob
            return self._spectral_prob(x)
        sr_arr = (
            np.array([self.sample_rate], dtype=np.int64)
            if self._sr_1d
            else np.array(self.sample_rate, dtype=np.int64)
        )
        offset = 0
        prob = self._last_onnx_prob
        while offset + win <= self._onnx_buf.size:
            frame = self._onnx_buf[offset : offset + win].reshape(1, win)
            prob = self._run_onnx_frame(frame, sr_arr)
            self._onnx_has_prob = True
            offset += win
        self._onnx_buf = self._onnx_buf[offset:].copy()
        self._last_onnx_prob = prob
        return prob

    def _run_onnx_frame(self, frame: np.ndarray, sr_arr: np.ndarray) -> float:
        assert self._session is not None
        if self._onnx_version == 5:
            assert self._state is not None
            model_in = frame
            if self._use_v5_context and self._context is not None:
                model_in = np.concatenate((self._context, frame), axis=1)
            out, state_n = self._session.run(
                None,
                {"input": model_in, "state": self._state, "sr": sr_arr},
            )
            self._state = state_n
            if self._use_v5_context and self._context is not None:
                self._context = frame[:, -self._onnx_context_size :].copy()
            return float(np.clip(float(np.asarray(out).reshape(-1)[0]), 0.0, 1.0))
        assert self._h is not None and self._c is not None
        out, hn, cn = self._session.run(
            None,
            {"input": frame, "h": self._h, "c": self._c, "sr": sr_arr},
        )
        self._h = hn
        self._c = cn
        return float(np.clip(float(np.asarray(out).reshape(-1)[0]), 0.0, 1.0))

    def _spectral_prob(self, x: np.ndarray) -> float:
        x = x - float(np.mean(x))
        rms = float(np.sqrt(np.mean(x * x)))
        if rms < 1e-6:
            return 0.0

        db_above = 20.0 * math.log10(rms / self.energy_threshold)
        clamped_db = max(-60.0, min(60.0, db_above))
        energy_score = 1.0 / (1.0 + math.exp(-0.35 * clamped_db))

        # Compute averaged power spectrum on 512-pt (or next power-of-2 up to 2048) Hann FFT
        n = x.size
        if n <= 2048:
            n_fft = max(512, 1 << (n - 1).bit_length())
            window = np.hanning(n).astype(np.float32)
            spec = np.fft.rfft(x * window, n=n_fft)
            power = (spec.real * spec.real + spec.imag * spec.imag) + 1e-12
        else:
            n_fft = 512
            window = np.hanning(n_fft).astype(np.float32)
            n_frames = n // n_fft
            frames = x[: n_frames * n_fft].reshape(n_frames, n_fft) * window
            spec = np.fft.rfft(frames, n=n_fft, axis=1)
            power = np.mean(spec.real * spec.real + spec.imag * spec.imag, axis=0) + 1e-12

        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(self.sample_rate))
        non_dc = power[freqs >= 40.0]
        speech_band = power[(freqs >= 80.0) & (freqs <= 3800.0)]
        if non_dc.size == 0 or speech_band.size == 0:
            return 0.0

        total_power = float(np.sum(non_dc))
        speech_ratio = float(np.sum(speech_band)) / max(total_power, 1e-12)

        # Wiener entropy (spectral flatness) within the speech band: low for harmonic voice, high for noise
        geo_mean = float(np.exp(np.mean(np.log(speech_band))))
        arith_mean = float(np.mean(speech_band))
        flatness = min(1.0, max(0.0, geo_mean / max(arith_mean, 1e-12)))

        band_score = min(1.0, max(0.0, (speech_ratio - 0.25) / 0.50))
        tonality_score = min(1.0, max(0.0, (0.65 - flatness) / 0.45))
        spectral_score = band_score * (0.20 + 0.80 * tonality_score)

        prob = energy_score * spectral_score
        return float(min(1.0, max(0.0, prob)))

    def is_speech(self, pcm_f32: np.ndarray) -> float:
        """Return estimated speech probability in ``[0.0, 1.0]`` for a float32 PCM chunk."""
        arr = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
        if arr.size < 16 or not np.all(np.isfinite(arr)):
            return 0.0
        if self._session is not None:
            try:
                return self._onnx_prob(arr)
            except Exception as exc:
                _log.debug("ONNX VAD inference failed, disabling ONNX: %s", exc)
                self._disable_onnx()
        return self._spectral_prob(arr)
