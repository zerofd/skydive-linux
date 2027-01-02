"""Deterministic, zero-spend local real-time DSP, motion classifier, and tool-schema benchmark.

Measures ONLY local CPU code paths with synthetic inputs (no live model calls,
no network requests, no API spend). Output explicitly flags
``synthetic_local_not_blind_arena: true`` and ``not_a_real_model_run: true`` so
it can never be confused with a live blind Arena evaluation.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from seatbox.audio_dsp import (
    AudioDSP,
    AudioEvent,
    detect_reference_change,
    estimate_bpm,
    matches_phrase,
)
from seatbox.live_classifiers import _compute_motion_delta, _downsample_for_motion
from seatbox.live_protocols import (
    _GENERAL_REALTIME_TOOL_NAMES,
    _translate_realtime_tool_call,
    _validated_live_steps,
)


def _latency_stats(samples_ms: list[float]) -> dict[str, Any]:
    s = sorted(samples_ms)
    n = len(s)
    if n == 0:
        return {"n": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}

    def _pct(p: float) -> float:
        idx = max(0, min(n - 1, math.ceil((p / 100.0) * n) - 1))
        return round(s[idx], 4)

    return {
        "n": n,
        "mean_ms": round(statistics.fmean(s), 4),
        "p50_ms": round(statistics.median(s), 4),
        "p95_ms": _pct(95.0),
        "p99_ms": _pct(99.0),
        "max_ms": round(s[-1], 4),
    }


def _midi_to_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _synth_melody(
    notes: list[int],
    *,
    rate: int = 16000,
    note_step_s: float = 0.45,
    note_dur_s: float = 0.30,
    start_s: float = 0.25,
    amp: float = 0.55,
) -> np.ndarray:
    total_s = start_s + len(notes) * note_step_s + 0.25
    n = int(round(total_s * rate))
    sig = np.zeros(n, dtype=np.float64)
    for idx, midi in enumerate(notes):
        t0 = start_s + idx * note_step_s
        i0 = int(round(t0 * rate))
        i1 = min(n, int(round((t0 + note_dur_s) * rate)))
        local_t = np.arange(i1 - i0, dtype=np.float64) / rate
        env = np.ones_like(local_t)
        atk = max(1, int(0.008 * rate))
        rel = max(1, int(0.015 * rate))
        env[:atk] = np.linspace(0.0, 1.0, atk)
        env[-rel:] = np.linspace(1.0, 0.0, rel)
        f0 = _midi_to_hz(midi)
        sig[i0:i1] += amp * env * np.sin(2.0 * np.pi * f0 * local_t)
    return sig.astype(np.float32)


def _synth_pulse_train(
    beat_times: list[float],
    *,
    total_s: float,
    rate: int = 16000,
    pulse_dur_s: float = 0.055,
    freq_hz: float = 440.0,
) -> np.ndarray:
    n = int(round(total_s * rate))
    sig = np.zeros(n, dtype=np.float64)
    plen = int(round(pulse_dur_s * rate))
    local_t = np.arange(plen, dtype=np.float64) / rate
    env = np.exp(-local_t / 0.018)
    atk = max(1, int(0.003 * rate))
    env[:atk] *= np.linspace(0.0, 1.0, atk)
    pulse = 0.65 * env * np.sin(2.0 * np.pi * freq_hz * local_t)
    for bt in beat_times:
        i0 = int(round(bt * rate))
        i1 = min(n, i0 + plen)
        if 0 <= i0 < i1:
            sig[i0:i1] += pulse[: i1 - i0]
    return sig.astype(np.float32)


def _feed_in_chunks(
    dsp: AudioDSP,
    signal: np.ndarray,
    *,
    rate: int = 16000,
    chunk_samples: int = 320,
    t_offset_s: float = 0.0,
) -> tuple[list[AudioEvent], list[float]]:
    events: list[AudioEvent] = []
    chunk_ms: list[float] = []
    for pos in range(0, len(signal), chunk_samples):
        chunk = signal[pos : pos + chunk_samples]
        end_t = t_offset_s + (pos + len(chunk)) / rate
        t0 = time.perf_counter_ns()
        ev = dsp.feed(chunk, end_time=end_t)
        chunk_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
        events.extend(ev)
    return events, chunk_ms


def _eval_pitch_motif(notes: list[int], rate: int = 16000) -> tuple[dict[str, Any], list[float]]:
    dsp = AudioDSP(sample_rate=rate)
    sig = _synth_melody(notes, rate=rate)
    events, chunk_ms = _feed_in_chunks(dsp, sig, rate=rate)
    tonal = [e for e in events if e.tonal and e.midi is not None]
    detected_midis = [int(e.midi) for e in tonal if e.midi is not None]

    cents_errors: list[float] = []
    exact_hits = 0
    for expected_midi, ev in zip(notes, tonal, strict=False):
        expected_hz = _midi_to_hz(expected_midi)
        cents_err = abs(1200.0 * math.log2(ev.hz / expected_hz)) if ev.hz > 0 else float("inf")
        cents_errors.append(cents_err)
        if ev.midi == expected_midi:
            exact_hits += 1

    count_match = len(tonal) == len(notes)
    phrase_exact = matches_phrase(detected_midis, notes, transpose=False)
    sorted_cents = sorted(cents_errors)
    summary: dict[str, Any] = {
        "expected_notes": notes,
        "detected_midis": detected_midis,
        "expected_count": len(notes),
        "detected_count": len(tonal),
        "count_match": count_match,
        "exact_midi_hits": exact_hits,
        "exact_midi_accuracy": round(exact_hits / len(notes), 4) if notes else 0.0,
        "median_abs_cents_err": round(statistics.median(sorted_cents), 3) if sorted_cents else None,
        "max_abs_cents_err": round(sorted_cents[-1], 3) if sorted_cents else None,
        "phrase_exact_match": phrase_exact,
    }
    return summary, chunk_ms


def bench_audio_dsp() -> dict[str, Any]:
    rate = 16000
    all_chunk_ms: list[float] = []

    # 1. Onset detection on a regular 120 BPM pulse train
    bpm_target = 120.0
    period_s = 60.0 / bpm_target
    expected_onsets = [0.25 + i * period_s for i in range(12)]
    pulse_sig = _synth_pulse_train(expected_onsets, total_s=expected_onsets[-1] + 0.5, rate=rate)
    onset_dsp = AudioDSP(sample_rate=rate)
    onset_events, c_ms = _feed_in_chunks(onset_dsp, pulse_sig, rate=rate)
    all_chunk_ms.extend(c_ms)
    detected_times = [e.timestamp for e in onset_events]
    matched_errors_ms: list[float] = []
    used: set[int] = set()
    for exp_t in expected_onsets:
        best_idx = -1
        best_err = float("inf")
        for j, det_t in enumerate(detected_times):
            if j in used:
                continue
            err = abs(det_t - exp_t)
            if err < best_err:
                best_err = err
                best_idx = j
        if best_idx >= 0 and best_err <= 0.05:
            used.add(best_idx)
            matched_errors_ms.append(best_err * 1000.0)
    tp = len(matched_errors_ms)
    precision = tp / len(detected_times) if detected_times else 0.0
    recall = tp / len(expected_onsets) if expected_onsets else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    beat_est = onset_dsp.beat_phase()
    onset_report: dict[str, Any] = {
        "target_bpm": bpm_target,
        "expected_onsets": len(expected_onsets),
        "detected_onsets": len(detected_times),
        "matched_within_50ms": tp,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "timing_error_ms": _latency_stats(matched_errors_ms),
        "beat_phase_bpm": beat_est.bpm,
        "beat_phase_confidence": beat_est.confidence,
        "beat_phase_err_bpm": round(abs(beat_est.bpm - bpm_target), 3),
    }

    # 2. YIN pitch accuracy on pure & transposed sine motifs
    base_motif = [60, 62, 64, 65, 67, 69, 71, 72]  # C4 major scale
    trans_up = [m + 5 for m in base_motif]
    trans_dn = [m - 3 for m in base_motif]
    pure_report, c_pure = _eval_pitch_motif(base_motif, rate=rate)
    up_report, c_up = _eval_pitch_motif(trans_up, rate=rate)
    dn_report, c_dn = _eval_pitch_motif(trans_dn, rate=rate)
    all_chunk_ms.extend(c_pure)
    all_chunk_ms.extend(c_up)
    all_chunk_ms.extend(c_dn)

    # 3. matches_phrase (exact, transposed, non-match, mid-reset)
    up_midis = up_report["detected_midis"]
    dn_midis = dn_report["detected_midis"]
    base_midis = pure_report["detected_midis"]
    phrase_checks = {
        "exact_match": matches_phrase(base_midis, base_motif, transpose=False),
        "transposed_up5_match": matches_phrase(up_midis, base_motif, transpose=True),
        "transposed_dn3_match": matches_phrase(dn_midis, base_motif, transpose=True),
        "transposed_rejected_when_false": not matches_phrase(up_midis, base_motif, transpose=False),
        "wrong_interval_rejected": not matches_phrase([60, 62, 64, 66], [60, 62, 64, 65], transpose=True),
        "mid_reset_allowed": matches_phrase([55, *up_midis], base_motif, transpose=True, allow_mid_reset=True),
        "mid_reset_disallowed": not matches_phrase([55, *up_midis], base_motif, transpose=True, allow_mid_reset=False),
    }

    # 4. detect_reference_change after silence gap (real AudioDSP stream)
    ref_a = [60, 64, 67]
    ref_b = [62, 65, 69, 74]
    gap_s = 1.3
    sig_a = _synth_melody(ref_a, rate=rate, start_s=0.15)
    sig_gap = np.zeros(int(round(gap_s * rate)), dtype=np.float32)
    sig_b = _synth_melody(ref_b, rate=rate, start_s=0.15)
    combined = np.concatenate([sig_a, sig_gap, sig_b])
    ref_dsp = AudioDSP(sample_rate=rate)
    ref_events, c_ref = _feed_in_chunks(ref_dsp, combined, rate=rate)
    all_chunk_ms.extend(c_ref)
    detected_new_ref = detect_reference_change(ref_events, silence_gap_s=1.0, min_notes=3)
    short_gap_events = [
        AudioEvent(seq=i + 1, timestamp=i * 0.4, hz=_midi_to_hz(60 + i), level=0.5, flux=0.5, tonal=True)
        for i in range(6)
    ]
    ref_change_report = {
        "expected_new_ref": ref_b,
        "detected_new_ref": detected_new_ref,
        "matched": detected_new_ref == ref_b,
        "no_false_positive_without_gap": detect_reference_change(short_gap_events, silence_gap_s=1.0, min_notes=3) is None,
    }

    # 5. estimate_bpm across multiple tempos + missed-onset resilience + irregular rejection
    bpm_cases: dict[str, Any] = {}
    for target in (90.0, 120.0, 140.0):
        step = 60.0 / target
        times = [0.2 + i * step for i in range(10)]
        est = estimate_bpm(times)
        bpm_cases[f"{int(target)}_bpm"] = {
            "expected": target,
            "estimated": est,
            "abs_err": round(abs((est or 0.0) - target), 3) if est is not None else None,
            "within_1_bpm": est is not None and abs(est - target) <= 1.0,
        }
    missed_times = [0.2 + i * 0.5 for i in range(10) if i != 4]
    est_missed = estimate_bpm(missed_times)
    irregular_times = [0.0, 0.21, 0.79, 1.02, 1.88, 2.13, 2.95]
    bpm_cases["missed_onset_120_bpm"] = {
        "expected": 120.0,
        "estimated": est_missed,
        "within_1_bpm": est_missed is not None and abs(est_missed - 120.0) <= 1.0,
    }
    bpm_cases["irregular_rejected"] = {
        "estimated": estimate_bpm(irregular_times),
        "returned_none": estimate_bpm(irregular_times) is None,
    }

    return {
        "sample_rate_hz": rate,
        "chunk_samples": 320,
        "chunk_duration_ms": 20.0,
        "feed_chunk_latency_ms": _latency_stats(all_chunk_ms),
        "onset_detection": onset_report,
        "yin_pitch_pure_sine": pure_report,
        "yin_pitch_transposed_up5": up_report,
        "yin_pitch_transposed_dn3": dn_report,
        "matches_phrase": phrase_checks,
        "detect_reference_change": ref_change_report,
        "estimate_bpm": bpm_cases,
    }


def bench_motion_classifiers(frames: int = 200) -> dict[str, Any]:
    height, width = 360, 640
    # Warmup once
    warm = np.zeros((height, width, 3), dtype=np.uint8)
    warm_small = _downsample_for_motion(warm, b"")
    _ = _compute_motion_delta(warm_small, warm_small)

    downsample_ms: list[float] = []
    delta_ms: list[float] = []
    prev_small: Any = None
    moving_deltas: list[float] = []
    shape_ok = True

    base = np.full((height, width, 3), (18, 24, 36), dtype=np.uint8)
    for i in range(frames):
        rgb = base.copy()
        x = (i * 7) % (width - 64)
        y = (i * 5) % (height - 64)
        rgb[y : y + 64, x : x + 64] = (235, 92, 42)

        t0 = time.perf_counter_ns()
        cur_small = _downsample_for_motion(rgb, b"")
        downsample_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)

        if cur_small is None or tuple(cur_small.shape) != (48, 64, 3):
            shape_ok = False

        if prev_small is not None:
            t1 = time.perf_counter_ns()
            d = _compute_motion_delta(prev_small, cur_small)
            delta_ms.append((time.perf_counter_ns() - t1) / 1_000_000.0)
            moving_deltas.append(d)
        prev_small = cur_small

    static_delta = _compute_motion_delta(prev_small, prev_small)
    return {
        "frame_size": [width, height],
        "frames_tested": frames,
        "output_shape": [48, 64, 3],
        "output_shape_ok": shape_ok,
        "downsample_for_motion_ms": _latency_stats(downsample_ms),
        "compute_motion_delta_ms": _latency_stats(delta_ms),
        "static_delta_zero": static_delta == 0.0,
        "static_delta": round(static_delta, 6),
        "moving_delta_min": round(min(moving_deltas), 6) if moving_deltas else 0.0,
        "moving_delta_mean": round(statistics.fmean(moving_deltas), 6) if moving_deltas else 0.0,
        "moving_delta_positive": bool(moving_deltas) and min(moving_deltas) > 0.0,
    }


def bench_tool_translation() -> dict[str, Any]:
    sample_args: dict[str, dict[str, Any]] = {
        "track_object": {"start_target": "Start", "timeout_ms": 45000, "click_after": True},
        "hold_and_track": {"target": "@xy:500,500", "release_on": "let go"},
        "servo_target": {"target": "@xy:300,400", "color": [255, 0, 0], "tolerance": 25},
        "watch_trigger": {"watch_box": [0.1, 0.2, 0.4, 0.5], "keys": "space", "replace": False},
        "audio_trigger": {"keys": "space"},
        "rhythm_lanes": {"keys": "a,s,d,f"},
        "speech_loop": {"keys": "enter", "addressee": "agent", "stop_keys": "space"},
        "select_by_speech": {"start_target": "Play"},
    }

    expected_defaults: dict[str, dict[str, Any]] = {
        "track_object": {"target": "auto", "track_timeout_ms": 45000},
        "hold_and_track": {"target": "@xy:500,500", "track_timeout_ms": 300000},
        "servo_target": {"target": "@xy:300,400", "track_timeout_ms": 300000},
        "watch_trigger": {"watch_box": [0.1, 0.2, 0.4, 0.5], "keys": "space", "track_timeout_ms": 300000},
        "audio_trigger": {
            "keys": "space",
            "repeat": 60,
            "sample_notes": -1,
            "transpose": True,
            "reset_on_pause_ms": 1000,
            "track_timeout_ms": 300000,
        },
        "rhythm_lanes": {"keys": "a,s,d,f", "repeat": 500, "track_timeout_ms": 300000},
        "speech_loop": {"keys": "enter", "repeat": 10, "track_timeout_ms": 300000},
        "select_by_speech": {"repeat": 30, "track_timeout_ms": 300000},
    }

    tool_names = sorted(_GENERAL_REALTIME_TOOL_NAMES)
    per_tool: dict[str, Any] = {}
    all_valid = True
    for name in tool_names:
        raw_args = sample_args[name]
        t_name, t_args = _translate_realtime_tool_call(name, raw_args)
        steps = t_args.get("steps")
        ok_envelope = t_name == "act" and isinstance(steps, list) and len(steps) >= 1
        expected_replace = bool(raw_args.get("replace", True))
        ok_replace = t_args.get("replace") is expected_replace
        has_start = bool(raw_args.get("start_target"))
        ok_start = (
            isinstance(steps, list)
            and len(steps) == 2
            and steps[0] == {"kind": "click", "target": raw_args["start_target"]}
        ) if has_start else (isinstance(steps, list) and len(steps) == 1)
        main_step = steps[-1] if isinstance(steps, list) and steps else {}
        defaults_ok = all(main_step.get(k) == v for k, v in expected_defaults[name].items())
        validated_kinds: list[str] = []
        schema_ok = False
        if isinstance(steps, list):
            parsed = _validated_live_steps(steps, None)
            validated_kinds = [s.kind for s in parsed]
            schema_ok = bool(parsed) and parsed[-1].kind == name
        passed = ok_envelope and ok_replace and ok_start and defaults_ok and schema_ok
        if not passed:
            all_valid = False
        per_tool[name] = {
            "passed": passed,
            "translated_name": t_name,
            "replace": t_args.get("replace"),
            "has_start_click": has_start and ok_start,
            "defaults_ok": defaults_ok,
            "validated_kinds": validated_kinds,
        }

    # Non-realtime passthrough check
    pass_name, pass_args = _translate_realtime_tool_call("memory_set", {"key": "k", "value": "v"})
    passthrough_ok = pass_name == "memory_set" and pass_args == {"key": "k", "value": "v"}

    # Translation latency over 200 calls
    lat_ms: list[float] = []
    for i in range(200):
        name = tool_names[i % len(tool_names)]
        args = sample_args[name]
        t0 = time.perf_counter_ns()
        _translate_realtime_tool_call(name, args)
        lat_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)

    return {
        "tools_tested": len(tool_names),
        "all_tools_valid": all_valid,
        "passthrough_ok": passthrough_ok,
        "translate_latency_ms": _latency_stats(lat_ms),
        "per_tool": per_tool,
    }


def run_benchmark(*, frames: int = 200) -> dict[str, Any]:
    return {
        "benchmark": "seatbox_realtime_local_dsp",
        "synthetic_local_not_blind_arena": True,
        "not_a_real_model_run": True,
        "disclaimer": (
            "Synthetic deterministic local CPU benchmark covering audio_dsp, "
            "live_classifiers motion delta, and live_protocols tool translation. "
            "NOT a live model run and NOT a blind Arena score."
        ),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "audio_dsp": bench_audio_dsp(),
        "live_classifiers": bench_motion_classifiers(frames=frames),
        "live_protocols": bench_tool_translation(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run local synthetic real-time DSP/timing/schema benchmark.")
    parser.add_argument("--out", type=Path, default=None, help="Write JSON report to this path.")
    parser.add_argument("--frames", type=int, default=200, help="Number of synthetic frames for motion benchmarks.")
    args = parser.parse_args(argv)

    if args.frames < 2:
        raise SystemExit("--frames must be >= 2")

    report = run_benchmark(frames=args.frames)
    payload = json.dumps(report, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    else:
        sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
