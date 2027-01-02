#!/usr/bin/env python3
"""Compare two reports from the same benchmark and flag measured regressions."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

METRICS: tuple[tuple[str, str, str], ...] = (
    ("cap_p50_ms", "Capture p50 (ms)", "lower"),
    ("cap_p95_ms", "Capture p95 (ms)", "lower"),
    ("diff_p50_ms", "CAP_DIFF p50 (ms)", "lower"),
    ("diff_p95_ms", "CAP_DIFF p95 (ms)", "lower"),
    ("vlm_calls", "VLM Calls", "lower"),
    ("planner_calls", "Planner Calls", "lower"),
    ("image_bytes", "Avg Image Bytes", "lower"),
    ("verified_rate", "Verified Completion Rate", "higher"),
    ("verified_jobs_per_human_hour", "Verified Jobs per Human-Hour", "higher"),
    ("verified_jobs_per_wall_hour", "Verified Jobs per Wall-Hour", "higher"),
)


def _num(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _first_num(*vals: Any) -> float | None:
    for v in vals:
        n = _num(v)
        if n is not None:
            return n
    return None


def extract_metrics(data: dict[str, Any]) -> dict[str, float | None]:
    """Normalize heterogeneous Seatbox benchmark/gate JSON files into a common metric dict."""
    live = data.get("live_capture") if isinstance(data.get("live_capture"), dict) else {}
    suite = data.get("suite") if isinstance(data.get("suite"), dict) else {}
    s_metrics = suite.get("metrics") if isinstance(suite.get("metrics"), dict) else {}
    simulated = data.get("benchmark_valid") is False or data.get("simulated_only") is True
    if simulated:
        return {
            **dict.fromkeys(key for key, _, _ in METRICS),
            "cap_p50_ms": _num(live.get("p50_ms")) if live.get("available") else None,
            "cap_p95_ms": _num(live.get("p95_ms")) if live.get("available") else None,
            "image_bytes": _num(live.get("avg_image_bytes")) if live.get("available") else None,
            "false_verified": None,
        }
    cap_block = data.get("capture", data.get("cap_full"))
    cap_block = cap_block if isinstance(cap_block, dict) else {}
    diff_block = data.get("diff", data.get("cap_diff"))
    diff_block = diff_block if isinstance(diff_block, dict) else {}

    cap_p50 = _first_num(
        data.get("cap_p50_ms"),
        cap_block.get("p50_ms"),
        live.get("p50_ms"),
        data.get("p50_ms"),
    )
    cap_p95 = _first_num(
        data.get("cap_p95_ms"),
        cap_block.get("p95_ms"),
        live.get("p95_ms"),
        data.get("p95_ms"),
    )
    diff_p50 = _first_num(
        data.get("diff_p50_ms"),
        data.get("cap_diff_p50_ms"),
        diff_block.get("p50_ms"),
    )
    diff_p95 = _first_num(
        data.get("diff_p95_ms"),
        data.get("cap_diff_p95_ms"),
        diff_block.get("p95_ms"),
    )
    vlm_calls = _first_num(
        data.get("vlm_calls"),
        s_metrics.get("vlm_calls"),
    )
    planner_calls = _first_num(
        data.get("planner_calls"),
        s_metrics.get("planner_calls"),
    )
    image_bytes = _first_num(
        data.get("image_bytes"),
        data.get("avg_image_bytes"),
        live.get("avg_image_bytes"),
    )
    verified_rate = _first_num(
        data.get("verified_rate"),
        s_metrics.get("verified_completion_rate"),
    )
    if verified_rate is None:
        v_jobs = _num(data.get("verified_jobs"))
        t_jobs = _num(data.get("total_jobs"))
        if v_jobs is not None and t_jobs and t_jobs > 0:
            verified_rate = v_jobs / t_jobs

    human_throughput = _first_num(
        data.get("verified_jobs_per_human_hour"),
        s_metrics.get("verified_jobs_per_human_hour"),
    )
    wall_throughput = _first_num(
        data.get("verified_jobs_per_wall_hour"), s_metrics.get("verified_jobs_per_wall_hour"),
    )
    if wall_throughput is None:
        v_jobs = _num(data.get("verified_jobs"))
        wall_s = _num(data.get("wall_seconds"))
        if v_jobs is not None and wall_s and wall_s > 0:
            wall_throughput = round(v_jobs / (wall_s / 3600.0), 1)

    false_verified = _first_num(
        data.get("false_verified"),
        data.get("false_verified_rate"),
        s_metrics.get("false_completions_per_claimed_success"),
    )

    return {
        "cap_p50_ms": cap_p50,
        "cap_p95_ms": cap_p95,
        "diff_p50_ms": diff_p50,
        "diff_p95_ms": diff_p95,
        "vlm_calls": vlm_calls,
        "planner_calls": planner_calls,
        "image_bytes": image_bytes,
        "verified_rate": verified_rate,
        "verified_jobs_per_human_hour": human_throughput,
        "verified_jobs_per_wall_hour": wall_throughput,
        "false_verified": false_verified,
    }


def _validate_verification_metrics(
    data: dict[str, Any],
    metrics: dict[str, float | None],
    *,
    label: str,
) -> list[str]:
    """Return error strings for malformed, non-finite, or out-of-range verification metrics."""
    errors: list[str] = []
    suite = data.get("suite") if isinstance(data.get("suite"), dict) else {}
    s_metrics = suite.get("metrics") if isinstance(suite.get("metrics"), dict) else {}

    def _check_raw(raw: Any, field: str, *, min_val: float, max_val: float | None = None) -> None:
        if raw is None:
            return
        if isinstance(raw, bool):
            errors.append(f"Invalid {label} {field}={raw!r} (must be a finite number).")
            return
        try:
            f = float(raw)
        except (TypeError, ValueError, OverflowError):
            errors.append(f"Invalid {label} {field}={raw!r} (must be a finite number).")
            return
        if not math.isfinite(f):
            errors.append(f"Invalid {label} {field}={raw!r} (must be finite).")
            return
        if f < min_val or (max_val is not None and f > max_val):
            if max_val is not None:
                errors.append(f"Invalid {label} {field}={f} (must be within [{min_val}, {max_val}]).")
            else:
                errors.append(f"Invalid {label} {field}={f} (must be >= {min_val}).")

    for container, key, field in (
        (data, "false_verified", "false_verified"),
        (data, "false_verified_rate", "false_verified_rate"),
        (s_metrics, "false_completions_per_claimed_success", "suite.metrics.false_completions_per_claimed_success"),
    ):
        if key in container:
            _check_raw(container[key], field, min_val=0.0)

    for container, key, field in (
        (data, "verified_rate", "verified_rate"),
        (s_metrics, "verified_completion_rate", "suite.metrics.verified_completion_rate"),
    ):
        if key in container:
            _check_raw(container[key], field, min_val=0.0, max_val=1.0)

    vr = metrics.get("verified_rate")
    if vr is not None and (not math.isfinite(vr) or vr < 0.0 or vr > 1.0):
        if not any(f"Invalid {label} verified_rate=" in e for e in errors):
            errors.append(f"Invalid {label} verified_rate={vr} (must be within [0.0, 1.0]).")

    fv = metrics.get("false_verified")
    if fv is not None and (not math.isfinite(fv) or fv < 0.0):
        if not any(f"Invalid {label} false_verified=" in e for e in errors):
            errors.append(f"Invalid {label} false_verified={fv} (must be >= 0.0).")

    return errors


def compare_reports(
    baseline_data: dict[str, Any],
    current_data: dict[str, Any],
    *,
    max_p95_regression: float = 0.20,
    min_verified_rate: float = 0.95,
) -> dict[str, Any]:
    """Compare normalized current metrics against baseline and evaluate CI gate rules."""
    base = extract_metrics(baseline_data)
    cur = extract_metrics(current_data)
    rows: list[dict[str, Any]] = []
    regressions: list[str] = [
        *_validate_verification_metrics(baseline_data, base, label="baseline"),
        *_validate_verification_metrics(current_data, cur, label="current"),
    ]

    for key, label, direction in METRICS:
        b = base.get(key)
        c = cur.get(key)
        delta: float | None = None
        pct_change: float | None = None
        status = "N/A"

        if b is not None and c is not None:
            delta = round(c - b, 4)
            pct_change = round(((c - b) / b) * 100.0, 2) if b != 0 else (0.0 if c == 0 else None)
            if direction == "lower":
                status = "IMPROVED" if c < b else ("UNCHANGED" if c == b else "SLOWER/HIGHER")
            else:
                status = "IMPROVED" if c > b else ("UNCHANGED" if c == b else "LOWER")
        elif c is not None:
            status = "CURRENT_ONLY"
        elif b is not None:
            status = "BASELINE_ONLY"

        if key in ("cap_p95_ms", "diff_p95_ms") and b is not None and b > 0:
            if c is None or c <= 0:
                status = "MISSING_CURRENT"
                regressions.append(f"Missing current measurement for {key}.")
            elif (c - b) / b > max_p95_regression:
                status = "REGRESSION"
                regressions.append(
                    f"REGRESSION: {key} rose from {b:.3f} ms to {c:.3f} ms "
                    f"(maximum increase {max_p95_regression:.0%})."
                )

        # Verified rate gate
        if key == "verified_rate" and c is not None:
            if not math.isfinite(c) or c < 0.0 or c > 1.0:
                status = "INVALID"
            elif c < min_verified_rate:
                status = "REGRESSION"
                regressions.append(
                    f"REGRESSION: verified_rate {c:.4f} dropped below minimum threshold {min_verified_rate:.4f}"
                )

        rows.append({
            "key": key,
            "label": label,
            "direction": direction,
            "baseline": b,
            "current": c,
            "delta": delta,
            "pct_change": pct_change,
            "status": status,
        })

    comparable_p95 = any(
        base[key] is not None and base[key] > 0 and cur[key] is not None and cur[key] > 0
        for key in ("cap_p95_ms", "diff_p95_ms")
    )
    if not regressions and not comparable_p95 and cur["verified_rate"] is None and cur["false_verified"] is None:
        regressions.append("No comparable p95 latency or current verification metric was supplied.")

    fv = cur.get("false_verified")
    if fv is not None and fv > 0:
        regressions.append(f"REGRESSION: false_verified={fv} (must be 0)")

    return {
        "ok": len(regressions) == 0,
        "verdict": "PASS" if not regressions else "REGRESSION",
        "max_p95_regression": max_p95_regression,
        "min_verified_rate": min_verified_rate,
        "baseline_metrics": base,
        "current_metrics": cur,
        "rows": rows,
        "regressions": regressions,
    }


def _fmt_val(key: str, val: float | None) -> str:
    if val is None:
        return "—"
    if key == "verified_rate":
        return f"{val * 100.0:.2f}%"
    if key in ("vlm_calls", "planner_calls", "image_bytes"):
        return f"{int(round(val)):,}"
    return f"{val:.2f}"


def _fmt_delta(row: dict[str, Any]) -> str:
    d = row["delta"]
    pct = row["pct_change"]
    if d is None:
        return "—"
    sign = "+" if d > 0 else ""
    if pct is not None:
        return f"{sign}{d:.2f} ({sign}{pct:.1f}%)"
    return f"{sign}{d:.2f}"


def render_markdown(
    report: dict[str, Any],
    *,
    baseline_path: str = "",
    current_path: str = "",
) -> str:
    lines = [
        "# Seatbox benchmark comparison",
        "",
        f"- **Verdict:** **`{report['verdict']}`**",
        f"- **Baseline:** `{baseline_path}`",
        f"- **Current:** `{current_path}`",
        f"- **Max Allowed p95 Regression:** `+{report['max_p95_regression'] * 100.0:.0f}%`",
        f"- **Min Verified Rate:** `{report['min_verified_rate'] * 100.0:.1f}%`",
        "",
        "| Metric | Baseline | Current | Delta | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for row in report["rows"]:
        lines.append(
            f"| {row['label']} (`{row['key']}`) | "
            f"{_fmt_val(row['key'], row['baseline'])} | "
            f"{_fmt_val(row['key'], row['current'])} | "
            f"{_fmt_delta(row)} | **{row['status']}** |"
        )
    if report["regressions"]:
        lines.extend(["", "## Regressions Detected", ""])
        for msg in report["regressions"]:
            lines.append(f"- {msg}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare JSON reports from the same Seatbox benchmark.")
    ap.add_argument("--baseline", required=True, help="Path to the baseline report JSON")
    ap.add_argument("--current", required=True, help="Path to current benchmark/stress JSON")
    ap.add_argument("--out", default="", help="Optional Markdown report output path")
    ap.add_argument("--json-out", default="", help="Optional JSON diff output path")
    ap.add_argument("--max-p95-regression", type=float, default=0.20, help="Max allowed p95 latency regression fraction (default 0.20)")
    ap.add_argument("--min-verified-rate", type=float, default=0.95, help="Min allowed verified completion rate (default 0.95)")
    args = ap.parse_args(argv)

    base_path = Path(args.baseline)
    cur_path = Path(args.current)
    base_data = json.loads(base_path.read_text(encoding="utf-8"))
    cur_data = json.loads(cur_path.read_text(encoding="utf-8"))

    report = compare_reports(
        base_data,
        cur_data,
        max_p95_regression=args.max_p95_regression,
        min_verified_rate=args.min_verified_rate,
    )
    md = render_markdown(report, baseline_path=str(base_path), current_path=str(cur_path))

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(md, encoding="utf-8")
    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(md)
    if not report["ok"]:
        for msg in report["regressions"]:
            print(msg, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
