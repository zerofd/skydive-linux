# Multi-Seat Wayland Isolation Benchmark

Reproducible, zero-account infrastructure benchmark measuring two concurrent isolated headless Sway seats via native `seatbox_wl` — zero host cursor hijacking, zero model calls, zero network access.

**Disclosure:** `kind: "infra_isolation_benchmark"`, `not_a_real_model_run: true`. This measures compositor boot, concurrent Wayland capture pacing, private clipboard isolation, secret env stripping, memory footprint, and teardown cleanliness — **not** LLM task accuracy.

## Reproduce

```bash
PYTHONPATH=. .venv/bin/python benchmarks/bench_multiseat.py \
  --seats 2 --frames 30 --json-out docs/benchmarks/multiseat_isolation.json
```

Raw output: [docs/benchmarks/multiseat_isolation.json](benchmarks/multiseat_isolation.json).

## Verified Run (2027-01-02, post-fix working tree, `pixman_headless`, `1920x1080` → `1280x720` q75 @ 60 Hz)

| Metric | `bench-0` | `bench-1` |
| --- | ---: | ---: |
| Boot time | **152.45 ms** | **76.59 ms** |
| Resident memory (`VmRSS`, incl. `seatbox_wl`) | **116.28 MiB** | **116.91 MiB** |
| Concurrent capture p50 (`n=30`) | **15.99 ms** | **16.04 ms** |
| Concurrent capture p95 (`n=30`) | **16.48 ms** | **16.48 ms** |
| Concurrent capture max (`n=30`) | 16.57 ms | 16.54 ms |
| Private clipboard canary | `match` | `match` |

- **Parallel wall time (`60` frames across `2` seats):** **528.27 ms** (full 60 Hz pacing with no cross-seat stall).
- **Capture parameters:** `capture_scale: 0.6667`, `capture_resolution: "1280x720"`, `jpeg_quality: 75`.
- **Host secret stripping (`SEATBOX_API_KEY` canary):** `true` (absent from both seat envs).
- **Clipboard isolation (`wl-copy` / `wl-paste`):** `true`.
- **Clean teardown:** `orphans_alive: false`, `runtime_dirs_left: false`.
- **Methodology note:** This run samples `VmRSS` *before* `NativeWaylandClient.close()`, so it includes the `seatbox_wl` daemon (~25 MiB above the earlier `91.39/91.97 MiB` compositor-only snapshot).
