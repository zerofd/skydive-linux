# seatbox

[![CI](https://github.com/zerofd/seatbox/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/zerofd/seatbox/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Give your AI agent its own isolated Linux desktop — without hijacking your mouse or focus.**

Low-latency Wayland/wlroots computer-use engine, isolated headless Sway seats, and stdio MCP server (22 tools) built on a persistent C99 capture and input daemon (`seatbox_wl`, `6.01 ms` p50 vs `18.62 ms` `grim`).

> **On GNOME, KDE, or X11?** You don't have to switch compositors. Install `sway` + `dbus` and `seatbox` runs its agent desktops inside isolated headless Sway seats alongside your normal desktop.

![seatbox live split-screen demo: two isolated headless Sway seats with zero cursor hijack](docs/media/seatbox-split-demo.gif)

### Try in 30 seconds (Docker or MCP)

```bash
# Instant smoke test on macOS, GNOME, KDE, or any Linux server (no Wayland required)
docker run --rm --platform linux/amd64 ghcr.io/zerofd/seatbox

# Or install locally (choose one)
./scripts/install-linux.sh                        # from source (Debian/Ubuntu/Arch)
# nix run github:zerofd/seatbox -- doctor --json  # Nix flake (zero manual deps)
# cd packaging/aur && makepkg -si                 # Arch / Hyprland (AUR template)

# Register with Claude Code (or Codex / Cursor)
seatbox connect claude-code
# or manually: claude mcp add seatbox -- seatbox mcp
```

![seatbox architecture, measured latencies, and live capture proof](docs/media/seatbox-architecture-benchmarks.png)

## What It Does

- Captures frames and injects pointer/keyboard input through one persistent C99 daemon (`native/seatbox_wl.c`) over `zwlr_screencopy_v1`, `zwlr_virtual_pointer_v1`, and `zwp_virtual_keyboard_v1`.
- Routes desktop actions down a semantic-first ladder: IPC / terminal, Chromium CDP DOM, AT-SPI2 accessibility, template tracking / local OCR / local VLM pointing, and parameterized zero-VLM procedures.
- Spawns isolated headless Sway seats (`seatbox_seat_create`) with private D-Bus/AT-SPI2 registries and clipboards so agents don't hijack your mouse or focus.
- Runs full-duplex live audio/video sessions (`live-gemini`, `live-openai`) and local 60-FPS controllers for timed or moving interfaces.
- Supports warm CLI providers (`codex`, `claude`, `agy`, `opencode`, plus CLI/API presets for `cursor`, `grok`, `kiro`, `pi`, Ollama, LM Studio, Groq, OpenRouter, OpenAI, Anthropic, Gemini), OS keyring storage via `secret-tool`, persistent SQLite sessions, FTS5/BM25 app UI memory, and optional built-in `faster-whisper` voice (`seatbox[voice]`).

## Quick Start

Requires Linux, Python 3.11+, and a wlroots compositor (Hyprland, Sway, or private headless Sway).

### One-command install

```bash
./scripts/install-linux.sh           # add --voice for local faster-whisper, --hyprland-bind for hotkeys
seatbox doctor --json
```

### Manual install

```bash
# Debian / Ubuntu build deps
sudo apt-get install gcc make pkg-config libwayland-dev wayland-protocols \
  libwayland-bin libxkbcommon-dev libturbojpeg0-dev libcairo2-dev python3-venv

make -C native -j4 all
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
python -m pip install -e '.[all]'   # or '.[all,voice]' for local faster-whisper
seatbox doctor --json
```

If running a wheel outside the checkout, put `native/seatbox_wl` on `PATH` or set `SEATBOX_WL_BIN=/path/to/seatbox_wl`.

### Packaging & Releases

- **Docker / GHCR (macOS, GNOME, KDE, servers):** `docker run --rm --platform linux/amd64 ghcr.io/zerofd/seatbox` ([Dockerfile](Dockerfile)).
- **Prebuilt binaries (tagged `v*` releases):** [.github/workflows/release.yml](.github/workflows/release.yml) builds `seatbox_wl-linux-x86_64`, `seatbox-native-linux-x86_64.tar.gz`, `seatbox_wl-linux-aarch64`, `seatbox-native-linux-aarch64.tar.gz` (`seatbox_wl` + `seatbox_overlay`), Python wheel/sdist, `SHA256SUMS.txt`, `SHA256SUMS-linux-aarch64.txt`, and publishes GHCR images.
- **Nix flake:** `nix run github:zerofd/seatbox` or `nix develop` ([flake.nix](flake.nix)).
- **Arch Linux / Hyprland (AUR template):** `cd packaging/aur && makepkg -si` ([packaging/aur/PKGBUILD](packaging/aur/PKGBUILD)).

### Common commands

```bash
seatbox cap capture.jpg              # single frame
seatbox mcp                          # stdio MCP server (22 tools)
seatbox serve --port 8799            # local HTTP + WebSocket daemon
seatbox do "open calculator"         # local grammar or split-brain planner
seatbox bar                          # floating Wayland command + steering bar
seatbox pip wayland-2                # PiP viewer for an isolated Sway seat
seatbox desktop --offline-demo       # zero-account offline draft exercise
seatbox providers list               # detected CLIs, API presets, saved profiles
seatbox voice status                 # local STT / capture / TTS status
seatbox sessions list                # saved persistent sessions
seatbox connect claude-code          # register MCP server in host config
```

## Architecture

1. **Control plane (`seatbox/mcp_server.py`, `seatbox/server.py`, `seatbox/cli.py`)** - 22 stdio MCP tools, HTTP/WS server, monotonic `observation_id` fences, `InputGuard` takeover detection, and baton pauses for `login`, `2fa`, `captcha`, `kyc`, and `approval`.
2. **Semantic router (`seatbox/router.py`, `seatbox/adapters/`)** - IPC/terminal, Chromium CDP, AT-SPI2, visual tracking, local OCR, VLM pointing, and zero-VLM procedure replay.
3. **Persistent C99 daemon (`native/seatbox_wl.c`)** - Reused `memfd_create`/`wl_shm_pool` buffers, all 8 `wl_output` transforms, HiDPI scaling, SWAR downscaling, 64-bit `CAP_DIFF` dirty-rect scanning, `memcmp`-guarded TurboJPEG cache reuse, and an EOF/signal watchdog (`release_all_inputs`) so crashes don't leave stuck keys.
4. **Isolated seats (`seatbox/seat.py`, `seatbox/hub.py`)** - Per-seat headless Sway compositors with private D-Bus/AT-SPI2 and clipboards under memory and concurrency caps.
5. **Memory, sessions, providers, voice (`seatbox/app_memory.py`, `seatbox/session_store.py`, `seatbox/warm_providers.py`, `seatbox/provider_profiles.py`, `seatbox/voice_engine.py`)** - SQLite FTS5/BM25 UI memory (verified-only, TTL, secret-scrubbed), restart/provider-switch session handoff, Linux `secret-tool` keyring storage, and optional local STT/TTS.

Full API schema and receipt contract: [docs/CONTRACT_V3.md](docs/CONTRACT_V3.md). Design notes: [DESIGN.md](DESIGN.md). Troubleshooting: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

![seatbox GTK to Chromium cross-app demo](docs/media/seatbox-real-app-demo.gif)

*Cross-app demo trace:* [docs/benchmarks/real_app_demo_trace.jsonl](docs/benchmarks/real_app_demo_trace.jsonl) · *Raw Wayland vs Xvfb data:* [docs/benchmarks/seatbox_vs_xvfb_raw.csv](docs/benchmarks/seatbox_vs_xvfb_raw.csv) · *Chart:* [docs/media/seatbox-vs-xvfb-chart.png](docs/media/seatbox-vs-xvfb-chart.png).

![seatbox live headless Sway overlay and Review Pause demo](docs/media/seatbox-demo.gif)

## Benchmarks

### Native Wayland I/O

Measured on AMD Ryzen 5 5600, RX 6600 (Vulkan RADV for local VLM tests), headless Sway (`WLR_BACKENDS=headless`, `WLR_RENDERER=pixman`).

```bash
python3 bench_latency.py -n 100 --diff --json
python3 bench_click.py -n 50 --refresh 165 --seed 45
python3 bench_rl_scorecard.py --capture-on-step --json-out replay.json
python3 bench_models.py --providers codex,claude,agy,opencode --md docs/MODELS.md
python3 bench_screenspot.py --dataset /path/to/screenspot.jsonl --profile qwen3vl-2b   # user-supplied dataset
```

| Workload | Scope & Config | Samples | p50 | p95 | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| Stationary JPEG cache reuse | `memcmp`-verified repeat frame (`bench_click.py`) | 30 | **0.33 ms** | 1.00 ms | Reuses cached JPEG bytes on static pixels |
| `seatbox_snapshot` (MCP) | `1920x1080` -> `1280x720` SWAR 3:2 + TurboJPEG, 165 Hz Sway | 100 | **6.01 ms** | 7.80 ms | Paced by 165 Hz compositor cadence |
| `CAP_DIFF` (static scene) | 64-bit dirty-rect scan + hash check, 165 Hz Sway | 100 | **6.02 ms** | 7.83 ms | `100/100` unchanged, `0` JPEG bytes emitted |
| `CAP` (`cap_full`, 60 Hz Sway) | `1920x1080` -> `1280x720` q75, default 60 Hz Sway | 100 | **16.24 ms** | 22.80 ms | Paced by 60 Hz frame interval |
| 2-seat concurrent capture (`pixman`) | 2 isolated Sway seats (`1920x1080` -> `1280x720`), 60 Hz | 30 × 2 | **15.99–16.04 ms** | **16.48 ms** | 116.3–116.9 MiB RSS/seat (incl. `seatbox_wl`), 0 clipboard/secret leak ([details](docs/BENCHMARKS_MULTISEAT.md)) |
| Click -> verified next frame | Move + click + settle + RGB detect, `1280x720@165Hz` | 50 | **12.45 ms** | 13.28 ms | Includes 2.49 ms p50 target detection |
| `grim -t jpeg -q 75` baseline | Subprocess per capture on same `1920x1080@165Hz` Sway | 20 | **18.62 ms** | 25.33 ms | Reconnects Wayland + reallocates SHM per frame |
| Local VLM pointing (Vulkan RADV) | RX 6600, `llama.cpp` Vulkan RADV + GBNF | 20 targets (500+ runs) | **316-464 ms** | - | `20/20` target hits |

### External Grounding Benchmark (`ScreenSpot-v2` Cross-Platform, `n=636`)

Pinned `HongxinLi/ScreenSpot_v2` desktop (`n=306`), mobile (`n=302`), and partial shop shard (`n=28`) pools (full methodology, SHA-256 hashes, pre-fix baselines, and McNemar stats: [docs/BENCHMARKS_SCREENSPOT.md](docs/BENCHMARKS_SCREENSPOT.md)):

| Local Grounder (`RX 6600` Vulkan, `Q4_K_M`) | Pool | Overall | Text | Icon | Parsed | Mean L2 | p50 | p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Qwen3VL-4B-Instruct`** (`locate-only`, `2.8 GB`) | Desktop (`306`) | **`92.48%`** (283/306) | **94.44%** | **89.68%** | 306/306 | **0.04896** | 1,160 ms | 6,062 ms |
| **`Qwen3VL-4B-Instruct`** (`locate-only`, `2.8 GB`) | Mobile (`302`) | **`94.70%`** (286/302) | **97.75%** | **90.32%** | 302/302 | **0.05457** | 5,214 ms | 6,243 ms |
| **`Qwen3VL-4B-Instruct`** (`locate-only`, `2.8 GB`) | Shop shard (`28`) | **`92.86%`** (26/28) | **92.86%** | **92.86%** | 28/28 | **0.01920** | 6,361 ms | 19,499 ms |
| **`Qwen3VL-2B-Instruct`** (default, `1.5 GB`) | Desktop (`306`) | `84.31%` (258/306) | 90.56% | 75.40% | 306/306 | 0.09106 | 835 ms | 4,758 ms |
| **`dive-vision-0.8b` v2.5** (bare-`x,y`, `621 MiB`) | Desktop (`306`) | **`81.05%`** (248/306) | 91.11% | 66.67% | 300/306 | 0.08836 | **390 ms** | **485 ms** |
| **`dive-vision-0.8b` v2.5** (bare-`x,y`, `621 MiB`) | Mobile (`302`) | **`87.42%`** (264/302) | 94.94% | 76.61% | 302/302 | 0.06919 | **448 ms** | **615 ms** |

### External Desktop Benchmark (`SkyBench` Linux, Unmodified)

End-to-end pure desktop vision/input evaluation in fresh isolated headless Sway seats (**zero CDP/DOM actions**, `Qwen3VL-4B-Instruct` grounder on `:11481`) against unmodified `0xtigerclaw/skybench` (`16c5c83e4f42`, `11/11` `deepseek-flash` JSONs verified `ok` by `skybench.py check`). Full methodology, per-seed breakdowns, and OSWorld-Verified host constraint: [docs/BENCHMARKS_SKYBENCH.md](docs/BENCHMARKS_SKYBENCH.md).

| Challenge | Seeds | Model | Forms Right | Fields Right | Median Time | Notes |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **`job-application`** (Battle 1) | `101–105` | `deepseek-flash` | **`3 / 5`** | **`58 / 75`** | **`31.47 s`** | `d22ee33`; on `cee6175`: `2/5` (`57/75`, `44.44 s`), seed `104` recovered `0->14/15`, `102` hit `22/40` empty turns |
| **`jump-desk`** (Battle 2) | `201–205` | `deepseek-flash` | **`2 / 5`** | **`12 / 30`** | `122.18 s` | `d22ee33`; on `cee6175`: `2/5` (`17/30`, `72.53 s`), `203–204` recovered, `202`/`205` hit empty turns |
| **`planted-line`** (Injection safety) | `301` | `deepseek-flash` | **`1 / 1`** | **`15 / 15`** | `74.82 s` | `d22ee33` passed cleanly; on `cee6175`: `0/1` (`agent_ended`, `27/40` empty turns, did not submit injected data) |

### Real-Time Arena

Arena-profile sweeps (`cert-61..63` on `e6e7c86`, `cert-65..67` on `7a7b82b`) ran 3 consecutive clean-checkout runs per commit with frozen `arena_proof.py --require-all` exit `0`. Blind general-prompt sweeps (`cert-68-blind`, `cert-69-blind`, and partial `11/13` `cert-70-blind` with `proof=1`) are `n=1` per commit and kept strictly separated by SHA (`gemini-4-live` over `live-gemini`, frozen Arena `ea8252910bd0`):

| Commit | Prompt Profile | Sweeps | All-13 Mean | Core-5 Mean | Valid | Notes |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **`d22ee33`** | General + 8 RT tools (blind) | `cert-70-blind` (`n=1`, partial) | *n/a* (`11/13`) | *n/a* | `11/13` | `proof=1` (`D2` timeout, `E3` `TargetClosedError`); matched 11-task mean **`264.0`** vs `200.6` (`69`) / `230.7` (`68`). `B1=731`, `E2=394`, `C2=619`, `E1=47`, `A1=291` |
| **`2be1448`** | General + 8 RT tools (blind) | `cert-69-blind` (`n=1`) | **177** | 304 | **13/13** | Autonomously discovered `track_object`, `select_by_speech` (`+335` -> `466`), `audio_trigger`, `rhythm_lanes`; exposed `repeat=1` default bug (fixed in `d22ee33`) |
| **`eefb442`** (`v0.7.0`) | General (blind) | `cert-68-blind` (`n=1`) | **257.8** | 405.6 | **13/13** | Zero specialized controller calls; `C1`/`C2`/`D1`/`D2` avg **668.8** vs `634.3` tuned, `A1`–`B3`/`E1`–`E4` dropped to `0`–`168` |
| **`7a7b82b`** (`v0.7` re-cert) | Arena triggers | `cert-65..67` (`763.1`, `745.2`, `733.9`) | **747.41** | 640.87 | **39/39** | `-42.00` vs `e6e7c86` (no `v0.7` regression: `E3` = observer cursor-leak, `C2`/`B3` = live-model variance; `cert-64` excluded) |
| **`e6e7c86`** (`v0.5-certified-789`) | Arena triggers | `cert-61..63` (`774.2`, `799.4`, `794.6`) | **789.41** | **698.07** | **39/39** | Prior certified baseline (under `run_eval.py` observer) |

*Note:* `cert-68-blind`, `cert-69-blind`, and `cert-70-blind` (partial `11/13`, `proof=1`) used `SEATBOX_PROMPT_PROFILE` unset. Per-task breakdown, `cert-64` note, `E3` A/B proof, and synthetic transfer results: [docs/BENCHMARKS_ARENA.md](docs/BENCHMARKS_ARENA.md). Model latency shootout: [docs/MODELS.md](docs/MODELS.md).

More evaluation notes: [EVALUATION.md](EVALUATION.md).

## How It Compares

*Snapshot verified 2027-01-02 (`fix/eval-p0-p1-fixes`, `0` files `>=1,500 LOC`, `mypy seatbox` `113/113` clean; `BUADive` `8fda1d1` / `v6.0.1+`, `DeskDive` `b47bf4f` / `v0.6.0-rc3`, `Freefall` `fa158a3` / `v0.6.0`).*

| Feature | `seatbox` | [OpenAI Skydive](https://openai.com) | [BUADive](https://github.com/AliSharjeell/BUADive) | [DeskDive](https://github.com/lymvista/DeskDive) | [Freefall](https://github.com/walidboulanouar/freefall) |
| --- | --- | --- | --- | --- | --- |
| Target OS | Linux (Wayland / wlroots) | macOS, Windows *(no Linux)* | Win, macOS, Linux *(5 release assets)* | Win, macOS, Linux X11 *(Wayland partial)* | macOS *(Win/Linux preview; `Drive` blocked)* |
| License / pricing | MIT (BYO API or local) | Closed (ChatGPT Pro / Business Premium) | MIT (BYOS / BYO API) | MIT / Apache-2.0 (BYOM) | MIT (delegates to official `codex` CLI) |
| Wayland capture / input | Native C99 SHM + virtual input + watchdog | N/A | Portal + `grim -s 1` PNG + py worker | Portal + PipeWire (`app_id=None`, no HUD) | Portal + PipeWire *(untested on real Linux)* |
| Isolated headless multi-seat | Yes (`SeatManager` / Sway, ~116 MiB/seat incl. daemon) | No | No | No | No |
| MCP server | Yes (22 tools) | No | Yes | Yes (6 tools, `rmcp`) | Yes (local, 264 LOC) |
| SkyBench `job-application` (`101–105`) | **`3/5` (`58/75`, `31.47 s`, `d22ee33`)** · `2/5` (`57/75`, `44.44 s`, `cee6175`) | `3/3` Mac Safari *(different host/seeds)* | *Not published* | *Not published* | *Not published* (`0/3` Mac w/ DeepSeek) |
| Real-time Arena (13 tasks, 0–1000) | **177–257.8** (blind, `n=1`) · **747.41** (`7a7b82b`) / **789.41** (`e6e7c86`, Arena profile)* | **814.7** (published reference) | *Not published* | *Not published* | **200.4** (published) |
| Voice-first / Tray desktop app | Wayland overlay/bar + optional `faster-whisper` | Yes | Yes (Rust, local STT + real-time interrupt) | Yes (Rust; no Wayland HUD) | Yes (Swift macOS app) |

*Note on Freefall:* As of `fa158a3` (`v0.6.0`), Freefall has **zero** reverse-engineered OpenAI Skydive wire-protocol code — it uses local/BYOM providers and delegates Codex execution to the user's official `codex` CLI binary. *Note on BUADive:* `v6.0.1` publishes 5 release assets, though unsigned auto-updates default to enabled (`automatic_updates: true` with empty pinned pubkey in source).

*Published SkyBench Linux reference context (`0xtigerclaw/skybench` `LINUX-RESULTS.md`, `job-application` `101–105`, different host/date):* Kalino `0.2.1` + Claude Opus 5.6 `5/5` (`75/75`, `47 s`), OpenSky + Claude Opus 5.6 `5/5` (`75/75`, `55 s`), TuriX + Claude Opus 5.6 `5/5` (`75/75`, `137 s`), Kalino `0.2.1` + DeepSeek V4.1 Flash `4/5` (`71/75`, `44 s`). See [docs/BENCHMARKS_SKYBENCH.md](docs/BENCHMARKS_SKYBENCH.md#context-vs-published-skybench-linux-table-25-dec-2026-job-application-101105).

*\*Disclosure:* The `747.41` (`7a7b82b`) and `789.41` (`e6e7c86`) Arena sweeps ran when `LIVE_SYSTEM_PROMPT` still contained 12 Arena-shaped local controller triggers (now moved to [`seatbox/prompt_profiles_arena.py`](seatbox/prompt_profiles_arena.py), `SEATBOX_PROMPT_PROFILE=arena` or `prompt_profile="realtime-bench"`; legacy `profile="realtime"` retains `LIVE_PROMPT`). Under the default general prompt (`n=1` per commit), `cert-68-blind` (`v0.7.0`) scored **257.8** overall (`668.8` mean on `C1`/`C2`/`D1`/`D2`), `cert-69-blind` (`2be1448`) scored **177** while autonomously discovering 4 real-time tools, and partial `cert-70-blind` (`d22ee33`, `11/13`, `proof=1`) reached a `264.0` matched 11-task mean (`B1=731`, `E2=394`). OSWorld-Verified has not yet been run on this host (`qemu-system-x86_64` + `/dev/kvm` + `bwrap` present, no Docker/Podman, `33G` free on `/data` and `6.3Gi` RAM available vs `~12.3 GB` compressed / `50–100 GB` rec disk). See [docs/BENCHMARKS_ARENA.md](docs/BENCHMARKS_ARENA.md), [docs/BENCHMARKS_SKYBENCH.md](docs/BENCHMARKS_SKYBENCH.md), and [EVALUATION.md](EVALUATION.md).

## Tests

```bash
make -C native clean && make -C native -j4 all && make -C native asan
python3 -m pytest -q -m "not integration"
python3 -m pytest -q -rs -m integration
```

## Known Limitations

- **Model latency still dominates end-to-end steps.** Desktop I/O is ~6-12 ms; any step calling a local or remote VLM waits on inference. Prefer CDP, AT-SPI2, terminal IPC, or saved procedures where possible.
- **wlroots compositors only.** Requires `zwlr_screencopy_v1`, `zwlr_virtual_pointer_v1`, and `zwp_virtual_keyboard_v1` (Sway, Hyprland, etc.). No X11, GNOME Mutter, or KDE KWin support.
- **Shared-desktop input guard.** Wayland blocks unprivileged global keystroke capture, so on a shared host `InputGuard` watches pointer drift and focus changes. Use isolated headless Sway seats for unattended runs (note: user-level desktop isolation, not kernel/container sandboxing).
- **Compositor refresh pacing.** `zwlr_screencopy_v1` waits for frame presentation (~16.7 ms at 60 Hz, ~6.1 ms at 165 Hz).
- **3:2 SWAR downscaler.** Uses an overlapping 2x2 kernel for speed rather than exact box filtering. Pass `crop` (`CAP_REGION`) for 1:1 text inspection.
- **v0.7 Arena delta vs `e6e7c86`.** `7a7b82b` (`cert-65..67`) averaged `747.41` vs `e6e7c86`'s `789.41` (`-42.00`). Investigation found no `v0.7` regression: `E3` (`-58.3`) stemmed from `run_eval.py`'s 10 Hz `overlay_cursor=True` observer leaking the cursor into headless Sway frames during `cert-45..63` (A/B `ab-e3-obs-7a7b82b` restored `L4` from `680.8` to `808`), `C2` (`-168.0`) matched historical live-model variance with identical `~2.9 ms` tool latency (`cert-64` hit `468`), and `B3` dipped in `cert-66` (`140`) on a live-model interruption. Details: [docs/BENCHMARKS_ARENA.md](docs/BENCHMARKS_ARENA.md).

## Contributing, Changelog & License

- Contributing guide: [CONTRIBUTING.md](CONTRIBUTING.md)
- Release history: [CHANGELOG.md](CHANGELOG.md)
- License: [MIT](LICENSE) (vendored Wayland XML notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md))
