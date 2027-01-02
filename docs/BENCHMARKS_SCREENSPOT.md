# External Grounding Benchmark: ScreenSpot-v2 (Desktop)

Zero-shot desktop GUI grounding evaluated locally on pinned public data with `bench_screenspot.py` (no paid APIs, no Arena prompt hints).

## Pinned Dataset

- **Source:** [`HongxinLi/ScreenSpot_v2`](https://huggingface.co/datasets/HongxinLi/ScreenSpot_v2) (`data/test-00000-of-00002.parquet`, `183.7 MB`)
- **Parquet SHA-256:** `f28b470234079fa0473e9c97bf6471eab548d517883b82b6eca926a25785e00c`
- **Desktop pool (`desktop_all.jsonl`):** `306` samples (`macos`: 84 text, 63 icon; `windows`: 96 text, 63 icon), SHA-256 `2db21a3d15aee517227910282e7192d9010e0f4c312747b453f06f395b9a5036`
- **Stratified subset (`desktop_strat100.jsonl`):** `100` samples (`25` each of `macos/text`, `macos/icon`, `windows/text`, `windows/icon`, deterministically evenly spaced after sorting by `(data_source, data_type, file_name, instruction)`), SHA-256 `0fd3858b1c14ec021451e2fcf89d5fb0b2b1bdb8b28fff6f5611caa60ec52953`
- **Hardware:** AMD Ryzen 5 5600, RX 6600 (Vulkan RADV via `llama-server -ngl 99 -np 1 --flash-attn on`)

## Results (`desktop_strat100.jsonl`, `n=100`, `0` errors)

| Grounder (`Q4_K_M` GGUF) | Disk Size | Overall Hit | Text (`50`) | Icon (`50`) | macOS Text (`25`) | macOS Icon (`25`) | Win Text (`25`) | Win Icon (`25`) | Mean L2 | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Qwen3VL-4B-Instruct`** (`qwen3vl-4b`) | ~3.3 GB | **`87.0%`** (87/100) | 88.0% (44/50) | **86.0%** (43/50) | 92.0% (23/25) | **96.0%** (24/25) | 84.0% (21/25) | 76.0% (19/25) | 0.04993 | 2,822.1 ms | 6,267.1 ms |
| **`Qwen3VL-4B-Instruct` + Stage-2 zoom** (`--zoom-frac 0.35`) | ~3.3 GB | **`89.0%`** (89/100) | **92.0%** (46/50) | **86.0%** (43/50) | 92.0% (23/25) | 88.0% (22/25) | **92.0%** (23/25) | **84.0%** (21/25) | **0.04917** | 3,164.4 ms | 7,088.7 ms |
| **`dive-vision-0.8b` v2.5** (`dive-vision-0.8b`) | 621 MiB | **`66.0%`** (66/100) | 76.0% (38/50) | 56.0% (28/50) | 72.0% (18/25) | 56.0% (14/25) | 80.0% (20/25) | 56.0% (14/25) | 0.07453 | **450.6 ms** | **941.9 ms** |
| **`dive-vision-0.8b` + Stage-2 zoom** (`--zoom-frac 0.35`) | 621 MiB | **`67.0%`** (67/100) | 74.0% (37/50) | **60.0%** (30/50) | 72.0% (18/25) | 56.0% (14/25) | 76.0% (19/25) | **64.0%** (16/25) | 0.08575 | 665.2 ms | 1,166.3 ms |

### Full Desktop Pool (`desktop_all.jsonl`, `n=306`, same `llama-server` boot `:11486`, `0` errors)

| Grounder (`Q4_K_M` GGUF) | Overall Hit | Text (`180`) | Icon (`126`) | macOS Text (`84`) | macOS Icon (`63`) | Win Text (`96`) | Win Icon (`63`) | Parsed | Mean L2 | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Qwen3VL-4B-Instruct`** (full-frame) | **`87.58%`** (268/306) | 90.00% (162/180) | **84.13%** (106/126) | 89.29% (75/84) | **90.48%** (57/63) | **90.62%** (87/96) | 77.78% (49/63) | 288/306 | **0.04187** | 1,224.3 ms | 6,277.8 ms |
| **`Qwen3VL-4B-Instruct` + Stage-2 zoom** (`--zoom-frac 0.35`) | 85.29% (261/306) | 88.33% (159/180) | 80.95% (102/126) | 86.90% (73/84) | 82.54% (52/63) | 89.58% (86/96) | **79.37%** (50/63) | 288/306 | 0.05012 | 1,765.5 ms | 7,197.2 ms |
| **`Qwen3VL-2B-Instruct`** (default, `:11487`, ~1.5 GB) | 84.31% (258/306) | **90.56%** (163/180) | 75.40% (95/126) | **92.86%** (78/84) | 74.60% (47/63) | 88.54% (85/96) | 76.19% (48/63) | **306/306** | 0.09106 | 834.6 ms | 4,757.7 ms |
| **`dive-vision-0.8b` v2.5** (`:11488`, 621 MiB) | 67.65% (207/306) | 74.44% (134/180) | 57.94% (73/126) | 70.24% (59/84) | 58.73% (37/63) | 78.12% (75/96) | 57.14% (36/63) | 253/306 | 0.09274 | **407.6 ms** | **498.4 ms** |

- **Complete 3-tier Pareto curve (`n=306`):** `dive-vision-0.8b` (`621 MiB`, `407.6 ms` p50 / **`498.4 ms` p95** — `12.6x` tighter tail than `4B`) suits ultra-low-latency text clicks (`67.65%`), `Qwen3VL-2B-Instruct` (`1.5 GB`, `834.6 ms` p50, `306/306` parsed) hits peak **text (`90.56%`)**, and `Qwen3VL-4B-Instruct` (`2.8 GB`, `1,224.3 ms` p50) leads overall (**`87.58%`**), **icons (`84.13%`)**, and L2 precision (**`0.04187`**).

- **Pareto insight (`2B` default vs `4B`, `n=306`):** `Qwen3VL-2B-Instruct` (`1.5 GB`, `834.6 ms` p50, **`306/306` parsed**) matches/beats `4B` on **text (`90.56%` vs `90.00%`, `macOS/text` `92.86%` vs `89.29%`)** at `1.47x` faster p50, while `4B` wins decisively on **icons (`84.13%` vs `75.40%`, `+8.73 pp`, `macOS/icon` `+15.88 pp`)** and lower miss tail (`mean_l2` `0.04187` vs `0.09106`).

- **Paired full-pool result (`n=306`, identical `18/306` null indices in both):** `both_ok=253`, `both_miss=30`, **`fixed=8`**, **`broken=15`** (`McNemar exact p=0.2100`; Stage-1-hit mean L2 drift **`+0.00998`**, `n=268`). The apparent `+2.0 pp` gain seen on `desktop_strat100` (`n=100`, `p=0.7539`) **reversed to `-2.29 pp`** on the full pool (`macOS/icon` dropped `-7.94 pp`, mean L2 worsened `0.04187 -> 0.05012`, `p50` rose `+541.2 ms` / `+44.2%`). **Engineering decision:** keep `zoom_refine=False` as default for `Qwen3VL-4B-Instruct`.

## Tradeoff & Repro Notes

- **`dive-vision-0.8b` runs `6.3x` faster (`450.6 ms` vs `2,822.1 ms` p50)** at `~1/5` the footprint (`621 MiB`), while **`Qwen3VL-4B-Instruct` leads accuracy by `+21 pp` overall** (`+30 pp` on small desktop icons).
- **Why `Qwen3VL-4B` returned `4/100` `pred_xy: null` (root-caused):** Re-running indices `[34, 46, 61, 88]` on `:11485` showed all `4/4` emitted valid JSON `{"found": false, "point": [x, y]}` (false abstentions, not parser failures): `3/4` (`[34]: [65, 708]`, `[46]: [130, 554]`, `[61]: [32, 38]`) were dead-center inside the ground-truth bbox; `[88]: [150, 388]` missed below `y=330`. Seatbox intentionally keeps `parse_grounder_point()` strict (`found: false` → `None` for zero-click safety), so the table above conservatively counts all `4` as misses.
- **Prompt/template fix caught during benchmarking:** `dive-vision-0.8b` v2.5 (`alisharjeell/dive-vision-0.8b-gguf`) is trained for zero-think RIL commands (`click!x,y`) rather than JSON. Without `chat_template_kwargs: {"enable_thinking": false}`, `llama-server` emits output into `reasoning_content` (leaving `content` empty) and causes `0/100` parses; with `-c 6144 --image-min-tokens 64 --image-max-tokens 768` and `bench_screenspot.py`'s native RIL chat request + `parse_dive_ril_point()`, **`82/100` `dive-vision-0.8b` samples** (`18/100` `pred_xy: null` in both full-frame and `--zoom-frac 0.35`) and **`96/100` `Qwen3VL-4B` samples** (`4/100` `pred_xy: null`) return parseable coordinates with `0` HTTP/runtime errors. Note that `errors: 0` counts only HTTP/exceptions, so `mean_l2` averages over parsed predictions (`n=82` for `dive-vision-0.8b`, `n=96` for `Qwen3VL-4B`), not `100`.
- Note that `dive-vision-0.8b` is measured on the desktop-only `ScreenSpot_v2` subset above (no web/mobile split). Comparing raw full-frame (run on `:11482`) vs blind Stage-2 zoom crop (`bench_screenspot.py --zoom-frac 0.35`, run on a separate local `llama-server` instance on `:11483`, reusing `seatbox.pointing.remap_crop_point`):
  - Blind Stage-2 zoom gave **`+1.0 pp` overall (`66 -> 67/100`)**, **`+4.0 pp` on icons (`28 -> 30/50`, `windows/icon` `56% -> 64%`)**, and **`-2.0 pp` on text (`38 -> 37/50`)** at **`+214.6 ms` p50** (`+47.6%`).
  - Paired diff vs full-frame: `both_ok=63`, `both_miss=30`, **`fixed_by_zoom=4`** (all small Windows icons: pencil tool, back folder, volume, network), **`broken_by_zoom=3`** (`minimize this window`, `save the file`, `check microphone`), and mean L2 delta on Stage-1 hits was `+0.01386` (`0.07453 -> 0.08575` overall). Conclusion: keep full-frame as default for `dive-vision-0.8b` rather than paying double-pass latency on every click.
- **`Qwen3VL-4B-Instruct` Stage-2 zoom (`--zoom-frac 0.35`, run on `:11484` vs full-frame on `:11481`, `96/100` parsed in both):**
  - Hit rate rose **`87 -> 89/100 (+2.0 pp)`** (`text` `44 -> 46/50`, **`+4.0 pp`**; `windows/text` `21 -> 23/25` and `windows/icon` `19 -> 21/25`, both **`+8.0 pp`**; `macos/icon` `24 -> 22/25`, `-8.0 pp`), mean L2 improved **`0.04993 -> 0.04917`** (`n=96`), and p50 rose only **`+342.3 ms` (`+12.1%`, `2,822.1 -> 3,164.4 ms`)** because the cropped `35%` patch encodes fewer vision tokens.
  - Paired diff vs full-frame: `both_ok=83`, `both_miss=7`, **`fixed_by_zoom=6`** (all Windows: rotate left, back folder, network settings, save file, choose shapes, account protection), **`broken_by_zoom=4`** (select python interpreter, unlock changes, screen timeout, adjust volume). Note: at `n=100`, two-sided McNemar exact `p=0.7539` (not yet statistically significant; Stage-1-hit mean L2 drift `+0.00719`, `n=87`).
- To verify or recompute per-OS/type sub-splits from historical result JSONs, join each result record against `desktop_strat100.jsonl` to attach `data_source` (`macos`/`windows`) and `data_type` (`text`/`icon`).

## Reproduce

```bash
# Qwen3VL-4B-Instruct (server on :11481, -c 4096 -ngl 99 --flash-attn on)
python3 bench_screenspot.py \
  --dataset /data/benchmarks/screenspot_v2/desktop_strat100.jsonl \
  --endpoint http://127.0.0.1:11481 \
  --profile qwen3vl-4b \
  --timeout 30 \
  --out results_strat100_qwen3vl4b.json

# Optional Stage-2 zoom crop for Qwen3VL-4B (server on :11484, --zoom-frac 0.35)
python3 bench_screenspot.py \
  --dataset /data/benchmarks/screenspot_v2/desktop_strat100.jsonl \
  --endpoint http://127.0.0.1:11484 \
  --profile qwen3vl-4b \
  --zoom-frac 0.35 \
  --timeout 45 \
  --out results_strat100_qwen3vl4b_zoom35.json

# dive-vision-0.8b (server on :11482, -c 6144 --image-min-tokens 64 --image-max-tokens 768 -ngl 99 --flash-attn on)
python3 bench_screenspot.py \
  --dataset /data/benchmarks/screenspot_v2/desktop_strat100.jsonl \
  --endpoint http://127.0.0.1:11482 \
  --profile dive-vision-0.8b \
  --timeout 30 \
  --out results_strat100_dive08b.json

# Full 306-sample desktop pool ablation (single server on :11486, -c 4096 -ngl 99 --flash-attn on)
python3 bench_screenspot.py \
  --dataset /data/benchmarks/screenspot_v2/desktop_all.jsonl \
  --endpoint http://127.0.0.1:11486 \
  --profile qwen3vl-4b \
  --timeout 45 \
  --out results_all306_qwen3vl4b.json
python3 bench_screenspot.py \
  --dataset /data/benchmarks/screenspot_v2/desktop_all.jsonl \
  --endpoint http://127.0.0.1:11486 \
  --profile qwen3vl-4b \
  --zoom-frac 0.35 \
  --timeout 45 \
  --out results_all306_qwen3vl4b_zoom35.json

# Default Qwen3VL-2B-Instruct full 306-sample desktop pool (:11487)
python3 bench_screenspot.py \
  --dataset /data/benchmarks/screenspot_v2/desktop_all.jsonl \
  --endpoint http://127.0.0.1:11487 \
  --profile qwen3vl-2b \
  --timeout 45 \
  --out results_all306_qwen3vl2b.json

# dive-vision-0.8b full 306-sample desktop pool (:11488, -c 6144 --image-min-tokens 64 --image-max-tokens 768)
python3 bench_screenspot.py \
  --dataset /data/benchmarks/screenspot_v2/desktop_all.jsonl \
  --endpoint http://127.0.0.1:11488 \
  --profile dive-vision-0.8b \
  --timeout 30 \
  --out results_all306_dive08b.json

# Optional Stage-2 zoom crop comparison (server on :11483, add --zoom-frac 0.35)
python3 bench_screenspot.py \
  --dataset /data/benchmarks/screenspot_v2/desktop_strat100.jsonl \
  --endpoint http://127.0.0.1:11483 \
  --profile dive-vision-0.8b \
  --zoom-frac 0.35 \
  --timeout 30 \
  --out results_strat100_dive08b_zoom35.json
```
