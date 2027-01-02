"""ScreenSpot zero-shot GUI grounding evaluator for any Seatbox grounder endpoint.

Evaluates a local Vulkan llama-server (or any OpenAI-compatible vision endpoint) against a
JSONL dataset of `{image_path, instruction, bbox: [x1, y1, x2, y2], width, height}` samples
using normalized `0..1` boxes (or auto-detected pixel boxes). Reports hit accuracy, mean L2
center error, and p50/p95 latency.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import re
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from seatbox.grounder_server import parse_grounder_point


@dataclass
class GroundingSampleResult:
    index: int
    instruction: str
    hit: bool
    pred_xy: list[float] | None
    center_l2: float | None
    latency_ms: float
    error: str = ""


def evaluate_point_in_bbox(
    pred_norm_xy: tuple[float, float] | None,
    bbox_norm: tuple[float, float, float, float],
) -> tuple[bool, float | None]:
    """Return `(inside_bbox, center_l2_distance)` in normalized `[0, 1]` coordinates."""
    if pred_norm_xy is None:
        return False, None
    px, py = pred_norm_xy
    x1, y1, x2, y2 = bbox_norm
    inside = (x1 <= px <= x2) and (y1 <= py <= y2)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    l2 = math.hypot(px - cx, py - cy)
    return inside, round(l2, 5)


def normalize_bbox(raw_bbox: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (float(v) for v in raw_bbox[:4])
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.5:
        w = max(1.0, float(width))
        h = max(1.0, float(height))
        x1, x2 = x1 / w, x2 / w
        y1, y2 = y1 / h, y2 / h
    return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


def summarize_results(results: list[GroundingSampleResult], *, profile: str, endpoint: str) -> dict[str, Any]:
    n = len(results)
    hits = sum(1 for r in results if r.hit)
    l2s = [r.center_l2 for r in results if r.center_l2 is not None]
    lats = [r.latency_ms for r in results if not r.error]
    return {
        "profile": profile,
        "endpoint": endpoint,
        "samples": n,
        "hits": hits,
        "hit_accuracy": round(hits / n, 4) if n else 0.0,
        "mean_l2": round(sum(l2s) / len(l2s), 5) if l2s else None,
        "latency_p50_ms": round(statistics.median(lats), 1) if lats else None,
        "latency_p95_ms": round(sorted(lats)[min(len(lats) - 1, int(0.95 * len(lats)))], 1) if lats else None,
        "errors": sum(1 for r in results if r.error),
    }


_DIVE_RIL_SYSTEM = (
    "RIL visual reflex. Coordinates x,y are integers 0..1000 normalized to the image. "
    "Never click when asked to highlight/show/annotate — use annotate!x,y. "
    "Emit ONLY one «...» command. Never think or explain.\n"
    'Verbs: click!x,y | dbl!x,y | rclick!x,y | annotate!x,y | type!"txt" | key!combo | '
    'scroll!dir,n | open!"url" | app!"name" | switch!"target" | confirm!act | '
    'wait_speech! | noop! | stop! | escalate!plan,"why" | done!"msg"'
)


_DIVE_NON_CLICK_VERB_RE = re.compile(
    r"^\s*«?\s*(?:open|type|key|scroll|app|switch|confirm|wait_speech|noop|stop|escalate|done)!",
    re.IGNORECASE,
)


def parse_dive_ril_point(raw_text: str) -> tuple[float, float] | None:
    """Parse a Dive-Vision RIL coordinate response (`click!x,y`, `annotate!x,y`, or bare `x,y`) into `[0, 1]` `(x, y)`."""
    txt = str(raw_text or "").strip()
    if not txt:
        return None
    if txt.startswith("«") and txt.endswith("»"):
        txt = txt[1:-1].strip()
    elif "«" in txt or "»" in txt:
        return None
    m = re.fullmatch(r"(?:click|dbl|rclick|annotate)!\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)", txt)
    if not m:
        # Dive-Vision 0.8B occasionally emits bare `x,y` (or `«x,y»`) without the `click!` verb prefix.
        m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)", txt)
    if not m:
        return None
    rx, ry = float(m.group(1)), float(m.group(2))
    if not (0.0 <= rx <= 1000.0 and 0.0 <= ry <= 1000.0):
        return None
    return (rx / 1000.0, ry / 1000.0)


def query_grounder_endpoint(
    client: httpx.Client,
    endpoint: str,
    *,
    image_path: Path | None = None,
    image_bytes: bytes | None = None,
    mime: str | None = None,
    instruction: str,
    profile: str,
    model: str = "",
    prompt_style: str = "default",
) -> tuple[tuple[float, float] | None, float, str]:
    if image_bytes is None:
        assert image_path is not None
        raw_bytes = image_path.read_bytes()
        eff_mime = mime or ("image/png" if image_path.suffix.lower() == ".png" else "image/jpeg")
    else:
        raw_bytes = image_bytes
        eff_mime = mime or "image/jpeg"
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    mime = eff_mime
    if str(profile or "").strip().lower() == "dive-vision-0.8b":
        # Dive-Vision 0.8B v2.5 uses zero-think RIL via chat completions (avoids randomized media_marker).
        payload: dict[str, Any] = {
            "temperature": 0.0,
            "max_tokens": 32,
            "stop": ["»", "<|im_end|>"],
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {"role": "system", "content": _DIVE_RIL_SYSTEM},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                        {"type": "text", "text": f'SPEECH[final]: "click {instruction}"'},
                    ],
                },
            ],
        }
        if model:
            payload["model"] = model
        from seatbox.live_session import normalize_openai_chat_url

        url = normalize_openai_chat_url(endpoint)
        t0 = time.monotonic()
        resp = client.post(url, json=payload)
        dt_ms = (time.monotonic() - t0) * 1000.0
        if resp.status_code != 200:
            return None, round(dt_ms, 1), f"http_{resp.status_code}"
        msg = (((resp.json().get("choices") or [{}])[0]).get("message") or {})
        text = str(msg.get("content") or msg.get("reasoning_content") or "")
        pt = parse_dive_ril_point(text)
        if pt is None and not _DIVE_NON_CLICK_VERB_RE.match(text):
            pt = parse_grounder_point(text, profile=profile)
        return pt, round(dt_ms, 1), ""

    if prompt_style == "locate-only":
        prompt_text = (
            f'Locate the UI element: "{instruction}". '
            'Respond with JSON only: {"point": [x, y]} using integer 0..1000 coordinates.'
        )
    elif prompt_style == "explicit-found":
        prompt_text = (
            f'Locate the UI element: "{instruction}". '
            'Respond with JSON only: {"found": true, "point": [x, y]} using 0..1000 coords. '
            'Always return the closest matching visible element; only use "found": false if it is completely absent.'
        )
    else:
        prompt_text = (
            f'Locate the UI element: "{instruction}". '
            'Respond with JSON only: {"found": true, "point": [x, y]} using 0..1000 coords.'
        )

    payload = {
        "temperature": 0.0,
        "max_tokens": 96,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    {
                        "type": "text",
                        "text": prompt_text,
                    },
                ],
            }
        ],
    }
    if model:
        payload["model"] = model
    from seatbox.live_session import normalize_openai_chat_url

    url = normalize_openai_chat_url(endpoint)

    t0 = time.monotonic()
    resp = client.post(url, json=payload)
    dt_ms = (time.monotonic() - t0) * 1000.0
    if resp.status_code != 200:
        return None, round(dt_ms, 1), f"http_{resp.status_code}"
    data = resp.json()
    msg = (((data.get("choices") or [{}])[0]).get("message") or {})
    text = str(msg.get("content") or msg.get("reasoning_content") or "")
    pt = parse_grounder_point(text, profile=profile)
    return pt, round(dt_ms, 1), ""


def compute_refine_crop_rect(
    stage1_norm_xy: tuple[float, float],
    width: int,
    height: int,
    zoom_frac: float,
) -> tuple[int, int, int, int]:
    """Compute a clamped (x, y, w, h) Stage-2 zoom crop centered on a Stage-1 `[0, 1]` point."""
    w = max(1, int(width))
    h = max(1, int(height))
    frac = max(0.15, min(1.0, float(zoom_frac)))
    cw = max(64, min(w, int(round(w * frac))))
    ch = max(64, min(h, int(round(h * frac))))
    cx = stage1_norm_xy[0] * w
    cy = stage1_norm_xy[1] * h
    x0 = max(0, min(w - cw, int(round(cx - cw * 0.5))))
    y0 = max(0, min(h - ch, int(round(cy - ch * 0.5))))
    return (x0, y0, cw, ch)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate a Seatbox grounder endpoint on a ScreenSpot-format JSONL file.")
    ap.add_argument("--dataset", required=True, help="Path to JSONL with image_path, instruction, bbox, width, height")
    ap.add_argument("--endpoint", default="http://127.0.0.1:11480")
    ap.add_argument("--profile", default="qwen3vl-2b")
    ap.add_argument("--model", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--zoom-frac", type=float, default=0.0, help="Enable Stage-2 zoom crop (e.g. 0.35 or 0.50); 0 disables")
    ap.add_argument(
        "--prompt-style",
        choices=("default", "explicit-found", "locate-only"),
        default="default",
        help="Prompt variant for JSON grounders (default preserves historical tables)",
    )
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    ds_path = Path(args.dataset)
    lines = [ln for ln in ds_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit > 0:
        lines = lines[: args.limit]

    results: list[GroundingSampleResult] = []
    zoom_frac = float(args.zoom_frac or 0.0)
    with httpx.Client(timeout=args.timeout, trust_env=False) as client:
        for idx, line in enumerate(lines):
            item = json.loads(line)
            img_p = Path(item["image_path"])
            if not img_p.is_absolute():
                img_p = (ds_path.parent / img_p).resolve()
            iw = int(item.get("width", 1000))
            ih = int(item.get("height", 1000))
            bbox = normalize_bbox(item["bbox"], iw, ih)
            try:
                pt, lat_ms, err = query_grounder_endpoint(
                    client,
                    args.endpoint,
                    image_path=img_p,
                    instruction=str(item["instruction"]),
                    profile=args.profile,
                    model=args.model,
                    prompt_style=args.prompt_style,
                )
                if zoom_frac > 0.0 and pt is not None and not err:
                    import io

                    from PIL import Image

                    from seatbox.pointing import remap_crop_point

                    with Image.open(img_p) as im:
                        rgb = im.convert("RGB")
                        rw, rh = rgb.size
                        crop_rect = compute_refine_crop_rect(pt, rw, rh, zoom_frac)
                        x0, y0, cw, ch = crop_rect
                        buf = io.BytesIO()
                        rgb.crop((x0, y0, x0 + cw, y0 + ch)).save(buf, format="JPEG", quality=92)
                    pt2, lat2, err2 = query_grounder_endpoint(
                        client,
                        args.endpoint,
                        image_bytes=buf.getvalue(),
                        mime="image/jpeg",
                        instruction=str(item["instruction"]),
                        profile=args.profile,
                        model=args.model,
                        prompt_style=args.prompt_style,
                    )
                    lat_ms = round(lat_ms + lat2, 1)
                    if err2:
                        err = f"stage2:{err2}"
                    elif pt2 is not None:
                        remapped = remap_crop_point(
                            (pt2[0] * 1000.0, pt2[1] * 1000.0),
                            crop_rect,
                            (rw, rh),
                        )
                        pt = (remapped[0] / 1000.0, remapped[1] / 1000.0)
            except Exception as exc:
                pt, lat_ms, err = None, 0.0, f"{type(exc).__name__}:{exc}"
            hit, l2 = evaluate_point_in_bbox(pt, bbox)
            results.append(
                GroundingSampleResult(
                    index=idx,
                    instruction=str(item["instruction"]),
                    hit=hit,
                    pred_xy=list(pt) if pt is not None else None,
                    center_l2=l2,
                    latency_ms=lat_ms,
                    error=err,
                )
            )

    summary = summarize_results(results, profile=args.profile, endpoint=args.endpoint)
    if args.prompt_style != "default":
        summary["prompt_style"] = args.prompt_style
    if zoom_frac > 0.0:
        summary["zoom_frac"] = zoom_frac
    out = {"summary": summary, "results": [asdict(r) for r in results]}
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
