"""Per-task redacted JSONL telemetry, token/image-byte accounting, and trace writer (T0004)."""
from __future__ import annotations

import json
import uuid
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .policy import redact_for_log
from .timing import FrameMeta, monotonic_ms

_IMAGE_BLOB_KEYS: frozenset[str] = frozenset({"jpeg_b64", "image_url", "data", "jpeg", "screenshot", "pixels"})


def _sanitize_trace_obj(obj: Any) -> Any:
    """Apply redact_for_log and strip any raw base64/image blobs before buffering or persisting."""
    redacted = redact_for_log(obj)
    return _strip_image_blobs(redacted)


def _strip_image_blobs(obj: Any) -> Any:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in _IMAGE_BLOB_KEYS:
                if isinstance(v, (bytes, bytearray)):
                    out[k] = f"<image_omitted bytes={len(v)}>"
                elif isinstance(v, str):
                    out[k] = f"<image_omitted len={len(v)}>"
                elif isinstance(v, dict) and isinstance(v.get("url"), str) and v["url"].startswith("data:image/"):
                    out[k] = f"<image_omitted len={len(v['url'])}>"
                else:
                    out[k] = _strip_image_blobs(v)
            else:
                out[k] = _strip_image_blobs(v)
        return out
    if isinstance(obj, list):
        return [_strip_image_blobs(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_strip_image_blobs(x) for x in obj)
    if isinstance(obj, str) and obj.startswith("data:image/"):
        return f"<image_omitted len={len(obj)}>"
    if isinstance(obj, (bytes, bytearray)):
        return f"<bytes_omitted len={len(obj)}>"
    return obj


class TaskTrace:
    """Bounded, per-task telemetry & redacted JSONL trace accumulator.

    Each task gets its own TaskTrace instance so reused runtimes never leak
    token counts, image bytes, or route stats across sequential tasks.
    """

    def __init__(
        self,
        *,
        goal: str = "",
        trace_path: str | Path | None = None,
        max_events: int = 500,
        task_id: str = "",
    ) -> None:
        self.task_id: str = task_id or f"task_{uuid.uuid4().hex[:12]}"
        self.goal: str = goal
        self.trace_path: Path | None = Path(trace_path) if trace_path is not None else None
        self.started_mono_ms: float = monotonic_ms()
        self.vlm_calls: int = 0
        self.image_bytes: int = 0
        self.frames_sent: int = 0
        self.full_frames: int = 0
        self.diff_crops: int = 0
        self.unchanged_turns: int = 0
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.route_counts: Counter[str] = Counter()
        self.stage_ms: dict[str, list[float]] = {}
        self.events: deque[dict[str, Any]] = deque(maxlen=max(16, max_events))

    def _emit_line(self, record: dict[str, Any]) -> None:
        if self.trace_path is None:
            return
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n")

    def record_event(self, kind: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        clean_data = _sanitize_trace_obj(data or {})
        rec = {
            "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "task_id": self.task_id,
            "elapsed_ms": round(monotonic_ms() - self.started_mono_ms, 2),
            "kind": str(kind),
            "data": clean_data,
        }
        self.events.append(rec)
        self._emit_line(rec)
        return rec

    def record_vlm_call(self, *, turn: int, model: str) -> None:
        self.vlm_calls += 1
        self.record_event("vlm_call", {"turn": turn, "model": model})

    def record_frame(self, frame: FrameMeta, *, turn: int, detail: str = "", mode: str = "") -> None:
        nbytes = len(frame.jpeg_bytes)
        eff_mode = mode
        if not eff_mode:
            if not getattr(frame, "changed", True) and nbytes == 0:
                eff_mode = "unchanged"
            elif not getattr(frame, "full_frame", True) and (
                getattr(frame, "logical_diff_bbox", None) or getattr(frame, "diff_bbox", None)
            ):
                eff_mode = "diff_crop"
            else:
                eff_mode = "full"

        if eff_mode == "unchanged":
            self.unchanged_turns += 1
        elif eff_mode == "diff_crop":
            self.diff_crops += 1
            self.frames_sent += 1
            self.image_bytes += nbytes
        else:
            self.full_frames += 1
            self.frames_sent += 1
            self.image_bytes += nbytes

        diff_bbox = frame.logical_diff_bbox or frame.diff_bbox
        self.record_event(
            "frame",
            {
                "turn": turn,
                "frame_id": frame.frame_id,
                "generation": frame.generation,
                "hash": frame.frame_hash,
                "bytes": nbytes,
                "mode": eff_mode,
                "image": [frame.width, frame.height],
                "diff_bbox": list(diff_bbox) if diff_bbox is not None else None,
                "cap_ms": frame.cap_ms,
                "enc_ms": frame.enc_ms,
                "detail": detail or "default",
            },
        )

    def add_tokens(self, inp: int = 0, out: int = 0) -> None:
        self.input_tokens += max(0, int(inp))
        self.output_tokens += max(0, int(out))

    def record_action(self, cmd: dict[str, Any], result: dict[str, Any], *, turn: int = 0) -> None:
        route = str(result.get("route") or result.get("type") or cmd.get("type") or "unknown")
        self.route_counts[route] += 1
        exec_ms = result.get("exec_ms")
        if isinstance(exec_ms, (int, float)) and exec_ms >= 0:
            self.stage_ms.setdefault("action_exec", []).append(float(exec_ms))
        self.record_event(
            "action",
            {
                "turn": turn,
                "route": route,
                "cmd": cmd,
                "result": result,
            },
        )

    def summary(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "elapsed_ms": round(monotonic_ms() - self.started_mono_ms, 2),
            "vlm_calls": self.vlm_calls,
            "frames_sent": self.frames_sent,
            "full_frames": self.full_frames,
            "diff_crops": self.diff_crops,
            "unchanged_turns": self.unchanged_turns,
            "image_bytes": self.image_bytes,
            "tokens": {"input": self.input_tokens, "output": self.output_tokens},
            "routes": dict(self.route_counts),
            "events_count": len(self.events),
            "trace_path": str(self.trace_path) if self.trace_path is not None else "",
        }
