"""Presence-First Visual Pointing Adapter for ActionRouter, DesktopExecutor, and MCP.

Implements hybrid visual pointing:
  1. Native `CAP_REGION` window crop extraction (logical display coords, HiDPI-safe)
  2. Presence-first grounding via VLM HTTP (`locate_target_checked`) and/or
     local Tesseract TSV (`locate_target_ocr`)
  3. True multi-view zoomed re-crop corroboration (`corroborate=True` captures a fresh
     tighter `CAP_REGION` around the predicted bbox and passes it as `corroborate_jpeg`)
  4. Strict zero-click safety: NEVER dispatches pointer events on `absent`, `ambiguous`,
     `error`, or `unavailable`.
"""
from __future__ import annotations

import os
from typing import Any

import httpx

from ..pointing import (
    PointingResult,
    locate_target_checked,
    locate_target_ocr,
    remap_crop_point,
)
from ..router import ActionContext


def resolve_window_crop(
    window: dict[str, Any] | None,
    display_size: tuple[int, int],
) -> tuple[int, int, int, int] | None:
    """Convert Hyprland/Sway window geometry dict into a clamped logical (rx, ry, rw, rh) crop rect."""
    if not isinstance(window, dict):
        return None
    dw, dh = max(1, int(display_size[0])), max(1, int(display_size[1]))
    rx = ry = rw = rh = 0
    if "at" in window and "size" in window:
        at = window["at"]
        sz = window["size"]
        if isinstance(at, (list, tuple)) and len(at) == 2 and isinstance(sz, (list, tuple)) and len(sz) == 2:
            rx, ry, rw, rh = int(at[0]), int(at[1]), int(sz[0]), int(sz[1])
    elif all(k in window for k in ("x", "y", "w", "h")):
        rx, ry, rw, rh = int(window["x"]), int(window["y"]), int(window["w"]), int(window["h"])
    elif all(k in window for k in ("x", "y", "width", "height")):
        rx, ry, rw, rh = int(window["x"]), int(window["y"]), int(window["width"]), int(window["height"])
    if rw <= 0 or rh <= 0:
        return None
    x1 = max(0, min(dw - 1, rx))
    y1 = max(0, min(dh - 1, ry))
    x2 = max(x1 + 1, min(dw, rx + rw))
    y2 = max(y1 + 1, min(dh, ry + rh))
    return (x1, y1, x2 - x1, y2 - y1)


def compute_zoom_crop(
    point_norm: tuple[float, float],
    bbox_norm: tuple[float, float, float, float] | None,
    base_crop: tuple[int, int, int, int] | None,
    display_size: tuple[int, int],
    *,
    pad_px: int = 48,
) -> tuple[int, int, int, int]:
    """Compute a tighter zoomed logical crop around a predicted target for independent multi-view corroboration."""
    dw, dh = max(1, int(display_size[0])), max(1, int(display_size[1]))
    cx_px = (point_norm[0] / 1000.0) * dw
    cy_px = (point_norm[1] / 1000.0) * dh

    if bbox_norm is not None:
        if base_crop is not None:
            bx, by, bw, bh = base_crop
            x1 = bx + (bbox_norm[0] / 1000.0) * bw
            y1 = by + (bbox_norm[1] / 1000.0) * bh
            x2 = bx + (bbox_norm[2] / 1000.0) * bw
            y2 = by + (bbox_norm[3] / 1000.0) * bh
        else:
            x1 = (bbox_norm[0] / 1000.0) * dw
            y1 = (bbox_norm[1] / 1000.0) * dh
            x2 = (bbox_norm[2] / 1000.0) * dw
            y2 = (bbox_norm[3] / 1000.0) * dh
        half_w = max(float(pad_px), (x2 - x1) * 1.25)
        half_h = max(float(pad_px), (y2 - y1) * 1.5)
    else:
        half_w = float(max(pad_px, 80))
        half_h = float(max(pad_px, 60))

    zx1 = max(0, int(round(cx_px - half_w)))
    zy1 = max(0, int(round(cy_px - half_h)))
    zx2 = min(dw, int(round(cx_px + half_w)))
    zy2 = min(dh, int(round(cy_px + half_h)))
    return (zx1, zy1, max(16, zx2 - zx1), max(16, zy2 - zy1))


class VisionPointingAdapter:
    """ActionRouter adapter wiring presence-first crop pointing + multi-view zoomed corroboration."""

    name: str = "visual_pointed"

    def __init__(
        self,
        *,
        provider: str = "auto",  # "auto" | "vlm" | "local_ocr"
        url: str | None = None,
        model: str | None = None,
        corroborate_url: str | None = None,
        corroborate_model: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.provider = provider
        self.url = url
        self.model = model
        self.corroborate_url = corroborate_url
        self.corroborate_model = corroborate_model
        self.http_client = http_client

    def supports(self, intent: dict[str, Any], ctx: ActionContext) -> bool:
        kind = str(intent.get("type") or "").strip().lower()
        if kind not in ("activate", "click", "locate"):
            return False
        desc = str(intent.get("visual_target") or intent.get("description") or intent.get("target") or "").strip()
        return bool(desc) and ctx.runtime is not None

    async def _capture_for_crop(
        self,
        runtime: Any,
        crop_rect: tuple[int, int, int, int] | None,
        *,
        quality: int = 90,
    ) -> tuple[bytes, tuple[int, int]]:
        client = runtime.client
        fence = runtime.fence
        fid = fence.next_frame_id()
        if crop_rect is not None:
            rx, ry, rw, rh = crop_rect
            frame = await client.capture_region(
                frame_id=fid,
                generation=fence.generation,
                rx=rx, ry=ry, rw=rw, rh=rh,
                quality=quality,
                overlay_cursor=False,
            )
        else:
            frame = await client.capture(
                frame_id=fid,
                generation=fence.generation,
                scale=1.0,
                quality=quality,
                overlay_cursor=False,
            )
        dw = int(getattr(client, "width", 0) or getattr(frame, "src_width", 1920) or 1920)
        dh = int(getattr(client, "height", 0) or getattr(frame, "src_height", 1080) or 1080)
        return frame.jpeg_bytes, (dw, dh)

    async def locate(
        self,
        description: str,
        *,
        runtime: Any,
        window: dict[str, Any] | None = None,
        crop_rect: tuple[int, int, int, int] | None = None,
        corroborate: bool = False,
        provider: str | None = None,
        url: str | None = None,
        model: str | None = None,
        use_ax: bool = False,
    ) -> dict[str, Any]:
        """Locate a visual target via native CAP_REGION window crop with optional zoomed multi-view corroboration."""
        desc = (description or "").strip()
        if not desc:
            return {
                "ok": False, "status": "error", "point": None, "screen_point": None,
                "bbox": None, "source": "none", "match_count": 0, "corroborated": False,
                "image_bytes": 0, "planner_calls": 0, "reason": "empty_description",
            }

        client = runtime.client
        dw = int(getattr(client, "width", 1920) or 1920)
        dh = int(getattr(client, "height", 1080) or 1080)
        eff_crop = crop_rect if crop_rect is not None else resolve_window_crop(window, (dw, dh))

        jpeg, display_size = await self._capture_for_crop(runtime, eff_crop, quality=92)
        total_image_bytes = len(jpeg)
        planner_calls = 0

        eff_provider = (provider or self.provider or "auto").strip().lower()
        eff_url = url or self.url or os.environ.get("SEATBOX_POINTING_URL", "").strip() or None
        eff_model = model or self.model or os.environ.get("SEATBOX_POINTING_MODEL", "").strip() or None
        ax_obj = getattr(runtime, "ax", None) if use_ax else None

        res: PointingResult
        if eff_provider == "local_ocr":
            res = locate_target_ocr(jpeg, desc, crop_rect=eff_crop, display_size=display_size)
        elif eff_provider == "vlm" or (eff_provider == "auto" and (eff_url is not None or self.http_client is not None)):
            planner_calls += 1
            res = await locate_target_checked(
                jpeg,
                desc,
                ax=ax_obj,
                crop_rect=eff_crop,
                display_size=display_size,
                corroborate=False,  # Handle true multi-view zoomed re-crop below!
                url=eff_url,
                model=eff_model,
                client=self.http_client,
            )
            # In auto mode without an explicit caller-forced URL, fall back to zero-spend local OCR if VLM unavailable
            if res.status == "unavailable" and eff_provider == "auto" and url is None and self.url is None and self.http_client is None:
                res = locate_target_ocr(jpeg, desc, crop_rect=eff_crop, display_size=display_size)
        else:
            # Default to local Tesseract OCR when no VLM endpoint is configured
            res = locate_target_ocr(jpeg, desc, crop_rect=eff_crop, display_size=display_size)

        zoom_crop: tuple[int, int, int, int] | None = None
        if corroborate and res.status == "found" and res.point is not None:
            zoom_crop = compute_zoom_crop(res.point, res.bbox, eff_crop, display_size)
            zoom_jpeg, _ = await self._capture_for_crop(runtime, zoom_crop, quality=95)
            total_image_bytes += len(zoom_jpeg)

            if res.source == "local_ocr":
                z_res = locate_target_ocr(zoom_jpeg, desc, crop_rect=zoom_crop, display_size=display_size)
                if z_res.status != "found" or z_res.point is None:
                    return {
                        "ok": False,
                        "status": z_res.status if z_res.status in ("absent", "ambiguous", "unavailable") else "error",
                        "point": None,
                        "screen_point": None,
                        "bbox": None,
                        "source": res.source,
                        "match_count": z_res.match_count,
                        "corroborated": False,
                        "crop_rect": list(eff_crop) if eff_crop else None,
                        "zoom_crop": list(zoom_crop),
                        "image_bytes": total_image_bytes,
                        "planner_calls": planner_calls,
                        "reason": f"corroboration_failed:{z_res.status}",
                    }
                res.point = z_res.point
                res.corroborated = True
            else:
                # Independent multi-view zoomed re-crop passed as corroborate_jpeg to locate_target_checked!
                planner_calls += 1
                z_res = await locate_target_checked(
                    zoom_jpeg,
                    desc,
                    crop_rect=zoom_crop,
                    display_size=display_size,
                    corroborate=False,
                    url=self.corroborate_url or eff_url,
                    model=self.corroborate_model or eff_model,
                    client=self.http_client,
                )
                if z_res.status != "found" or z_res.point is None:
                    return {
                        "ok": False,
                        "status": z_res.status if z_res.status in ("absent", "ambiguous", "unavailable") else "error",
                        "point": None,
                        "screen_point": None,
                        "bbox": None,
                        "source": res.source,
                        "match_count": z_res.match_count,
                        "corroborated": False,
                        "crop_rect": list(eff_crop) if eff_crop else None,
                        "zoom_crop": list(zoom_crop),
                        "image_bytes": total_image_bytes,
                        "planner_calls": planner_calls,
                        "reason": f"corroboration_failed:{z_res.status}",
                    }
                # Refine point to zoomed re-crop center and mark corroborated=True
                res.point = z_res.point
                res.corroborated = True

        screen_pt: list[int] | None = None
        if res.status == "found" and res.point is not None:
            sx = int(round((res.point[0] / 1000.0) * display_size[0]))
            sy = int(round((res.point[1] / 1000.0) * display_size[1]))
            screen_pt = [sx, sy]

        return {
            "ok": res.status == "found" and res.point is not None,
            "status": res.status,
            "point": [round(res.point[0], 2), round(res.point[1], 2)] if res.point is not None else None,
            "screen_point": screen_pt,
            "bbox": list(res.bbox) if res.bbox is not None else None,
            "source": res.source,
            "match_count": res.match_count,
            "corroborated": res.corroborated,
            "crop_rect": list(eff_crop) if eff_crop else None,
            "zoom_crop": list(zoom_crop) if zoom_crop else None,
            "image_bytes": total_image_bytes,
            "planner_calls": planner_calls,
            "reason": res.reason,
        }

    async def execute(self, intent: dict[str, Any], ctx: ActionContext) -> dict[str, Any]:
        if ctx.runtime is None:
            return {"ok": False, "status": "unavailable", "error": "no_runtime", "planner_calls": 0, "image_bytes": 0}

        desc = str(intent.get("visual_target") or intent.get("description") or intent.get("target") or "").strip()
        if not desc:
            return {"ok": False, "status": "unsupported", "error": "no_visual_target", "planner_calls": 0, "image_bytes": 0}

        crop_arg = intent.get("crop_rect")
        crop_rect: tuple[int, int, int, int] | None = (
            (int(crop_arg[0]), int(crop_arg[1]), int(crop_arg[2]), int(crop_arg[3]))
            if isinstance(crop_arg, (list, tuple)) and len(crop_arg) == 4
            else None
        )
        win = intent.get("window") if isinstance(intent.get("window"), dict) else ctx.window
        corroborate = bool(intent.get("corroborate", False))

        loc = await self.locate(
            desc,
            runtime=ctx.runtime,
            window=win,
            crop_rect=crop_rect,
            corroborate=corroborate,
            provider=intent.get("provider"),
            url=intent.get("url"),
            model=intent.get("model"),
            use_ax=bool(intent.get("use_ax", False)),
        )

        # Strict zero-click safety: NEVER click on absent, ambiguous, error, or unavailable!
        if not loc["ok"] or loc["status"] != "found" or loc["screen_point"] is None:
            return {
                "ok": False,
                "status": loc["status"],
                "error": loc["reason"] or f"visual_locate_{loc['status']}",
                "evidence": {
                    "source": loc["source"],
                    "match_count": loc["match_count"],
                    "corroborated": loc["corroborated"],
                },
                "planner_calls": loc["planner_calls"],
                "image_bytes": loc["image_bytes"],
            }

        kind = str(intent.get("type") or "").strip().lower()
        if kind == "locate":
            return {
                "ok": True,
                "status": "verified",
                "evidence": loc,
                "planner_calls": loc["planner_calls"],
                "image_bytes": loc["image_bytes"],
            }

        sx, sy = loc["screen_point"]
        click_res = await ctx.runtime.executor.execute({"type": "click", "x": sx, "y": sy, "coord_space": "screen"})
        if not click_res.get("ok"):
            return {
                "ok": False,
                "status": str(click_res.get("status") or "failed"),
                "error": str(click_res.get("error") or "visual_click_failed"),
                "evidence": loc,
                "planner_calls": loc["planner_calls"],
                "image_bytes": loc["image_bytes"],
            }

        return {
            "ok": True,
            "status": "verified" if loc["corroborated"] else "completed_unverified",
            "evidence": {
                "source": loc["source"],
                "point": loc["point"],
                "screen_point": loc["screen_point"],
                "corroborated": loc["corroborated"],
                "crop_rect": loc["crop_rect"],
                "zoom_crop": loc["zoom_crop"],
            },
            "planner_calls": loc["planner_calls"],
            "image_bytes": loc["image_bytes"],
        }


__all__ = ["VisionPointingAdapter", "compute_zoom_crop", "remap_crop_point", "resolve_window_crop"]
