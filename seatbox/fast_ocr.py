"""In-process libtesseract.so.5 fast whole-screen OCR index (~18 ms/frame, zero subprocess spawn)."""
from __future__ import annotations
import logging

import atexit
import ctypes
import ctypes.util
import glob
import io
import re
import threading
import weakref
from dataclasses import dataclass
from typing import Any

from .pointing import PointingResult

_log = logging.getLogger(__name__)

_UI_ROLE_SUFFIXES = frozenset({
    "checkbox", "check", "box", "button", "btn", "link", "tab",
    "field", "input", "toggle", "switch", "option", "item", "menu", "row",
})

# Targets describing pure icons/graphics (no visible text label) skip OCR -> go straight to VLM
_VISUAL_ONLY_HINTS_RE = re.compile(
    r"\b(?:icon|glyph|svg|avatar|logo|thumbnail|magnifying\s+glass|gear|cog|wrench|trash\s+can|"
    r"star\s+icon|bookmark\s+icon|hamburger|three\s+dots|kebab|chevron|caret|arrow\s+icon)\b",
    re.IGNORECASE,
)


def is_visual_only_target(label: str) -> bool:
    """Return True if a target description clearly refers to a text-free icon/glyph (skip OCR)."""
    s = str(label or "").strip()
    if not s:
        return True
    if '"' in s or "'" in s:
        return False
    return bool(_VISUAL_ONLY_HINTS_RE.search(s))


@dataclass
class OCRWord:
    line_key: tuple[int, int, int]
    word: str
    x1: int
    y1: int
    x2: int
    y2: int


def _find_libtesseract() -> str | None:
    found = ctypes.util.find_library("tesseract")
    if found:
        return found
    for pattern in ("/usr/lib/libtesseract.so.5*", "/usr/lib64/libtesseract.so.5*", "/usr/lib/x86_64-linux-gnu/libtesseract.so.5*"):
        hits = sorted(glob.glob(pattern))
        if hits:
            return hits[0]
    return None


def _normalize_tokens(text: str, *, strip_role_suffix: bool = False) -> list[str]:
    toks = [t for t in re.findall(r"[a-z0-9&]+", text.lower()) if t]
    if strip_role_suffix and len(toks) > 1:
        if toks[-1] in _UI_ROLE_SUFFIXES:
            toks = toks[:-1]
        elif toks[0] in ("start", "play", "begin", "continue", "retry", "next") and toks[-1] in (
            "game", "round", "quiz", "level", "task", "challenge",
        ):
            toks = toks[:-1]
    return toks


def _parse_tsv_words(tsv: str) -> list[OCRWord]:
    words: list[OCRWord] = []
    for ln in tsv.splitlines():
        cols = ln.split("\t")
        if len(cols) < 12:
            continue
        raw = cols[11].strip()
        if not raw:
            continue
        toks = _normalize_tokens(raw)
        if not toks:
            continue
        try:
            line_key = (int(cols[2]), int(cols[3]), int(cols[4]))
            x = int(cols[6])
            y = int(cols[7])
            bw = int(cols[8])
            bh = int(cols[9])
        except ValueError:
            continue
        if bw > 0 and bh > 0:
            for tok in toks:
                words.append(OCRWord(line_key=line_key, word=tok, x1=x, y1=y, x2=x + bw, y2=y + bh))
    return words


def _is_isolated_span(words: list[OCRWord], start_idx: int, n_tok: int) -> bool:
    span = words[start_idx : start_idx + n_tok]
    line_key = span[0].line_key
    x1 = min(w.x1 for w in span)
    x2 = max(w.x2 for w in span)
    y1 = min(w.y1 for w in span)
    y2 = max(w.y2 for w in span)
    sh = max(1, y2 - y1)
    gap_thresh = max(20, int(sh * 1.15))
    for j, w in enumerate(words):
        if start_idx <= j < start_idx + n_tok:
            continue
        if w.line_key == line_key:
            # Ignore 1-char checkbox/bullet/radio glyph artifacts (e.g. '☐' misread as '7'/'b'/'o') next to a control label
            if len(w.word) == 1 and (w.x2 - w.x1) <= max(18, int(sh * 1.4)):
                continue
            # Neighboring word on the same line within normal word-spacing distance -> prose, not isolated control
            if w.x2 <= x1 and (x1 - w.x2) < gap_thresh:
                return False
            if w.x1 >= x2 and (w.x1 - x2) < gap_thresh:
                return False
        elif n_tok == 1 and len(w.word) >= 2:
            # Reject single-word hits sitting inside a vertically wrapped paragraph block
            wh = max(1, w.y2 - w.y1)
            if min(x2, w.x2) + 32 > max(x1, w.x1):
                v_gap_limit = max(sh, wh) * 1.45
                if (0 <= y1 - w.y2 <= v_gap_limit) or (0 <= w.y1 - y2 <= v_gap_limit):
                    return False
    return True


def _ocr_fold(tok: str) -> str:
    """Fold classic Tesseract 15px sans-serif homoglyphs (l/1 -> i, 0 -> o)."""
    return tok.replace("l", "i").replace("1", "i").replace("0", "o")


def _cursor_occluded_tok(ocr_tok: str, target_tok: str) -> bool:
    """Allow a 1-char leading/trailing drop (e.g. cursor hiding 'd' in 'done' -> 'one')."""
    if len(target_tok) < 4 or len(ocr_tok) != len(target_tok) - 1:
        return False
    return target_tok[1:] == ocr_tok or target_tok[:-1] == ocr_tok


def _token_matches(ocr_tok: str, target_tok: str, *, allow_fuzzy: bool = False, allow_occluded: bool = False) -> bool:
    if ocr_tok == target_tok:
        return True
    if len(target_tok) >= 4 and _ocr_fold(ocr_tok) == _ocr_fold(target_tok):
        return True
    if allow_fuzzy and len(target_tok) >= 5 and len(ocr_tok) == len(target_tok):
        diffs = sum(1 for a, b in zip(ocr_tok, target_tok, strict=True) if a != b)
        if diffs == 1:
            return True
    if allow_occluded and _cursor_occluded_tok(ocr_tok, target_tok):
        return True
    return False


def _match_phrase(
    words: list[OCRWord],
    target_tokens: list[str],
    iw: int,
    ih: int,
    *,
    require_isolated_single: bool = False,
) -> PointingResult | None:
    if not target_tokens or not words:
        return None
    n_tok = len(target_tokens)
    for allow_fuzzy in (False, True):
        hits: list[tuple[int, int, int, int, bool]] = []
        for i in range(len(words) - n_tok + 1):
            span = words[i : i + n_tok]
            if n_tok > 1 and any(w.line_key != span[0].line_key for w in span[1:]):
                continue
            if all(
                _token_matches(
                    w.word,
                    t,
                    allow_fuzzy=allow_fuzzy,
                    allow_occluded=(allow_fuzzy and n_tok >= 2),
                )
                for w, t in zip(span, target_tokens, strict=True)
            ):
                x1 = min(w.x1 for w in span)
                y1 = min(w.y1 for w in span)
                x2 = max(w.x2 for w in span)
                y2 = max(w.y2 for w in span)
                hits.append((x1, y1, x2, y2, _is_isolated_span(words, i, n_tok)))

        # Deduplicate near-identical boxes
        dedup: list[tuple[int, int, int, int, bool]] = []
        for b in hits:
            cx, cy = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
            if not any(abs(cx - (d[0] + d[2]) * 0.5) < 16 and abs(cy - (d[1] + d[3]) * 0.5) < 16 for d in dedup):
                dedup.append(b)

        if len(dedup) > 1:
            isolated = [b for b in dedup if b[4]]
            if len(isolated) == 1:
                dedup = isolated

        if len(dedup) == 1:
            x1, y1, x2, y2, is_iso = dedup[0]
            if require_isolated_single and n_tok == 1 and not is_iso:
                return None
            pad_x = max(8, int((x2 - x1) * 0.08))
            pad_y = max(6, int((y2 - y1) * 0.25))
            bx1 = max(0.0, (x1 - pad_x) / iw * 1000.0)
            by1 = max(0.0, (y1 - pad_y) / ih * 1000.0)
            bx2 = min(1000.0, (x2 + pad_x) / iw * 1000.0)
            by2 = min(1000.0, (y2 + pad_y) / ih * 1000.0)
            return PointingResult(
                status="found",
                point=((bx1 + bx2) * 0.5, (by1 + by2) * 0.5),
                bbox=(bx1, by1, bx2, by2),
                source="fast_ocr",
                match_count=1,
            )
        if len(dedup) > 1:
            return None
    return None


class FastOCR:
    """Warm in-process libtesseract.so.5 handle (~18 ms/frame for all UI text at once)."""

    def __init__(self, lang: bytes = b"eng") -> None:
        self._lock = threading.Lock()
        self._lib: Any = None
        self._api: Any = None
        self._available = False
        lib_path = _find_libtesseract()
        if not lib_path:
            return
        try:
            lib = ctypes.CDLL(lib_path)
            lib.TessBaseAPICreate.restype = ctypes.c_void_p
            lib.TessBaseAPIInit3.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
            lib.TessBaseAPIInit3.restype = ctypes.c_int
            lib.TessBaseAPISetPageSegMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.TessBaseAPISetImage.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
            ]
            lib.TessBaseAPISetSourceResolution.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.TessBaseAPIGetTsvText.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.TessBaseAPIGetTsvText.restype = ctypes.c_void_p
            lib.TessDeleteText.argtypes = [ctypes.c_void_p]
            lib.TessBaseAPIEnd.argtypes = [ctypes.c_void_p]
            lib.TessBaseAPIDelete.argtypes = [ctypes.c_void_p]

            api = lib.TessBaseAPICreate()
            if api and lib.TessBaseAPIInit3(api, None, lang) == 0:
                lib.TessBaseAPISetPageSegMode(api, 11)  # PSM_SPARSE_TEXT
                self._lib = lib
                self._api = api
                self._available = True
                self._finalizer = weakref.finalize(self, _tess_cleanup, lib, api)
        except (OSError, AttributeError, ctypes.ArgumentError, TypeError, ValueError) as exc:
            _log.debug("FastOCR initialization failed: %s", exc)
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def _scan_gray_bytes(self, data: bytes, w: int, h: int) -> list[OCRWord]:
        if not self._available or w <= 0 or h <= 0:
            return []
        with self._lock:
            if not self._available or self._api is None:
                return []
            self._lib.TessBaseAPISetImage(self._api, ctypes.c_char_p(data), w, h, 1, w)
            self._lib.TessBaseAPISetSourceResolution(self._api, 96)
            ptr = self._lib.TessBaseAPIGetTsvText(self._api, 0)
            if not ptr:
                return []
            try:
                tsv = ctypes.string_at(ptr).decode("utf-8", errors="ignore")
            finally:
                self._lib.TessDeleteText(ptr)
        return _parse_tsv_words(tsv)

    def locate_targets(
        self,
        jpeg_bytes: bytes,
        targets: list[str],
        *,
        require_isolated_single: bool = True,
    ) -> list[PointingResult | None]:
        """Locate labels with warm in-process OCR, retrying only unresolved targets."""
        if not self._available or not targets:
            return [None for _ in targets]
        # Short-circuit pure visual/icon targets immediately so we never waste 250ms OCR before VLM
        text_indices = [i for i, t in enumerate(targets) if not is_visual_only_target(t)]
        if not text_indices:
            return [None for _ in targets]
        try:
            from PIL import Image, ImageFilter, ImageOps, ImageStat
        except ImportError:
            return [None for _ in targets]

        img = Image.open(io.BytesIO(jpeg_bytes)).convert("L")
        iw, ih = max(1, img.width), max(1, img.height)
        is_dark = float(ImageStat.Stat(img).mean[0]) < 128.0
        inv_img = ImageOps.invert(img)
        first_img = inv_img if is_dark else img

        out: list[PointingResult | None] = [None] * len(targets)
        token_sets = [_normalize_tokens(t, strip_role_suffix=True) for t in targets]

        words1 = self._scan_gray_bytes(first_img.tobytes(), iw, ih)

        def _match_q(words: list[OCRWord], toks: list[str], w_px: int = iw, h_px: int = ih) -> PointingResult | None:
            hit = _match_phrase(words, toks, w_px, h_px, require_isolated_single=require_isolated_single)
            if (
                hit is None
                and len(toks) >= 2
                and toks[0] in ("start", "play", "begin", "continue", "retry")
            ):
                hit = _match_phrase(words, [toks[0]], w_px, h_px, require_isolated_single=True)
            return hit

        for i in text_indices:
            out[i] = _match_q(words1, token_sets[i])

        # White lettering over coloured gradients often merges with the button.
        # Isolate highlights before the expensive 2x pass. Thresholding can erase
        # neighbours, so reject hits the original scan places inside a sentence.
        if is_dark and any(out[i] is None for i in text_indices):
            highlights = img.point(lambda p: 0 if p >= 218 else 255)
            words = self._scan_gray_bytes(highlights.tobytes(), iw, ih)
            for i in text_indices:
                if out[i] is not None:
                    continue
                hit = _match_q(words, token_sets[i])
                if hit is None or hit.point is None:
                    continue
                px, py = hit.point[0] * iw / 1000, hit.point[1] * ih / 1000
                if require_isolated_single and len(token_sets[i]) == 1 and any(
                    w.x1 <= px <= w.x2 and w.y1 <= py <= w.y2 and not _is_isolated_span(words1, n, 1)
                    for n, w in enumerate(words1)
                ):
                    continue
                out[i] = hit

        # White lettering inside a small dark translucent pill over a bright gradient button
        # (e.g. frosted labels on orange/cyan buttons) merges in global thresholds.
        if is_dark and any(out[i] is None for i in text_indices):
            try:
                import numpy as _np

                p_arr = _np.asarray(img, dtype=_np.int16)
                b3_arr = _np.asarray(img.filter(ImageFilter.BoxBlur(radius=3)), dtype=_np.int16)
                b4_arr = _np.asarray(img.filter(ImageFilter.BoxBlur(radius=4)), dtype=_np.int16)
                pill_masks = (
                    (p_arr >= 220) & (b3_arr < 205),
                    (p_arr >= 200) & ((p_arr - b4_arr) >= 35),
                )
                for pm in pill_masks:
                    if not any(out[i] is None for i in text_indices):
                        break
                    pill_arr = _np.where(pm, 0, 255).astype(_np.uint8)
                    words_pill = self._scan_gray_bytes(pill_arr.tobytes(), iw, ih)
                    for i in text_indices:
                        if out[i] is not None:
                            continue
                        hit = _match_q(words_pill, token_sets[i])
                        if hit is None or hit.point is None:
                            continue
                        px, py = hit.point[0] * iw / 1000, hit.point[1] * ih / 1000
                        if require_isolated_single and len(token_sets[i]) == 1 and any(
                            len(w.word) >= 2
                            and w.x1 <= px <= w.x2
                            and w.y1 <= py <= w.y2
                            and not _is_isolated_span(words1, n, 1)
                            for n, w in enumerate(words1)
                        ):
                            continue
                        out[i] = hit
            except (ImportError, OSError, ValueError, TypeError, RuntimeError, ctypes.ArgumentError) as exc:
                _log.debug("FastOCR pill mask fallback failed: %s", exc)

        # If any text targets were missed on 1x (common for 9-11px UI text like 3-letter acronyms on scaled captures),
        # retry on a 2x upscaled grayscale pass before paying for slow VLM fallback.
        if any(out[i] is None for i in text_indices) and max(iw, ih) <= 1600:
            up_w, up_h = iw * 2, ih * 2
            up_img = first_img.resize((up_w, up_h), Image.Resampling.BILINEAR)
            words_up = self._scan_gray_bytes(up_img.tobytes(), up_w, up_h)
            for i in text_indices:
                if out[i] is None:
                    out[i] = _match_q(words_up, token_sets[i], up_w, up_h)

        # Only run opposite-polarity pass if a text-labeled target was missed (e.g. bright button on dark UI)
        if any(out[i] is None for i in text_indices):
            blur = img.filter(ImageFilter.BoxBlur(radius=9))
            if is_dark:
                mask = blur.point(lambda p: 255 if p > 110 else 0)
                second_raw = Image.new("L", (iw, ih), 255)
                second_raw.paste(img, mask=mask)
            else:
                mask = blur.point(lambda p: 255 if p < 115 else 0)
                second_raw = Image.new("L", (iw, ih), 255)
                second_raw.paste(inv_img, mask=mask)
            if ImageStat.Stat(mask).mean[0] >= 0.5:
                second_img = second_raw.point(lambda p: 0 if p < 128 else 255) if is_dark else second_raw
                words2 = self._scan_gray_bytes(second_img.tobytes(), iw, ih)
                for i in text_indices:
                    if out[i] is None:
                        out[i] = _match_q(words2, token_sets[i])
                # Retry unthresholded bright-button mask when hard binarization dropped a mid-tone gradient pill
                if is_dark and any(out[i] is None for i in text_indices):
                    words2_soft = self._scan_gray_bytes(second_raw.tobytes(), iw, ih)
                    for i in text_indices:
                        if out[i] is None:
                            out[i] = _match_q(words2_soft, token_sets[i])

        return out

    def extract_text(self, jpeg_bytes: bytes) -> str:
        """Return plain whitespace-joined OCR tokens from a JPEG frame/crop (auto-handles dark/light polarity)."""
        if not self._available or not jpeg_bytes:
            return ""
        try:
            from PIL import Image, ImageOps, ImageStat
        except ImportError:
            return ""
        img = Image.open(io.BytesIO(jpeg_bytes)).convert("L")
        iw, ih = max(1, img.width), max(1, img.height)
        is_dark = float(ImageStat.Stat(img).mean[0]) < 128.0
        gray = ImageOps.invert(img) if is_dark else img
        if max(iw, ih) < 320:
            scale = 3 if max(iw, ih) <= 200 else 2
            iw, ih = iw * scale, ih * scale
            gray = gray.resize((iw, ih), Image.Resampling.BICUBIC)
        words = self._scan_gray_bytes(gray.tobytes(), iw, ih)
        return " ".join(w.word for w in words)

    def close(self) -> None:
        with self._lock:
            self._available = False
            self._api = None
            fin = getattr(self, "_finalizer", None)
            if fin is not None and fin.alive:
                fin()


def _tess_cleanup(lib: Any, api: Any) -> None:
    try:
        lib.TessBaseAPIEnd(api)
        lib.TessBaseAPIDelete(api)
    except (OSError, AttributeError, ctypes.ArgumentError, TypeError, ValueError) as exc:
        _log.debug("FastOCR cleanup failed: %s", exc)


_GLOBAL_OCR: FastOCR | None = None
_GLOBAL_OCR_LOCK = threading.Lock()


def get_fast_ocr() -> FastOCR:
    global _GLOBAL_OCR
    with _GLOBAL_OCR_LOCK:
        if _GLOBAL_OCR is None:
            _GLOBAL_OCR = FastOCR()
            atexit.register(_GLOBAL_OCR.close)
        return _GLOBAL_OCR
