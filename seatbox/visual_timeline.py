"""Ground relative spoken references against an ephemeral visual history.

A depicted object can move from a large preview to a smaller card in a
list. Match appearance rather than assuming order is preserved. No screen
coordinates or image content survive the current action.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import Any

_COUNTS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
}
_NUMBER = r"(?:[1-9]|" + "|".join(_COUNTS) + ")"
_REFERENCE = re.compile(
    rf"\b(?:(?P<count>{_NUMBER})\s+(?:(?:items?|images?|ones?|slides?|pictures?|steps?|places?)\s+)?)?"
    r"(?P<direction>ago|back(?:wards?)?|earlier|before|previous|prior|last|next|ahead|after|later|forward|"
    r"current|this|that|here|now)\b"
    rf"(?:\s+(?P<count_after>{_NUMBER})\b)?"
)
_NEGATED = re.compile(r"\b(?:not|never|don'?t|ignore|skip(?!\s+(?:ahead|forward|back|to)\b)|except|neither)\b")
_CORRECTION_SEP = re.compile(r"\b(?:actually|instead|rather|sorry|correction|i mean|no|but|wait)\b")


def relative_offset(text: str) -> int | None:
    """Resolve temporal deixis. Later corrections keep the original time anchor."""
    raw = text.lower().replace("’", "'")
    # Normalize common ASR count homophones immediately preceding plural sequence nouns
    # (e.g. fast Whisper decoding "go back two pictures" as "go back to pictures").
    raw = re.sub(r"\b(?:to|too)\s+(?=(?:pictures?|images?|items?|slides?|ones?|steps?|places?)\b)", "two ", raw)
    raw = re.sub(r"\bfor\s+(?=(?:pictures?|images?|items?|slides?|ones?|steps?|places?)\b)", "four ", raw)
    # Split on explicit correction markers (which may overwrite any previous offset) or punctuation
    # (where a bare trailing demonstrative is anaphoric rather than resetting the offset to 0).
    tokens = re.split(r"([,;]+|\b(?:actually|instead|rather|sorry|correction|i mean|no|but|wait)\b)", raw)
    answer = None
    is_correction = False
    for tok in tokens:
        if not tok:
            continue
        if re.fullmatch(r"[,;\s]+", tok):
            continue
        if _CORRECTION_SEP.fullmatch(tok.strip()):
            is_correction = True
            continue
        clause = re.sub(r"[^a-z0-9']+", " ", tok).strip()
        if not clause:
            continue
        if _NEGATED.search(clause):
            answer = None
            is_correction = True
            continue
        matches = list(_REFERENCE.finditer(clause))
        if not matches:
            continue
        # An explicit direction is more precise than a trailing demonstrative,
        # as in "two before this one".
        choices = []
        for m in matches:
            d = m["direction"]
            n = m["count"] or (m["count_after"] if d in ("back", "backward", "backwards", "ahead", "forward", "earlier", "later", "before", "after") else None) or "one"
            count = int(n) if n.isdigit() else _COUNTS[n]
            if d in ("current", "this", "that", "here", "now"):
                choices.append(0)
            elif d in ("next", "ahead", "after", "later", "forward"):
                choices.append(count)
            else:
                choices.append(-count)
        cand = next((v for v in reversed(choices) if v), 0)
        if cand != 0 or answer is None or is_correction:
            answer = cand
        is_correction = False
    return answer


@dataclass(frozen=True, slots=True)
class Tile:
    box: tuple[int, int, int, int]
    signature: Any

    @property
    def area(self) -> int:
        return self.box[2] * self.box[3]

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.box
        return x + w / 2, y + h / 2

    def distance(self, other: Tile) -> float:
        import numpy as np

        return float(np.abs(self.signature - other.signature).mean())


def image_tiles(rgb: Any) -> list[Tile]:
    """Extract image panels from a masked RGB view, merging concentric borders."""
    import cv2
    import numpy as np

    height, width = rgb.shape[:2]
    scale = min(1.0, 720 / max(height, width))
    frame = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 28, 76)
    # Straight edges may be interrupted by the cursor or a badge. Complement
    # edge contours with connected foreground regions for both polarities.
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    contours = [
        c for mask in (edges, binary) for c in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    ]
    candidates = []
    for contour in contours:
        x, y, tw, th = cv2.boundingRect(contour)
        if min(tw, th) < 22 or not 0.004 < tw * th / (w * h) < 0.72:
            continue
        if not 0.28 < tw / th < 3.6 or cv2.contourArea(contour) < 0.88 * tw * th:
            continue
        candidates.append((x, y, tw, th))
    result: list[Tile] = []
    for x, y, tw, th in sorted(candidates, key=lambda c: -c[2] * c[3])[:128]:
        if any(
            abs(x + tw / 2 - a.center[0] * scale) < tw * 0.12
            and abs(y + th / 2 - a.center[1] * scale) < th * 0.12
            and a.area * scale**2 < tw * th * 1.7
            for a in result
        ):
            continue
        mx, my = max(1, round(tw * 0.07)), max(1, round(th * 0.09))
        interior = frame[y + my : y + th - my, x + mx : x + tw - mx]
        sample = cv2.resize(interior, (40, 30), interpolation=cv2.INTER_AREA).astype(np.float32)
        if float(sample.std(axis=(0, 1)).mean()) < 11.0:
            continue
        result.append(
            Tile(
                (round(x / scale), round(y / scale), round(tw / scale), round(th / scale)),
                sample,
            )
        )
    return result


@dataclass(slots=True)
class Exposure:
    start: float
    end: float
    tile: Tile
    observations: int = 1


@dataclass(frozen=True, slots=True)
class Selection:
    point: tuple[float, float]
    distance: float
    margin: float
    offset: int


class VisualTimeline:
    """Observe single previews then locate one in a subsequent group of peers."""

    def __init__(self, *, retention_s: float = 45.0):
        self.history: deque[Exposure] = deque(maxlen=96)
        self.retention_s = retention_s
        self.anchor: float | None = None
        self.offset: int | None = None
        self.pending: Selection | None = None
        self.last_choice = -float("inf")
        self.last_speech = -float("inf")
        self.last_onset = -float("inf")
        self.last_group = -float("inf")

    def hear(self, text: str, onset: float, received: float) -> None:
        if onset <= self.last_choice:
            return
        new_turn = self.anchor is None or self.anchor < self.last_group < onset
        if new_turn:
            self.anchor = onset
            self.offset = None
        continuation = not new_turn and (onset - self.last_onset) <= 2.8
        self.last_speech = received
        self.last_onset = onset
        low = text.lower()
        has_correction = bool(_CORRECTION_SEP.search(low))
        if _NEGATED.search(low):
            self.offset = None
        offset = relative_offset(text)
        if offset is not None:
            if offset != 0 or self.offset is None or has_correction or not continuation:
                self.offset = offset
        self.pending = None

    def clear(self, now: float) -> None:
        self.last_choice = now
        self.history.clear()
        self.anchor = self.pending = self.offset = None
        self.last_onset = -float("inf")

    def reference(self) -> Tile | None:
        if self.anchor is None or self.offset is None:
            return None
        stable = [e for e in self.history if e.observations > 1]
        eligible = [i for i, e in enumerate(stable) if e.start <= self.anchor + 0.035]
        if not eligible:
            return None
        index = eligible[-1]
        if self.anchor - stable[index].end > 0.35:
            return None
        target = index + self.offset
        return stable[target].tile if 0 <= target < len(stable) else None

    def update(self, rgb: Any, now: float) -> Selection | None:
        tiles = image_tiles(rgb)
        while self.history and self.history[0].end < now - self.retention_s:
            self.history.popleft()
        if self.anchor is not None and now - self.anchor > self.retention_s:
            self.clear(now)
        if not tiles:
            self.pending = None
            return None
        first = tiles[0]
        group = [
            t
            for t in tiles
            if t.area >= 0.72 * first.area
            and abs(t.box[2] / first.box[2] - 1) < 0.19
            and abs(t.box[3] / first.box[3] - 1) < 0.19
        ]
        if len(group) == 1:
            self.pending = None
            if self.history and first.distance(self.history[-1].tile) < 10 and now - self.history[-1].end < 0.45:
                self.history[-1].end = now
                self.history[-1].observations += 1
            else:
                self.history.append(Exposure(now, now, first))
            return None
        self.last_group = now
        ref = self.reference()
        if ref is None or now < self.last_speech + 0.15:
            return None
        ranked = sorted((ref.distance(tile), i) for i, tile in enumerate(group))
        error, idx = ranked[0]
        margin = ranked[1][0] - error
        if error > 26 or margin < max(1.2, error * 0.18):
            self.pending = None
            return None
        x, y = group[idx].center
        h, w = rgb.shape[:2]
        hit = Selection((1000 * x / w, 1000 * y / h), error, margin, int(self.offset or 0))
        prev, self.pending = self.pending, hit
        if prev and max(abs(a - b) for a, b in zip(prev.point, hit.point, strict=True)) < 15:
            return hit
        return None
