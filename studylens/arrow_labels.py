"""Arrow labels: text written along an arrow (yes/no, Query, task, evaporation) names what the arrow means.

Without this step every OCR text that is not the title becomes a part, so "Query" on the arrow
User -> Agent Harness became a part of its own, and the arrow's end could attach to it instead of to
Agent Harness. Here a text becomes the arrow's label (its relation) when all of these hold:

  * it has no outline and no picture of its own (a part's name next to its drawing is never taken),
  * it is short (at most MAX_WORDS words),
  * it lies close to the arrow's shape (within NEAR_FRAC of the image's longer side),
  * it sits along the middle of the arrow, not at either end: its centre projects onto the arrow's
    tail-to-head line between MID_LO and MID_HI, and it does not touch either end.

Each text goes to the arrow it is closest to, and each arrow keeps at most one label (the closest).
No AI: geometry only. ARROW_LABELS=0 turns the step off (the frozen Phase 3 behaviour).
"""

from __future__ import annotations

import math
import os

from .arrows import _dist_to_box, arrow_ends

NEAR_FRAC = 0.035  # how close the text's box must be to the arrow's pixels (x the image's longer side)
END_FRAC = 0.02  # how far the text's box must stay from both ends of the arrow
MID_LO, MID_HI = 0.12, 0.88  # where along the arrow (0 = one end, 1 = the other) the text's centre may sit
MIN_LEN_FRAC = 0.05  # arrows shorter than this carry no label
MAX_WORDS, MAX_CHARS = 4, 32


def enabled() -> bool:
    return os.environ.get("ARROW_LABELS", "1") != "0"


def _box_dist(points, box) -> float:
    return min(_dist_to_box(p, box) for p in points)


def _along(c, p, q) -> float:
    vx, vy = q[0] - p[0], q[1] - p[1]
    n = vx * vx + vy * vy
    return ((c[0] - p[0]) * vx + (c[1] - p[1]) * vy) / n if n else 0.0


def is_label_text(text: str) -> bool:
    t = text.strip()
    return bool(t) and len(t) <= MAX_CHARS and len(t.split()) <= MAX_WORDS


def find_arrow_labels(arrows: list[dict], candidates: dict[int, tuple[str, list[float]]],
                      size: tuple[int, int]) -> dict[int, int]:
    """``candidates``: {part index: (label, label box)} for parts with no outline and no picture.
    Returns {part index: arrow index} for the parts that are arrow labels."""
    L = max(size)
    geo = []
    for a in arrows:
        ends = arrow_ends(a["points"])
        pts = a["points"] if len(a["points"]) <= 300 else a["points"][:: math.ceil(len(a["points"]) / 300)]
        geo.append((ends, pts))
    best: dict[int, tuple[float, int]] = {}  # part -> (distance, arrow)
    for k, (label, box) in candidates.items():
        if not is_label_text(label):
            continue
        c = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        for i, (ends, pts) in enumerate(geo):
            if not ends or math.dist(*ends) < MIN_LEN_FRAC * L:
                continue
            p, q = ends
            if min(_dist_to_box(p, box), _dist_to_box(q, box)) < END_FRAC * L:
                continue
            if not MID_LO <= _along(c, p, q) <= MID_HI:
                continue
            d = _box_dist(pts, box)
            if d <= NEAR_FRAC * L and (k not in best or d < best[k][0]):
                best[k] = (d, i)
    per_arrow: dict[int, tuple[float, int]] = {}  # arrow -> (distance, part)
    for k, (d, i) in best.items():
        if i not in per_arrow or d < per_arrow[i][0]:
            per_arrow[i] = (d, k)
    return {k: i for i, (_, k) in per_arrow.items()}
