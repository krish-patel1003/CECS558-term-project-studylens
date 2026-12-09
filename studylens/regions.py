"""Deterministic region finding (no AI): the shape that encloses a label.

In flowcharts and architecture diagrams a label usually sits inside a box, circle or cylinder. From
the label's OCR box we cast rays outward (left, right, up, down; several rays per side) on a
binarised image and stop at the first dark pixel run, i.e. the shape's border. If borders are
found on all four sides, within a size limit, and the rays on each side agree, the enclosing box
is returned. Otherwise ``None``: the label is not inside a closed shape (e.g. an anatomy label
connected to a part by a leader line), and the caller must locate the part another way.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def binarise(image: Image.Image, threshold: int = 140) -> np.ndarray:
    """True where the pixel is dark (ink)."""
    return np.asarray(image.convert("L")) < threshold


def _first_ink(line: np.ndarray, skip: int) -> int | None:
    """Index of the first ink pixel after ``skip`` pixels; None if there is none."""
    idx = np.flatnonzero(line[skip:])
    return int(idx[0]) + skip if idx.size else None


def enclosing_box(ink: np.ndarray, box: list[float], max_grow: float = 4.0, pad: int = 3,
                  agree_px: int = 6) -> list[float] | None:
    """Box of the closed shape around the text ``box``, or None (see module docstring).

    Tries rays that start at the text's edges; if the text overflows its shape (long labels in tight
    boxes), falls back to rays along the rows just above / below the text, starting from its centre.
    """
    b = _enclosing_box_edges(ink, box, max_grow, pad, agree_px)
    return b if b is not None else _enclosing_box_centre(ink, box, max_grow, agree_px)


def _enclosing_box_centre(ink: np.ndarray, box: list[float], max_grow: float, agree_px: int) -> list[float] | None:
    h, w = ink.shape
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    tw, th = max(1, x2 - x1), max(1, y2 - y1)
    cx = (x1 + x2) // 2
    reach_x, reach_y = int(tw * max_grow + 60), int(th * max_grow + 60)
    rows = [y for y in (y1 - 4, y1 - 7, y2 + 4, y2 + 7) if 0 <= y < h]
    if len(rows) < 2:
        return None
    left, right = [], []
    for y in rows:
        lft = ink[y, max(0, cx - reach_x): cx][::-1]
        rgt = ink[y, cx: min(w, cx + reach_x)]
        li, ri = np.flatnonzero(lft), np.flatnonzero(rgt)
        if not li.size or not ri.size:
            return None
        left.append(cx - int(li[0]))
        right.append(cx + int(ri[0]))
    if max(left) - min(left) > agree_px or max(right) - min(right) > agree_px:
        return None
    bx1, bx2 = float(np.median(left)), float(np.median(right))
    if bx2 - bx1 < 0.6 * tw:  # hit something narrower than the text: not its enclosing shape
        return None
    cols = [int(bx1 + (bx2 - bx1) * f) for f in (0.3, 0.5, 0.7)]
    up = [_first_ink(ink[max(0, y1 - 3 - reach_y): max(0, y1 - 3), c][::-1], 0) for c in cols]
    down = [_first_ink(ink[min(h, y2 + 3): min(h, y2 + 3 + reach_y), c], 0) for c in cols]
    if any(v is None for v in up + down) or max(up) - min(up) > agree_px or max(down) - min(down) > agree_px:
        return None
    return [bx1, y1 - 3 - float(np.median(up)), bx2, y2 + 3 + float(np.median(down))]


def _enclosing_box_edges(ink: np.ndarray, box: list[float], max_grow: float, pad: int,
                         agree_px: int) -> list[float] | None:
    """Box of the closed shape around the text ``box`` [x1, y1, x2, y2], or None.

    ``max_grow``: the shape may be at most this many times the text size (+ 60 px) on each axis.
    ``agree_px``: the rays on one side must hit the border within this many pixels of each other.
    """
    h, w = ink.shape
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    tw, th = x2 - x1, y2 - y1
    reach_x, reach_y = int(tw * max_grow + 60), int(th * max_grow + 60)
    ys = [y1 + th // 4, (y1 + y2) // 2, y2 - th // 4]
    xs = [x1 + tw // 4, (x1 + x2) // 2, x2 - tw // 4]
    sides = {}
    # left / right: scan rows outward from the text box
    left = [_first_ink(ink[y, max(0, x1 - pad - reach_x): max(0, x1 - pad)][::-1], 0) for y in ys]
    right = [_first_ink(ink[y, min(w, x2 + pad): min(w, x2 + pad + reach_x)], 0) for y in ys]
    up = [_first_ink(ink[max(0, y1 - pad - reach_y): max(0, y1 - pad), x][::-1], 0) for x in xs]
    down = [_first_ink(ink[min(h, y2 + pad): min(h, y2 + pad + reach_y), x], 0) for x in xs]
    for name, hits in (("l", left), ("r", right), ("u", up), ("d", down)):
        if any(v is None for v in hits) or max(hits) - min(hits) > agree_px:
            return None
        sides[name] = float(np.median(hits))
    bx1 = x1 - pad - sides["l"]
    bx2 = x2 + pad + sides["r"]
    by1 = y1 - pad - sides["u"]
    by2 = y2 + pad + sides["d"]
    # the found border must look like a line along the side, not a stray mark: check ink coverage
    def coverage(a: np.ndarray) -> float:
        return float(a.mean()) if a.size else 0.0
    xl, xr, yt, yb = int(bx1), int(min(w - 1, bx2)), int(by1), int(min(h - 1, by2))
    span_y = slice(int(by1 + (by2 - by1) * 0.2), int(by2 - (by2 - by1) * 0.2) + 1)
    span_x = slice(int(bx1 + (bx2 - bx1) * 0.2), int(bx2 - (bx2 - bx1) * 0.2) + 1)
    cov = min(coverage(ink[span_y, max(0, xl - 1): xl + 2].any(axis=1)), coverage(ink[span_y, max(0, xr - 1): xr + 2].any(axis=1)),
              coverage(ink[max(0, yt - 1): yt + 2, span_x].any(axis=0)), coverage(ink[max(0, yb - 1): yb + 2, span_x].any(axis=0)))
    if cov < 0.6:
        return None
    return [bx1, by1, bx2, by2]


def leader_tip(ink: np.ndarray, box: list[float], ring: tuple[int, int] = (2, 14), min_len: int = 15,
               max_len: int | None = None) -> tuple[float, float] | None:
    """Follow a leader line that starts next to a label and return the point where it ends.

    Anatomy-style diagrams connect a label to its part with a thin line. Ink pixels in a thin ring
    just outside the label box are line candidates; from each, we walk away from the label along the
    line's direction, re-centring on the ink at every step (lines may be slightly slanted), until the
    ink stops. The longest walk wins; its end point is the tip (the part being labelled).
    Returns None if no line of at least ``min_len`` pixels leaves the label.
    """
    h, w = ink.shape
    x1, y1, x2, y2 = (float(v) for v in box)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    max_len = max_len or int(0.6 * (h ** 2 + w ** 2) ** 0.5)
    r0, r1 = ring
    X1, Y1, X2, Y2 = int(max(0, x1 - r1)), int(max(0, y1 - r1)), int(min(w - 1, x2 + r1)), int(min(h - 1, y2 + r1))
    sub = ink[Y1:Y2 + 1, X1:X2 + 1]
    ys, xs = np.nonzero(sub)
    xs, ys = xs + X1, ys + Y1
    # ring: outside the box by at least r0 pixels on some axis
    dx_out = np.maximum(x1 - xs, xs - x2)
    dy_out = np.maximum(y1 - ys, ys - y2)
    out = np.maximum(dx_out, dy_out)
    sel = (out >= r0) & (out <= r1)
    if not sel.any():
        return None
    seeds = list(zip(xs[sel].tolist(), ys[sel].tolist()))
    # thin the seeds: one per 4x4 cell
    seen, uniq = set(), []
    for sx, sy in seeds:
        k = (sx // 4, sy // 4)
        if k not in seen:
            seen.add(k)
            uniq.append((sx, sy))
    best, best_score = None, 0.0
    for sx, sy in uniq[:60]:
        vx, vy = sx - cx, sy - cy
        n = (vx * vx + vy * vy) ** 0.5 or 1.0
        vx, vy = vx / n, vy / n
        px, py, length, misses = float(sx), float(sy), 0, 0
        widths: list[int] = []
        while length < max_len and misses < 3:
            nx_, ny_ = px + vx * 2, py + vy * 2
            found = []
            for o in range(-4, 5):
                qx, qy = int(round(nx_ - vy * o)), int(round(ny_ + vx * o))
                if 0 <= qx < w and 0 <= qy < h and ink[qy, qx]:
                    found.append((qx, qy))
            if found:
                mx = sum(f[0] for f in found) / len(found)
                my = sum(f[1] for f in found) / len(found)
                # the line meets the drawing where the ink suddenly gets wider: stop there
                if len(widths) >= 4 and len(found) > 2 * (sum(widths[-4:]) / 4) + 1:
                    px, py = mx, my
                    break
                widths.append(len(found))
                dvx, dvy = mx - px, my - py
                dn = (dvx * dvx + dvy * dvy) ** 0.5 or 1.0
                vx, vy = 0.85 * vx + 0.15 * dvx / dn, 0.85 * vy + 0.15 * dvy / dn
                vn = (vx * vx + vy * vy) ** 0.5 or 1.0
                vx, vy = vx / vn, vy / vn
                px, py, misses = mx, my, 0
            else:
                px, py, misses = nx_, ny_, misses + 1
            length += 2
        if length < min_len:
            continue
        straight = (((px - sx) ** 2 + (py - sy) ** 2) ** 0.5) / max(length, 1)
        score = length * straight ** 4  # leader lines are long AND straight; outlines curve
        if score > best_score:
            best, best_score = (px, py), score
    return best


# ---------------------------------------------------------------------------------------------------
# Picture regions (Phase 3). In food webs, life cycles and many science diagrams a part is a DRAWING
# with its label beside it, and arrows point at the drawing, not at the label. A label that is not
# inside a closed shape gets the drawing nearest to it: the ink left after removing all text and all
# detected arrows is split into connected pieces, each piece is given to the nearest such label within
# reach, and a label's region is the box around its pieces. No model is used.
# ---------------------------------------------------------------------------------------------------

PIC_REACH_FRAC = 0.06  # a piece farther than this from every label (x the image's longer side) is ignored
PIC_MIN_AREA_FRAC = 0.0005  # pieces whose box is smaller than this fraction of the image are noise
PIC_MAX_SIDE_FRAC = 0.6  # pieces wider or taller than this fraction of the image (frames, backgrounds) are ignored
PIC_CLOSE_PX = 1  # morphological closing radius, so a drawing with small gaps stays one piece
PIC_RATIO = 0.35  # a piece goes to its nearest label only if that gap <= PIC_RATIO x the gap to the next label
PIC_KEEP = "all"  # "all": a label's region covers all its pieces | "largest": only its largest piece


def _box_gap(a, b) -> float:
    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)
    return float(np.hypot(dx, dy))


def picture_regions(ink: np.ndarray, label_boxes: dict[str, list[float]], text_boxes: list[list[float]],
                    erase: np.ndarray | None = None, shapes: list[list[float]] | None = None) -> dict[str, list[float]]:
    """Region (x0, y0, x1, y1) of the drawing each label names, for the labels in ``label_boxes``
    (id -> label box; pass only labels that are NOT inside a shape). ``text_boxes``: every OCR box (text
    is erased first). ``erase``: optional bool mask of arrow pixels to remove (arrows would otherwise
    join every drawing into one piece). ``shapes``: regions already given to other parts (their
    outlines are not drawings). Labels with no drawing within reach are left out."""
    from scipy import ndimage

    if not label_boxes:
        return {}
    h, w = ink.shape
    L = max(h, w)
    m = ink.copy()
    for b in text_boxes:
        x0, y0, x1, y1 = (int(round(v)) for v in b)
        m[max(0, y0 - 2): min(h, y1 + 3), max(0, x0 - 2): min(w, x1 + 3)] = False
    if erase is not None:
        m &= ~ndimage.binary_dilation(erase, iterations=3)
    if PIC_CLOSE_PX:
        m = ndimage.binary_closing(m, structure=np.ones((3, 3), bool), iterations=PIC_CLOSE_PX)
    lab, n = ndimage.label(m, structure=np.ones((3, 3), bool))
    if n == 0:
        return {}
    pieces = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        bw, bh = x1 - x0, y1 - y0
        if bw * bh < PIC_MIN_AREA_FRAC * w * h or bw > PIC_MAX_SIDE_FRAC * w or bh > PIC_MAX_SIDE_FRAC * h:
            continue
        box = [float(x0), float(y0), float(x1), float(y1)]
        if shapes and any(_box_gap(box, s) == 0 and _inside_frac(box, s) > 0.8 for s in shapes):
            continue  # the outline (or contents) of a shape that is already some part's region
        pieces.append(box)
    owned: dict[str, list[list[float]]] = {}
    for p in pieces:
        gaps = sorted((_box_gap(p, b), k) for k, b in label_boxes.items())
        g1, best = gaps[0]
        if g1 > PIC_REACH_FRAC * L:
            continue
        if len(gaps) > 1 and g1 > 0.01 * L and g1 > PIC_RATIO * gaps[1][0]:
            continue  # about as close to another label: ambiguous, give it to neither
        owned.setdefault(best, []).append(p)
    out = {}
    for k, ps in owned.items():
        if PIC_KEEP == "largest":
            ps = [max(ps, key=lambda p: (p[2] - p[0]) * (p[3] - p[1]))]
        out[k] = [min(p[0] for p in ps), min(p[1] for p in ps), max(p[2] for p in ps), max(p[3] for p in ps)]
    return out


def _inside_frac(a, b) -> float:
    """Fraction of box a's area that lies inside box b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    return ix * iy / area
