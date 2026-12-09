"""Synthetic box-and-arrow diagrams with exact arrow and arrowhead masks, for training the arrow detector.

AI2D is mostly science diagrams (food webs, life cycles) with straight or gently curved arrows. Flowcharts
and software architecture diagrams use connectors AI2D rarely has: elbow (orthogonal) connectors,
dashed lines, thin lines, open or filled heads, many boxes. ``render(seed)`` draws one such diagram
and returns the image with targets in the format ``scripts/train_arrow_detector.py`` uses
(arrow polygons/masks, arrowhead boxes) plus the directed edges between boxes, so the same images can
also test the linking rule. Generated on the fly from the seed: nothing is stored, no licence issue.
"""

from __future__ import annotations

import math
import random

from PIL import Image, ImageDraw, ImageFont

WORDS = ("client", "server", "cache", "queue", "worker", "database", "gateway", "auth", "store", "index", "parser",
         "router", "logger", "monitor", "frontend", "backend", "scheduler", "storage", "service", "api", "input",
         "output", "process", "decision", "start", "end", "load", "validate", "transform", "export", "sensor",
         "controller", "module", "report", "user", "admin", "billing", "search", "upload", "notify")


def _font(size: int):
    for name in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _head_polygon(tip, direction, length, width):
    dx, dy = direction
    n = math.hypot(dx, dy) or 1.0
    dx, dy = dx / n, dy / n
    bx, by = tip[0] - dx * length, tip[1] - dy * length
    px, py = -dy, dx
    return [tip, (bx + px * width / 2, by + py * width / 2), (bx - px * width / 2, by - py * width / 2)]


def _poly_box(poly):
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return [min(xs), min(ys), max(xs), max(ys)]


def _stroke_polygon(path, w):
    """A polygon outline around a polyline of width w (for the arrow's mask)."""
    left, right = [], []
    for i, (x, y) in enumerate(path):
        if i == 0:
            dx, dy = path[1][0] - x, path[1][1] - y
        elif i == len(path) - 1:
            dx, dy = x - path[i - 1][0], y - path[i - 1][1]
        else:
            dx, dy = path[i + 1][0] - path[i - 1][0], path[i + 1][1] - path[i - 1][1]
        n = math.hypot(dx, dy) or 1.0
        px, py = -dy / n * w / 2, dx / n * w / 2
        left.append((x + px, y + py))
        right.append((x - px, y - py))
    return left + right[::-1]


def render(seed: int, size: tuple[int, int] | None = None):
    """One synthetic diagram: (PIL image, {"arrows": [polygon], "heads": [box], "boxes": {id: box},
    "edges": [(src id, dst id)]})."""
    rng = random.Random(seed)
    W, H = size or (rng.choice((640, 800, 960, 1024)), rng.choice((480, 600, 720, 800)))
    bg = rng.choice(((255, 255, 255), (250, 250, 245), (245, 248, 255)))
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    ink = rng.choice(((0, 0, 0), (40, 40, 40), (30, 60, 120), (90, 90, 90)))
    font = _font(rng.randint(11, 18))

    # boxes on a jittered grid
    cols, rows = rng.randint(2, 5), rng.randint(2, 4)
    cw, ch = W / cols, H / rows
    boxes = {}
    k = 0
    for r in range(rows):
        for c in range(cols):
            if rng.random() < 0.25:
                continue
            bw, bh = rng.uniform(0.35, 0.6) * cw, rng.uniform(0.25, 0.45) * ch
            cx, cy = (c + 0.5) * cw + rng.uniform(-0.12, 0.12) * cw, (r + 0.5) * ch + rng.uniform(-0.12, 0.12) * ch
            boxes[f"b{k}"] = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
            k += 1
    fill = rng.choice((None, (230, 240, 255), (240, 240, 240), (255, 245, 220)))
    for bid, b in boxes.items():
        shape = rng.choice(("rect", "rect", "round", "ellipse"))
        lw = rng.randint(1, 3)
        if shape == "ellipse":
            d.ellipse(b, outline=ink, width=lw, fill=fill)
        elif shape == "round":
            d.rounded_rectangle(b, radius=8, outline=ink, width=lw, fill=fill)
        else:
            d.rectangle(b, outline=ink, width=lw, fill=fill)
        text = rng.choice(WORDS)
        tw = d.textlength(text, font=font)
        d.text(((b[0] + b[2]) / 2 - tw / 2, (b[1] + b[3]) / 2 - 8), text, fill=ink, font=font)

    # arrows between nearby boxes
    ids = list(boxes)
    pairs = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            ca = ((boxes[a][0] + boxes[a][2]) / 2, (boxes[a][1] + boxes[a][3]) / 2)
            cb = ((boxes[b][0] + boxes[b][2]) / 2, (boxes[b][1] + boxes[b][3]) / 2)
            if math.dist(ca, cb) < 1.6 * max(cw, ch):
                pairs.append((a, b) if rng.random() < 0.5 else (b, a))
    rng.shuffle(pairs)
    pairs = pairs[: rng.randint(max(1, len(ids) - 2), max(2, len(ids) + 2))]
    arrows, heads, edges = [], [], []
    for s, t in pairs:
        bs, bt = boxes[s], boxes[t]
        cs = ((bs[0] + bs[2]) / 2, (bs[1] + bs[3]) / 2)
        ct = ((bt[0] + bt[2]) / 2, (bt[1] + bt[3]) / 2)
        horiz = abs(ct[0] - cs[0]) > abs(ct[1] - cs[1])
        style = rng.choice(("straight", "elbow", "elbow", "curve"))
        if horiz:
            p0 = (bs[2] if ct[0] > cs[0] else bs[0], cs[1])
            p1 = (bt[0] if ct[0] > cs[0] else bt[2], ct[1])
        else:
            p0 = (cs[0], bs[3] if ct[1] > cs[1] else bs[1])
            p1 = (ct[0], bt[1] if ct[1] > cs[1] else bt[3])
        gap = rng.uniform(0, 4)
        if style == "straight":
            path = [p0, p1]
        elif style == "elbow":
            if horiz:
                mx = (p0[0] + p1[0]) / 2
                path = [p0, (mx, p0[1]), (mx, p1[1]), p1]
            else:
                my = (p0[1] + p1[1]) / 2
                path = [p0, (p0[0], my), (p1[0], my), p1]
        else:
            bend = rng.uniform(-0.3, 0.3) * math.dist(p0, p1)
            mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
            nx, ny = -(p1[1] - p0[1]), p1[0] - p0[0]
            nn = math.hypot(nx, ny) or 1.0
            ctrl = (mx + nx / nn * bend, my + ny / nn * bend)
            path = [((1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * ctrl[0] + u * u * p1[0],
                     (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * ctrl[1] + u * u * p1[1]) for u in [i / 16 for i in range(17)]]
        # shorten the end by the gap so the head tip touches (or nearly touches) the box
        ex, ey = path[-1][0] - path[-2][0], path[-1][1] - path[-2][1]
        en = math.hypot(ex, ey) or 1.0
        tip = (path[-1][0] - ex / en * gap, path[-1][1] - ey / en * gap)
        lw = rng.randint(1, 3)
        hl, hw = rng.uniform(8, 16), rng.uniform(7, 13)
        head = _head_polygon(tip, (ex, ey), hl, hw)
        base = ((head[1][0] + head[2][0]) / 2, (head[1][1] + head[2][1]) / 2)
        line = path[:-1] + [base]
        if rng.random() < 0.2:  # dashed
            for (x0, y0), (x1, y1) in zip(line, line[1:]):
                L = math.dist((x0, y0), (x1, y1))
                for u in range(0, int(L), 10):
                    a0, a1 = u / L, min(1.0, (u + 6) / L)
                    d.line([(x0 + (x1 - x0) * a0, y0 + (y1 - y0) * a0), (x0 + (x1 - x0) * a1, y0 + (y1 - y0) * a1)], fill=ink, width=lw)
        else:
            d.line(line, fill=ink, width=lw, joint="curve")
        if rng.random() < 0.7:
            d.polygon(head, fill=ink)
        else:  # open head
            d.line([head[1], head[0], head[2]], fill=ink, width=lw)
        arrows.append(_stroke_polygon(line + [tip], lw + 2))
        heads.append(_poly_box(head))
        edges.append((s, t))
    return img, {"arrows": arrows, "heads": heads, "boxes": boxes, "edges": edges}
