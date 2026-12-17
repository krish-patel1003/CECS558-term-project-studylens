"""Arrow detector (optional): a Mask R-CNN trained on AI2D's arrow and arrowhead annotations
(``scripts/train_arrow_detector.py``) finds the drawn arrows; a deterministic rule attaches each arrow's
tail and head to the nearest scene-graph part.

Why: the VLM's arrow list is the weakest stage (arrow F1 ~0.30 on the AI2D dev set). Attaching the TRUE
AI2D arrow outlines to our parts with the same rule gives F1 0.53 on those diagrams, so a good detector
can replace the VLM's arrow call. When no weights are present, the scene graph keeps the VLM call.

Weights are derived from AI2D (non-commercial licence) and are not committed.
"""

from __future__ import annotations

import functools
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = ROOT / "checkpoints" / "arrow_detector.pt"
CLASSES = ("background", "arrow", "arrowhead")
MAX_LINK_FRAC = 0.15  # an arrow end farther than this (x the image's longer side) from every part is not linked
HEAD_FRAC = 0.08  # an arrowhead must lie within this distance of an arrow end to give its direction


def build_model(num_classes: int = len(CLASSES), pretrained: bool = False, min_size: int = 640, max_size: int = 1024):
    """torchvision Mask R-CNN (BSD licence); ``pretrained`` starts from COCO weights for training."""
    import torchvision
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

    weights = torchvision.models.detection.MaskRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
    m = torchvision.models.detection.maskrcnn_resnet50_fpn(weights=weights, weights_backbone=None, min_size=min_size, max_size=max_size)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, num_classes)
    m.roi_heads.mask_predictor = MaskRCNNPredictor(m.roi_heads.mask_predictor.conv5_mask.in_channels, 256, num_classes)
    return m


def arrow_ends(points: list[list[float]]) -> tuple[list[float], list[float]] | None:
    """The two points of the outline farthest apart (the arrow's ends; adequate for gently curved arrows)."""
    pts = points if len(points) <= 400 else points[:: math.ceil(len(points) / 400)]
    best, pair = -1.0, None
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = (pts[i][0] - pts[j][0]) ** 2 + (pts[i][1] - pts[j][1]) ** 2
            if d > best:
                best, pair = d, (list(pts[i]), list(pts[j]))
    return pair


def _dist_to_box(p, b) -> float:
    dx = max(b[0] - p[0], 0.0, p[0] - b[2])
    dy = max(b[1] - p[1], 0.0, p[1] - b[3])
    return math.hypot(dx, dy)


def link_arrows_v1(arrows: list[dict], heads: list[list[float]], nodes, size: tuple[int, int],
                   explain: dict | None = None) -> list[tuple[str, str]]:
    """Phase 2 linking rule (kept for comparison in scripts/evaluate_graph.py).
    ``arrows``: [{"points": outline or mask pixels}], ``heads``: arrowhead boxes, ``nodes``: scene-graph
    nodes (bbox, label_bbox). Returns directed (source id, target id) pairs, deduplicated. An arrow whose
    direction is unknown (no arrowhead near either end) or whose ends meet the same part is skipped."""
    L = max(size)
    out: list[tuple[str, str]] = []
    why = explain if explain is not None else {}
    if len(nodes) < 2:
        why["reason"] = "too_few_parts"
        return out

    def nearest(p):
        best = min(nodes, key=lambda n: min(_dist_to_box(p, n.bbox), _dist_to_box(p, n.label_bbox or n.bbox)))
        d = min(_dist_to_box(p, best.bbox), _dist_to_box(p, best.label_bbox or best.bbox))
        return best if d <= MAX_LINK_FRAC * L else None

    centres = [((h[0] + h[2]) / 2, (h[1] + h[3]) / 2) for h in heads]
    for a in arrows:
        ends = arrow_ends(a["points"])
        if not ends or not centres:
            why["reason"] = "no_direction"
            continue
        p, q = ends
        dp = min(math.dist(p, c) for c in centres)
        dq = min(math.dist(q, c) for c in centres)
        if min(dp, dq) > HEAD_FRAC * L:
            why["reason"] = "no_direction"
            continue
        tail, head = (p, q) if dq < dp else (q, p)
        s, t = nearest(tail), nearest(head)
        if s is None or t is None:
            why["reason"] = "too_far"
            continue
        if s.id == t.id:
            why["reason"] = "same_part"
            continue
        if (s.id, t.id) in out:
            continue
        out.append((s.id, t.id))
    return out


# ---------------------------------------------------------------------------------------------------
# Phase 3 linking rule (v2). Measured against v1 with scripts/evaluate_graph.py (docs/evaluation.md).
#
# 1. Geodesic ends: the arrow's ends are the two extremes of its shape measured ALONG the shape (two
#    breadth-first searches over a downscaled mask), not the two farthest points in a straight line,
#    which is wrong for bent, elbowed and curved arrows.
# 2. Local direction at each end, from the shape just behind the end; used to extend the end a little
#    in the direction it points (a ray), so an arrow that stops short of a part still reaches it.
# 3. Direction from the arrowhead nearest an END (distance to the head's box, not its centre).
# 4. Each end is linked to the part it points into: the smallest part region containing the end, else
#    the first part the ray enters, else the nearest part within reach. The tail may not reuse the
#    head's part (an arrow whose ends fall in one part tries the next-best part for its tail).
# ---------------------------------------------------------------------------------------------------

GRID = 96  # the mask is downscaled so its longer side is at most this many cells (speed)
RAY_FRAC = 0.08  # how far an end is extended along its direction (x the image's longer side)
LINK_FRAC = 0.10  # nearest-part fallback reach (x the image's longer side)
HEAD_TOL_FRAC = 0.05  # an arrowhead's box must lie within this distance of an end to give the direction
BACK_CELLS = 4  # how far behind an end (in grid cells) the local direction is measured
# Step switches (tuned with scripts/evaluate_graph.py; the defaults are the chosen configuration).
CFG = {
    "ends": "farthest",  # "farthest" (v1) | "geodesic" (along the shape; no gain on AI2D outlines, kept for bent arrows)
    "head": "box",  # "box": distance from an end to the arrowhead's box | "centre" (v1)
    "link": "contain_ray",  # "contain_ray" | "nearest" (v1)
    "same_part_fallback": False,  # try the next-best part when both ends fall in one part
}


def _shape_mask(a: dict):
    """(boolean grid mask, x0, y0, scale) for an arrow given as a polygon outline, a pixel cloud, or a
    detector mask crop ({"mask": 2-D bool array, "origin": [x0, y0]})."""
    import numpy as np
    from PIL import Image as _Image, ImageDraw

    if a.get("mask") is not None:
        m = np.asarray(a["mask"], dtype=bool)
        x0, y0 = a.get("origin", (0, 0))
        h, w = m.shape
        s = min(1.0, GRID / max(h, w, 1))
        if s < 1.0:
            img = _Image.fromarray(m.astype(np.uint8) * 255).resize((max(1, round(w * s)), max(1, round(h * s))), _Image.BILINEAR)
            m = np.asarray(img) > 60
        return m, float(x0), float(y0), s
    pts = a["points"]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, y0 = min(xs) - 1, min(ys) - 1
    w, h = max(xs) - x0 + 2, max(ys) - y0 + 2
    s = min(1.0, GRID / max(w, h, 1))
    W, H = max(2, math.ceil(w * s) + 1), max(2, math.ceil(h * s) + 1)
    img = _Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(img)
    scaled = [((x - x0) * s, (y - y0) * s) for x, y in pts]
    if len(pts) >= 3 and a.get("kind") != "pixels" and len(pts) <= 200:
        d.polygon(scaled, fill=255, outline=255)
    else:  # a pixel cloud (e.g. a subsampled mask): draw each pixel as a small disc so the shape stays connected
        r = max(1.0, 2.0 * s)
        for x, y in scaled:
            d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    return np.asarray(img) > 0, float(x0), float(y0), s


def _bfs(m, start):
    import numpy as np
    from collections import deque

    H, W = m.shape
    dist = np.full(m.shape, -1, dtype=np.int32)
    dist[start] = 0
    q = deque([start])
    last = start
    while q:
        y, x = q.popleft()
        last = (y, x)
        d = dist[y, x] + 1
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            yy, xx = y + dy, x + dx
            if 0 <= yy < H and 0 <= xx < W and m[yy, xx] and dist[yy, xx] < 0:
                dist[yy, xx] = d
                q.append((yy, xx))
    return dist, last


def arrow_pixels(arrows: list[dict], heads: list[list[float]], size: tuple[int, int]):
    """Bool mask (H, W) of all arrow and arrowhead pixels, used to erase arrows before finding drawings."""
    import numpy as np
    from PIL import Image as _Image, ImageDraw

    W, H = size
    if not arrows and not heads:
        return np.zeros((H, W), dtype=bool)
    img = _Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(img)
    for h in heads:
        d.rectangle([h[0], h[1], h[2], h[3]], fill=255)
    out = np.asarray(img) > 0
    out = out.copy()
    for a in arrows:
        if a.get("mask") is not None:
            m = np.asarray(a["mask"], dtype=bool)
            x0, y0 = (int(v) for v in a.get("origin", (0, 0)))
            hh, ww = m.shape
            out[y0: y0 + hh, x0: x0 + ww] |= m[: max(0, H - y0), : max(0, W - x0)]
        elif len(a.get("points", [])) >= 3:
            img = _Image.new("L", (W, H), 0)
            ImageDraw.Draw(img).polygon([tuple(p) for p in a["points"]], fill=255, outline=255)
            out |= np.asarray(img) > 0
    return out


def geodesic_ends(a: dict):
    """The arrow's two ends along its shape, each with a unit direction pointing OUT of the arrow:
    [((x, y), (dx, dy)), ((x, y), (dx, dy))] in image pixels, or None for an empty shape."""
    import numpy as np

    m, x0, y0, s = _shape_mask(a)
    ys, xs = np.nonzero(m)
    if len(xs) < 2:
        return None
    # keep the largest connected piece: start the BFS from its densest point is not needed; any pixel works
    # for a connected shape, and for a broken one the farthest-pair search stays within one piece.
    start = (int(ys[len(ys) // 2]), int(xs[len(xs) // 2]))
    _, a_end = _bfs(m, start)
    dist_a, b_end = _bfs(m, a_end)
    dist_b, _ = _bfs(m, b_end)

    def to_img(y, x):
        return (x0 + (x + 0.5) / s, y0 + (y + 0.5) / s)

    out = []
    for (ey, ex), dist in ((a_end, dist_a), (b_end, dist_b)):
        k = BACK_CELLS
        near = (dist >= k) & (dist <= 2 * k)
        if not near.any():
            near = dist >= 1
        if near.any():
            by, bx = np.nonzero(near)
            vx, vy = ex - bx.mean(), ey - by.mean()
        else:
            vx, vy = 0.0, 0.0
        n = math.hypot(vx, vy) or 1.0
        out.append((to_img(ey, ex), (vx / n, vy / n)))
    return out


def _region(n):
    return n.bbox


def _contains(b, p, pad=0.0) -> bool:
    return b[0] - pad <= p[0] <= b[2] + pad and b[1] - pad <= p[1] <= b[3] + pad


def _area(b) -> float:
    return max(1.0, (b[2] - b[0]) * (b[3] - b[1]))


def _end_candidates(p, d, nodes, L) -> list[tuple[float, object]]:
    """Parts an arrow end may attach to, best first, as (cost, node). Cost 0 = the end lies in the part."""
    cands: dict[str, tuple[float, object]] = {}

    def put(n, c):
        if n.id not in cands or c < cands[n.id][0]:
            cands[n.id] = (c, n)

    inside = [n for n in nodes if _contains(_region(n), p) or (n.label_bbox and _contains(n.label_bbox, p))]
    for n in inside:  # smaller containing parts first (a blob inside a larger blob)
        a = min(_area(_region(n)), _area(n.label_bbox) if n.label_bbox and _contains(n.label_bbox, p) else 1e18)
        put(n, a / (L * L) * 1e-3)
    if d != (0.0, 0.0):
        steps = 24
        for i in range(1, steps + 1):
            t = RAY_FRAC * L * i / steps
            q = (p[0] + d[0] * t, p[1] + d[1] * t)
            for n in nodes:
                if _contains(_region(n), q) or (n.label_bbox and _contains(n.label_bbox, q)):
                    put(n, 0.01 + t / L)
    for n in nodes:
        dd = min(_dist_to_box(p, _region(n)), _dist_to_box(p, n.label_bbox or _region(n)))
        if dd <= LINK_FRAC * L:
            put(n, 0.02 + 1.5 * dd / L)
    return sorted(cands.values(), key=lambda cn: cn[0])


def _nearest_candidates(p, nodes, L) -> list[tuple[float, object]]:
    """v1's rule: parts by distance from the end to the part's region or label box, within reach."""
    out = []
    for n in nodes:
        d = min(_dist_to_box(p, n.bbox), _dist_to_box(p, n.label_bbox or n.bbox))
        if d <= MAX_LINK_FRAC * L:
            out.append((d, n))
    return sorted(out, key=lambda cn: cn[0])


def link_arrows(arrows: list[dict], heads: list[list[float]], nodes, size: tuple[int, int],
                explain: dict | None = None, per_arrow: list | None = None) -> list[tuple[str, str]]:
    """Directed (source id, target id) pairs for the arrows, deduplicated; see the comment above.
    ``explain`` (optional dict) receives the reason the last arrow was skipped, for diagnostics.
    ``per_arrow`` (optional list) receives (arrow index, source id, target id) for every linked arrow,
    duplicates included (used to give an edge the label written on its arrow)."""
    L = max(size)
    out: list[tuple[str, str]] = []
    why = explain if explain is not None else {}
    if len(nodes) < 2:
        why["reason"] = "too_few_parts"
        return out
    for ai, a in enumerate(arrows):
        if CFG["ends"] == "geodesic":
            ends = geodesic_ends(a)
        else:
            fe = arrow_ends(a["points"])
            ends = [(fe[0], (0.0, 0.0)), (fe[1], (0.0, 0.0))] if fe else None
        if not ends:
            why["reason"] = "no_direction"
            continue
        (p, dp_), (q, dq_) = ends
        if CFG["head"] == "box":
            hp = min((_dist_to_box(p, h) for h in heads), default=math.inf)
            hq = min((_dist_to_box(q, h) for h in heads), default=math.inf)
            tol = HEAD_TOL_FRAC * L
        else:
            cs = [((h[0] + h[2]) / 2, (h[1] + h[3]) / 2) for h in heads]
            hp = min((math.dist(p, c) for c in cs), default=math.inf)
            hq = min((math.dist(q, c) for c in cs), default=math.inf)
            tol = HEAD_FRAC * L
        if min(hp, hq) > tol:
            why["reason"] = "no_direction"
            continue
        (head, hd), (tail, td) = ((q, dq_), (p, dp_)) if hq < hp else ((p, dp_), (q, dq_))
        if CFG["link"] == "nearest":
            hc, tc = _nearest_candidates(head, nodes, L), _nearest_candidates(tail, nodes, L)
        else:
            hc = _end_candidates(head, hd, nodes, L)
            tc = _end_candidates(tail, td, nodes, L)
        if not hc or not tc:
            why["reason"] = "too_far"
            continue
        t_node, s_node = hc[0][1], tc[0][1]
        if s_node.id == t_node.id and not CFG["same_part_fallback"]:
            why["reason"] = "same_part"
            continue
        if s_node.id == t_node.id:
            s_node = next((n for _, n in tc if n.id != t_node.id), None)
        if s_node is None:  # the tail has only the head's part: try the head's next-best part
            s_node = tc[0][1]
            t_node = next((n for _, n in hc if n.id != s_node.id), None)
            if t_node is None:
                why["reason"] = "same_part"
                continue
        if per_arrow is not None:
            per_arrow.append((ai, s_node.id, t_node.id))
        if (s_node.id, t_node.id) not in out:
            out.append((s_node.id, t_node.id))
    return out


class ArrowDetector:
    """Loads the trained detector; ``detect(image)`` -> (arrows, arrowhead boxes) in original pixels."""

    def __init__(self, path: str | os.PathLike = DEFAULT_WEIGHTS, device: str | None = None, score: float | None = None,
                 score_head: float | None = None):
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # per-class thresholds: ARROW_SCORE / ARROW_HEAD_SCORE override the defaults (0.7, the Phase 2 value)
        self.score = score if score is not None else float(os.environ.get("ARROW_SCORE", 0.7))
        self.score_head = score_head if score_head is not None else float(os.environ.get("ARROW_HEAD_SCORE", self.score))
        state = torch.load(path, map_location="cpu")
        # Phase 3 checkpoints record their training resolution; Phase 2 ones use the defaults
        self.model = build_model(min_size=state.get("min_size", 640), max_size=state.get("max_size", 1024)) \
            if isinstance(state, dict) and "model" in state else build_model()
        self.model.load_state_dict(state.get("model", state))
        self.model.eval().to(self.device)

    def detect(self, image, with_head_scores: bool = False):
        """(arrows, arrowhead boxes), and the arrowheads' scores when ``with_head_scores``."""
        import numpy as np
        from torchvision.transforms.functional import to_tensor

        with self.torch.no_grad():
            out = self.model([to_tensor(image.convert("RGB")).to(self.device)])[0]
        arrows, heads, head_scores = [], [], []
        for box, label, sc, mask in zip(out["boxes"], out["labels"], out["scores"], out["masks"]):
            if float(sc) < (self.score_head if int(label) == 2 else self.score):
                continue
            if int(label) == 2:
                heads.append([float(v) for v in box])
                head_scores.append(float(sc))
            elif int(label) == 1:
                full = mask[0].cpu().numpy() > 0.5
                ys, xs = np.nonzero(full)
                if len(xs) >= 2:
                    pts = np.stack([xs, ys], 1)[:: max(1, len(xs) // 400)].tolist()
                    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
                    # "mask"/"origin": the full-resolution shape for the v2 linker (geodesic ends);
                    # "points": a pixel sample, as used by the v1 linker
                    arrows.append({"points": pts, "kind": "pixels", "mask": full[y0:y1, x0:x1], "origin": [x0, y0],
                                   "score": float(sc), "bbox": [float(v) for v in box]})
        return (arrows, heads, head_scores) if with_head_scores else (arrows, heads)


@functools.lru_cache(maxsize=1)
def load_detector() -> ArrowDetector | None:
    """The detector if weights exist (ARROW_DETECTOR_PATH or checkpoints/arrow_detector.pt), else None."""
    path = Path(os.environ.get("ARROW_DETECTOR_PATH", DEFAULT_WEIGHTS))
    if os.environ.get("ARROW_DETECTOR", "1") == "0" or not path.exists():
        return None
    return ArrowDetector(path)
