"""Train the arrow detector (studylens/arrows.py) on AI2D's arrow and arrowhead annotations.

Mask R-CNN (torchvision, COCO start), two classes: arrow (polygon mask) and arrowhead (box). Only the AI2D
TRAIN split is used; 150 train diagrams (seeded) are held out for validation. The AI2D test split is never
used here. Resumable: a checkpoint is written every epoch to checkpoints/<run>/last.pt.

    python scripts/train_arrow_detector.py --probe                 # seconds per step, nothing saved
    python scripts/train_arrow_detector.py --run arrows --epochs 12
    python scripts/train_arrow_detector.py --run arrows --eval     # validation on the held-out diagrams

Phase 3 options (see docs/specs/phase3_final.md, G6):
    python scripts/train_arrow_detector.py --run arrows_v3 --epochs 8 --aug --synth 1000 --min-size 800 \
        --init checkpoints/arrows/arrow_detector.pt      # warm start from the Phase 2 detector
    python scripts/train_arrow_detector.py --run arrows_v3 --eval --sweep    # per-class score thresholds
  --aug       random scale, 90-degree rotations, vertical flips, contrast/greyscale jitter
  --synth N   N synthetic flowchart/architecture diagrams (studylens/synth_arrows.py) added to every epoch
  --min-size  training/inference resolution (shorter side); stored in the checkpoint

Outputs checkpoints/<run>/arrow_detector.pt (model weights) and checkpoints/<run>/val_metrics.json.
Copy arrow_detector.pt to checkpoints/ on the laptop (or set ARROW_DETECTOR_PATH). The weights are
derived from AI2D (non-commercial licence): keep them private, do not commit or publish them.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw  # noqa: E402

from studylens.arrows import build_model, link_arrows  # noqa: E402
from studylens.datasets import ai2d  # noqa: E402
from studylens.evalkit import norm  # noqa: E402
from studylens.schema import Node  # noqa: E402

CKPT = ROOT / "checkpoints"


def split(n_holdout: int, seed: int = 458):
    ids = sorted(d.image_id for d in ai2d.load("train"))
    random.Random(seed).shuffle(ids)
    return ids[n_holdout:], ids[:n_holdout]


def annotation(image_id: str) -> dict:
    return json.loads((ai2d.AI2D_DIR / "annotations" / f"{image_id}.json").read_text())


def targets(ann: dict, size: tuple[int, int]):
    """Boxes, labels (1 arrow, 2 arrowhead) and masks from the annotation."""
    W, H = size
    boxes, labels, masks = [], [], []

    def add(poly, label):
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
        b = [max(0, min(xs)), max(0, min(ys)), min(W, max(xs)), min(H, max(ys))]
        if b[2] - b[0] < 2 or b[3] - b[1] < 2:
            return
        m = Image.new("L", (W, H), 0)
        ImageDraw.Draw(m).polygon([tuple(p) for p in poly], fill=1)
        boxes.append(b)
        labels.append(label)
        masks.append(m)

    for a in ann.get("arrows", {}).values():
        if len(a.get("polygon", [])) >= 3:
            add(a["polygon"], 1)
    for h in ann.get("arrowHeads", {}).values():
        (x1, y1), (x2, y2) = h["rectangle"]
        add([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], 2)
    return boxes, labels, masks


SYNTH_SEED0 = 1_000_000  # synthetic training seeds; validation uses SYNTH_VAL_SEED0 + i (disjoint)
SYNTH_VAL_SEED0 = 9_000_000


def synth_targets(seed: int):
    """A synthetic diagram as (image, ann-like dict) in the AI2D annotation format used by targets()."""
    from studylens.synth_arrows import render

    img, t = render(seed)
    ann = {"arrows": {f"A{i}": {"polygon": [list(p) for p in poly]} for i, poly in enumerate(t["arrows"])},
           "arrowHeads": {f"H{i}": {"rectangle": [[h[0], h[1]], [h[2], h[3]]]} for i, h in enumerate(t["heads"])}}
    return img, ann, t


def _mask_boxes(masks):
    import numpy as np

    out = []
    for m in masks:
        ys, xs = np.nonzero(np.array(m))
        out.append([float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1] if len(xs) else None)
    return out


def augment(img, boxes, labels, masks):
    """Geometry (scale, 90-degree rotation, flips) and appearance (contrast, greyscale) jitter. Boxes are
    recomputed from the transformed masks, so they stay exact; objects that vanish are dropped."""
    from PIL import ImageEnhance, ImageOps

    s = random.uniform(0.7, 1.3)
    if abs(s - 1) > 0.02:
        W, H = img.size
        nw, nh = max(32, round(W * s)), max(32, round(H * s))
        img = img.resize((nw, nh), Image.BILINEAR)
        masks = [m.resize((nw, nh), Image.NEAREST) for m in masks]
    for op, p in ((Image.FLIP_LEFT_RIGHT, 0.5), (Image.FLIP_TOP_BOTTOM, 0.2), (Image.ROTATE_90, 0.15), (Image.ROTATE_270, 0.15)):
        if random.random() < p:
            img = img.transpose(op)
            masks = [m.transpose(op) for m in masks]
    if random.random() < 0.3:
        img = ImageOps.grayscale(img).convert("RGB")
    if random.random() < 0.5:
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.6, 1.4))
    keep = [(b, l_, m) for b, l_, m in zip(_mask_boxes(masks), labels, masks) if b is not None and b[2] - b[0] >= 2 and b[3] - b[1] >= 2]
    return img, [k[0] for k in keep], [k[1] for k in keep], [k[2] for k in keep]


class AI2DArrows:
    """AI2D train diagrams, plus ``n_synth`` synthetic diagrams (indices after the AI2D ones)."""

    def __init__(self, ids, train: bool, aug: bool = False, n_synth: int = 0):
        self.ids, self.train, self.aug, self.n_synth = ids, train, aug, n_synth

    def __len__(self):
        return len(self.ids) + self.n_synth

    def __getitem__(self, i):
        import numpy as np
        import torch
        from torchvision.transforms.functional import to_tensor

        if i >= len(self.ids):
            img, ann, _ = synth_targets(SYNTH_SEED0 + i - len(self.ids))
        else:
            iid = self.ids[i]
            img = Image.open(ai2d.AI2D_DIR / "images" / iid).convert("RGB")
            ann = annotation(iid)
        boxes, labels, masks = targets(ann, img.size)
        if self.train and self.aug:
            img, boxes, labels, masks = augment(img, boxes, labels, masks)
        elif self.train and random.random() < 0.5:  # horizontal flip (Phase 2 training)
            W = img.size[0]
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            masks = [m.transpose(Image.FLIP_LEFT_RIGHT) for m in masks]
            boxes = [[W - b[2], b[1], W - b[0], b[3]] for b in boxes]
        W, H = img.size
        t = {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
             "labels": torch.tensor(labels, dtype=torch.int64),
             "masks": torch.from_numpy(np.stack([np.array(m) for m in masks])) if masks else torch.zeros((0, H, W), dtype=torch.uint8)}
        return to_tensor(img), t


def collate(b):
    return tuple(zip(*b))


def train(args) -> None:
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, _ = split(args.n_holdout)
    if args.limit:
        tr = tr[: args.limit]
    dl = torch.utils.data.DataLoader(AI2DArrows(tr, True, aug=args.aug, n_synth=args.synth), batch_size=args.batch,
                                     shuffle=True, num_workers=args.workers, collate_fn=collate, drop_last=True)
    model = build_model(pretrained=True, min_size=args.min_size, max_size=args.max_size).to(dev)
    if args.init:  # warm start (e.g. from the Phase 2 detector): weights only, a fresh optimiser and schedule
        st = torch.load(args.init, map_location="cpu")
        model.load_state_dict(st.get("model", st))
        print(f"initialised from {args.init}", flush=True)
    meta = {"min_size": args.min_size, "max_size": args.max_size, "aug": args.aug, "synth": args.synth, "epochs": args.epochs}
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    steps = args.epochs * len(dl)
    warm = min(500, len(dl))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    out = CKPT / args.run
    out.mkdir(parents=True, exist_ok=True)
    start = 0
    if (out / "last.pt").exists() and not args.probe:
        st = torch.load(out / "last.pt", map_location="cpu")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start = st["epoch"] + 1
        print(f"resumed after epoch {start}", flush=True)
    model.train()
    for ep in range(start, args.epochs):
        t0, run = time.time(), 0.0
        for k, (imgs, tgts) in enumerate(dl):
            imgs = [x.to(dev) for x in imgs]
            tgts = [{kk: v.to(dev) for kk, v in t.items()} for t in tgts]
            with torch.autocast(device_type="cuda", enabled=dev == "cuda"):
                loss = sum(model(imgs, tgts).values())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += float(loss.detach())
            if args.probe and k == 9:
                print(f"probe: {(time.time() - t0) / 10:.2f} s/step at batch {args.batch}; "
                      f"~{(time.time() - t0) / 10 * len(dl) / 60:.0f} min/epoch; "
                      f"max memory {torch.cuda.max_memory_allocated() / 1e9 if dev == 'cuda' else 0:.1f} GB", flush=True)
                return
            if k % 100 == 0:
                print(f"epoch {ep + 1} step {k}/{len(dl)} loss {run / (k + 1):.3f} {time.time() - t0:.0f}s", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep}, out / "last.pt")
        torch.save({"model": model.state_dict(), **meta}, out / "arrow_detector.pt")
        print(f"epoch {ep + 1} done: loss {run / len(dl):.3f}, {time.time() - t0:.0f}s", flush=True)


def gold_nodes(ann: dict) -> tuple[list[Node], set[tuple[str, str]]]:
    """Gold parts (label text box; region = the labelled blob when there is one) and gold directed arrows."""
    g, _ = ai2d.build_graph(ann)
    blobs = ann.get("blobs", {})
    region = {}
    for r in ann.get("relationships", {}).values():
        if r["category"] in ("intraObjectLabel", "intraObjectRegionLabel"):
            t, b = (r["origin"], r["destination"]) if r["origin"].startswith("T") else (r["destination"], r["origin"])
            if t.startswith("T") and b in blobs:
                xs, ys = [p[0] for p in blobs[b]["polygon"]], [p[1] for p in blobs[b]["polygon"]]
                region[norm(ann["text"][t]["value"])] = [min(xs), min(ys), max(xs), max(ys)]
    nodes = [Node(id=n.id, label=n.label, bbox=region.get(norm(n.label), n.bbox), label_bbox=n.bbox) for n in g.nodes]
    edges = {(norm(g.label_of(e.source)), norm(g.label_of(e.target))) for e in g.edges}
    return nodes, edges


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u else 0.0


def evaluate(args) -> dict:
    if args.sweep:
        return sweep(args)
    from studylens.arrows import ArrowDetector

    _, held = split(args.n_holdout)
    det = ArrowDetector(CKPT / args.run / "arrow_detector.pt", score=args.score, score_head=args.score_head)
    box = {c: [0, 0, 0] for c in ("arrow", "arrowhead")}  # tp, pred, gold
    link = {k: [0, 0, 0] for k in ("detector", "gold_outlines")}
    t0 = time.time()
    for k, iid in enumerate(held[: args.n_eval]):
        ann = annotation(iid)
        img = Image.open(ai2d.AI2D_DIR / "images" / iid).convert("RGB")
        arrows, heads = det.detect(img)
        gb, gl, _ = targets(ann, img.size)
        for c, lab, pred in (("arrow", 1, [a["bbox"] for a in arrows]), ("arrowhead", 2, heads)):
            gold = [b for b, l_ in zip(gb, gl) if l_ == lab]
            used = set()
            for p in pred:
                j = max(range(len(gold)), key=lambda i: _iou(p, gold[i]), default=None)
                if j is not None and j not in used and _iou(p, gold[j]) >= 0.5:
                    used.add(j)
            box[c][0] += len(used)
            box[c][1] += len(pred)
            box[c][2] += len(gold)
        nodes, gold_edges = gold_nodes(ann)
        lab = {n.id: norm(n.label) for n in nodes}
        gold_arrows = [{"points": a["polygon"]} for a in ann.get("arrows", {}).values()]
        gold_heads = [[h["rectangle"][0][0], h["rectangle"][0][1], h["rectangle"][1][0], h["rectangle"][1][1]] for h in ann.get("arrowHeads", {}).values()]
        for name, (A, Hd) in (("detector", (arrows, heads)), ("gold_outlines", (gold_arrows, gold_heads))):
            pred = {(lab[s], lab[t]) for s, t in link_arrows(A, Hd, nodes, img.size)}
            link[name][0] += len(pred & gold_edges)
            link[name][1] += len(pred)
            link[name][2] += len(gold_edges)
        if k % 20 == 0:
            print(f"[{k + 1}/{min(args.n_eval, len(held))}] {time.time() - t0:.0f}s", flush=True)

    def prf(tp, np_, ng):
        p, r = (tp / np_ if np_ else 0.0), (tp / ng if ng else 0.0)
        return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
                "tp": tp, "pred": np_, "gold": ng}

    res = {"n_diagrams": min(args.n_eval, len(held)), "score_threshold": args.score,
           "detection_iou50": {c: prf(*v) for c, v in box.items()},
           "arrow_f1_on_gold_parts": {k: prf(*v) for k, v in link.items()},
           "note": "arrow_f1_on_gold_parts: detected (or true) arrow outlines attached to the GOLD parts with "
                   "studylens.arrows.link_arrows; gold_outlines is the ceiling of the linking rule."}
    (CKPT / args.run / "val_metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


def sweep(args) -> dict:
    """Run the detector once at a low threshold on the held-out AI2D diagrams and on held-out synthetic
    diagrams, then score arrow F1 (detected arrows linked to the gold parts) for every pair of per-class
    thresholds. Writes checkpoints/<run>/sweep.json; use the best pair as ARROW_SCORE / ARROW_HEAD_SCORE."""
    from studylens.arrows import ArrowDetector, link_arrows

    _, held = split(args.n_holdout)
    det = ArrowDetector(CKPT / args.run / "arrow_detector.pt", score=0.2, score_head=0.2)
    cache = []
    for k, iid in enumerate(held[: args.n_eval]):
        ann = annotation(iid)
        img = Image.open(ai2d.AI2D_DIR / "images" / iid).convert("RGB")
        A, Hd, hs = det.detect(img, with_head_scores=True)
        nodes, gold = gold_nodes(ann)
        cache.append(("ai2d", img.size, A, Hd, hs, nodes, gold, {n.id: norm(n.label) for n in nodes}))
        if k % 25 == 0:
            print(f"[ai2d {k + 1}] ", flush=True)
    for i in range(args.n_synth_eval):
        img, _, t = synth_targets(SYNTH_VAL_SEED0 + i)
        A, Hd, hs = det.detect(img, with_head_scores=True)
        nodes = [Node(id=b, label=b, bbox=box, label_bbox=box) for b, box in t["boxes"].items()]
        cache.append(("synth", img.size, A, Hd, hs, nodes, set(t["edges"]), {n.id: n.id for n in nodes}))
    grid = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    res = []
    for sa in grid:
        for sh in grid:
            tot = {"ai2d": [0, 0, 0], "synth": [0, 0, 0]}
            for kind, size, A, Hd, hs, nodes, gold, lab in cache:
                A2 = [a for a in A if a["score"] >= sa]
                H2 = [h for h, s_ in zip(Hd, hs) if s_ >= sh]
                pred = {(lab[s_], lab[t_]) for s_, t_ in link_arrows(A2, H2, nodes, size)}
                v = tot[kind]
                v[0] += len(pred & gold); v[1] += len(pred); v[2] += len(gold)

            def f1(v):
                p, r = (v[0] / v[1] if v[1] else 0), (v[0] / v[2] if v[2] else 0)
                return round(2 * p * r / (p + r), 3) if p + r else 0.0
            res.append({"score_arrow": sa, "score_head": sh, "ai2d_f1": f1(tot["ai2d"]), "synth_f1": f1(tot["synth"])})
    res.sort(key=lambda r: -r["ai2d_f1"])
    out = {"n_ai2d": min(args.n_eval, len(held)), "n_synth": args.n_synth_eval, "best": res[0], "grid": res}
    (CKPT / args.run / "sweep.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("n_ai2d", "n_synth", "best")}, indent=1))
    print("top 5:", json.dumps(res[:5]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="arrows")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n-holdout", type=int, default=150)
    ap.add_argument("--limit", type=int, default=0, help="train on only this many diagrams (smoke tests)")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--n-eval", type=int, default=150)
    ap.add_argument("--score", type=float, default=0.7, help="arrow score threshold")
    ap.add_argument("--score-head", type=float, default=None, help="arrowhead score threshold (default: --score)")
    ap.add_argument("--aug", action="store_true", help="Phase 3 augmentation (scale, rotations, flips, contrast)")
    ap.add_argument("--synth", type=int, default=0, help="synthetic flowchart diagrams added per epoch")
    ap.add_argument("--min-size", type=int, default=640)
    ap.add_argument("--max-size", type=int, default=1024)
    ap.add_argument("--init", default="", help="start from these detector weights (warm start)")
    ap.add_argument("--sweep", action="store_true", help="with --eval: per-class threshold sweep")
    ap.add_argument("--n-synth-eval", type=int, default=150, help="held-out synthetic diagrams for --sweep")
    args = ap.parse_args(argv)
    if args.eval:
        evaluate(args)
    else:
        train(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
