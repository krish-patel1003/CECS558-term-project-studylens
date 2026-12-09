"""Score graph extraction (arrows between parts) on AI2D, without any language model.

The arrow stage has three error sources: the parts, the linking rule and the detector. This script
holds the first two apart:

  arrows = gold   AI2D's true arrow outlines and arrowheads  -> measures the LINKING rule alone
  arrows = det    our Mask R-CNN detections (needs checkpoints/arrow_detector.pt) -> detector + linking
  parts  = gold   AI2D's labelled parts (label box + labelled blob region)
  parts  = ocr    our parts, built as the app builds them: PaddleOCR lines -> grouping (learned model if
                  checkpoints/grouping_model.json exists, else the hand rule) -> enclosing shapes -> picture
                  regions. Edges are matched to gold by normalised label text. Compares the Phase 2
                  configuration (shape regions, linker v1) with Phase 3 (+ picture regions, linker v2).
                  OCR output is cached in external/graph_eval/ (derived from AI2D: not committed).

Sets (all from the AI2D TRAIN split; the test split is never touched here):
  tune     500 train diagrams with arrows, disjoint from the detector's 150 held-out diagrams (choices are made here)
  heldout  the detector's 150 held-out train diagrams (seed 458), for confirmation

    python scripts/evaluate_graph.py --set tune --linker v1 v2         # compare linking rules, seconds
    python scripts/evaluate_graph.py --set heldout --arrows det --linker v1 v2
    python scripts/evaluate_graph.py --set heldout --parts ocr                # end to end with our parts

Per-arrow diagnosis (gold arrows only): for each annotated arrow->edge, what the linker did with that one
arrow: correct, reversed, wrong part, no direction, same part at both ends, or too far from any part.
Output: results/graph_eval_<set>_<arrows>.json (ids and metrics only; no AI2D content).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from PIL import Image  # noqa: E402

from studylens import arrows as arrows_mod  # noqa: E402
from studylens.datasets import ai2d  # noqa: E402
from studylens.datasets.ai2d import norm  # noqa: E402
from train_arrow_detector import annotation, gold_nodes, split  # noqa: E402

LINKERS = {"v1": arrows_mod.link_arrows_v1, "v2": arrows_mod.link_arrows}


def sets(name: str, n_tune: int = 500) -> list[str]:
    train, held = split(150)
    if name == "heldout":
        return held
    with_arrows = [i for i in train if annotation(i).get("arrows")]
    random.Random(4580).shuffle(with_arrows)
    return with_arrows[:n_tune]


def gold_arrows(ann: dict):
    A = [{"id": k, "points": a["polygon"]} for k, a in ann.get("arrows", {}).items()]
    H = [[h["rectangle"][0][0], h["rectangle"][0][1], h["rectangle"][1][0], h["rectangle"][1][1]]
         for h in ann.get("arrowHeads", {}).values()]
    return A, H


def connector_edges(ann: dict, nodes) -> dict[str, tuple[str, str]]:
    """Gold arrow id -> (source label, target label), for directed linkages between labelled parts."""
    g, _ = ai2d.build_graph(ann)
    texts, blobs = ann.get("text", {}), ann.get("blobs", {})
    blob_label = {}
    for r in ann.get("relationships", {}).values():
        if r["category"] in ("intraObjectLabel", "intraObjectRegionLabel"):
            t, b = (r["origin"], r["destination"]) if r["origin"].startswith("T") else (r["destination"], r["origin"])
            if t in texts and b in blobs:
                blob_label.setdefault(b, norm(texts[t]["value"]))
    labels = {norm(n.label) for n in nodes}

    def lab(x):
        v = norm(texts[x]["value"]) if x in texts else blob_label.get(x)
        return v if v in labels else None

    out = {}
    for r in ann.get("relationships", {}).values():
        if r["category"] == "interObjectLinkage" and r.get("hasDirectionality") and r.get("connector", "").startswith("A"):
            s, t = lab(r["origin"]), lab(r["destination"])
            if s and t and s != t:
                out[r["connector"]] = (s, t)
    return out


def prf(tp, np_, ng):
    p, r = (tp / np_ if np_ else 0.0), (tp / ng if ng else 0.0)
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
            "tp": tp, "pred": np_, "gold": ng}


def bootstrap_f1(per, n=1000, seed=0):
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        s = [per[rng.randrange(len(per))] for _ in per]
        tp, np_, ng = (sum(x[i] for x in s) for i in range(3))
        vals.append(prf(tp, np_, ng)["f1"])
    vals.sort()
    return [vals[int(0.025 * n)], vals[int(0.975 * n) - 1]]


def run(ids, arrows_src: str, linkers: list[str], score: float | None, weights: str = "", score_head: float | None = None) -> dict:
    det = None
    if arrows_src == "det":
        det = arrows_mod.ArrowDetector(weights or arrows_mod.DEFAULT_WEIGHTS, score=score, score_head=score_head)
    per = {k: [] for k in linkers}
    diag = {k: Counter() for k in linkers}
    t0 = time.time()
    for k, iid in enumerate(ids):
        ann = annotation(iid)
        img = Image.open(ai2d.AI2D_DIR / "images" / iid).convert("RGB")
        nodes, gold = gold_nodes(ann)
        lab = {n.id: norm(n.label) for n in nodes}
        if det is not None:
            A, H = det.detect(img)
        else:
            A, H = gold_arrows(ann)
        conn = connector_edges(ann, nodes) if det is None else {}
        for name in linkers:
            fn = LINKERS[name]
            pred = {(lab[s], lab[t]) for s, t in fn(A, H, nodes, img.size)}
            per[name].append((len(pred & gold), len(pred), len(gold)))
            for a in A:  # per-arrow diagnosis, gold outlines only
                if a.get("id") not in conn:
                    continue
                gs, gt = conn[a["id"]]
                why = {}
                got = fn([a], H, nodes, img.size, explain=why)
                got = [(lab[s], lab[t]) for s, t in got]
                if (gs, gt) in got:
                    diag[name]["correct"] += 1
                elif (gt, gs) in got:
                    diag[name]["reversed"] += 1
                elif got:
                    diag[name]["wrong_part"] += 1
                else:
                    diag[name][why.get("reason", "skipped")] += 1
        if k % 100 == 0:
            print(f"[{k + 1}/{len(ids)}] {time.time() - t0:.0f}s", flush=True)
    res = {}
    for name in linkers:
        tp, np_, ng = (sum(x[i] for x in per[name]) for i in range(3))
        res[name] = {**prf(tp, np_, ng), "f1_ci95": bootstrap_f1(per[name]), "per_arrow": dict(diag[name])}
    return res


OCR_CACHE = ROOT / "external" / "graph_eval"
# (name, picture regions?, linker): Phase 2 system, the two changes alone, Phase 3 system
OCR_SYSTEMS = [("p2: shapes + v1", False, "v1"), ("shapes + v2", False, "v2"), ("pictures + v1", True, "v1"),
               ("p3: pictures + v2", True, "v2")]


def ocr_lines(set_name: str, iid: str, img, cache: dict, client) -> list[dict]:
    if iid not in cache:
        cache[iid] = client.read(img)
        path = OCR_CACHE / f"ocr_{set_name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"image_id": iid, "lines": cache[iid]}) + "\n")
    return cache[iid]


def our_parts(lines, img, A, H, pictures: bool, grouping):
    """Nodes as studylens.dsg.DSGExtractor builds them, without any VLM call (no grounding)."""
    from studylens import dsg
    from studylens.regions import binarise, picture_regions
    from studylens.schema import Node

    texts = dsg.number_texts(lines)
    ink = binarise(img)
    parts, _ = dsg.group_parts(texts, ink, img.size, model=grouping)
    pics = {}
    if pictures:
        free = {k: q["label_box"] for k, q in enumerate(parts) if q["shape"] is None}
        pics = picture_regions(ink, free, [t["box"] for t in texts], erase=arrows_mod.arrow_pixels(A, H, img.size),
                               shapes=[q["shape"] for q in parts if q["shape"] is not None])
    return [Node(id=f"n{k + 1}", label=q["label"], bbox=q["shape"] or pics.get(k) or q["label_box"], label_bbox=q["label_box"])
            for k, q in enumerate(parts)]


def run_ocr(set_name, ids, arrows_src, score, weights="", score_head=None) -> dict:
    from studylens.dsg import load_grouping_model
    from studylens.ocr import OCRClient

    cache = {}
    path = OCR_CACHE / f"ocr_{set_name}.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cache[r["image_id"]] = r["lines"]
    client = OCRClient()
    grouping = load_grouping_model()
    det = arrows_mod.ArrowDetector(weights or arrows_mod.DEFAULT_WEIGHTS, score=score, score_head=score_head) \
        if arrows_src == "det" else None
    # Two label matches: "exact" (normalised text, as in Phase 2) and "lenient" (spaces also ignored, so an OCR
    # reading such as "310 days" for "3-10 days" is not counted as a missing part). Same rule for every system.
    per = {(name, m): [] for name, _, _ in OCR_SYSTEMS for m in ("exact", "lenient")}
    found = {"exact": [0, 0], "lenient": [0, 0]}  # gold edges with both labels among our parts, all gold edges
    t0 = time.time()
    for k, iid in enumerate(ids):
        ann = annotation(iid)
        img = Image.open(ai2d.AI2D_DIR / "images" / iid).convert("RGB")
        _, gold = gold_nodes(ann)
        A, H = det.detect(img) if det is not None else gold_arrows(ann)
        lines = ocr_lines(set_name, iid, img, cache, client)
        for pictures in (False, True):
            nodes = our_parts(lines, img, A, H, pictures, grouping)
            for m, key in (("exact", lambda x: x), ("lenient", lambda x: x.replace(" ", ""))):
                lab = {n.id: key(norm(n.label)) for n in nodes}
                g = {(key(a), key(b)) for a, b in gold}
                if not pictures:
                    labels = set(lab.values())
                    found[m][0] += sum(a in labels and b in labels for a, b in g)
                    found[m][1] += len(g)
                for name, pic, linker in OCR_SYSTEMS:
                    if pic == pictures:
                        pred = {(lab[a], lab[b]) for a, b in LINKERS[linker](A, H, nodes, img.size)}
                        per[(name, m)].append((len(pred & g), len(pred), len(g)))
        if k % 25 == 0:
            print(f"[{k + 1}/{len(ids)}] {time.time() - t0:.0f}s", flush=True)
    res = {"grouping": "learned" if grouping else "hand rule"}
    for m in ("exact", "lenient"):
        r = {"gold_edges_with_both_labels_found": round(found[m][0] / max(1, found[m][1]), 3)}
        for name, _, _ in OCR_SYSTEMS:
            v = per[(name, m)]
            tp, np_, ng = (sum(x[i] for x in v) for i in range(3))
            r[name] = {**prf(tp, np_, ng), "f1_ci95": bootstrap_f1(v)}
        # paired bootstrap: Phase 3 minus Phase 2 F1, resampling diagrams
        a, b = per[(OCR_SYSTEMS[0][0], m)], per[(OCR_SYSTEMS[-1][0], m)]
        rng, diffs = random.Random(1), []
        for _ in range(1000):
            idx = [rng.randrange(len(a)) for _ in a]
            fa = prf(*(sum(a[i][j] for i in idx) for j in range(3)))["f1"]
            fb = prf(*(sum(b[i][j] for i in idx) for j in range(3)))["f1"]
            diffs.append(fb - fa)
        diffs.sort()
        r["p3_minus_p2_f1_ci95"] = [round(diffs[25], 3), round(diffs[974], 3)]
        res[m] = r
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="tune", choices=["tune", "heldout"])
    ap.add_argument("--arrows", default="gold", choices=["gold", "det"])
    ap.add_argument("--parts", default="gold", choices=["gold", "ocr"])
    ap.add_argument("--linker", nargs="+", default=["v1", "v2"], choices=list(LINKERS))
    ap.add_argument("--n", type=int, default=0, help="only the first n diagrams (quick runs)")
    ap.add_argument("--score", type=float, default=None, help="detector arrow threshold (default ARROW_SCORE or 0.7)")
    ap.add_argument("--score-head", type=float, default=None, help="detector arrowhead threshold (default: --score)")
    ap.add_argument("--weights", default="", help="detector weights (default checkpoints/arrow_detector.pt)")
    ap.add_argument("--tag", default="", help="suffix for the output file name")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args(argv)
    if not ai2d.available():
        print("AI2D not found: python scripts/get_ai2d.py --accept-license")
        return 2
    ids = sets(args.set)
    if args.n:
        ids = ids[: args.n]
    res = {"set": args.set, "n_diagrams": len(ids), "arrows": args.arrows, "parts": args.parts,
           "weights": Path(args.weights).name if args.weights else None, "score": args.score, "score_head": args.score_head}
    if args.parts == "ocr":
        res["systems"] = run_ocr(args.set, ids, args.arrows, args.score, args.weights, args.score_head)
    else:
        res["linkers"] = run(ids, args.arrows, args.linker, args.score, args.weights, args.score_head)
    print(json.dumps(res, indent=1))
    if not args.no_save:
        parts = "_ocrparts" if args.parts == "ocr" else ""
        out = ROOT / "results" / f"graph_eval_{args.set}_{args.arrows}{parts}{'_' + args.tag if args.tag else ''}.json"
        out.write_text(json.dumps(res, indent=1))
        print("wrote", out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
