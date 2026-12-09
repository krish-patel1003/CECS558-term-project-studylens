"""E-C: how much of the remaining error is the graph? Same questions on the TRUE graph (E3*) and on OUR graph (E3).

Both graphs go through the same deterministic NetworkX query with the keyword rules only (no model), so any
difference between them is extraction error, and what E3* still gets wrong is query/reasoning error.

Our graph is the Phase 3 scene graph without any VLM call: PaddleOCR, learned text grouping, enclosing shapes /
picture regions, the v3 arrow detector (thresholds 0.6 / 0.7 from the sweep) and the v2 arrow linker.
(The app also lets Qwen ground parts that have no shape; that only moves boxes, not labels or arrows.)

Sets:
  pilot    the 27 synthetic Phase 2 diagrams (304 questions, exact gold answers)
  heldout  the detector's 150 held-out AI2D train diagrams (never used to train the detector or the grouping);
           AI2D multiple-choice questions, true graph from the AI2D annotation

For each question that the rules parse on either graph, its outcome is put in one cell of
{right on true graph, wrong/unanswered} x {right on ours, wrong/unanswered}, and every loss is given a cause
read off the query status on our graph: label not found, no supporting arrow, wrong answer from a wrong arrow.

    python scripts/evaluate_extraction_split.py --set pilot
    python scripts/evaluate_extraction_split.py --set heldout --weights checkpoints/checkpoints_v3/arrow_detector.pt

Writes results/extraction_split_<set>.json (AI2D: ids and numbers only, AI2D is non-commercial).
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
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from PIL import Image  # noqa: E402

from evaluate_graph import OCR_CACHE, gold_arrows, ocr_lines, our_parts  # noqa: E402
from studylens import arrows as arrows_mod  # noqa: E402
from studylens.datasets import ai2d  # noqa: E402
from studylens.datasets.ai2d import norm  # noqa: E402
from studylens.evalkit import accuracy, mcnemar_exact, score_e3  # noqa: E402
from studylens.pipelines import combine_e3  # noqa: E402
from studylens.query import structured_answer  # noqa: E402
from studylens.schema import DiagramGraph, Edge  # noqa: E402
from train_arrow_detector import annotation, split  # noqa: E402

PILOT = ROOT / "data" / "synthetic"


def load_items(set_name: str):
    """[(image_id, image_path, true DiagramGraph, [question dict])]."""
    if set_name == "pilot":
        m = json.loads((PILOT / "manifest.json").read_text())
        return [(d["file"], PILOT / d["file"], DiagramGraph.from_dict(d["graph"]),
                 [{"qid": f"{d['file']}#{k}", "text": q["question"], "gold": q["gold"], "entities": q["entities"],
                   "kind": q.get("kind")} for k, q in enumerate(d["questions"])]) for d in m["diagrams"]]
    _, held = split(150)
    held = set(held)
    out = []
    for d in ai2d.load("train"):
        if d.image_id in held:
            out.append((d.image_id, d.image_path, d.graph,
                        [{"qid": q.qid, "text": q.text, "choices": q.choices, "answer": q.answer} for q in d.questions]))
    return out


def our_graph(iid, path, set_name, det, grouping, ocr_cache, client, gcache: dict) -> DiagramGraph:
    if iid in gcache:
        return DiagramGraph.from_dict(gcache[iid])
    img = Image.open(path).convert("RGB")
    A, H = det.detect(img)
    lines = ocr_lines(set_name, iid, img, ocr_cache, client)
    nodes = our_parts(lines, img, A, H, True, grouping)
    edges = [Edge(source=s, target=t) for s, t in arrows_mod.link_arrows(A, H, nodes, img.size)]
    g = DiagramGraph(nodes=nodes, edges=edges)
    gcache[iid] = g.to_dict()
    with open(OCR_CACHE / f"split_graphs_{set_name}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"image_id": iid, "graph": gcache[iid]}) + "\n")
    return g


def graph_answer(q: dict, g: DiagramGraph):
    """(status, correct) for the rules-only graph query; status in answered / abstained / not_parsed / other."""
    s = structured_answer(q["text"], g, q.get("choices"), parser=None)
    if not str(s.get("parser") or "").startswith("rules") or s["status"] not in ("answered", "abstained"):
        return s["status"], 0, s
    if "choices" in q:  # AI2D multiple choice: an abstention is never right
        return s["status"], int(s["status"] == "answered" and s.get("choice_index") == q["answer"]), s
    res = combine_e3(s, None, g)
    labels = [n.label for n in g.nodes]
    return s["status"], int(score_e3(res, q["gold"], q["entities"], labels, g)), s


def prf(tp, np_, ng):
    p, r = (tp / np_ if np_ else 0.0), (tp / ng if ng else 0.0)
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
            "tp": tp, "pred": np_, "gold": ng}


def extraction(true_g: DiagramGraph, g: DiagramGraph):
    tl, ol = {norm(n.label) for n in true_g.nodes} - {""}, {norm(n.label) for n in g.nodes} - {""}
    te = {(norm(true_g.label_of(e.source)), norm(true_g.label_of(e.target))) for e in true_g.edges}
    oe = {(norm(g.label_of(e.source)), norm(g.label_of(e.target))) for e in g.edges}
    return (len(tl & ol), len(ol), len(tl)), (len(te & oe), len(oe), len(te)), (sum(a in ol and b in ol for a, b in te), len(te)), \
        {"missing_labels": len(tl - ol), "missed_arrows": len(te - oe), "spurious_arrows": len(oe - te),
         "reversed_arrows": len({(b, a) for a, b in te} & (oe - te))}


def loss_cause(r: dict) -> str:
    """Primary cause of an extraction loss, from the query status on our graph and the diagram's graph errors."""
    if r["ours_status"] in ("unknown_entity", "unparsed", "not_structural") and r["missing_labels"]:
        return "label missing from our graph (OCR / grouping)"
    if r["reversed_arrows"]:
        return "reversed arrow"
    if r["missed_arrows"] and not r["spurious_arrows"]:
        return "missed arrow"
    if r["spurious_arrows"] and not r["missed_arrows"]:
        return "spurious arrow"
    if r["missed_arrows"]:
        return "missed and spurious arrows"
    return f"other ({r['ours_status']})"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=("pilot", "heldout"), default="pilot")
    ap.add_argument("--weights", default=str(ROOT / "checkpoints" / "checkpoints_v3" / "arrow_detector.pt"))
    ap.add_argument("--score", type=float, default=0.6)
    ap.add_argument("--score-head", type=float, default=0.7)
    args = ap.parse_args(argv)

    from studylens.dsg import load_grouping_model
    from studylens.ocr import OCRClient

    items = load_items(args.set)
    ocr_cache, gcache = {}, {}
    for name, store in ((f"ocr_{args.set}.jsonl", ocr_cache), (f"split_graphs_{args.set}.jsonl", gcache)):
        p = OCR_CACHE / name
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    store[r["image_id"]] = r.get("lines", r.get("graph"))
    need = [i for i, *_ in items if i not in gcache]
    det = arrows_mod.ArrowDetector(args.weights, score=args.score, score_head=args.score_head) if need else None
    client = OCRClient() if any(i not in ocr_cache for i in need) else None
    grouping = load_grouping_model()

    recs, ent, edg, both = [], [0, 0, 0], [0, 0, 0], [0, 0]
    per_diag = []
    t0 = time.time()
    for k, (iid, path, true_g, qs) in enumerate(items):
        g = our_graph(iid, path, args.set, det, grouping, ocr_cache, client, gcache)
        e1, e2, e3, diag = extraction(true_g, g)
        for acc, v in ((ent, e1), (edg, e2)):
            for j in range(3):
                acc[j] += v[j]
        both[0] += e3[0]; both[1] += e3[1]
        per_diag.append(e2)
        for q in qs:
            st_t, ok_t, s_t = graph_answer(q, true_g)
            st_o, ok_o, s_o = graph_answer(q, g)
            recs.append({"qid": q["qid"], "image_id": iid, "true_status": st_t, "ours_status": st_o,
                         "true_correct": ok_t, "ours_correct": ok_o, **diag,
                         "parsed": int(str(s_t.get("parser") or s_o.get("parser") or "").startswith("rules"))})
        if (k + 1) % 10 == 0:
            print(f"[{k + 1}/{len(items)}] {time.time() - t0:.0f}s", flush=True)
    if client is not None:
        client.close()

    parsed = [r for r in recs if r["parsed"]]
    cells = Counter((r["true_correct"], r["ours_correct"]) for r in parsed)
    lost = [r for r in parsed if r["true_correct"] and not r["ours_correct"]]
    cause = Counter(loss_cause(r) for r in lost)
    still = Counter(r["true_status"] for r in parsed if not r["true_correct"])
    # bootstrap CI of the gap, resampling diagrams
    by_img = {}
    for r in parsed:
        by_img.setdefault(r["image_id"], []).append(r)
    imgs, rng, gaps = list(by_img), random.Random(0), []
    for _ in range(1000):
        sample = [r for i in (rng.choice(imgs) for _ in imgs) for r in by_img[i]]
        gaps.append((sum(r["true_correct"] for r in sample) - sum(r["ours_correct"] for r in sample)) / max(1, len(sample)))
    gaps.sort()
    summary = {
        "set": args.set, "n_diagrams": len(items), "n_questions": len(recs),
        "rule_parsed_questions": len(parsed),
        "accuracy_true_graph_E3star": accuracy([r["true_correct"] for r in parsed]),
        "accuracy_our_graph_E3": accuracy([r["ours_correct"] for r in parsed]),
        "gap_ci95": [round(gaps[25], 3), round(gaps[974], 3)],
        "mcnemar": mcnemar_exact([r["true_correct"] for r in parsed], [r["ours_correct"] for r in parsed]),
        "cells": {"both_right": cells[(1, 1)], "true_only": cells[(1, 0)], "ours_only": cells[(0, 1)], "both_wrong": cells[(0, 0)]},
        "error_split_of_E3": {
            "total_E3_errors": len(parsed) - sum(r["ours_correct"] for r in parsed),
            "extraction (right on true graph, not on ours)": len(lost),
            "query/reasoning (wrong on the true graph too)": cells[(0, 0)],
        },
        "extraction_losses_by_cause": dict(cause),
        "true_graph_failures_by_status": dict(still),
        "extraction": {"labels": prf(*ent), "arrows": prf(*edg),
                       "true_arrows_with_both_labels_found": round(both[0] / max(1, both[1]), 3)},
        "system": {"detector": Path(args.weights).as_posix().split("checkpoints/")[-1], "score": args.score,
                   "score_head": args.score_head, "grouping": "learned" if grouping else "hand rule",
                   "regions": "shapes + pictures", "linker": "v2", "query": "keyword rules only (no model)"},
    }
    out = {"title": "E-C: extraction vs reasoning, same questions on the true graph and on ours", "summary": summary,
           "records": recs}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"extraction_split_{args.set}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
