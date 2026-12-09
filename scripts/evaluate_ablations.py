"""E-D: ablations of the Phase 3 system. Each row removes one input or one component; nothing else changes.

Phase 1 promised: "Ablations remove OCR text, edges or coordinates from E3." On top of those, each Phase 3
graph component is switched off in turn.

  full          the frozen Phase 3 scene graph (OCR, learned grouping, shapes + picture regions, v3 detector, v2 linker)
  no_edges      the same parts, no arrows
  no_text       the same graph, labels removed (the query cannot name any part)
  no_coords     region geometry removed: every part is its label box when arrows are linked to parts
                (the query itself never reads coordinates; they matter for linking arrows and for pointing)
  hand_grouping the Phase 2 hand rule instead of the learned text grouping
  no_pictures   enclosing shapes only, no picture regions
  linker_v1     the Phase 2 arrow linker instead of v2
  vlm_graph     (pilot only) Phase 2: labels and arrows read by Qwen2.5-VL instead of OCR + detector; from
                results/pilot_eval.json (E3-zs), not recomputed

Per row:
  graph only    accuracy of the keyword-rule graph query alone (unparsed or unanswered counts as wrong)
  routed        the app's policy: the graph answer for rule-parsed questions it answers, otherwise the cached
                image-only Qwen answer (E2) for the same question (pilot: results/pilot_eval.json;
                counterfactual: results/counterfactual_eval.json). No model is run.
  label / arrow F1 of the graph against the true graph

Sets: pilot (27 synthetic, 304 q), counterfactual (48 synthetic, 273 q), heldout (150 AI2D, graph F1 only).
Everything runs on the CPU; OCR and detections are cached in external/graph_eval/.

    python scripts/evaluate_ablations.py                 # all three sets
    python scripts/evaluate_ablations.py --sets pilot

Writes results/ablations.json (AI2D rows: numbers only).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from PIL import Image  # noqa: E402

from evaluate_extraction_split import extraction, graph_answer, prf  # noqa: E402
from evaluate_graph import OCR_CACHE, ocr_lines, our_parts  # noqa: E402
from studylens import arrows as arrows_mod  # noqa: E402
from studylens.datasets import ai2d  # noqa: E402
from studylens.evalkit import accuracy, mcnemar_exact  # noqa: E402
from studylens.schema import DiagramGraph, Edge, Node  # noqa: E402
from train_arrow_detector import split  # noqa: E402

ROWS = ("full", "no_edges", "no_text", "no_coords", "hand_grouping", "no_pictures", "linker_v1")
DATA = {"pilot": ROOT / "data" / "synthetic", "counterfactual": ROOT / "data" / "counterfactual"}


def load_set(name: str):
    """[(image_id, path, true graph, questions)], and {qid: E2 correct} for the QA sets."""
    if name == "heldout":
        held = set(split(150)[1])
        return [(d.image_id, d.image_path, d.graph, []) for d in ai2d.load("train") if d.image_id in held], {}
    m = json.loads((DATA[name] / "manifest.json").read_text())
    items = [(d["file"], DATA[name] / d["file"], DiagramGraph.from_dict(d["graph"]),
              [{"qid": f"{d['file']}#{k}", "text": q["question"], "gold": q["gold"], "entities": q["entities"]}
               for k, q in enumerate(d["questions"])]) for d in m["diagrams"]]
    res = "pilot_eval.json" if name == "pilot" else "counterfactual_eval.json"
    e2 = {r["qid"]: r["E2"]["correct"] for r in json.loads((ROOT / "results" / res).read_text())["records"] if "E2" in r}
    return items, e2


def build(row: str, lines, img, A, H, grouping, hand) -> DiagramGraph:
    nodes = our_parts(lines, img, A, H, row != "no_pictures", hand if row == "hand_grouping" else grouping)
    link_nodes = [Node(id=n.id, label=n.label, bbox=n.label_bbox, label_bbox=n.label_bbox) for n in nodes] \
        if row == "no_coords" else nodes
    linker = arrows_mod.link_arrows_v1 if row == "linker_v1" else arrows_mod.link_arrows
    edges = [] if row == "no_edges" else [Edge(source=s, target=t) for s, t in linker(A, H, link_nodes, img.size)]
    if row == "no_text":
        nodes = [Node(id=n.id, label="", bbox=n.bbox, label_bbox=n.label_bbox) for n in nodes]
    return DiagramGraph(nodes=nodes, edges=edges)


def run_set(name: str, det, grouping, client_box: list) -> dict:
    items, e2 = load_set(name)
    ocr = {}
    p = OCR_CACHE / f"ocr_{name}.jsonl"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                ocr[r["image_id"]] = r["lines"]
    dpath = OCR_CACHE / f"det_{name}.pkl"
    dets = pickle.loads(dpath.read_bytes()) if dpath.exists() else {}
    stats = {r: {"ent": [0, 0, 0], "edg": [0, 0, 0], "graph": [], "routed": []} for r in ROWS}
    t0 = time.time()
    for k, (iid, path, true_g, qs) in enumerate(items):
        img = Image.open(path).convert("RGB")
        if iid not in dets:
            dets[iid] = det().detect(img)
        if iid not in ocr and client_box[0] is None:
            from studylens.ocr import OCRClient
            client_box[0] = OCRClient()
        lines = ocr_lines(name, iid, img, ocr, client_box[0])
        A, H = dets[iid]
        for row in ROWS:
            g = build(row, lines, img, A, H, grouping, None)
            e1, e2_, _, _ = extraction(true_g, g)
            for acc, v in ((stats[row]["ent"], e1), (stats[row]["edg"], e2_)):
                for j in range(3):
                    acc[j] += v[j]
            for q in qs:
                st, ok, s = graph_answer(q, g)
                used = st == "answered" and str(s.get("parser") or "").startswith("rules")
                stats[row]["graph"].append((q["qid"], ok))
                if q["qid"] in e2:
                    stats[row]["routed"].append((q["qid"], ok if used else e2[q["qid"]]))
        if (k + 1) % 10 == 0:
            print(f"  {name} [{k + 1}/{len(items)}] {time.time() - t0:.0f}s", flush=True)
            dpath.write_bytes(pickle.dumps(dets))
    dpath.write_bytes(pickle.dumps(dets))

    out = {"n_diagrams": len(items), "n_questions": sum(len(q) for *_, q in items), "rows": {}}
    full = {r: dict(stats["full"][r]) for r in ("graph", "routed")}
    for row in ROWS:
        s = stats[row]
        o = {"labels_f1": prf(*s["ent"])["f1"], "arrows": prf(*s["edg"])}
        for kind in ("graph", "routed"):
            if s[kind]:
                o[kind] = accuracy([ok for _, ok in s[kind]])
                if row != "full":
                    o[kind]["vs_full_mcnemar"] = mcnemar_exact([full[kind][q] for q, _ in s[kind]], [ok for _, ok in s[kind]])
        out["rows"][row] = o
    if e2:
        out["rows"]["E2_image_only"] = {"routed": accuracy([e2[q] for q, _ in stats["full"]["routed"]])}
    if name == "pilot":  # Phase 2 VLM-read graph, from the Phase 2 results
        recs = json.loads((ROOT / "results" / "pilot_eval.json").read_text())
        r_zs = [(r["E3-zs"].get("source") == "graph_query" and str(r["E3-zs"].get("parser") or "").startswith("rules")
                 and r["E3-zs"].get("query_status") == "answered", r["E3-zs"]["correct"], r["E2"]["correct"])
                for r in recs["records"]]
        ex = recs["summary"]["extraction"]["zs"]
        out["rows"]["vlm_graph"] = {"labels_f1": ex["entities"]["f1"], "arrows": ex["edges"],
                                    "graph": accuracy([int(u and c) for u, c, _ in r_zs]),
                                    "routed": accuracy([c if u else e for u, c, e in r_zs]),
                                    "note": "Phase 2 E3-zs (Qwen reads labels and arrows), from results/pilot_eval.json"}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["pilot", "counterfactual", "heldout"])
    ap.add_argument("--weights", default=str(ROOT / "checkpoints" / "checkpoints_v3" / "arrow_detector.pt"))
    args = ap.parse_args(argv)
    from studylens.dsg import load_grouping_model

    grouping = load_grouping_model()
    if grouping is None:
        raise SystemExit("checkpoints/grouping_model.json is missing")
    holder = {}

    def det():
        if "d" not in holder:
            holder["d"] = arrows_mod.ArrowDetector(args.weights, score=0.6, score_head=0.7)
        return holder["d"]

    client_box = [None]
    out_path = ROOT / "results" / "ablations.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    res.setdefault("sets", {})
    for name in args.sets:
        print(name, flush=True)
        res["sets"][name] = run_set(name, det, grouping, client_box)
    if client_box[0] is not None:
        client_box[0].close()
    res.update(title="E-D: ablations of the Phase 3 system", rows=list(ROWS),
               system={"detector": "checkpoints_v3/arrow_detector.pt", "score": 0.6, "score_head": 0.7,
                       "query": "keyword rules; routed = graph answer if rule-parsed and answered, else cached E2"})
    out_path.write_text(json.dumps(res, indent=1))
    for name, s in res["sets"].items():
        print(f"\n{name}: {s['n_diagrams']} diagrams, {s['n_questions']} questions")
        for row, o in s["rows"].items():
            g = f"{o['graph']['accuracy']:.3f}" if "graph" in o else "  -  "
            r = f"{o['routed']['accuracy']:.3f}" if "routed" in o else "  -  "
            a = f"{o['arrows']['f1']:.3f}" if "arrows" in o else "  -  "
            lf = f"{o['labels_f1']:.3f}" if "labels_f1" in o else "  -  "
            print(f"  {row:15s} graph {g}  routed {r}  labels F1 {lf}  arrows F1 {a}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
