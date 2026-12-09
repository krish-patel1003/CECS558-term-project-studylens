"""E-E: failure analysis of the Phase 3 system. Every wrong or abstained answer gets one primary cause.

Failures are taken from the full Phase 3 system under the app's routed policy (scripts/evaluate_ablations.py,
row "full") on the two sets where both the true graph and every answer are available:
  pilot           27 synthetic diagrams, 304 questions
  counterfactual  48 synthetic diagrams, 273 questions (textbook processes with reversed arrows)
(AI2D failures of the graph query are analysed in docs/evaluation.md §7; AI2D answers stay on Drive.)

For each failure two things are recorded:
  path    who gave the final answer: "graph" (rule-parsed and answered by the query) or "E2" (the question
          went to the image-only model, which was wrong)
  cause   the root cause, checked against the true graph, in this order (a correct "not shown" from the
          graph is checked first: then it is "routing" whatever else is missing):
            missing part     a question entity (or an end of a missed arrow) is not among our labels and
                             nothing close is: OCR missed it, so no arrow can attach to it
            OCR misread      ... but a label of ours is a near match (e.g. "_arge intestine")
            merged label     ... and it is inside a longer label of ours (two text lines grouped together)
            missing arrow    a true arrow touching a question entity is missing (for whole-graph questions:
                             path, ancestors, descendants, start and end points, any true arrow)
            reversed arrow   ... is present the wrong way round
            spurious arrow   we have an arrow touching an entity that is not in the true graph
            rule gap         the graph is right but the keyword rules do not parse the question
            parser misread   parsed and answered from a correct graph, still wrong
            routing          the graph correctly found no supporting arrow (the answer is "not shown"),
                             but the routed policy passed the question to E2, which answered from memory
  "Explanation contradicts the fact" needs the cached explanations (Colab); it is left to E-F.

    python scripts/failure_analysis.py          # needs the OCR / detection caches from evaluate_ablations.py

Writes results/failure_analysis.json and docs/figures/failure_case_{1,2,3}.png (synthetic data only).
"""

from __future__ import annotations

import difflib
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from PIL import Image, ImageDraw  # noqa: E402

from evaluate_ablations import build, load_set  # noqa: E402
from evaluate_extraction_split import graph_answer  # noqa: E402
from evaluate_graph import OCR_CACHE  # noqa: E402
from studylens.datasets.ai2d import norm  # noqa: E402
from studylens.dsg import load_grouping_model  # noqa: E402

FIX = {
    "missing part": "better OCR (higher input resolution) and grouping",
    "merged label": "grouping: split lines that belong to different parts",
    "OCR misread": "OCR at a higher resolution; fuzzy matching of question entities to labels",
    "missing arrow": "detector recall: more varied training arrows, lower score threshold with a precision check",
    "reversed arrow": "arrowhead detection and the head-to-end rule in the linker",
    "spurious arrow": "detector precision; reject arrows whose ends do not reach a part",
    "rule gap": "more question templates, or a constrained parser for structural questions",
    "parser misread": "fix the rule or the answer formatting",
    "routing": "honour a rule-parsed abstention when the detector is confident (E3-abs, §6)",
}


def edges_of(g):
    return {(norm(g.label_of(e.source)), norm(g.label_of(e.target))) for e in g.edges}


GLOBAL = {"path", "ancestors", "descendants", "sources", "sinks"}  # answers depend on the whole graph


def cause_of(q, path, st, true_g, g) -> tuple[str, dict]:
    if q["gold"]["type"] == "abstain" and st == "abstained":
        return "routing", {}  # the graph was right ("not shown"); the routed policy overrode it
    labels = {norm(n.label) for n in g.nodes}
    ents = [norm(e) for e in q["entities"]]
    te, oe = edges_of(true_g), edges_of(g)
    for e in ents:
        if e not in labels:
            merged = [l for l in labels if e in l and l != e]
            if merged:
                return "merged label", {"entity": e, "merged_into": merged[:1]}
            near = difflib.get_close_matches(e, list(labels), n=1, cutoff=0.8)
            if near:
                return "OCR misread", {"entity": e, "read_as": near[0]}
            return "missing part", {"entity": e}
    if q.get("kind") in GLOBAL:
        rel_t, rel_o = te, oe
    else:  # arrows touching a question entity
        touch = lambda E: {x for x in E if x[0] in ents or x[1] in ents}  # noqa: E731
        rel_t, rel_o = touch(te), touch(oe)
    missed, extra = rel_t - oe, rel_o - te
    rev = {x for x in missed if (x[1], x[0]) in oe}
    if rev:
        return "reversed arrow", {"arrows": sorted(rev)}
    unlabelled = sorted({x for e in missed for x in e if x not in labels})
    if unlabelled:  # the arrow cannot be attached: one of its parts was never read
        return "missing part", {"entity": unlabelled[0], "arrows": sorted(missed)}
    if missed:
        return "missing arrow", {"arrows": sorted(missed)}
    if extra:
        return "spurious arrow", {"arrows": sorted(extra)}
    if path == "E2":
        return "rule gap", {"query_status": st}
    return "parser misread", {"query_status": st}


def _crosses(p1, p2, p3, p4) -> bool:
    def o(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return o(p1, p2, p3) * o(p1, p2, p4) < 0 and o(p3, p4, p1) * o(p3, p4, p2) < 0


def crossing_counts(true_g, g, acc: dict) -> None:
    """True arrows whose parts we read: found vs missed, and whether each crosses another true arrow
    (straight centre-to-centre segments; arrows sharing a part are not counted as crossing)."""
    c = {norm(n.label): ((n.bbox[0] + n.bbox[2]) / 2, (n.bbox[1] + n.bbox[3]) / 2) for n in true_g.nodes if n.bbox}
    te, oe, labels = edges_of(true_g), edges_of(g), {norm(n.label) for n in g.nodes}
    for e in te:
        if e[0] in labels and e[1] in labels and e[0] in c and e[1] in c:
            x = any(_crosses(c[e[0]], c[e[1]], c[f[0]], c[f[1]]) for f in te if not set(f) & set(e) and f[0] in c and f[1] in c)
            k = "found" if e in oe else "missed"
            acc[k]["n"] += 1
            acc[k]["crossing"] += int(x)


def draw_case(img, true_g, g, path: Path, title: str):
    """Our graph over the image: green = correct arrow, red = missed true arrow, orange = spurious."""
    im = img.copy()
    d = ImageDraw.Draw(im)
    centre = {}
    for gg in (true_g, g):
        for n in gg.nodes:
            b = n.bbox or n.label_bbox
            if b:
                centre.setdefault(norm(n.label), ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
    te, oe = edges_of(true_g), edges_of(g)
    for (s, t), col in [(x, "#2e9e44") for x in te & oe] + [(x, "#d62728") for x in te - oe] + [(x, "#ff9f1c") for x in oe - te]:
        if s in centre and t in centre:
            (x0, y0), (x1, y1) = centre[s], centre[t]
            d.line([(x0, y0), (x1, y1)], fill=col, width=5)
            d.ellipse([x1 - 9, y1 - 9, x1 + 9, y1 + 9], fill=col)
    x = im.width - 330
    for k, (txt, col) in enumerate((("arrow found", "#2e9e44"), ("true arrow missed", "#d62728"), ("arrow not in the figure", "#ff9f1c"))):
        d.line([(x, 20 + 22 * k), (x + 30, 20 + 22 * k)], fill=col, width=5)
        d.text((x + 40, 11 + 22 * k), txt, fill="black", font_size=16)
    d.rectangle([0, im.height - 34, im.width, im.height], fill="white")
    d.text((10, im.height - 28), title, fill="black", font_size=18)
    im.save(path)


def main() -> int:
    grouping = load_grouping_model()
    recs = []
    keep = {}
    cross = {"found": {"n": 0, "crossing": 0}, "missed": {"n": 0, "crossing": 0}}
    for name in ("pilot", "counterfactual"):
        items, e2 = load_set(name)
        ocr = {}
        for line in (OCR_CACHE / f"ocr_{name}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                ocr[r["image_id"]] = r["lines"]
        dets = pickle.loads((OCR_CACHE / f"det_{name}.pkl").read_bytes())
        man = json.loads((ROOT / "data" / ("synthetic" if name == "pilot" else "counterfactual") / "manifest.json").read_text())
        kinds = {f"{d['file']}#{k}": q.get("kind") for d in man["diagrams"] for k, q in enumerate(d["questions"])}
        e2_answer = {r["qid"]: r["E2"]["answer"] for r in json.loads((ROOT / "results" / (
            "pilot_eval.json" if name == "pilot" else "counterfactual_eval.json")).read_text())["records"]}
        for iid, p, true_g, qs in items:
            img = Image.open(p).convert("RGB")
            A, H = dets[iid]
            g = build("full", ocr[iid], img, A, H, grouping, None)
            crossing_counts(true_g, g, cross)
            for q in qs:
                q = {**q, "kind": kinds[q["qid"]]}
                st, ok, s = graph_answer(q, g)
                used = st == "answered" and str(s.get("parser") or "").startswith("rules")
                final_ok = ok if used else e2[q["qid"]]
                if final_ok:
                    continue
                path = "graph" if used else "E2"
                cause, det = cause_of(q, path, st, true_g, g)
                recs.append({"set": name, "qid": q["qid"], "question": q["text"], "kind": q["kind"], "gold": q["gold"],
                             "path": path, "query_status": st,
                             "answer": s.get("answer") if used else e2_answer.get(q["qid"]),
                             "cause": cause, "detail": det})
                keep[q["qid"]] = (img, true_g, g)
    by = Counter(r["cause"] for r in recs)
    table = {c: {"n": n, "pilot": sum(r["cause"] == c and r["set"] == "pilot" for r in recs),
                 "counterfactual": sum(r["cause"] == c and r["set"] == "counterfactual" for r in recs),
                 "answered_by_graph": sum(r["cause"] == c and r["path"] == "graph" for r in recs),
                 "fix": FIX[c]} for c, n in by.most_common()}
    # three illustrated cases: the most common extraction cause, the routing cause, and one more extraction cause
    picks = []
    for c in ("missing arrow", "routing", "OCR misread", "missing part", "merged label", "rule gap"):
        r = next((r for r in recs if r["cause"] == c), None)
        if r and len(picks) < 3:
            picks.append(r)
    figs = ROOT / "docs" / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    for k, r in enumerate(picks, 1):
        img, tg, g = keep[r["qid"]]
        draw_case(img, tg, g, figs / f"failure_case_{k}.png", f"Case {k} ({r['cause']}): {r['question']}")
        r["figure"] = f"docs/figures/failure_case_{k}.png"
    out = {"title": "E-E: failure analysis of the Phase 3 system (routed policy)",
           "n_failures": len(recs), "n_questions": {"pilot": 304, "counterfactual": 273},
           "by_path": dict(Counter(r["path"] for r in recs)), "causes": table,
           "true_arrows_by_crossing": cross,
           "cases": [r["qid"] for r in picks], "records": recs}
    (ROOT / "results" / "failure_analysis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "records"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
