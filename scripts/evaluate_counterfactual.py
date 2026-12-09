"""Counterfactual evaluation (spec E-B): do answers follow the arrows in the figure, or the textbook?

Data: data/counterfactual (scripts/make_counterfactual.py): 16 textbook processes, each drawn as taught,
with one arrow reversed and with all arrows reversed, the same questions on every variant.

Conditions (identical questions):
  E2   image + question -> Qwen2.5-VL-3B (the plain-VLM baseline)
  E3   the current StudyLens system: scene graph (PaddleOCR + learned grouping + arrow detector + regions)
       -> graph query; routed policy as in the app (rule-parsed questions answered by the graph, others by E2)
  E3*  the same query on the GOLD graph (upper bound: perfect extraction)

Measures:
  accuracy             per condition and variant
  consistency          (topic, question) pairs correct on the original AND on the modified variant
  memory rate          on modified variants, among questions whose drawn answer differs from the textbook
                       answer: the share answered with the TEXTBOOK answer (following memory, not the figure)
  McNemar              E2 vs E3 on the modified variants (paired, exact)

    python scripts/evaluate_counterfactual.py --no-model     # E3* with the keyword rules only, seconds
    python scripts/evaluate_counterfactual.py                # full run (GPU; ~1 h on a T4; resumable cache)

Writes results/counterfactual_eval.json (synthetic data: questions and answers included).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from studylens import qa_nl  # noqa: E402
from studylens.evalkit import Cache, accuracy, mcnemar_exact, score_e3  # noqa: E402
from studylens.pipelines import route_e3  # noqa: E402
from studylens.query import structured_answer  # noqa: E402
from studylens.schema import DiagramGraph  # noqa: E402

DATA = ROOT / "data" / "counterfactual"
CACHE = ROOT / "external" / "counterfactual_runs" / "cache.jsonl"
CONDS = ("E2", "E3", "E3*", "E3-abs", "E3*-abs")


def run(diagrams, cache: Cache, no_model: bool) -> None:
    vlm = dsg = None
    if not no_model:
        from studylens.dsg import DSGExtractor
        from studylens.extractors.qwen_vl import QwenVLExtractor
        from studylens.ocr import get_ocr

        vlm = QwenVLExtractor()
        vlm._load()
        dsg = DSGExtractor(vlm, get_ocr())  # arrow detector, learned grouping and picture regions when present
        print("arrow detector:", dsg.arrow_detector is not None, "| learned grouping:", dsg.grouping is not None, flush=True)
    t0 = time.time()
    for di, d in enumerate(diagrams):
        img = Image.open(DATA / d["file"]).convert("RGB")
        graphs = {"gold": DiagramGraph.from_dict(d["graph"])}
        if dsg is not None:
            key = f"dsg|{d['file']}"
            if cache.get(key) is None:
                t = time.time()
                g = dsg.extract(img)
                cache.put(key, {"graph": g.to_dict(), "latency_s": round(time.time() - t, 2)})
            graphs["dsg"] = DiagramGraph.from_dict(cache.get(key)["graph"])
        for qi, q in enumerate(d["questions"]):
            qid = f"{d['file']}#{qi}"
            if vlm is not None and cache.get(f"E2|{qid}") is None:
                cache.put(f"E2|{qid}", qa_nl.direct_answer(vlm, img, q["question"]))
            for gk, g in graphs.items():
                k = f"Q|{gk}|{qid}" if vlm is not None else f"Qrules|{gk}|{qid}"
                if cache.get(k) is None:
                    cache.put(k, structured_answer(q["question"], g, None, parser=vlm))
        print(f"[{di + 1}/{len(diagrams)}] {d['file']} ({time.time() - t0:.0f}s)", flush=True)


def summarize(diagrams, cache: Cache, no_model: bool) -> dict:
    recs = []
    for d in diagrams:
        gold_g = DiagramGraph.from_dict(d["graph"])
        dsg_rec = cache.get(f"dsg|{d['file']}")
        graphs = {"gold": gold_g, **({"dsg": DiagramGraph.from_dict(dsg_rec["graph"])} if dsg_rec else {})}
        labels = [n.label for n in gold_g.nodes]
        for qi, q in enumerate(d["questions"]):
            qid = f"{d['file']}#{qi}"
            e2 = cache.get(f"E2|{qid}")
            r = {"qid": qid, "topic": d["topic"], "title": d["title"], "variant": d["variant"], "tid": q["tid"],
                 "role": q["role"], "question": q["question"], "gold": q["gold"], "textbook_gold": q["textbook_gold"],
                 "differs_from_textbook": q["gold"] != q["textbook_gold"]}
            if e2:
                res = {"answer": e2["answer"], "status": "image_only", "source": "model_direct", "answer_nodes": []}
                r["E2"] = {"answer": e2["answer"], "correct": int(score_e3(res, q["gold"], q["entities"], labels, gold_g)),
                           "textbook": int(score_e3(res, q["textbook_gold"], q["entities"], labels, gold_g))}
            for c, gk in (("E3", "dsg"), ("E3*", "gold")):
                s = cache.get(f"Q|{gk}|{qid}") or cache.get(f"Qrules|{gk}|{qid}")
                if s is None or gk not in graphs:
                    continue
                if not e2 and not (str(s.get("parser") or "").startswith("rules") and s["status"] == "answered"):
                    continue  # needs the image-only answer (routed policy) and there is none (--no-model)
                res = route_e3(s, e2)
                g = graphs[gk]
                r[c] = {"answer": res["answer"], "source": res["source"], "query_status": s["status"], "parser": s.get("parser"),
                        "answer_nodes": [g.label_of(n) for n in res.get("answer_nodes") or []],
                        "correct": int(score_e3(res, q["gold"], q["entities"], labels, g)),
                        "textbook": int(score_e3(res, q["textbook_gold"], q["entities"], labels, g))}
            recs.append(r)
    add_abstain_policy(recs)
    summary = stats(recs, len(diagrams))
    lat = [cache.get(f"dsg|{d['file']}")["latency_s"] for d in diagrams if cache.get(f"dsg|{d['file']}")]
    if lat:
        summary["scene_graph_latency_s_mean"] = round(sum(lat) / len(lat), 1)
    return {"title": "Counterfactual set: textbook processes with reversed arrows (E2 vs E3 vs E3*)",
            "dataset": "data/counterfactual (synthetic)", "created": str(date.today()),
            "model": "Qwen/Qwen2.5-VL-3B-Instruct", "mode": "rules only, no model" if no_model else "full",
            "summary": summary, "records": recs}


def rule_abstained(c: dict) -> bool:
    return c["query_status"] == "abstained" and str(c.get("parser") or "").startswith("rules")


def add_abstain_policy(recs: list[dict]) -> None:
    """E3-abs / E3*-abs: as routed, but when a rule-parsed question's graph query finds no supporting arrow the
    system says "not shown" instead of handing the question to the image-only model (which answers from memory)."""
    for r in recs:
        for c in ("E3", "E3*"):
            if c not in r:
                continue
            if rule_abstained(r[c]):
                r[c + "-abs"] = {"answer": None, "source": "graph_query", "query_status": "abstained",
                                 "parser": r[c].get("parser"), "correct": int(r["gold"]["type"] == "abstain"),
                                 "textbook": int(r["textbook_gold"]["type"] == "abstain")}
            else:
                r[c + "-abs"] = dict(r[c])


def stats(recs: list[dict], n_diagrams: int) -> dict:
    conds = [c for c in CONDS if any(c in r for r in recs)]
    out = {"n_diagrams": n_diagrams, "n_questions": len(recs), "conditions": conds,
           "coverage": {c: sum(c in r for r in recs) for c in conds}}
    out["accuracy"] = {c: {v: accuracy([r[c]["correct"] for r in recs if r["variant"] == v and c in r])
                           for v in ("original", "one_reversed", "all_reversed")} for c in conds}
    # consistency: same topic and question template, correct on the original and on the modified variant
    by = defaultdict(dict)
    for r in recs:
        by[(r["topic"], r["tid"])][r["variant"]] = r
    out["consistency"] = {}
    for c in conds:
        out["consistency"][c] = {}
        for v in ("one_reversed", "all_reversed"):
            pairs = [(p["original"], p[v]) for p in by.values() if "original" in p and v in p
                     and c in p["original"] and c in p[v] and p[v]["differs_from_textbook"]]
            both = sum(a[c]["correct"] and b[c]["correct"] for a, b in pairs)
            out["consistency"][c][v] = {"n_pairs": len(pairs), "both_correct": both,
                                        "rate": round(both / len(pairs), 3) if pairs else None}
    # memory rate: modified variants, questions whose drawn answer differs from the textbook answer
    out["memory_rate"] = {}
    for c in conds:
        sub = [r for r in recs if r["variant"] != "original" and r["differs_from_textbook"] and c in r]
        out["memory_rate"][c] = {"n": len(sub), "textbook_answer": sum(r[c]["textbook"] for r in sub),
                                 "drawn_answer": sum(r[c]["correct"] for r in sub),
                                 "rate_textbook": round(sum(r[c]["textbook"] for r in sub) / len(sub), 3) if sub else None,
                                 "rate_drawn": round(sum(r[c]["correct"] for r in sub) / len(sub), 3) if sub else None}
    # control questions (arrows the single reversal does not change): a system should not flip these
    out["control_accuracy_one_reversed"] = {c: accuracy([r[c]["correct"] for r in recs if r["variant"] == "one_reversed"
                                                         and r["role"] == "control" and c in r]) for c in conds}
    out["paired_tests"] = {}
    mod = [r for r in recs if r["variant"] != "original"]
    for a, b in (("E2", "E3"), ("E2", "E3*"), ("E3", "E3*"), ("E2", "E3-abs"), ("E3", "E3-abs"), ("E3-abs", "E3*-abs")):
        both = [r for r in mod if a in r and b in r]
        if both:
            out["paired_tests"][f"{a} vs {b} (modified variants)"] = mcnemar_exact([r[a]["correct"] for r in both],
                                                                                    [r[b]["correct"] for r in both])
    return out


def rescore(diagrams, path: Path) -> dict:
    """Re-score a saved full run against the current manifest gold, without the model or the cache
    (the records keep every answer). Used after the gold fix for nodes left without an arrow."""
    old = json.loads(path.read_text())
    by_file = {d["file"]: d for d in diagrams}
    for r in old["records"]:
        file, qi = r["qid"].split("#")
        d = by_file[file]
        q = d["questions"][int(qi)]
        labels = [n["label"] for n in d["graph"]["nodes"]]
        if q["gold"] == r["gold"] and q["textbook_gold"] == r["textbook_gold"]:
            continue
        r["gold"], r["textbook_gold"] = q["gold"], q["textbook_gold"]
        r["differs_from_textbook"] = q["gold"] != q["textbook_gold"]
        for c in ("E2", "E3", "E3*"):
            x = r.get(c)
            if x is None:
                continue
            if x.get("source") == "graph_query":
                if "answer_nodes" not in x and "set" in (q["gold"]["type"], q["textbook_gold"]["type"]):
                    raise SystemExit(f"{r['qid']}: graph answer without answer_nodes; rerun the full evaluation")
                res = {"answer": x["answer"], "source": "graph_query", "answer_nodes": x.get("answer_nodes", []),
                       "status": "abstained" if x["query_status"] == "abstained" else "graph_answer"}
                g = DiagramGraph.from_dict({"nodes": [{"id": l, "label": l, "bbox": None} for l in res["answer_nodes"]], "edges": []})
                res["answer_nodes"] = [n.id for n in g.nodes]
            else:
                res, g = {"answer": x["answer"], "source": "model_direct", "status": "image_only", "answer_nodes": []}, None
            x["correct"] = int(score_e3(res, q["gold"], q["entities"], labels, g))
            x["textbook"] = int(score_e3(res, q["textbook_gold"], q["entities"], labels, g))
    recs = [{k: v for k, v in r.items() if not k.endswith("-abs")} for r in old["records"]]
    add_abstain_policy(recs)
    summary = stats(recs, len(diagrams))
    if "scene_graph_latency_s_mean" in old["summary"]:
        summary["scene_graph_latency_s_mean"] = old["summary"]["scene_graph_latency_s_mean"]
    old.update(summary=summary, records=recs, rescored=str(date.today()))
    return old


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-model", action="store_true", help="E3* with the keyword rules only")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--rescore", action="store_true",
                    help="re-score results/counterfactual_eval.json against the current manifest (no model, no cache)")
    ap.add_argument("--limit", type=int, default=None, help="first N diagrams only")
    args = ap.parse_args(argv)
    manifest = json.loads((DATA / "manifest.json").read_text())
    diagrams = manifest["diagrams"][: args.limit]
    for d in diagrams:
        if hashlib.sha256((DATA / d["file"]).read_bytes()).hexdigest() != d["sha256"]:
            raise SystemExit(f"{d['file']} does not match manifest.json; regenerate with scripts/make_counterfactual.py")
    if args.rescore:
        R = ROOT / "results" / "counterfactual_eval.json"
        out = rescore(diagrams, R)
        R.write_text(json.dumps(out, indent=1))
        print(json.dumps(out["summary"], indent=1))
        return 0
    cache = Cache(CACHE)
    if not args.summarize_only:
        run(diagrams, cache, args.no_model)
    out = summarize(diagrams, cache, args.no_model)
    name = "counterfactual_eval_rules.json" if args.no_model else "counterfactual_eval.json"
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / name).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
