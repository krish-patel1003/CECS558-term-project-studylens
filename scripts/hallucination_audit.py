"""E-F: hallucination audit of the diagram explanations ("walk me through this diagram").

Sample: 50 AI2D test diagrams from the final grounding run (cache on Drive, copied to
external/grounding_runs/grounding_cache.jsonl): all 40 flow diagrams (food webs, life cycles, rock cycle,
photosynthesis) and 10 "parts of" diagrams (seed 458). For each one, two explanations are audited:
  ours  StudyLens v2d x3 (scene graph -> explanation with part citations, flows checked against the graph)
  b2    the same Qwen2.5-VL-3B asked to explain the diagram and box the parts itself (native grounding)

Claims about the FIGURE are labelled against the AI2D annotation (the reference):
  part claim      a part named as a heading/listed part: supported (a label in the figure) or absent
                  (no such label: an invented part)
  arrow claim     "X eats Y", "X turns into Y", "the arrow from X to Y" ...: supported (that arrow is annotated),
                  reversed (the annotated arrow goes the other way), absent (no arrow between them).
                  "parts of" diagrams have no flow arrows (their lines are leader lines): only explicit "arrow
                  from X to Y" claims are taken there.
Background knowledge ("the lungs exchange gases") cannot be checked from the figure and is not labelled.

Workflow:
  python scripts/hallucination_audit.py extract   # claims + automatic pre-labels -> external/audit/claims.csv
  (review: fill "label" for every claim, checking the image where the annotation may be incomplete:
   supported / reversed / absent, or "invalid" when the extraction misread the sentence; then score)
  python scripts/hallucination_audit.py score     # -> results/hallucination_audit.json (ids and counts only)
  python scripts/hallucination_audit.py relabel   # a blind sheet: the arrow claims of 10 diagrams, labels hidden
  python scripts/hallucination_audit.py kappa     # Cohen's kappa, first labels vs blind re-labels

The CSVs quote AI2D text and stay in external/ (AI2D is non-commercial).
"""

from __future__ import annotations

import csv
import difflib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from studylens.datasets import ai2d  # noqa: E402
from studylens.datasets.ai2d import norm  # noqa: E402
from train_arrow_detector import annotation  # noqa: E402

CACHE = ROOT / "external" / "grounding_runs" / "grounding_cache.jsonl"
OUT = ROOT / "external" / "audit"
LABELS = ("supported", "reversed", "absent")
FIELDS = ["cid", "image_id", "category", "system", "type", "claim_from", "claim_to", "sentence", "pre_label", "label", "note"]

# A -> B means: the arrow in the figure would go from A to B (energy / process flow)
FORWARD = r"(?:becomes|turns into|develops into|grows into|changes into|transforms into|forms|leads to|flows to|" \
          r"flows into|goes to|moves to|passes to|is followed by|then becomes|is eaten by|is consumed by|" \
          r"is preyed (?:up)?on by|provides (?:food|energy) (?:for|to)|is food for|transfers energy to|gives energy to)"
BACKWARD = r"(?:eats|consumes|preys on|feeds on|hunts|gets (?:its )?energy from|comes from|develops from|" \
           r"forms from|is formed from|is eaten after)"


def load_cache() -> dict:
    C = {}
    for line in CACHE.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        C[r["key"]] = r
    return C


def sample(C: dict) -> list[str]:
    cats = json.loads((ai2d.AI2D_DIR / "categories.json").read_text())
    ids = sorted(k.split("|", 1)[1] for k in C if k.startswith("ours_v2d_x3|") and f"b2|{k.split('|', 1)[1]}" in C)
    flow = [i for i in ids if cats[i] != "partsOfA"]
    parts = [i for i in ids if cats[i] == "partsOfA"]
    random.Random(458).shuffle(parts)
    return flow + parts[: 50 - len(flow)]


def explanation_text(C: dict, system: str, iid: str) -> tuple[str, list[str]]:
    """(plain text, listed part names)."""
    if system == "ours":
        t = C[f"ours_v2d_x3|{iid}"]["text"]
        t = re.sub(r"\[\[\d+\]\]", "", t)
        return t, re.findall(r"\*\*([^*]+?)\*\*", t)
    raw = C[f"b2|{iid}"]["raw"]
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        obj = json.loads(m.group(0)) if m else {}
    except ValueError:  # the model's JSON often has raw newlines inside the string
        try:
            obj = json.loads(re.sub(r"(?<=[^\\])\n", r"\\n", m.group(0)))
        except (ValueError, AttributeError):
            obj = {}
    t = obj.get("explanation") or raw
    names = [p.get("name", "") for p in obj.get("parts", []) if isinstance(p, dict)]
    return t, names + re.findall(r"\*\*([^*]+?)\*\*", t)


NOT_A_PART = re.compile(r"arrow|\bstages?\b|\bflow\b|->|→|\bto\b|time stamp|cycle|step\b", re.I)


def match_label(name: str, labels: list[str]) -> str | None:
    """The figure label a name refers to; "Caterpillar (Larva)" matches either "Caterpillar" or "Larva"."""
    inner = re.findall(r"\((.*?)\)", name)
    outer = re.sub(r"\(.*?\)", "", name)
    for cand in [outer] + inner + [name]:
        lab = _match_one(cand, labels)
        if lab:
            return lab
    return None


QUALIFIER = re.compile(r"\s*(?:\(|~|\d|e\.g|\bis\b|\bprimary\b|\bsecondary\b|\btertiary\b|\bproducer\b|"
                       r"\bdecomposer\b|\bconsumer\b).*$", re.I)


def aliases(labels: list[str]) -> dict[str, str]:
    """alias text -> figure label: the label itself and the label before a qualifier
    ("Mouse Primary Consumer" -> "Mouse", "eggs ~12 days" -> "eggs", "Ammonia (NH3)" -> "Ammonia")."""
    out = {}
    for l in labels:
        for a in (l, QUALIFIER.sub("", l)):
            a = a.strip(" -")
            if len(norm(a)) >= 3:
                out.setdefault(a, l)
    return out


def _match_one(name: str, labels: list[str]) -> str | None:
    n = norm(name)
    if not n:
        return None
    al = aliases(labels)
    for a, l in al.items():
        if norm(a) == n or norm(a).rstrip("s") == n.rstrip("s"):
            return l
    # word-level containment: "Killer Whale" ~ "Killer", "Rabbits Squirrels" ~ "Rabbits"
    words = set(n.split())
    for a, l in al.items():
        aw = set(norm(a).split())
        if aw and (aw <= words or words <= aw) and len(" ".join(aw & words)) >= 4:
            return l
    for l in labels:
        if norm(l) == n or norm(l).rstrip("s") == n.rstrip("s"):
            return l
    near = difflib.get_close_matches(n, [norm(l) for l in labels], n=1, cutoff=0.85)
    return next((l for l in labels if norm(l) == near[0]), None) if near else None


def mentions(sentence: str, labels: list[str]) -> list[tuple[int, str]]:
    out = []
    s = sentence.lower()
    al = aliases(labels)
    for alias in sorted(al, key=len, reverse=True):
        l = al[alias]
        key = re.escape(alias.lower().strip()).replace(r"\ ", r"\s+")
        for m in re.finditer(rf"(?<![a-z]){key}(?:e?s)?(?![a-z])", s):
            if not any(a <= m.start() < b for a, b, _ in out):
                out.append((m.start(), m.end(), l))
    return [(a, l) for a, _, l in sorted(out)]


def arrow_claims(sentence: str, labels: list[str]) -> list[tuple[str, str]]:
    """Directed claims (from, to) stated in one sentence."""
    s = sentence.replace("“", '"').replace("”", '"')
    out = []
    # explicit: arrow(s) from X to Y / pointing from X to Y / X -> Y
    for m in re.finditer(r"from\s+\"?([^\"]+?)\"?\s+(?:to|towards|toward)\s+\"?([^\",.;]+?)\"?(?=[\",.;)]|\s+(?:and|which|indicat|show)|$)", s, re.I):
        a, b = match_label(m.group(1), labels), match_label(m.group(2), labels)
        if a and b and a != b and re.search(r"arrow|point|flow|energy|direction", s, re.I):
            out.append((a, b))
    for m in re.finditer(r"([A-Za-z][\w \-]{0,30}?)\s*(?:->|→)\s*([A-Za-z][\w \-]{0,30})", s):
        a, b = match_label(m.group(1), labels), match_label(m.group(2), labels)
        if a and b and a != b:
            out.append((a, b))
    if out:
        return out
    ms = mentions(s, labels)
    if len(ms) < 2:
        return []
    low = s.lower()
    for (p1, l1), (p2, l2) in zip(ms, ms[1:]):
        between = low[p1:p2]
        if re.search(FORWARD, between):
            out.append((l1, l2))
        elif re.search(BACKWARD, between):
            out.append((l2, l1))
    # "X consumes A and B" / "X eats A, B and C": the verb applies to every later mention
    m0 = ms[0]
    rest = low[m0[0]:]
    if re.match(rf"[^.]*?{BACKWARD}", rest) and len(ms) > 2:
        out += [(l, m0[1]) for _, l in ms[2:] if l != m0[1]]
    return list(dict.fromkeys((a, b) for a, b in out if a != b))


def extract() -> int:
    C = load_cache()
    cats = json.loads((ai2d.AI2D_DIR / "categories.json").read_text())
    ids = sample(C)
    rows, k = [], 0
    for iid in ids:
        g, _ = ai2d.build_graph(annotation(iid))
        labels = [n.label for n in g.nodes]
        edges = {(norm(g.label_of(e.source)), norm(g.label_of(e.target))) for e in g.edges}
        flow = cats[iid] != "partsOfA"
        for system in ("ours", "b2"):
            text, names = explanation_text(C, system, iid)
            seen = set()
            for nm in names:  # part claims
                nm = nm.strip().strip(":").strip()
                if not nm or norm(nm) in seen or len(nm) > 40 or NOT_A_PART.search(nm):
                    continue
                seen.add(norm(nm))
                lab = match_label(nm, labels)
                k += 1
                rows.append({"cid": f"c{k:04d}", "image_id": iid, "category": cats[iid], "system": system, "type": "part",
                             "claim_from": nm, "claim_to": "", "sentence": "", "pre_label": "supported" if lab else "absent",
                             "label": "", "note": f"= {lab}" if lab and norm(lab) != norm(nm) else ""})
            claimed = set()
            for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
                if not flow and not re.search(r"arrow", sent, re.I):
                    continue
                for a, b in arrow_claims(sent, labels):
                    if (a, b) in claimed:
                        continue
                    claimed.add((a, b))
                    na, nb = norm(a), norm(b)
                    pre = "supported" if (na, nb) in edges else "reversed" if (nb, na) in edges else "absent"
                    k += 1
                    rows.append({"cid": f"c{k:04d}", "image_id": iid, "category": cats[iid], "system": system, "type": "arrow",
                                 "claim_from": a, "claim_to": b, "sentence": sent.strip()[:300], "pre_label": pre,
                                 "label": "", "note": ""})
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "claims.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    (OUT / "sample_ids.txt").write_text("\n".join(ids))
    c = Counter((r["system"], r["type"], r["pre_label"]) for r in rows)
    print(f"{len(ids)} diagrams, {len(rows)} claims -> {OUT / 'claims.csv'}")
    for key in sorted(c):
        print(" ", key, c[key])
    return 0


def read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def final(r: dict) -> str:
    return (r.get("label") or r["pre_label"]).strip()


def rate(rows):
    rows = [r for r in rows if final(r) != "invalid"]  # extraction errors: not a claim of the explanation
    n = len(rows)
    c = Counter(final(r) for r in rows)
    return {"n": n, **{l: c[l] for l in LABELS}, "hallucinated": c["reversed"] + c["absent"],
            "rate": round((c["reversed"] + c["absent"]) / n, 3) if n else None}


def score() -> int:
    rows = read(OUT / "claims.csv")
    reviewed = sum(bool(r["label"].strip()) for r in rows)
    corrected = sum(bool(r["label"].strip()) and r["label"].strip() != r["pre_label"] for r in rows)
    out = {"title": "E-F: hallucination audit of diagram explanations (AI2D test, 50 diagrams)",
           "invalid_extractions": sum(final(r) == "invalid" for r in rows),
           "sample": "all 40 flow diagrams + 10 parts-of diagrams (seed 458) from the final grounding run",
           "reference": "AI2D annotation (labels and arrows)",
           "reviewed_labels": reviewed, "pre_labels_corrected": corrected, "systems": {}}
    for system in ("ours", "b2"):
        S = [r for r in rows if r["system"] == system]
        by_img = {}
        for r in S:
            if r["type"] == "arrow" and final(r) != "invalid":
                by_img.setdefault(r["image_id"], []).append(final(r) != "supported")
        flow_imgs = {r["image_id"] for r in S if r["category"] != "partsOfA"}
        out["systems"][system] = {
            "part_claims": rate([r for r in S if r["type"] == "part"]),
            "arrow_claims": rate([r for r in S if r["type"] == "arrow"]),
            "arrow_claims_flow_diagrams": rate([r for r in S if r["type"] == "arrow" and r["category"] != "partsOfA"]),
            "explanations_with_a_hallucinated_arrow": sum(any(v) for v in by_img.values()),
            "flow_explanations_with_no_arrow_claim": len(flow_imgs - set(by_img)),
        }
    # ours - b2 arrow hallucination rate, bootstrap over diagrams (claims within a diagram are not independent)
    per = {}
    for r in rows:
        if r["type"] == "arrow" and final(r) != "invalid":
            d = per.setdefault(r["image_id"], {"ours": [0, 0], "b2": [0, 0]})
            d[r["system"]][0] += final(r) != "supported"
            d[r["system"]][1] += 1
    imgs, rng, diffs = sorted(per), random.Random(0), []
    for _ in range(2000):
        smp = [per[rng.choice(imgs)] for _ in imgs]
        h = {s_: sum(x[s_][0] for x in smp) / max(1, sum(x[s_][1] for x in smp)) for s_ in ("ours", "b2")}
        diffs.append(h["ours"] - h["b2"])
    diffs.sort()
    out["arrow_rate_ours_minus_b2_ci95"] = [round(diffs[50], 3), round(diffs[1949], 3)]
    out["image_checked"] = "every absent / reversed label, and every claim on diagrams whose annotation is incomplete"
    out["claims"] = [{k: r[k] for k in ("cid", "image_id", "system", "type")} | {"label": final(r)} for r in rows]
    (ROOT / "results" / "hallucination_audit.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "claims"}, indent=1))
    return 0


def relabel() -> int:
    rows = [r for r in read(OUT / "claims.csv") if r["type"] == "arrow"]  # part claims are ~all supported
    ids = sorted({r["image_id"] for r in rows})
    pick = set(random.Random(24).sample(ids, 10))
    blind = [{k: r[k] for k in FIELDS if k not in ("pre_label", "label", "note")} | {"label": ""}
             for r in rows if r["image_id"] in pick]
    random.Random(1).shuffle(blind)
    with open(OUT / "relabel.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, [k for k in FIELDS if k not in ("pre_label", "note")])
        w.writeheader()
        w.writerows(blind)
    print(f"{len(blind)} arrow claims from 10 diagrams -> {OUT / 'relabel.csv'} (labels hidden; fill in 'label': "
          "supported / reversed / absent / invalid, looking at external/ai2d/ai2d/images/<image_id>)")
    return 0


def kappa() -> int:
    first = {r["cid"]: final(r) for r in read(OUT / "claims.csv")}
    second = {r["cid"]: r["label"].strip() for r in read(OUT / "relabel.csv") if r["label"].strip()}
    pairs = [(first[c], second[c]) for c in second]
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[l] * cb[l] for l in set(ca) | set(cb)) / n ** 2
    k = (po - pe) / (1 - pe) if pe < 1 else 1.0
    res = json.loads((ROOT / "results" / "hallucination_audit.json").read_text())
    res["relabel"] = {"n_claims": n, "agreement": round(po, 3), "cohens_kappa": round(k, 3)}
    (ROOT / "results" / "hallucination_audit.json").write_text(json.dumps(res, indent=1))
    print(res["relabel"])
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "extract"
    sys.exit({"extract": extract, "score": score, "relabel": relabel, "kappa": kappa}[cmd]())
