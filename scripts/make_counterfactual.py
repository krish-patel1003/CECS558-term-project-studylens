"""Generate the counterfactual test set: textbook processes drawn as taught, and with arrows reversed.

Phase 1 promised a counterfactual set (Phase 1 §8–9): does an answer follow the arrows in THIS figure,
or the textbook version the model memorised? Each topic is a well-known process (food chains, blood flow,
digestion, life cycles, a compiler, an HTTP request ...). It is drawn three times with the SAME caption and
layout, so the image gives no hint that anything changed:

  original      the textbook direction
  one_reversed  one arrow (the middle one) reversed
  all_reversed  every arrow reversed

The same questions are asked on all three variants; their gold answers are computed from each variant's
drawn graph. Questions about the reversed arrow change answer; "control" questions about unchanged arrows
do not. This allows three paired measures (scripts/evaluate_counterfactual.py):

  accuracy per variant
  consistency   correct on the original AND on the modified variant (follows the figure both times)
  memory rate   on a modified variant, the answer matches the TEXTBOOK answer instead of the drawn one

All content is synthetic and created by this script (redistributable). Deterministic.

    python scripts/make_counterfactual.py          # writes data/counterfactual/*.png + manifest.json
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from make_synthetic import BOX_H, BOX_W, H, W, box_of, render  # noqa: E402

OUT = ROOT / "data" / "counterfactual"

# (title shown on the image, kind, nodes in textbook order); kind "chain" = a -> b -> c ..., "cycle" adds last -> first,
# "food" = a chain where each arrow means "is eaten by" (energy flow)
TOPICS = [
    ("Food chain", "food", ["Grass", "Grasshopper", "Frog", "Snake", "Hawk"]),
    ("Ocean food chain", "food", ["Phytoplankton", "Zooplankton", "Small fish", "Seal", "Shark"]),
    ("Water cycle", "cycle", ["Evaporation", "Condensation", "Precipitation", "Collection"]),
    ("Butterfly life cycle", "cycle", ["Egg", "Caterpillar", "Pupa", "Butterfly"]),
    ("Plant life cycle", "cycle", ["Seed", "Seedling", "Adult plant", "Flower", "Fruit"]),
    ("Blood flow through the heart", "chain", ["Right atrium", "R. ventricle", "Lungs", "Left atrium", "L. ventricle"]),
    ("Digestive system", "chain", ["Mouth", "Esophagus", "Stomach", "Small intestine", "Large intestine"]),
    ("Cell cycle", "cycle", ["G1 phase", "S phase", "G2 phase", "Mitosis"]),
    ("Protein synthesis", "chain", ["DNA", "mRNA", "Ribosome", "Protein"]),
    ("Rock cycle", "cycle", ["Magma", "Igneous rock", "Sediment", "Sed. rock", "Metam. rock"]),
    ("Life cycle of a star", "chain", ["Nebula", "Protostar", "Main sequence", "Red giant", "White dwarf"]),
    ("Electricity grid", "chain", ["Power plant", "Transformer", "Power lines", "Substation", "Homes"]),
    ("Compiler pipeline", "chain", ["Source code", "Lexer", "Parser", "Code gen", "Machine code"]),
    ("Web request", "chain", ["Browser", "DNS server", "Web server", "Database"]),
    ("Waterfall model", "chain", ["Requirements", "Design", "Implement", "Testing", "Deployment"]),
    ("Scientific method", "chain", ["Question", "Hypothesis", "Experiment", "Analysis", "Conclusion"]),
]

VARIANTS = ("original", "one_reversed", "all_reversed")


def layout(nodes: list[str], cycle: bool) -> dict[str, tuple[float, float]]:
    n = len(nodes)
    if cycle:  # around a circle, clockwise from the top
        cx, cy, rx, ry = W / 2, H / 2 + 20, 300, 190
        return {lab: (cx + rx * math.sin(2 * math.pi * i / n), cy - ry * math.cos(2 * math.pi * i / n)) for i, lab in enumerate(nodes)}
    # a chain in a zig-zag, left to right, so long labels have room and arrows are not all horizontal
    x0, x1 = 20 + BOX_W / 2, W - 20 - BOX_W / 2
    return {lab: (x0 + (x1 - x0) * i / (n - 1), H / 2 + (-110 if i % 2 == 0 else 110)) for i, lab in enumerate(nodes)}


def edges_of(kind: str, nodes: list[str], variant: str) -> list[tuple[str, str]]:
    e = list(zip(nodes, nodes[1:]))
    if kind == "cycle":
        e.append((nodes[-1], nodes[0]))
    if variant == "one_reversed":
        k = (len(e) - 1) // 2  # the middle arrow
        e[k] = (e[k][1], e[k][0])
    elif variant == "all_reversed":
        e = [(t, s) for s, t in e]
    return e


def questions(title: str, kind: str, nodes: list[str]) -> list[dict]:
    """Question templates for a topic. Gold answers are filled in per variant by gold_for()."""
    e = edges_of(kind, nodes, "original")
    a, b = e[(len(e) - 1) // 2]  # the arrow that one_reversed flips
    food = kind == "food"
    qs = [
        {"tid": "key_forward", "question": f"Is there an arrow from {a} to {b}?", "kind": "edge", "args": [a, b], "role": "changed"},
        {"tid": "key_backward", "question": f"Is there an arrow from {b} to {a}?", "kind": "edge", "args": [b, a], "role": "changed"},
        {"tid": "after_a", "question": f"What eats the {a}?" if food else f"What comes right after {a}?",
         "kind": "successors", "args": [a], "role": "changed"},
        {"tid": "before_b", "question": f"What does the {b} eat?" if food else f"What comes right before {b}?",
         "kind": "predecessors", "args": [b], "role": "changed"},
    ]
    # control: an arrow that one_reversed does NOT change (the first one)
    c0, c1 = e[0]
    if (c0, c1) != (a, b):
        qs.append({"tid": "control_edge", "question": f"Is there an arrow from {c0} to {c1}?", "kind": "edge",
                   "args": [c0, c1], "role": "control"})
    if kind != "cycle":  # in a cycle every node reaches every other, so a path question says nothing
        qs.append({"tid": "path_ends", "question": f"Can you get from {nodes[0]} to {nodes[-1]} by following the arrows?",
                   "kind": "path", "args": [nodes[0], nodes[-1]], "role": "changed"})
    return qs


def gold_for(q: dict, G: nx.DiGraph) -> dict:
    if q["kind"] == "edge":
        return {"type": "yesno", "value": G.has_edge(*q["args"])}
    if q["kind"] == "path":
        return {"type": "yesno", "value": nx.has_path(G, *q["args"])}
    nb = sorted(G.successors(q["args"][0]) if q["kind"] == "successors" else G.predecessors(q["args"][0]))
    # no arrow leaves / enters the node in this drawing: the right answer is "not shown", not a guess
    return {"type": "set", "value": nb} if nb else {"type": "abstain"}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    diagrams = []
    for ti, (title, kind, nodes) in enumerate(TOPICS, start=1):
        pos = layout(nodes, kind == "cycle")
        qs = questions(title, kind, nodes)
        textbook = nx.DiGraph(edges_of(kind, nodes, "original"))
        for variant in VARIANTS:
            edges = edges_of(kind, nodes, variant)
            G = nx.DiGraph()
            G.add_nodes_from(nodes)
            G.add_edges_from(edges)
            fname = f"cf_{ti:02d}_{variant}.png"
            render(title, pos, edges, OUT / fname)
            ids = {lab: f"n{k + 1}" for k, lab in enumerate(nodes)}
            graph = {"nodes": [{"id": ids[lab], "label": lab, "bbox": box_of(c), "confidence": 1.0} for lab, c in pos.items()],
                     "edges": [{"source": ids[s], "target": ids[t], "relation": "points_to", "confidence": 1.0} for s, t in edges],
                     "source": "annotation", "image_size": [W, H]}
            diagrams.append({
                "file": fname, "title": title, "topic": ti, "variant": variant,
                "sha256": hashlib.sha256((OUT / fname).read_bytes()).hexdigest(), "graph": graph,
                "questions": [{"tid": q["tid"], "question": q["question"], "kind": q["kind"], "role": q["role"],
                               "entities": q["args"], "gold": gold_for(q, G),
                               "textbook_gold": gold_for(q, textbook)} for q in qs],
            })
    manifest = {"version": 1, "generator": "scripts/make_counterfactual.py", "license": "synthetic, created for this project",
                "box": [BOX_W, BOX_H], "diagrams": diagrams}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    nq = sum(len(d["questions"]) for d in diagrams)
    changed = sum(q["gold"] != q["textbook_gold"] for d in diagrams for q in d["questions"])
    print(f"wrote {len(diagrams)} diagrams ({len(TOPICS)} topics x {len(VARIANTS)} variants), {nq} questions, "
          f"{changed} whose answer differs from the textbook")
    return 0


if __name__ == "__main__":
    sys.exit(main())
