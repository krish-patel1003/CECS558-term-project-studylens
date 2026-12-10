"""Quiz generator (Phase 3, F1): practice questions about the student's own diagram.

The answer key is computed by NetworkX from the scene graph, never by the language model. Every item carries
the graph operation that proves it (``check``: an operation of ``graph_qa.execute``) and is verified with that
operation before it is returned: the keyed answer must follow from the graph and no distractor may.

Question types
  mc  successors    "Which part does an arrow from X point to?"
  mc  predecessors  "Which part has an arrow pointing to X?"
  mc  sources       "Where does the process start (no arrow comes in)?"
  mc  sinks         "Where does it end (no arrow leaves)?"
  tf  edge          "There is an arrow from A to B."          (true: a real arrow)
  tf  reversed      "There is an arrow from B to A."          (false: the real arrow goes A -> B)
  tf  path          "Following the arrows, you can get from A to C."   (true or false)

Distractors are NEAR misses, chosen in this order: the same neighbours in the wrong direction, parts two
arrows away, parts sharing a neighbour, then the rest of the diagram. Deterministic for a given graph and seed.
If the extracted graph is wrong, the quiz is wrong in the same way: the student can fix the graph first.
"""

from __future__ import annotations

import random
from typing import Any

import networkx as nx

from .graph_qa import execute
from .schema import DiagramGraph

N_OPTIONS = 4


def _labelled(graph: DiagramGraph) -> list[str]:
    """Node ids with a usable, unique label (duplicates would make options ambiguous)."""
    seen, out = set(), []
    for n in graph.nodes:
        key = " ".join(str(n.label or "").lower().split())
        if key and key not in seen:
            seen.add(key)
            out.append(n.id)
    return out


def _near(G: nx.DiGraph, x: str, wrong_dir: list[str], exclude: set[str], pool: list[str], rng: random.Random) -> list[str]:
    """Distractor candidates for a question about x, nearest first."""
    two = {m for k in list(G.successors(x)) + list(G.predecessors(x)) for m in list(G.successors(k)) + list(G.predecessors(k))}
    sib = {m for k in G.predecessors(x) for m in G.successors(k)} | {m for k in G.successors(x) for m in G.predecessors(k)}
    out = []
    for tier in (wrong_dir, sorted(two), sorted(sib), pool):
        t = [m for m in dict.fromkeys(tier) if m in pool and m not in exclude and m not in out]
        rng.shuffle(t)
        out += t
    return out


def _mc(graph, rng, template, question, correct, distractors, check) -> dict | None:
    if len(distractors) < N_OPTIONS - 1:
        return None
    opts = [correct] + distractors[: N_OPTIONS - 1]
    rng.shuffle(opts)
    return {"kind": "mc", "template": template, "question": question, "option_nodes": opts,
            "options": [graph.label_of(o) for o in opts], "answer": opts.index(correct), "check": check}


def _tf(template, question, truth: bool, check) -> dict:
    return {"kind": "tf", "template": template, "question": question, "options": ["True", "False"],
            "option_nodes": [], "answer": 0 if truth else 1, "check": check}


def candidates(graph: DiagramGraph, rng: random.Random) -> list[dict]:
    G = graph.to_networkx()
    pool = [n for n in _labelled(graph) if n in G]
    L = graph.label_of
    items = []
    for x in pool:
        succ, pred = [s for s in G.successors(x) if s in pool], [p for p in G.predecessors(x) if p in pool]
        if succ:
            c = rng.choice(succ)
            items.append(_mc(graph, rng, "successors", f"Which part does an arrow from {L(x)} point to?", c,
                             _near(G, x, pred, set(succ) | {x}, pool, rng), {"op": "successors", "x": x, "y": None}))
        if pred:
            c = rng.choice(pred)
            items.append(_mc(graph, rng, "predecessors", f"Which part has an arrow pointing to {L(x)}?", c,
                             _near(G, x, succ, set(pred) | {x}, pool, rng), {"op": "predecessors", "x": x, "y": None}))
    sources = [n for n in pool if G.in_degree(n) == 0 and G.out_degree(n) > 0]
    sinks = [n for n in pool if G.out_degree(n) == 0 and G.in_degree(n) > 0]
    # start / end questions only make sense when the diagram is not a pure cycle and has 1-2 such points
    for kind, pts, q in (("sources", sources, "Where does the process start (no arrow comes into it)?"),
                         ("sinks", sinks, "Where does the process end (no arrow leaves it)?")):
        if 1 <= len(pts) <= 2:
            c = rng.choice(pts)
            nxt = [m for p in pts for m in (G.successors(p) if kind == "sources" else G.predecessors(p))]
            items.append(_mc(graph, rng, kind, q, c, _near(G, c, nxt, set(pts), pool, rng),
                             {"op": kind, "x": None, "y": None}))
    for e in graph.edges:
        a, b = e.source, e.target
        if a not in pool or b not in pool or a == b:
            continue
        items.append(_tf("edge", f"There is an arrow from {L(a)} to {L(b)}.", True, {"op": "edge", "x": a, "y": b}))
        if not G.has_edge(b, a):
            items.append(_tf("reversed", f"There is an arrow from {L(b)} to {L(a)}.", False, {"op": "edge", "x": b, "y": a}))
    for a in pool:
        far = [c for c, d in nx.single_source_shortest_path_length(G, a).items() if d >= 2 and c in pool]
        if far:
            c = rng.choice(sorted(far))
            items.append(_tf("path", f"Following the arrows, you can get from {L(a)} to {L(c)}.", True,
                             {"op": "path", "x": a, "y": c}))
            if not nx.has_path(G, c, a):
                items.append(_tf("path", f"Following the arrows, you can get from {L(c)} to {L(a)}.", False,
                                 {"op": "path", "x": c, "y": a}))
    return [i for i in items if i is not None]


def verify(item: dict, graph: DiagramGraph) -> tuple[bool, Any]:
    """Re-derive the key with graph_qa.execute. Returns (ok, the QAResult)."""
    c = item["check"]
    r = execute(c["op"], graph, c["x"], c["y"])
    if r.status != "answered":
        return False, r
    if item["kind"] == "tf":
        return r.answer.startswith("Yes") == (item["answer"] == 0), r
    keyed = item["option_nodes"][item["answer"]]
    others = [o for k, o in enumerate(item["option_nodes"]) if k != item["answer"]]
    ans = set(r.answer_nodes)
    return keyed in ans and not (ans & set(others)), r


def generate_quiz(graph: DiagramGraph, n: int = 6, seed: int = 0) -> dict:
    """Up to n verified items, mixing the question types; deterministic for (graph, seed)."""
    rng = random.Random(seed)
    pool = candidates(graph, rng)
    rng.shuffle(pool)
    by_t: dict[str, list[dict]] = {}
    for it in pool:
        by_t.setdefault(it["template"], []).append(it)
    order = ["successors", "reversed", "predecessors", "path", "sources", "edge", "sinks"]
    chosen, used_q, rejected = [], set(), 0
    while len(chosen) < n and any(by_t.get(t) for t in order):
        for t in order:
            if len(chosen) >= n or not by_t.get(t):
                continue
            it = by_t[t].pop()
            if it["question"] in used_q:
                continue
            ok, r = verify(it, graph)
            if not ok:
                rejected += 1
                continue
            used_q.add(it["question"])
            keyed_edges = r.evidence
            if it["kind"] == "mc" and it["template"] in ("successors", "predecessors"):
                k = it["option_nodes"][it["answer"]]  # show only the arrow that proves the keyed option
                keyed_edges = [e for e in r.evidence if k in (e["source"], e["target"])]
            chosen.append({**it, "id": f"q{len(chosen) + 1}", "evidence": keyed_edges, "explanation": r.answer})
    return {"seed": seed, "n_candidates": len(pool), "rejected": rejected, "items": chosen,
            "method": "answer key computed by NetworkX (graph_qa.execute); every item re-verified"}
