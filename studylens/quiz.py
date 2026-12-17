"""Quiz generator (Phase 3, F1): practice questions about the student's own diagram.

The answer key is computed by NetworkX from the scene graph, never by the language model. Every item carries
the graph operation that proves it (``check``: an operation of ``graph_qa.execute``) and is verified with that
operation before it is returned: the keyed answer must follow from the graph and no distractor may.

Reasoning question types (asked first: they need more than one arrow)
  mc  what_if       "If X were removed, which part could no longer be reached from S?"
  mc  what_if_count "If X were removed, how many parts would be cut off from S?"   (works on plain chains)
  tf  what_if_tf    "If X were removed, you could still get from S to Y."      (true or false)
  mc  bottleneck    "Every route from A to B passes through which part?"
  mc  fill_gap      "Fill the gap: A -> ? -> C"
  mc  order         "Which order follows the arrows?"            (one ordering is a chain of arrows)
  mc  path_len      "What is the fewest arrows to follow from A to C?"
  mc  loop          "Which part is on a loop (its arrows lead back to it)?"
  mc  not_upstream  "Which of these does NOT lead to X, directly or through other parts?"
  mc  hub           "Which part receives arrows from the most parts?" / "... sends arrows to the most parts?"

Concept question types for one diagram style (studylens/quiz_style.py; all wording depends on the style)
  mc  starve        food web: "If X disappeared, which organism would run out of food?"
  mc  starve_count  food web: "... how many organisms would run out of food?"
  tf  is_cycle      cycle / process: "This diagram is a closed cycle ..."
  mc  cycle_len     cycle: "How many stages make up one full cycle?"

One-arrow question types (fill the quiz when the graph is too small for the above)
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
Reasoning items carry their own check (``check.op`` in REASONING_OPS) and are re-verified by ``verify_reasoning``,
which recomputes the set of correct answers from the graph independently of how the item was built.
"""

from __future__ import annotations

import random
from typing import Any

import networkx as nx

from . import quiz_style
from .graph_qa import _ev, execute
from .schema import DiagramGraph, Edge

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


# ------------------------------------------------------------------ reasoning templates
REASONING_OPS = ("rel_label", "rel_tf", "rel_edge", "rel_branch", "starve", "starve_count", "is_cycle", "cycle_len", "what_if", "what_if_count", "what_if_tf", "bottleneck", "fill_gap", "order", "path_len", "loop", "not_upstream", "hub_in", "hub_out")


def _without(G: nx.DiGraph, x: str) -> nx.DiGraph:
    H = G.copy()
    H.remove_node(x)
    return H


def _reach(G: nx.DiGraph, s: str) -> set[str]:
    return set(nx.descendants(G, s)) if s in G else set()


def _cut_off(G: nx.DiGraph, s: str, x: str) -> set[str]:
    """Parts reachable from s that are no longer reachable once x is removed (x itself excluded)."""
    return _reach(G, s) - _reach(_without(G, x), s) - {x}


def _bottlenecks(G: nx.DiGraph, a: str, b: str) -> set[str]:
    """Parts that every route from a to b passes through."""
    if not nx.has_path(G, a, b):
        return set()
    return {v for v in G if v not in (a, b) and not nx.has_path(_without(G, v), a, b)}


def _on_loop(G: nx.DiGraph) -> set[str]:
    return {v for c in nx.strongly_connected_components(G) if len(c) > 1 for v in c}


def _path_edges(graph: DiagramGraph, path: list[str]) -> list[dict]:
    by = {(e.source, e.target): e for e in graph.edges}
    return _ev(graph, [by[(a, b)] for a, b in zip(path, path[1:]) if (a, b) in by])


def _edges_of(graph: DiagramGraph, pred) -> list[dict]:
    return _ev(graph, [e for e in graph.edges if pred(e)])


def _rmc(graph, rng, template, question, correct, distractors, check, explanation, evidence, labels=None) -> dict | None:
    """A multiple-choice reasoning item; ``labels`` maps an option key to its text (default: node labels)."""
    d = [x for x in dict.fromkeys(distractors) if x != correct][: N_OPTIONS - 1]
    if len(d) < N_OPTIONS - 1:
        return None
    opts = [correct] + d
    if all(isinstance(o, int) for o in opts):
        opts.sort()  # numbers read best in order
    else:
        rng.shuffle(opts)
    text = labels or {}
    return {"kind": "mc", "template": template, "question": question, "option_nodes": opts,
            "options": [text.get(o, graph.label_of(o)) if isinstance(o, str) else text[o] for o in opts],
            "answer": opts.index(correct), "check": check, "explanation": explanation, "evidence": evidence}


def reasoning_candidates(graph: DiagramGraph, rng: random.Random) -> list[dict]:
    G = graph.to_networkx()
    pool = [n for n in _labelled(graph) if n in G]
    P = set(pool)
    L = graph.label_of
    items: list[dict | None] = []
    near = lambda x, cands: _near(G, x, [], set(), [c for c in pool if c in cands], rng)  # noqa: E731

    # what if X were removed: which part is cut off from S (S = a start, or any part in a cycle diagram)
    starts = [n for n in pool if G.in_degree(n) == 0 and G.out_degree(n) > 0] or pool
    for s_ in starts:
        for x in sorted(_reach(G, s_) & P):
            lost = sorted(_cut_off(G, s_, x) & P)
            if not lost:
                continue
            kept = _reach(_without(G, x), s_) & P
            c = rng.choice(lost)
            route = nx.shortest_path(G, s_, c)
            items.append(_rmc(graph, rng, "what_if", f"If {L(x)} were removed, which part could no longer be reached from {L(s_)} by following the arrows?",
                              c, near(c, kept), {"op": "what_if", "x": x, "y": s_},
                              f"Every route from {L(s_)} to {L(c)} goes through {L(x)}; the other parts can still be reached another way.",
                              _path_edges(graph, route)))
            lost_all = sorted(_cut_off(G, s_, x))
            n = len(lost_all)
            nums = [n] + [v for v in (n + 1, n - 1, n + 2, n + 3) if v >= 0 and v != n]
            items.append(_rmc(graph, rng, "what_if_count", f"If {L(x)} were removed, how many parts could no longer be reached from {L(s_)}?",
                              n, nums[1:], {"op": "what_if_count", "x": x, "y": s_},
                              f"Without {L(x)}, {L(s_)} can no longer reach: {', '.join(L(v) for v in lost_all)} ({n}).",
                              _path_edges(graph, nx.shortest_path(G, s_, c)), labels={v: str(v) for v in nums}))
            # a "still reachable" statement is only worth asking when the route needs 2+ arrows
            H = _without(G, x)
            stay = sorted(v for v in (kept - {s_}) if nx.shortest_path_length(H, s_, v) >= 2)
            y, truth = (rng.choice(stay), True) if stay and rng.random() < 0.5 else (c, False)
            items.append({"kind": "tf", "template": "what_if_tf", "options": ["True", "False"], "option_nodes": [],
                          "question": f"If {L(x)} were removed, you could still get from {L(s_)} to {L(y)} by following the arrows.",
                          "answer": 0 if truth else 1, "check": {"op": "what_if_tf", "x": x, "y": s_, "z": y},
                          "explanation": (f"Yes: a route from {L(s_)} to {L(y)} avoids {L(x)}." if truth
                                          else f"No: every route from {L(s_)} to {L(y)} passes through {L(x)}."),
                          "evidence": _path_edges(graph, nx.shortest_path(_without(G, x), s_, y)) if truth else _path_edges(graph, nx.shortest_path(G, s_, y))})

    # bottleneck: every route from A to B passes through which part?
    for a in pool:
        for b in sorted(_reach(G, a) & P):
            if nx.shortest_path_length(G, a, b) < 2:
                continue
            cut = sorted(_bottlenecks(G, a, b) & P)
            if not cut:
                continue
            c = rng.choice(cut)
            on_some = {v for path in nx.all_simple_paths(G, a, b, cutoff=8) for v in path} - set(cut) - {a, b}
            others = [v for v in pool if v not in cut and v not in (a, b)]
            items.append(_rmc(graph, rng, "bottleneck", f"Every route from {L(a)} to {L(b)} passes through which part?",
                              c, near(c, on_some) + near(c, others), {"op": "bottleneck", "x": a, "y": b},
                              f"Removing {L(c)} disconnects {L(a)} from {L(b)}; no other route avoids it.",
                              _path_edges(graph, nx.shortest_path(G, a, b))))

    # fill the gap: A -> ? -> C
    for a in pool:
        for c in pool:
            mids = sorted(m for m in P if m not in (a, c) and G.has_edge(a, m) and G.has_edge(m, c))
            if a == c or not mids:
                continue
            m = rng.choice(mids)
            wrong = [v for v in pool if v not in mids and v not in (a, c)]
            items.append(_rmc(graph, rng, "fill_gap", f"Fill the gap: {L(a)} → ? → {L(c)}", m, near(m, wrong),
                              {"op": "fill_gap", "x": a, "y": c},
                              f"{L(a)} points to {L(m)}, and {L(m)} points to {L(c)}.", _path_edges(graph, [a, m, c])))

    # order: which sequence follows the arrows?
    chains = []
    for a in pool:
        for b in pool:
            if a != b and nx.has_path(G, a, b):
                chains += [p for p in nx.all_simple_paths(G, a, b, cutoff=3) if len(p) == 4 and set(p) <= P]
    if chains:
        chains.sort()
        ch = rng.choice(chains)
        is_chain = lambda seq: all(G.has_edge(u, v) for u, v in zip(seq, seq[1:]))  # noqa: E731
        perms, tries = [], 0
        while len(perms) < N_OPTIONS - 1 and tries < 200:
            q = ch[:]
            rng.shuffle(q)
            tries += 1
            if not is_chain(q) and tuple(q) not in perms:
                perms.append(tuple(q))
        key = tuple(ch)
        labels = {t: " → ".join(L(v) for v in t) for t in [key, *perms]}
        items.append(_rmc(graph, rng, "order", "Which order follows the arrows, step by step?", key, perms,
                          {"op": "order", "x": None, "y": None}, f"{labels[key]}: each step is an arrow in the diagram.",
                          _path_edges(graph, ch), labels=labels))

    # fewest arrows from A to C
    for a in pool:
        for c, d in sorted(nx.single_source_shortest_path_length(G, a).items()):
            if d >= 2 and c in P:
                nums = [d] + [v for v in (d + 1, d - 1, d + 2, d + 3) if v >= 1 and v != d]
                labels = {v: str(v) for v in nums}
                items.append(_rmc(graph, rng, "path_len", f"What is the fewest number of arrows you must follow to get from {L(a)} to {L(c)}?",
                                  d, nums[1:], {"op": "path_len", "x": a, "y": c},
                                  f"Shortest route: {' → '.join(L(v) for v in nx.shortest_path(G, a, c))} ({d} arrows).",
                                  _path_edges(graph, nx.shortest_path(G, a, c)), labels=labels))

    # loop membership (only when some parts are on a loop and some are not)
    loop = _on_loop(G) & P
    if loop and len(P - loop) >= N_OPTIONS - 1:
        c = rng.choice(sorted(loop))
        cyc = next(cy for cy in nx.simple_cycles(G) if c in cy)
        items.append(_rmc(graph, rng, "loop", "Which part is on a loop: following its arrows leads back to it?", c,
                          near(c, P - loop), {"op": "loop", "x": None, "y": None},
                          f"{' → '.join(L(v) for v in cyc + [cyc[0]])} comes back to where it started.",
                          _path_edges(graph, cyc + [cyc[0]])))

    # which of these does NOT lead to X
    for x in pool:
        up = sorted(set(nx.ancestors(G, x)) & P)
        if len(up) < N_OPTIONS - 1:
            continue
        down = sorted((_reach(G, x) & P) - set(up) - {x})  # comes after X: the tempting wrong direction
        rest = sorted(P - set(up) - {x})
        c = rng.choice(down or rest) if (down or rest) else None
        if c is None:
            continue
        rng.shuffle(up)
        items.append(_rmc(graph, rng, "not_upstream", f"Which of these does NOT lead to {L(x)}, directly or through other parts?",
                          c, up, {"op": "not_upstream", "x": x, "y": None},
                          f"No chain of arrows goes from {L(c)} to {L(x)}" + (f"; {L(c)} comes after {L(x)}." if c in down else "."),
                          _edges_of(graph, lambda e, A=set(nx.ancestors(G, x)) | {x}: e.source in A and e.target in A)))

    # hubs: unique maximum in- or out-degree
    for op, deg, q, why in (("hub_in", G.in_degree, "Which part receives arrows from the most other parts?", "receives arrows from"),
                            ("hub_out", G.out_degree, "Which part sends arrows to the most other parts?", "sends arrows to")):
        ds = {v: deg(v) for v in pool}
        top = max(ds.values(), default=0)
        best = [v for v, k in ds.items() if k == top]
        if top >= 2 and len(best) == 1:
            c = best[0]
            others = sorted((v for v in pool if v != c), key=lambda v: (-ds[v], v))
            items.append(_rmc(graph, rng, op, q, c, others, {"op": op, "x": None, "y": None},
                              f"{L(c)} {why} {top} parts; no other part has as many.",
                              _edges_of(graph, (lambda e, c=c: e.target == c) if op == "hub_in" else (lambda e, c=c: e.source == c))))
    return [i for i in items if i is not None]


def _starving(G: nx.DiGraph, x: str) -> set[str]:
    """Food web: organisms that get energy from a producer now, but from none once x is gone (x excluded).
    Producers are the parts nothing points to (they make their own food)."""
    prod = {v for v in G if G.in_degree(v) == 0}
    fed = set().union(*(nx.descendants(G, p) for p in prod)) - prod if prod else set()
    H = _without(G, x)
    still = set().union(*(nx.descendants(H, p) for p in prod - {x})) if prod - {x} else set()
    return fed - still - {x}


def style_candidates(graph: DiagramGraph, style: str, rng: random.Random) -> list[dict]:
    G = graph.to_networkx()
    pool = [n for n in _labelled(graph) if n in G]
    P = set(pool)
    L = graph.label_of
    items: list[dict | None] = []
    if style == "food_web" and nx.is_directed_acyclic_graph(G):
        for x in pool:
            gone = _starving(G, x)
            if not gone:
                continue
            fine = [v for v in pool if v != x and v not in gone]
            names = ", ".join(L(v) for v in sorted(gone, key=L))
            if gone & P:
                c = rng.choice(sorted(gone & P))
                route = next((nx.shortest_path(G, p, c) for p in sorted(G) if G.in_degree(p) == 0 and nx.has_path(G, p, c)), [])
                items.append(_rmc(graph, rng, "starve", "", c, _near(G, c, [], set(), fine, rng), {"op": "starve", "x": x, "y": None},
                                  f"Without {L(x)}, no food chain from a producer reaches: {names}.", _path_edges(graph, route)))
            n = len(gone)
            nums = [n] + [v for v in (n + 1, n - 1, n + 2, n + 3) if v >= 0 and v != n]
            items.append(_rmc(graph, rng, "starve_count", "", n, nums[1:], {"op": "starve_count", "x": x, "y": None},
                              f"Without {L(x)}, no food chain from a producer reaches: {names} ({n}).",
                              _edges_of(graph, lambda e, x=x: e.source == x), labels={v: str(v) for v in nums}))
    if style in ("cycle", "process") and G.number_of_nodes() >= 3:
        closed = nx.is_strongly_connected(G)
        cyc = next(iter(nx.simple_cycles(G)), None)
        items.append({"kind": "tf", "template": "is_cycle", "options": ["True", "False"], "option_nodes": [], "question": "",
                      "answer": 0 if closed else 1, "check": {"op": "is_cycle", "x": None, "y": None},
                      "explanation": ("Yes: from every part the arrows lead back to it." if closed
                                      else "No: some parts cannot be returned to by following the arrows."),
                      "evidence": _path_edges(graph, cyc + [cyc[0]]) if closed and cyc else []})
    if style == "cycle" and quiz_style.is_closed_cycle(G):
        n = G.number_of_nodes()
        nums = [n, n - 1, n + 1, n + 2] if n > 3 else [n, n + 1, n + 2, n + 3]
        cyc = next(iter(nx.simple_cycles(G)))
        items.append(_rmc(graph, rng, "cycle_len", "", n, nums[1:], {"op": "cycle_len", "x": None, "y": None},
                          f"One full cycle: {' → '.join(L(v) for v in cyc + [cyc[0]])} ({n} stages).",
                          _path_edges(graph, cyc + [cyc[0]]), labels={v: str(v) for v in nums}))
    return [i for i in items if i is not None]


# ---------------------------------------------------------------------------------------------------
# Arrow labels: questions about what is written on an arrow ("yes", "task", "evaporation"), asked only
# when the graph has labelled arrows. Option keys: "r:<label>" for a label, "e:<source>><target>" for an arrow.
# ---------------------------------------------------------------------------------------------------
REL_WORDING = {  # (what is on the arrow from x to y?, which arrow carries z?)
    "system": ("What does {x} send to {y}?", "Which connection carries “{z}”?"),
    "cycle": ("Which process takes {x} to {y}?", "Which step of the cycle is “{z}”?"),
    "process": ("What is written on the arrow from {x} to {y}?", "Which arrow is labelled “{z}”?"),
}
REL_DEFAULT = ("What is written on the arrow from {x} to {y}?", "Which arrow is labelled “{z}”?")


def _rel(G: nx.DiGraph, u: str, v: str) -> str | None:
    r = G.edges[u, v].get("relation") if G.has_edge(u, v) else None
    return r.strip() if r and r != "points_to" and r.strip() else None


def _rkey(r: str) -> str:
    return "r:" + r.lower()


def relation_candidates(graph: DiagramGraph, rng: random.Random, style: str = "generic") -> list[dict]:
    G = graph.to_networkx()
    L = graph.label_of
    lab = [(u, v, _rel(G, u, v)) for u, v in G.edges if _rel(G, u, v)]
    if not lab:
        return []
    names = {}  # one spelling per label (case-insensitive)
    for _, _, r in lab:
        names.setdefault(_rkey(r), r)
    ask_label, ask_edge = REL_WORDING.get(style, REL_DEFAULT)
    items: list[dict | None] = []
    for u, v, r in lab:
        ev = _edges_of(graph, lambda e: e.source == u and e.target == v)
        # what is on the arrow from u to v? (multiple choice when there are 4+ different labels, else true/false)
        wrong = [k for k in names if k != _rkey(r)]
        rng.shuffle(wrong)
        it = _rmc(graph, rng, "rel_label", ask_label.format(x=L(u), y=L(v)), _rkey(r), wrong,
                  {"op": "rel_label", "x": u, "y": v}, f"The arrow {L(u)} → {L(v)} is labelled “{r}”.", ev, labels=names)
        if it is None and wrong:
            z, truth = (r, True) if rng.random() < 0.5 else (names[rng.choice(wrong)], False)
            it = {"kind": "tf", "template": "rel_tf", "options": ["True", "False"], "option_nodes": [],
                  "question": f"The arrow from {L(u)} to {L(v)} is labelled “{z}”.", "answer": 0 if truth else 1,
                  "check": {"op": "rel_tf", "x": u, "y": v, "label": z},
                  "explanation": f"The arrow {L(u)} → {L(v)} is labelled “{r}”.", "evidence": ev}
        items.append(it)
        # which arrow carries this label? The reverse arrow is the natural wrong answer.
        same = {(a, b) for a, b, q in lab if q.lower() == r.lower()}
        if len(same) == 1:
            ek = lambda a, b: f"e:{a}>{b}"  # noqa: E731
            rest = [(a, b) for a, b in G.edges if (a, b) != (u, v) and (a, b) != (v, u)]
            rng.shuffle(rest)
            pool = [(v, u)] + rest
            opts = {ek(a, b): f"{L(a)} → {L(b)}" for a, b in [(u, v)] + pool}
            items.append(_rmc(graph, rng, "rel_edge", ask_edge.format(z=r), ek(u, v), [ek(a, b) for a, b in pool],
                              {"op": "rel_edge", "label": r}, f"“{r}” is written on the arrow {L(u)} → {L(v)}.", ev, labels=opts))
    # branches: a part with 2+ labelled arrows leaving it (a decision): where does the "no" arrow lead?
    for x in G:
        outs = [(v, _rel(G, x, v)) for v in G.successors(x) if _rel(G, x, v)]
        if len(outs) < 2:
            continue
        v, r = rng.choice(outs)
        if sum(1 for _, q in outs if q.lower() == r.lower()) > 1:
            continue
        wrong = [w for w, _ in outs if w != v] + [w for w in G if w not in (x, v) and not G.has_edge(x, w)]
        items.append(_rmc(graph, rng, "rel_branch", f"At {L(x)}, where does the “{r}” arrow lead?", v, wrong,
                          {"op": "rel_branch", "x": x, "label": r}, f"From {L(x)}, the arrow labelled “{r}” goes to {L(v)}.",
                          _edges_of(graph, lambda e: e.source == x and e.target == v)))
    return [it for it in items if it]


def _correct_set(item: dict, G: nx.DiGraph) -> set | bool:
    """Every correct answer for a reasoning item, recomputed from the graph (for tf: the truth value)."""
    c = item["check"]
    op, x, y = c["op"], c.get("x"), c.get("y")
    if op == "rel_label":
        r = _rel(G, x, y)
        return {_rkey(r)} if r else set()
    if op == "rel_tf":
        return (_rel(G, x, y) or "").lower() == c["label"].lower()
    if op == "rel_edge":
        return {f"e:{a}>{b}" for a, b in G.edges if (_rel(G, a, b) or "").lower() == c["label"].lower()}
    if op == "rel_branch":
        return {v for v in G.successors(x) if (_rel(G, x, v) or "").lower() == c["label"].lower()}
    if op == "starve":
        return _starving(G, x)
    if op == "starve_count":
        return {len(_starving(G, x))}
    if op == "is_cycle":
        return nx.is_strongly_connected(G)
    if op == "cycle_len":
        return {G.number_of_nodes()} if quiz_style.is_closed_cycle(G) else set()
    if op == "what_if":
        return _cut_off(G, y, x)
    if op == "what_if_count":
        return {len(_cut_off(G, y, x))}
    if op == "what_if_tf":
        H = _without(G, x)
        return c["z"] in H and nx.has_path(H, y, c["z"])
    if op == "bottleneck":
        return _bottlenecks(G, x, y)
    if op == "fill_gap":
        return {m for m in G if m not in (x, y) and G.has_edge(x, m) and G.has_edge(m, y)}
    if op == "order":
        return {tuple(o) for o in item["option_nodes"] if all(G.has_edge(u, v) for u, v in zip(o, o[1:]))}
    if op == "path_len":
        return {nx.shortest_path_length(G, x, y)} if nx.has_path(G, x, y) else set()
    if op == "loop":
        return _on_loop(G)
    if op == "not_upstream":
        return set(G) - set(nx.ancestors(G, x)) - {x}
    if op in ("hub_in", "hub_out"):
        deg = G.in_degree if op == "hub_in" else G.out_degree
        top = max((deg(v) for v in G), default=0)
        return {v for v in G if deg(v) == top}
    raise ValueError(op)


def verify_reasoning(item: dict, graph: DiagramGraph) -> bool:
    G = graph.to_networkx()
    ok = _correct_set(item, G)
    if item["kind"] == "tf":
        return bool(ok) == (item["answer"] == 0)
    norm = lambda o: tuple(o) if isinstance(o, list) else o  # noqa: E731 - JSON turns tuples into lists
    keyed = norm(item["option_nodes"][item["answer"]])
    others = {norm(o) for k, o in enumerate(item["option_nodes"]) if k != item["answer"]}
    return keyed in ok and not (others & ok)


def verify(item: dict, graph: DiagramGraph) -> tuple[bool, Any]:
    """Re-derive the key: reasoning items with verify_reasoning, the others with graph_qa.execute.
    Returns (ok, the QAResult or None)."""
    c = item["check"]
    if c["op"] in REASONING_OPS:
        return verify_reasoning(item, graph), None
    r = execute(c["op"], graph, c["x"], c["y"])
    if r.status != "answered":
        return False, r
    if item["kind"] == "tf":
        return r.answer.startswith("Yes") == (item["answer"] == 0), r
    keyed = item["option_nodes"][item["answer"]]
    others = [o for k, o in enumerate(item["option_nodes"]) if k != item["answer"]]
    ans = set(r.answer_nodes)
    return keyed in ans and not (ans & set(others)), r


def generate_quiz(graph: DiagramGraph, n: int = 6, seed: int = 0, style: str | None = None) -> dict:
    """Up to n verified items, mixing the question types; deterministic for (graph, seed, style).

    ``style`` (quiz_style.STYLES) sets the wording and the concept questions; None or "auto" detects it."""
    rng = random.Random(seed)
    if style in quiz_style.STYLES:
        reason = "chosen by you"
    else:
        style, reason = quiz_style.detect_style(graph)
    skip = quiz_style.CLOSED_CYCLE_SKIP if quiz_style.is_closed_cycle(graph.to_networkx()) else set()
    pool = [it for it in relation_candidates(graph, rng, style) + style_candidates(graph, style, rng)
            + reasoning_candidates(graph, rng) + candidates(graph, rng) if it["template"] not in skip]
    for it in pool:
        q = quiz_style.phrase(it, style, graph.label_of)
        if q:
            it["question"] = q
    pool = [it for it in pool if it["question"]]
    rng.shuffle(pool)
    by_t: dict[str, list[dict]] = {}
    for it in pool:
        by_t.setdefault(it["template"], []).append(it)
    # up to 3 concept questions for this kind of diagram, then the reasoning questions, then one-arrow questions
    # only to fill small graphs. Shuffled per seed, so "New quiz" leads with different question types.
    first = list(quiz_style.STYLE_FIRST.get(style, []))
    rng.shuffle(first)
    reasoning = [t for t in ["what_if", "what_if_count", "bottleneck", "fill_gap", "order", "not_upstream", "path_len",
                             "loop", "hub_in", "hub_out", "what_if_tf"] if t not in first[:3]]
    rng.shuffle(reasoning)
    # questions about arrow labels come early when the diagram has them: they are its most specific facts
    rel = ["rel_branch", "rel_label", "rel_edge", "rel_tf"]
    rng.shuffle(rel)
    order = list(dict.fromkeys(first[:2] + rel[:2] + first[2:3] + reasoning + rel[2:] + first[3:] + ["path", "successors", "reversed", "predecessors",
                                                                    "sources", "edge", "sinks"]))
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
            if r is None:  # reasoning item: explanation and proof arrows were built with it
                chosen.append({**it, "id": f"q{len(chosen) + 1}"})
                continue
            keyed_edges = r.evidence
            if it["kind"] == "mc" and it["template"] in ("successors", "predecessors"):
                k = it["option_nodes"][it["answer"]]  # show only the arrow that proves the keyed option
                keyed_edges = [e for e in r.evidence if k in (e["source"], e["target"])]
            chosen.append({**it, "id": f"q{len(chosen) + 1}", "evidence": keyed_edges, "explanation": r.answer})
    return {"seed": seed, "style": style, "style_name": quiz_style.STYLE_NAMES[style], "style_reason": reason,
            "n_candidates": len(pool), "rejected": rejected, "items": chosen,
            "method": "answer key computed by NetworkX; every item re-verified"}
