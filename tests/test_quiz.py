"""Quiz generator (F1): the key comes from the graph, no distractor is correct, deterministic, works via the API."""

import json
from pathlib import Path

import networkx as nx
import pytest
from fastapi.testclient import TestClient

from studylens.app import app
from studylens.config import settings
from studylens.graph_qa import execute
from studylens.quiz import REASONING_OPS, generate_quiz, verify
from studylens.schema import DiagramGraph

ROOT = Path(__file__).resolve().parent.parent
GRAPHS = []
for sub in ("synthetic", "counterfactual"):
    m = ROOT / "data" / sub / "manifest.json"
    if m.exists():
        GRAPHS += [(d["file"], DiagramGraph.from_dict(d["graph"])) for d in json.loads(m.read_text())["diagrams"]]


@pytest.mark.parametrize("name,g", GRAPHS, ids=[n for n, _ in GRAPHS])
def test_every_item_is_proved_by_the_graph(name, g):
    q = generate_quiz(g, n=8, seed=3)
    assert q["items"], f"no quiz for {name}"
    G = g.to_networkx()
    for it in q["items"]:
        ok, _ = verify(it, g)
        assert ok, it
        c = it["check"]
        if c["op"] in REASONING_OPS:
            _check_reasoning_independently(it, G)
            continue
        r = execute(c["op"], g, c["x"], c["y"])
        if it["kind"] == "mc":
            assert len(set(it["options"])) == len(it["options"]) == 4
            keyed = it["option_nodes"][it["answer"]]
            assert keyed in r.answer_nodes
            for k, o in enumerate(it["option_nodes"]):
                if k != it["answer"]:
                    assert o not in r.answer_nodes, f"distractor {g.label_of(o)} is also correct: {it['question']}"
        else:
            truth = it["answer"] == 0
            if c["op"] == "edge":
                assert G.has_edge(c["x"], c["y"]) == truth
            else:
                assert nx.has_path(G, c["x"], c["y"]) == truth


def test_deterministic_and_seeded():
    g = GRAPHS[0][1]
    a, b = generate_quiz(g, seed=1), generate_quiz(g, seed=1)
    assert a == b
    many = {json.dumps(generate_quiz(g, seed=s)["items"]) for s in range(6)}
    assert len(many) > 1  # different seeds give different quizzes


def test_reversed_arrow_items_are_false():
    g = DiagramGraph.from_dict({"nodes": [{"id": i, "label": l} for i, l in (("a", "Sun"), ("b", "Grass"), ("c", "Rabbit"), ("d", "Fox"))],
                                "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}, {"source": "c", "target": "d"}]})
    items = [i for s in range(10) for i in generate_quiz(g, n=10, seed=s)["items"] if i["template"] == "reversed"]
    assert items and all(i["answer"] == 1 for i in items)  # "False"
    assert all(i["evidence"] for i in items)  # the real arrow is shown


def test_empty_or_arrowless_graph_gives_no_items():
    g = DiagramGraph.from_dict({"nodes": [{"id": "a", "label": "A"}, {"id": "b", "label": "B"}], "edges": []})
    assert generate_quiz(g)["items"] == []


def test_quiz_api_with_annotation_backend(monkeypatch):
    monkeypatch.setattr("studylens.app.settings", settings.__class__(extractor_backend="annotation"))
    client = TestClient(app)
    m = json.loads((settings.synthetic_dir / "manifest.json").read_text())
    d = m["diagrams"][0]
    g = client.post("/api/extract", files={"file": (d["file"], (settings.synthetic_dir / d["file"]).read_bytes(), "image/png")}).json()
    r = client.post("/api/quiz", json={"graph": g, "n": 5, "seed": 2})
    assert r.status_code == 200
    body = r.json()
    assert 1 <= len(body["items"]) <= 5
    assert body == client.post("/api/quiz", json={"graph": g, "n": 5, "seed": 2}).json()
    assert client.post("/api/quiz", json={"graph": g, "n": 500}).status_code == 422



def _oracle(it, G):
    """Correct answers recomputed by brute force (simple paths and cycles), not with the generator's helpers."""
    c = it["check"]
    op, x, y = c["op"], c.get("x"), c.get("y")
    paths = lambda a, b: list(nx.all_simple_paths(G, a, b)) if a != b else []  # noqa: E731
    # arrow labels: read straight off the edge list (the generator goes through networkx edge attributes)
    rel = {(e.source, e.target): e.relation.lower() for e in it["_graph"].edges if e.relation != "points_to"} if op.startswith("rel_") else {}
    if op == "rel_label":
        return {"r:" + rel[(x, y)]} if (x, y) in rel else set()
    if op == "rel_tf":
        return rel.get((x, y)) == c["label"].lower()
    if op == "rel_edge":
        return {f"e:{a}>{b}" for (a, b), r in rel.items() if r == c["label"].lower()}
    if op == "rel_branch":
        return {b for (a, b), r in rel.items() if a == x and r == c["label"].lower()}
    if op == "what_if":  # reachable from y before, and every path from y to it uses x
        return {v for v in G if v not in (x, y) and paths(y, v) and all(x in pth for pth in paths(y, v))}
    if op in ("starve", "starve_count"):  # fed by some producer before, by none without x (paths avoiding x)
        prod = [v for v in G if not list(G.predecessors(v))]
        fed = lambda v, avoid: any(avoid not in pth for p_ in prod if p_ != avoid for pth in paths(p_, v))  # noqa: E731
        gone = {v for v in G if v not in prod and v != x and fed(v, None) and not fed(v, x)}
        return gone if op == "starve" else {len(gone)}
    if op == "is_cycle":
        return all(u == v or paths(u, v) for u in G for v in G)
    if op == "cycle_len":
        cycles = list(nx.simple_cycles(G))
        return {len(cycles[0])} if len(cycles) == 1 and len(cycles[0]) == G.number_of_nodes() else set()
    if op == "what_if_count":
        return {len({v for v in G if v not in (x, y) and paths(y, v) and all(x in pth for pth in paths(y, v))})}
    if op == "what_if_tf":
        return any(x not in pth for pth in paths(y, c["z"]))
    if op == "bottleneck":
        ps = paths(x, y)
        return set.intersection(*(set(pth) for pth in ps)) - {x, y} if ps else set()
    if op == "fill_gap":
        return {pth[1] for pth in paths(x, y) if len(pth) == 3}
    if op == "order":
        return {tuple(o) for o in it["option_nodes"] if all(G.has_edge(u, v) for u, v in zip(o, o[1:]))}
    if op == "path_len":
        return {min(len(pth) - 1 for pth in paths(x, y))}
    if op == "loop":
        return {v for cyc in nx.simple_cycles(G) for v in cyc}
    if op == "not_upstream":
        return {v for v in G if v != x and not paths(v, x)}
    if op in ("hub_in", "hub_out"):
        k = {v: len(list(G.predecessors(v) if op == "hub_in" else G.successors(v))) for v in G}
        return {v for v in G if k[v] == max(k.values())}
    raise AssertionError(op)


def _check_reasoning_independently(it, G):
    ok = _oracle(it, G)
    if it["kind"] == "tf":
        assert ok == (it["answer"] == 0), it["question"]
        return
    norm = lambda o: tuple(o) if isinstance(o, list) else o  # noqa: E731
    opts = [norm(o) for o in it["option_nodes"]]
    assert len(set(it["options"])) == len(opts) == 4, it
    assert opts[it["answer"]] in ok, it["question"]
    for k, o in enumerate(opts):
        if k != it["answer"]:
            assert o not in ok, f"distractor {it['options'][k]} is also correct: {it['question']}"
    for e in it["evidence"]:  # the proof arrows are real arrows
        assert G.has_edge(e["source"], e["target"])


def test_quizzes_lead_with_reasoning_questions():
    """On graphs big enough, most of a 6-question quiz needs more than one arrow to answer."""
    one_arrow = {"successors", "predecessors", "edge", "reversed"}
    shares = []
    for _, g in GRAPHS:
        items = generate_quiz(g, n=6, seed=0)["items"]
        if len(g.edges) >= 4 and items:
            shares.append(sum(i["template"] not in one_arrow for i in items) / len(items))
    assert shares and sum(shares) / len(shares) >= 0.8


def test_what_if_on_a_known_graph():
    # Sun -> Grass -> Rabbit -> Fox, Grass -> Mouse -> Fox: removing Rabbit cuts nothing off, removing Grass cuts all
    names = ["Sun", "Grass", "Rabbit", "Mouse", "Fox"]
    g = DiagramGraph.from_dict({"nodes": [{"id": n.lower(), "label": n} for n in names],
                                "edges": [{"source": a, "target": b} for a, b in (("sun", "grass"), ("grass", "rabbit"), ("rabbit", "fox"), ("grass", "mouse"), ("mouse", "fox"))]})
    items = [i for s in range(20) for i in generate_quiz(g, n=12, seed=s)["items"]]
    wc = [i for i in items if i["template"] == "what_if_count" and i["check"]["y"] == "sun"]
    assert wc, "no what-if question"
    for i in wc:  # from Sun: removing Grass cuts off 3 parts, Rabbit or Mouse 0 (never asked), Fox nothing after it
        assert i["options"][i["answer"]] == {"grass": "3"}[i["check"]["x"]], i["question"]
    tf = [i for i in items if i["template"] == "what_if_tf" and i["check"]["x"] == "rabbit"]
    assert all(i["answer"] == 0 for i in tf)  # Fox is still reachable through Mouse
    bn = [i for i in items if i["template"] == "bottleneck" and i["check"]["x"] == "sun" and i["check"]["y"] == "fox"]
    assert all(i["option_nodes"][i["answer"]] == "grass" for i in bn)


from studylens.quiz_style import detect_style  # noqa: E402

TITLED = {"Pond food web": "food_web", "Food chain": "food_web", "Ocean food chain": "food_web", "Water cycle": "cycle",
          "Butterfly life cycle": "cycle", "Cell cycle": "cycle", "CI/CD pipeline": "process", "Compiler stages": "process",
          "Waterfall model": "process", "Web service architecture": "system", "Home network": "system", "Web request": "system"}


@pytest.mark.parametrize("title,expected", sorted(TITLED.items()))
def test_style_detection(title, expected):
    g = next(DiagramGraph.from_dict(d["graph"]) for sub in ("synthetic", "counterfactual")
             for d in json.loads((ROOT / "data" / sub / "manifest.json").read_text())["diagrams"] if d["title"] == title)
    assert detect_style(g, title)[0] == expected
    assert detect_style(g, "")[0] == expected  # the labels alone are enough for these


def test_nonsense_labels_get_neutral_wording():
    g = next(g for n, g in GRAPHS if n == "diagram_16.png")
    assert detect_style(g, "")[0] == "generic"


def test_food_web_wording_and_starvation_key():
    names = ["Grass", "Rabbit", "Mouse", "Fox"]
    g = DiagramGraph.from_dict({"nodes": [{"id": n.lower(), "label": n} for n in names],
                                "edges": [{"source": a, "target": b} for a, b in (("grass", "rabbit"), ("grass", "mouse"), ("rabbit", "fox"), ("mouse", "fox"))]})
    items = [i for s in range(15) for i in generate_quiz(g, n=8, seed=s, style="food_web")["items"]]
    st = [i for i in items if i["template"] == "starve_count"]
    assert st and all(i["options"][i["answer"]] == {"grass": "3", "rabbit": "0", "mouse": "0"}.get(i["check"]["x"], "x") for i in st if i["check"]["x"] == "grass")
    edge_q = [i["question"] for i in items if i["template"] == "edge"]
    assert all(" eats " in q for q in edge_q)
    assert any(i["question"].startswith("Which organism is the top predator") for i in items)


def test_api_reports_detected_style_and_accepts_override():
    client = TestClient(app)
    g = next(g for n, g in GRAPHS if n == "diagram_08.png").to_dict()  # pond food web
    auto = client.post("/api/quiz", json={"graph": g, "n": 6, "seed": 0}).json()
    assert auto["style"] == "food_web" and auto["style_reason"]
    forced = client.post("/api/quiz", json={"graph": g, "n": 6, "seed": 0, "style": "generic"}).json()
    assert forced["style"] == "generic" and forced["style_reason"] == "chosen by you"


# ---- arrow labels -----------------------------------------------------------------------------------
def _labelled_graph(nodes, edges):
    return DiagramGraph.from_dict({"nodes": [{"id": n.lower().replace(" ", "_").rstrip("?"), "label": n} for n in nodes],
                                   "edges": [{"source": a.lower().replace(" ", "_").rstrip("?"), "target": b.lower().replace(" ", "_").rstrip("?"),
                                              "relation": r or "points_to"} for a, b, r in edges]})


LABELLED = [
    _labelled_graph(["User", "Agent", "Environment"],
                    [("User", "Agent", "Query"), ("Agent", "User", "Answer"), ("Agent", "Environment", "Action"),
                     ("Environment", "Agent", "Feedback")]),
    _labelled_graph(["Start", "Password", "Valid?", "Dashboard", "Show error"],
                    [("Start", "Password", ""), ("Password", "Valid?", ""), ("Valid?", "Dashboard", "yes"),
                     ("Valid?", "Show error", "no"), ("Show error", "Password", "retry")]),
    _labelled_graph(["Ocean", "Clouds", "Land"],
                    [("Ocean", "Clouds", "evaporation"), ("Clouds", "Land", "precipitation"), ("Land", "Ocean", "runoff")]),
    _labelled_graph(["Parent", "Child", "Tools"], [("Parent", "Child", "task"), ("Child", "Parent", "summary"), ("Child", "Tools", "")]),
]


def test_arrow_label_questions_are_asked_and_their_keys_are_right():
    seen = set()
    for g in LABELLED:
        G = g.to_networkx()
        for seed in range(8):
            q = generate_quiz(g, n=8, seed=seed)
            assert q["rejected"] == 0
            for it in q["items"]:
                if it["check"]["op"].startswith("rel_"):
                    seen.add(it["template"])
                    _check_reasoning_independently({**it, "_graph": g}, G)
    assert seen == {"rel_label", "rel_tf", "rel_edge", "rel_branch"}, seen


def test_arrow_label_question_wording():
    q = generate_quiz(LABELLED[1], n=10, seed=1)
    texts = [it["question"] for it in q["items"] if it["template"] == "rel_branch"]
    assert texts and texts[0].startswith("At Valid?, where does the “")
    agent = LABELLED[0]
    qs = {it["question"] for s in range(10) for it in generate_quiz(agent, n=10, seed=s, style="system")["items"]}
    assert "What does User send to Agent?" in qs or "Which connection carries “Query”?" in qs
    # the reverse arrow is offered as the tempting wrong answer
    edge_items = [it for s in range(10) for it in generate_quiz(agent, n=10, seed=s)["items"] if it["template"] == "rel_edge"]
    assert edge_items and all(len(it["options"]) == 4 for it in edge_items)


def test_graphs_without_labels_get_no_label_questions():
    for _, g in GRAPHS:
        assert not any(it["template"].startswith("rel_") for it in generate_quiz(g, n=8, seed=0)["items"])


def test_arrow_labels_tell_the_kind_of_diagram():
    from studylens.quiz_style import detect_style
    assert detect_style(LABELLED[0], "")[0] == "system"  # Query / Answer / Action / Feedback
    assert detect_style(LABELLED[1], "")[0] == "process"  # yes / no branches
    assert detect_style(LABELLED[3], "")[0] == "system"  # task / summary
    unlabelled = DiagramGraph.from_dict({**LABELLED[3].to_dict(), "edges": [
        {"source": e.source, "target": e.target} for e in LABELLED[3].edges]})
    assert detect_style(unlabelled, "")[0] == "generic"
