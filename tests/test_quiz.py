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
    if op == "what_if":  # reachable from y before, and every path from y to it uses x
        return {v for v in G if v not in (x, y) and paths(y, v) and all(x in pth for pth in paths(y, v))}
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
