"""Quiz generator (F1): the key comes from the graph, no distractor is correct, deterministic, works via the API."""

import json
from pathlib import Path

import networkx as nx
import pytest
from fastapi.testclient import TestClient

from studylens.app import app
from studylens.config import settings
from studylens.graph_qa import execute
from studylens.quiz import generate_quiz, verify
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
