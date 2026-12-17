"""Arrow labels (studylens/arrow_labels.py): text along the middle of an arrow becomes its relation."""

from studylens.arrow_labels import find_arrow_labels, is_label_text
from studylens.arrows import link_arrows
from studylens.schema import DiagramGraph, Edge, Node

SIZE = (900, 600)


def _line(p, q, n=60):
    return {"points": [[p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n] for i in range(n + 1)]}


def _box(cx, cy, w=60, h=20):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def test_text_beside_the_middle_of_an_arrow_is_its_label():
    arrows = [_line((200, 300), (600, 300))]
    assert find_arrow_labels(arrows, {0: ("Query", _box(400, 280))}, SIZE) == {0: 0}


def test_text_at_an_arrow_end_is_a_part_not_a_label():
    # a part name written where the arrow ends (text-only diagrams) must stay a part
    arrows = [_line((200, 300), (600, 300))]
    assert find_arrow_labels(arrows, {0: ("Frog", _box(640, 300))}, SIZE) == {}
    assert find_arrow_labels(arrows, {0: ("Frog", _box(230, 280))}, SIZE) == {}


def test_far_or_long_text_is_not_a_label():
    arrows = [_line((200, 300), (600, 300))]
    assert find_arrow_labels(arrows, {0: ("Query", _box(400, 200))}, SIZE) == {}
    long = "water vapour rises from the warm ocean surface"
    assert not is_label_text(long)
    assert find_arrow_labels(arrows, {0: (long, _box(400, 285, w=300))}, SIZE) == {}


def test_two_parallel_arrows_each_get_the_nearer_label():
    arrows = [_line((200, 285), (600, 285)), _line((600, 315), (200, 315))]
    got = find_arrow_labels(arrows, {0: ("task", _box(400, 262)), 1: ("summary", _box(400, 338, w=90))}, SIZE)
    assert got == {0: 0, 1: 1}


def test_an_arrow_keeps_only_its_closest_label():
    arrows = [_line((200, 300), (600, 300))]
    got = find_arrow_labels(arrows, {0: ("yes", _box(400, 285)), 1: ("maybe", _box(400, 325))}, SIZE)
    assert got == {0: 0}


def test_linker_reports_which_arrow_made_each_edge():
    nodes = [Node(id="a", label="A", bbox=[100, 270, 200, 330]), Node(id="b", label="B", bbox=[600, 270, 700, 330])]
    arrows = [_line((205, 300), (595, 300))]
    heads = [[580, 290, 598, 310]]
    per = []
    assert link_arrows(arrows, heads, nodes, SIZE, per_arrow=per) == [("a", "b")]
    assert per == [(0, "a", "b")]


def test_relation_and_its_box_survive_the_round_trip_and_reach_the_text_form():
    g = DiagramGraph(nodes=[Node(id="a", label="Parent"), Node(id="b", label="Child")],
                     edges=[Edge(source="a", target="b", relation="task", label_bbox=[1, 2, 3, 4])])
    g2 = DiagramGraph.from_dict(g.to_dict())
    assert g2.edges[0].relation == "task" and g2.edges[0].label_bbox == [1.0, 2.0, 3.0, 4.0]
    assert 'Parent -> Child (labelled "task")' in g2.as_text()
    plain = DiagramGraph.from_dict({"nodes": [{"id": "a", "label": "A"}, {"id": "b", "label": "B"}],
                                    "edges": [{"source": "a", "target": "b"}]})
    assert plain.edges[0].relation == "points_to" and plain.as_text().endswith("- A -> B")
