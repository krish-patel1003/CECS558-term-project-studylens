"""Phase 3 graph extraction: picture regions, the v2 arrow-linking rule, synthetic training diagrams."""

import numpy as np
from PIL import Image, ImageDraw

from studylens import arrows as A
from studylens import regions as R
from studylens.schema import Node


def _canvas(w=400, h=300):
    img = Image.new("RGB", (w, h), "white")
    return img, ImageDraw.Draw(img)


def test_picture_region_is_the_drawing_next_to_its_label():
    img, d = _canvas()
    d.ellipse([40, 40, 120, 110], outline="black", width=3)  # a drawing (e.g. an animal)
    d.rectangle([60, 118, 100, 130], fill="black")  # its label text, just below
    d.ellipse([260, 40, 340, 110], outline="black", width=3)
    d.rectangle([280, 118, 320, 130], fill="black")
    ink = R.binarise(img)
    labels = {"fox": [60, 118, 100, 130], "owl": [280, 118, 320, 130]}
    out = R.picture_regions(ink, labels, list(labels.values()))
    assert set(out) == {"fox", "owl"}
    fx = out["fox"]
    assert fx[0] <= 42 and fx[2] >= 118 and fx[1] <= 42 and fx[3] >= 108


def test_picture_between_two_labels_is_given_to_neither():
    img, d = _canvas()
    d.ellipse([170, 100, 230, 160], outline="black", width=3)
    ink = R.binarise(img)
    labels = {"a": [120, 120, 150, 130], "b": [250, 120, 280, 130]}  # equally close on either side
    assert R.picture_regions(ink, labels, list(labels.values())) == {}


def test_arrows_are_erased_before_finding_drawings():
    img, d = _canvas()
    d.ellipse([40, 40, 120, 110], outline="black", width=3)
    d.ellipse([260, 40, 340, 110], outline="black", width=3)
    d.line([120, 75, 260, 75], fill="black", width=3)  # an arrow joining the two drawings
    ink = R.binarise(img)
    erase = A.arrow_pixels([{"points": [[118, 72], [262, 72], [262, 78], [118, 78]]}], [], img.size)
    labels = {"fox": [60, 118, 100, 130], "owl": [280, 118, 320, 130]}
    out = R.picture_regions(ink, labels, list(labels.values()), erase=erase)
    assert out["fox"][2] < 200 and out["owl"][0] > 200  # two separate drawings, not one merged piece


def test_v2_links_an_elbow_arrow_into_the_part_it_points_at():
    nodes = [Node(id="n1", label="client", bbox=[10, 10, 90, 50], label_bbox=[20, 20, 80, 40]),
             Node(id="n2", label="server", bbox=[110, 150, 200, 190], label_bbox=[120, 160, 190, 180])]
    # elbow: right from n1, then down, ending just above n2 (a gap of 6 px), head at the lower end
    poly = [[90, 28], [150, 28], [150, 142], [146, 142], [146, 32], [90, 32]]
    arrow = {"points": poly}
    heads = [[140, 132, 156, 146]]
    assert A.link_arrows([arrow], heads, nodes, (300, 200)) == [("n1", "n2")]


def test_v2_skips_a_leader_line_inside_one_part():
    # a label's leader line: both ends within the same part, so it is not an edge
    nodes = [Node(id="n1", label="leaf", bbox=[10, 10, 200, 150], label_bbox=[20, 20, 60, 30]),
             Node(id="n2", label="stem", bbox=[300, 10, 380, 60], label_bbox=[310, 20, 370, 30])]
    why = {}
    out = A.link_arrows([{"points": [[60, 25], [150, 100], [152, 102], [62, 27]]}], [[145, 95, 155, 105]], nodes,
                        (400, 200), explain=why)
    assert out == [] and why["reason"] == "same_part"


def test_geodesic_ends_follow_a_bent_shape():
    # an L-shaped arrow: the straight-line farthest pair and the ends along the shape agree here, and
    # the direction at each end points outwards
    a = {"points": [[0, 0], [100, 0], [100, 100], [96, 100], [96, 4], [0, 4]]}
    (p, dp), (q, dq) = A.geodesic_ends(a)
    ends = sorted([p, q])
    assert ends[0][0] < 10 and ends[1][1] > 90
    for (x, y), (dx, dy) in ((p, dp), (q, dq)):
        if x < 10:
            assert dx < -0.5  # the left end points left
        else:
            assert dy > 0.5  # the bottom end points down


def test_synthetic_diagrams_are_deterministic_and_linkable():
    from studylens.synth_arrows import render

    img1, t1 = render(7)
    img2, t2 = render(7)
    assert np.array_equal(np.asarray(img1), np.asarray(img2)) and t1["edges"] == t2["edges"]
    assert len(t1["arrows"]) == len(t1["heads"]) == len(t1["edges"]) > 0
    nodes = [Node(id=k, label=k, bbox=b, label_bbox=b) for k, b in t1["boxes"].items()]
    pred = set(A.link_arrows([{"points": p} for p in t1["arrows"]], t1["heads"], nodes, img1.size))
    assert len(pred & set(t1["edges"])) >= 0.8 * len(t1["edges"])
