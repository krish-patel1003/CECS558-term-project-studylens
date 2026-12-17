"""Test diagrams whose arrows carry labels (Query/Answer, task/summary, yes/no, evaporation).

    python scripts/make_labelled_arrows.py        # writes data/arrow_labels/*.png + manifest.json

Each diagram has boxes, straight arrows and a short label beside the middle of some arrows; the
manifest gives the gold edges with their labels ("" = unlabelled). A pair of opposite arrows between
two boxes is drawn as two parallel arrows, each label on its outer side, as in textbook figures.
Used by tests/test_arrow_labels.py (geometry only) and to check the full pipeline by hand.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_synthetic import BOX_H, BOX_W, H, W, border_point, box_of, font  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "arrow_labels"

# (name, title, {label: (cx, cy)}, [(source, target, arrow label or "")])
DIAGRAMS = [
    ("agent_loop", "Agent loop",
     {"User": (130, 330), "Agent": (450, 330), "Environment": (770, 330)},
     [("User", "Agent", "Query"), ("Agent", "User", "Answer"),
      ("Agent", "Environment", "Action"), ("Environment", "Agent", "Feedback")]),
    ("delegation", "Multi-agent delegation",
     {"Parent": (220, 300), "Child": (680, 300), "Tools": (680, 500)},
     [("Parent", "Child", "task"), ("Child", "Parent", "summary"), ("Child", "Tools", "")]),
    ("login_flow", "Login flowchart",
     {"Start": (120, 120), "Password": (420, 120), "Valid?": (420, 320), "Dashboard": (760, 320),
      "Show error": (420, 510)},
     [("Start", "Password", ""), ("Password", "Valid?", ""), ("Valid?", "Dashboard", "yes"),
      ("Valid?", "Show error", "no")]),
    ("water_cycle", "Water cycle",
     {"Ocean": (150, 460), "Clouds": (450, 140), "Land": (750, 460)},
     [("Ocean", "Clouds", "evaporation"), ("Clouds", "Land", "precipitation"), ("Land", "Ocean", "runoff")]),
    ("plain_chain", "Plain chain (no labels)",
     {"Input": (130, 300), "Filter": (450, 300), "Output": (770, 300)},
     [("Input", "Filter", ""), ("Filter", "Output", "")]),
]

OFFSET = 14  # half the gap between two opposite arrows
LABEL_GAP = 18  # distance from the arrow line to the label's near edge


def _arrow(d, p0, p1):
    d.line([p0, p1], fill="black", width=3)
    ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    L, Wd = 18, 9
    bx, by = p1[0] - L * math.cos(ang), p1[1] - L * math.sin(ang)
    d.polygon([p1, (bx + Wd * math.sin(ang), by - Wd * math.cos(ang)), (bx - Wd * math.sin(ang), by + Wd * math.cos(ang))],
              fill="black")


def render(title, pos, edges, path: Path) -> list[dict]:
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((20, 14), title, fill="#444444", font=font(20))
    f, fl = font(22), font(20)
    boxes = {lab: box_of(c) for lab, c in pos.items()}
    pairs = {(s, t) for s, t, _ in edges}
    gold = []
    for s, t, lab in edges:
        cs, ct = pos[s], pos[t]
        # the normal of the pair's canonical direction (alphabetical), so two opposite arrows get
        # opposite offsets: each sits on its own side, with its label outside
        a_, b_ = sorted((s, t))
        dx, dy = pos[b_][0] - pos[a_][0], pos[b_][1] - pos[a_][1]
        n = math.hypot(dx, dy)
        nx_, ny_ = -dy / n, dx / n
        sign = 1 if s == a_ else -1
        off = OFFSET if (t, s) in pairs else 0
        ox, oy = nx_ * off * sign, ny_ * off * sign
        p0 = border_point(boxes[s], ct[0] + ox, ct[1] + oy)
        p1 = border_point(boxes[t], cs[0] + ox, cs[1] + oy)
        p0, p1 = (p0[0] + ox, p0[1] + oy), (p1[0] + ox, p1[1] + oy)
        _arrow(d, p0, p1)
        if lab:
            mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
            side = sign if off else 1
            tw, th = d.textlength(lab, font=fl), 20
            ux, uy = nx_ * side, ny_ * side  # put the label on the outer side
            cx = mx + ux * (LABEL_GAP + tw / 2 * abs(ux))
            cy = my + uy * (LABEL_GAP + th / 2 * abs(uy))
            d.text((cx - tw / 2, cy - th / 2 - 3), lab, fill="#b03030", font=fl)
        gold.append({"source": s, "target": t, "label": lab})
    for lab, b in boxes.items():
        d.rounded_rectangle(b, radius=10, outline="#1f3b73", width=3, fill="#eaf1ff")
        tw = d.textlength(lab, font=f)
        d.text(((b[0] + b[2]) / 2 - tw / 2, (b[1] + b[3]) / 2 - 13), lab, fill="black", font=f)
    img.save(path, format="PNG")
    return gold


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, title, pos, edges in DIAGRAMS:
        gold = render(title, pos, edges, OUT / f"{name}.png")
        manifest.append({"image": f"{name}.png", "title": title, "nodes": list(pos), "edges": gold,
                         "box_size": [BOX_W, BOX_H]})
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"wrote {len(manifest)} diagrams to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
