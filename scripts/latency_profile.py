"""E-G (part 1): latency per stage of the Phase 3 system.

Two sources, reported separately:
  cpu   every stage that needs no language model, timed here on this machine's CPU: PaddleOCR (worker process),
        text grouping, region finding (enclosing shapes + picture regions), the v3 arrow detector, arrow linking,
        and the deterministic graph query. 30 AI2D held-out diagrams + the 27 synthetic pilot diagrams.
  t4    the model calls, measured on a Colab T4 (Qwen2.5-VL-3B fp16) in the final AI2D test run, read from the
        run's cache (external/grounding_runs/grounding_cache.jsonl, copied from Drive): the full scene graph with
        the detector (v2d), the explanation, the question parser, the image-only answer, and B2.

    python scripts/latency_profile.py          # writes results/latency.json

The machine is described in the output (CPU count, RAM); numbers from a laptop are an upper bound for a server CPU.
"""

from __future__ import annotations

import json
import os
import platform
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from PIL import Image  # noqa: E402

CACHE = ROOT / "external" / "grounding_runs" / "grounding_cache.jsonl"


def summary(v: list[float]) -> dict:
    v = sorted(v)
    return {"n": len(v), "median_s": round(st.median(v), 3), "mean_s": round(st.mean(v), 3),
            "p90_s": round(v[max(0, int(0.9 * len(v)) - 1)], 3)}


def cpu_stages(n_ai2d: int = 30) -> dict:
    from studylens import arrows as arrows_mod
    from studylens import dsg
    from studylens.datasets import ai2d
    from studylens.ocr import OCRClient
    from studylens.query import structured_answer
    from studylens.regions import binarise, picture_regions
    from studylens.schema import DiagramGraph, Edge, Node
    from train_arrow_detector import split

    held = split(150)[1][:n_ai2d]
    pilot = json.loads((ROOT / "data" / "synthetic" / "manifest.json").read_text())["diagrams"]
    images = [(i, ai2d.AI2D_DIR / "images" / i, "Which part does the first arrow point to?") for i in held]
    images += [(d["file"], ROOT / "data" / "synthetic" / d["file"], d["questions"][0]["question"]) for d in pilot]
    t = {k: [] for k in ("ocr", "grouping", "regions", "arrow_detector", "linking", "graph_query", "total")}
    t0 = time.perf_counter()
    det = arrows_mod.ArrowDetector(str(ROOT / "checkpoints" / "checkpoints_v3" / "arrow_detector.pt"), score=0.6, score_head=0.7)
    load_detector = time.perf_counter() - t0
    client = OCRClient()
    client.read(Image.new("RGB", (64, 64), "white"))  # start the worker (model load) outside the timings
    grouping = dsg.load_grouping_model()
    for k, (iid, path, q) in enumerate(images):
        img = Image.open(path).convert("RGB")
        a = time.perf_counter()
        lines = client.read(img)
        b = time.perf_counter()
        texts = dsg.number_texts(lines)
        ink = binarise(img)
        parts, _ = dsg.group_parts(texts, ink, img.size, model=grouping)
        c = time.perf_counter()
        A, H = det.detect(img)
        d = time.perf_counter()
        free = {j: p["label_box"] for j, p in enumerate(parts) if p["shape"] is None}
        pics = picture_regions(ink, free, [x["box"] for x in texts], erase=arrows_mod.arrow_pixels(A, H, img.size),
                               shapes=[p["shape"] for p in parts if p["shape"] is not None])
        nodes = [Node(id=f"n{j + 1}", label=p["label"], bbox=p["shape"] or pics.get(j) or p["label_box"], label_bbox=p["label_box"])
                 for j, p in enumerate(parts)]
        e = time.perf_counter()
        edges = [Edge(source=s, target=tt) for s, tt in arrows_mod.link_arrows(A, H, nodes, img.size)]
        g = DiagramGraph(nodes=nodes, edges=edges)
        f = time.perf_counter()
        structured_answer(q, g, None, parser=None)
        h = time.perf_counter()
        for key, v in (("ocr", b - a), ("grouping", c - b), ("arrow_detector", d - c), ("regions", e - d),
                       ("linking", f - e), ("graph_query", h - f), ("total", h - a)):
            t[key].append(v)
        if (k + 1) % 10 == 0:
            print(f"  [{k + 1}/{len(images)}]", flush=True)
    client.close()
    try:
        import psutil
        ram = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except ImportError:
        ram = None
    return {"machine": {"platform": platform.platform(), "processor": platform.processor(), "cpus": os.cpu_count(),
                        "ram_gb": ram, "torch_device": "cpu"},
            "n_images": len(images), "detector_load_s": round(load_detector, 2),
            "stages": {k: summary(v) for k, v in t.items()}}


def t4_stages() -> dict:
    C = {}
    for line in CACHE.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        C[r["key"]] = r
    pick = lambda prefix, f: [f(r) for k, r in C.items() if k.startswith(prefix + "|") and f(r) is not None]  # noqa: E731
    return {
        "source": "final AI2D test grounding run on a Colab T4 (100 diagrams, 127 questions), Qwen2.5-VL-3B fp16",
        "stages": {
            "scene_graph_final (v2d: OCR + grouping + detector + Qwen grounding)": summary(pick("dsg_v2d", lambda r: r.get("latency_s"))),
            "scene_graph_phase2 (v2: Qwen lists the arrows)": summary(pick("dsg_v2", lambda r: r.get("latency_s"))),
            "explanation (walk-through with part references)": summary(pick("ours_v2d_x3", lambda r: r.get("total_s"))),
            "question_parse_by_qwen (only when the keyword rules do not parse)": summary(
                pick("Q_v2d", lambda r: r.get("parse_latency_s"))),
            "image_only_answer (E2, also the routed fallback)": summary(pick("E2", lambda r: r.get("latency_s"))),
            "b2_explain_and_box (baseline)": summary(pick("b2", lambda r: r.get("latency_s"))),
        },
    }


def main() -> int:
    out = {"title": "E-G: latency per stage", "t4": t4_stages()}
    print(json.dumps(out["t4"], indent=1))
    out["cpu"] = cpu_stages()
    print(json.dumps(out["cpu"], indent=1))
    (ROOT / "results" / "latency.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
