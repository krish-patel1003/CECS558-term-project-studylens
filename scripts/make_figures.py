"""Draw the architecture figures.

architecture.png: Phase 2 pipeline (kept for the Phase 2 report).
architecture_p3.png: Phase 3 system (scene graph stages, arrow linking, routed answer, quiz).
scaling.png: deployment and scaling architecture with the measured numbers (results/latency.json, load_test.json).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"
AI, DET, UI, DATA = "#d9ead3", "#dbe7fb", "#fff2cc", "#eeeeee"


def box(ax, x, y, w, h, text, color, bold=False, fs=8.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec="#333", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")


def arrow(ax, p, q, text=None, dashed=False, off=0.1):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.1, color="#333",
                                 linestyle="--" if dashed else "-"))
    if text:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + off, text, ha="center", va="bottom", fontsize=6.8, color="#444")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 6.1))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 7.25)
    ax.axis("off")
    # step 1: intake + extraction (shared by E3; the graph is shown and editable in the UI)
    box(ax, 0.1, 6.0, 1.9, 1.15, "Browser UI\n1 upload + extract\n2 question\n3 live pipelines", UI, True, 7.4)
    box(ax, 2.4, 6.0, 1.9, 1.15, "Image intake\nany format, EXIF,\nin memory only", DET, fs=7.4)
    box(ax, 4.7, 6.0, 2.5, 1.15, "Qwen2.5-VL-3B + LoRA (AI)\nimage → entities, boxes,\narrows (step 1)", AI, True, 7.4)
    box(ax, 7.6, 6.0, 2.2, 1.15, "DiagramGraph\nparsed, validated,\nuser-correctable", DET, fs=7.4)
    arrow(ax, (2.0, 6.57), (2.4, 6.57))
    arrow(ax, (4.3, 6.57), (4.7, 6.57))
    arrow(ax, (7.2, 6.57), (7.6, 6.57))
    # E3 lane: main path on top, fallback below
    ax.text(0.1, 4.8, "E3  graph-grounded\n(proposed)", fontsize=7.6, weight="bold", va="center")
    box(ax, 1.9, 4.85, 2.2, 0.85, "Question → query\nrules, else Qwen as\nparser only (AI)", AI, fs=7.0)
    box(ax, 4.5, 4.85, 1.9, 0.85, "NetworkX query\n(no AI) → answer\n+ supporting arrows", DET, True, 7.0)
    box(ax, 6.8, 4.85, 2.0, 0.85, "Qwen explains\nfrom cited arrows\n(AI, no new facts)", AI, fs=7.0)
    box(ax, 6.8, 3.8, 2.6, 0.8, "Fallback (AI): Qwen + graph,\nmust cite arrow ids →\ncitation verifier (no AI)", AI, fs=6.8)
    box(ax, 11.3, 3.8, 1.6, 1.9, "Answer +\nevidence\nor abstain", UI, True, 7.2)
    arrow(ax, (4.1, 5.27), (4.5, 5.27))
    arrow(ax, (6.4, 5.27), (6.8, 5.27))
    arrow(ax, (8.8, 5.27), (11.3, 5.27), "answered from the graph")
    arrow(ax, (5.45, 4.85), (6.8, 4.2), dashed=True)
    ax.text(5.2, 4.25, "query cannot\napply", fontsize=6.4, color="#444", ha="center", va="center")
    arrow(ax, (9.4, 4.2), (11.3, 4.2))
    arrow(ax, (8.0, 6.0), (3.0, 5.7), "graph", dashed=True, off=0.02)
    # E2 lane
    ax.text(0.1, 3.25, "E2  image → VLM\n(main baseline)", fontsize=7.6, weight="bold", va="center")
    box(ax, 1.9, 2.85, 4.5, 0.8, "Qwen2.5-VL-3B base (AI): image + question → answer", AI, fs=7.0)
    box(ax, 11.3, 2.85, 1.6, 0.8, "Answer\n(no evidence)", UI, fs=7.0)
    arrow(ax, (6.4, 3.25), (11.3, 3.25))
    # E1 lane
    ax.text(0.1, 2.05, "E1  OCR text only\n(baseline)", fontsize=7.6, weight="bold", va="center")
    box(ax, 1.9, 1.65, 2.2, 0.8, "PaddleOCR (AI)\ntext + positions", AI, fs=7.0)
    box(ax, 4.5, 1.65, 3.0, 0.8, "Qwen base, text only (AI)\nOCR lines + question → answer", AI, fs=7.0)
    box(ax, 11.3, 1.65, 1.6, 0.8, "Answer\n(no evidence)", UI, fs=7.0)
    arrow(ax, (4.1, 2.05), (4.5, 2.05))
    arrow(ax, (7.5, 2.05), (11.3, 2.05))
    # offline
    ax.plot([0.1, 12.9], [1.4, 1.4], color="#999", lw=0.8, ls=":")
    ax.text(0.12, 1.25, "offline", fontsize=7, color="#666", style="italic")
    box(ax, 0.1, 0.05, 2.6, 1.0, "AI2D (4,903 real diagrams)\nannotations → gold graphs\n+ human questions", DATA, fs=7.0)
    box(ax, 3.0, 0.05, 2.5, 1.0, "LoRA fine-tuning of\nextraction (train split)", AI, fs=7.0)
    box(ax, 5.8, 0.05, 3.6, 1.0, "Evaluation: AI2D test split + 304-question\nsynthetic pilot; E1 / E2 / E3 (zs, ft, gold);\nextraction F1, bootstrap CIs, McNemar", DATA, fs=6.8)
    box(ax, 9.7, 0.05, 3.2, 1.0, "results/*.json → Evaluation tab\n(AI2D: ids + metrics only)", UI, fs=7.0)
    arrow(ax, (2.7, 0.55), (3.0, 0.55))
    arrow(ax, (5.5, 0.55), (5.8, 0.55))
    arrow(ax, (9.4, 0.55), (9.7, 0.55))
    for i, (c, t) in enumerate([(AI, "learned model"), (DET, "deterministic code"), (UI, "front end / output"), (DATA, "data / evaluation")]):
        x = 10.1 + (i % 2) * 1.45
        y = 6.9 - (i // 2) * 0.35
        ax.add_patch(FancyBboxPatch((x, y), 0.18, 0.18, boxstyle="square,pad=0", fc=c, ec="#333", lw=0.6))
        ax.text(x + 0.25, y + 0.09, t, fontsize=6.4, va="center")
    fig.tight_layout(pad=0.1)
    fig.savefig(OUT / "architecture.png", dpi=200)
    print("wrote", OUT / "architecture.png")


def phase3():
    fig, ax = plt.subplots(figsize=(12, 6.6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.7)
    ax.axis("off")
    # row 1: intake
    box(ax, 0.1, 6.45, 1.8, 1.05, "Browser UI\nupload, review,\nask, quiz", UI, True, 7.4)
    box(ax, 2.2, 6.45, 1.8, 1.05, "Image intake\nany format,\nin memory only", DET, fs=7.2)
    arrow(ax, (1.9, 6.97), (2.2, 6.97))
    # scene graph block
    ax.add_patch(FancyBboxPatch((4.3, 3.95), 9.55, 3.6, boxstyle="round,pad=0.02,rounding_size=0.1", fc="none", ec="#888", lw=1, ls="--"))
    ax.text(4.45, 7.35, "Diagram Scene Graph (studylens/dsg.py): T4 median 20 s per new diagram", fontsize=7.6, weight="bold", color="#444")
    arrow(ax, (4.0, 6.97), (4.5, 6.6))
    # parts lane
    ax.text(4.45, 6.75, "parts", fontsize=7, style="italic", color="#555")
    box(ax, 4.5, 5.95, 1.9, 0.75, "PaddleOCR (AI)\ntext + exact boxes", AI, fs=6.9)
    box(ax, 6.7, 5.95, 2.0, 0.75, "Learned grouping (AI)\nlines → part labels", AI, fs=6.9)
    box(ax, 9.0, 5.95, 2.2, 0.75, "Regions (no AI)\nenclosing shape,\npicture next to label", DET, fs=6.6)
    box(ax, 11.5, 5.95, 2.2, 0.75, "Qwen grounding (AI)\nonly parts outside\nshapes / pictures", AI, fs=6.6)
    arrow(ax, (6.4, 6.32), (6.7, 6.32)); arrow(ax, (8.7, 6.32), (9.0, 6.32)); arrow(ax, (11.2, 6.32), (11.5, 6.32))
    # arrows lane
    ax.text(4.45, 5.55, "arrows", fontsize=7, style="italic", color="#555")
    arrow(ax, (4.0, 6.7), (4.5, 5.05))
    box(ax, 4.5, 4.7, 2.6, 0.75, "Arrow detector (AI)\nMask R-CNN v3: arrow\n+ arrowhead masks", AI, True, 6.6)
    box(ax, 7.4, 4.7, 3.0, 0.75, "Linker v2 (no AI): tail and head\nends → nearest part regions;\ndirection from the arrowhead", DET, fs=6.4)
    box(ax, 10.7, 4.7, 3.0, 0.75, "DiagramGraph\nparts + directed arrows,\neditable by the student", DET, True, 6.8)
    arrow(ax, (7.1, 5.07), (7.4, 5.07)); arrow(ax, (10.4, 5.07), (10.7, 5.07))
    arrow(ax, (10.1, 5.95), (8.9, 5.45), dashed=True)
    arrow(ax, (12.6, 5.95), (12.2, 5.45))
    ax.text(13.75, 4.2, "Without the detector weights,\nQwen lists the arrows by name (Phase 2 path).", fontsize=6.4, color="#555", style="italic", ha="right", va="center")
    # question lane
    ax.text(0.1, 3.35, "Ask", fontsize=8, weight="bold")
    box(ax, 0.1, 2.35, 2.3, 0.85, "Question\n→ keyword rules\n(else Qwen parser)", AI, fs=6.8)
    box(ax, 2.75, 2.35, 2.3, 0.85, "NetworkX query (no AI)\nanswer + the arrows\nthat prove it", DET, True, 6.6)
    box(ax, 5.4, 2.35, 2.5, 0.85, "Qwen explains from the\ncited arrows; references\nlinked to parts (no AI)", AI, fs=6.6)
    box(ax, 11.3, 2.35, 2.55, 0.85, "Answer + clickable\nevidence (spotlight,\nanimated flow)", UI, True, 6.8)
    arrow(ax, (2.4, 2.77), (2.75, 2.77)); arrow(ax, (5.05, 2.77), (5.4, 2.77)); arrow(ax, (7.9, 2.77), (11.3, 2.77), "answered from the graph")
    box(ax, 5.4, 1.35, 3.6, 0.75, "Not parsed / not answerable: Qwen answers\nfrom the image, labelled \"no graph evidence\"", AI, fs=6.5)
    arrow(ax, (3.9, 2.35), (5.4, 1.72), dashed=True)
    arrow(ax, (9.0, 1.72), (11.3, 2.5))
    arrow(ax, (10.9, 4.7), (1.25, 3.2), dashed=True)
    ax.text(6.0, 3.62, "graph (after the student's corrections)", fontsize=6.6, color="#444", rotation=8.8, ha="center")
    # quiz lane
    ax.text(0.1, 0.95, "Quiz", fontsize=8, weight="bold")
    box(ax, 0.1, 0.1, 3.6, 0.7, "Quiz generator (no AI): templates + near\ndistractors from the graph (studylens/quiz.py)", DET, fs=6.5)
    box(ax, 4.0, 0.1, 3.3, 0.7, "Every key re-verified with\ngraph_qa.execute; bad items dropped", DET, fs=6.5)
    box(ax, 11.3, 0.1, 2.55, 0.7, "Question → answer →\nproving arrows animated", UI, fs=6.6)
    arrow(ax, (3.7, 0.45), (4.0, 0.45)); arrow(ax, (7.3, 0.45), (11.3, 0.45))
    for i, (c, t) in enumerate([(AI, "learned model"), (DET, "deterministic code"), (UI, "front end / output")]):
        ax.add_patch(FancyBboxPatch((9.6 + i * 1.45, 0.95), 0.16, 0.16, boxstyle="square,pad=0", fc=c, ec="#333", lw=0.6))
        ax.text(9.82 + i * 1.45, 1.03, t, fontsize=6.3, va="center")
    fig.tight_layout(pad=0.1)
    fig.savefig(OUT / "architecture_p3.png", dpi=200)
    print("wrote", OUT / "architecture_p3.png")


def scaling():
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    box(ax, 0.1, 2.0, 1.9, 1.4, "Students'\nbrowsers\n(graph + image\nkept client-side)", UI, True, 7.0)
    box(ax, 2.4, 2.0, 1.6, 1.4, "Load\nbalancer", DET, fs=7.4)
    box(ax, 4.4, 2.9, 3.6, 1.9, "CPU tier: stateless FastAPI pods\n(scale out horizontally)\nintake, OCR, arrow detector,\nNetworkX queries, quiz\nmeasured: ~200 req/s per process,\n0 errors to 128 users; query 1 ms", DET, fs=6.6)
    box(ax, 4.4, 0.4, 3.6, 1.9, "GPU job queue (FIFO)\nonly model calls wait here:\nQwen grounding, explanations,\nimage-only answers", DET, fs=6.8)
    box(ax, 8.6, 0.4, 2.6, 1.9, "T4 workers (Qwen2.5-VL)\nscene graph 20 s, explanation\n19 s (measured medians)\n~100 peak-hour students\nper GPU at p95 < 80 s", AI, True, 6.5)
    box(ax, 11.5, 0.4, 1.4, 1.9, "add GPUs\nlinearly:\n4 GPUs ≈\n400 students", UI, fs=6.8)
    box(ax, 8.6, 3.2, 4.3, 1.6, "No database of uploads: images are processed\nin memory and dropped. Cost: $1.63 per paying\nstudent-month (3B), 59% margin at $4;\nexplanations are 84% of GPU time", DATA, fs=6.6)
    arrow(ax, (2.0, 2.7), (2.4, 2.7)); arrow(ax, (4.0, 3.0), (4.4, 3.6)); arrow(ax, (6.2, 2.9), (6.2, 2.3))
    arrow(ax, (8.0, 1.35), (8.6, 1.35)); arrow(ax, (11.2, 1.35), (11.5, 1.35))
    ax.text(6.35, 2.55, "model calls", fontsize=6.4, color="#444")
    ax.text(0.1, 5.1, "Scaling architecture. CPU numbers are measured (scripts/load_test.py); the GPU tier is simulated from measured T4 latencies.", fontsize=7.2, color="#444")
    fig.tight_layout(pad=0.1)
    fig.savefig(OUT / "scaling.png", dpi=200)
    print("wrote", OUT / "scaling.png")


if __name__ == "__main__":
    import sys
    if "--phase2" in sys.argv:
        main()  # architecture.png (Phase 2 report)
    phase3()
    scaling()
