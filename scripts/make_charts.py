"""Charts for the slides and the final report, read from results/*.json (no numbers typed in by hand).

    python scripts/make_charts.py      # writes docs/figures/chart_{headline,counterfactual,arrows,failures}.png

Palette: the dataviz reference categorical slots 1-3 (blue, orange, aqua) for series and a neutral grey
for references; light surface; values are direct-labelled so identity is never colour alone.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures"
R = lambda f: json.loads((ROOT / "results" / f).read_text(encoding="utf-8"))  # noqa: E731

S1, S2, S3, GREY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})


def frame(ax, ylab=None):
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    if ylab:
        ax.set_ylabel(ylab)


def bars(ax, xs, vals, cis, color, width, labels=True, fmt="{:.1f}%"):
    lo = [v - c[0] for v, c in zip(vals, cis)]
    hi = [c[1] - v for v, c in zip(vals, cis)]
    ax.bar(xs, vals, width=width, color=color, edgecolor="white", linewidth=1.5)
    ax.errorbar(xs, vals, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    if labels:
        for x, v, c in zip(xs, vals, cis):
            ax.text(x, c[1] + 1.5, fmt.format(v), ha="center", va="bottom", fontsize=8.5, color=INK)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def headline():
    acc = R("pilot_eval.json")["summary"]["accuracy"]
    abl = R("ablations.json")["sets"]["pilot"]["rows"]
    rows = [("E1\nOCR text\n→ VLM", acc["E1"], GREY), ("E2\nimage → VLM\n(plain AI)", acc["E2"], GREY),
            ("E3, Phase 2\nVLM-read\ngraph", acc["E3-zs"], S2), ("E3, Phase 3\ndetected\ngraph", abl["full"]["routed"], S1),
            ("E3*\ntrue graph\n(upper bound)", acc["E3*"], "#bcd6f5")]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = range(len(rows))
    for x, (_, r, c) in zip(xs, rows):
        bars(ax, [x], [100 * r["accuracy"]], [[100 * r["ci95"][0], 100 * r["ci95"][1]]], c, 0.62)
    ax.set_xticks(list(xs), [r[0] for r in rows], fontsize=8.8)
    ax.set_ylim(0, 105)
    frame(ax, "accuracy, 304 questions (%)")
    ax.set_title("Synthetic pilot: accuracy by condition (95% bootstrap CI over diagrams)", loc="left", fontsize=11, color=INK)
    fig.text(0.01, 0.01, "27 diagrams incl. knowledge-free and counterfactual ones; Qwen2.5-VL-3B; E3* was run with the Phase 2 query. "
             "Sources: results/pilot_eval.json, results/ablations.json", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "chart_headline.png")


def counterfactual():
    s = R("counterfactual_eval.json")["summary"]
    acc = s["accuracy"]
    series = [("E2: plain VLM (image only)", "E2", GREY), ("E3: StudyLens, routed (app default)", "E3", S2),
              ("E3-abs: StudyLens, graph abstentions kept", "E3-abs", S1)]
    groups = [("original", "as taught"), ("one_reversed", "one arrow reversed"), ("all_reversed", "all arrows reversed")]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    w = 0.26
    for i, (lab, k, c) in enumerate(series):
        xs = [g + (i - 1) * w for g in range(len(groups))]
        vals = [100 * acc[k][g]["accuracy"] for g, _ in groups]
        cis = [[100 * acc[k][g]["ci95"][0], 100 * acc[k][g]["ci95"][1]] for g, _ in groups]
        bars(ax, xs, vals, cis, c, w * 0.92, fmt="{:.0f}%")
    ax.set_xticks(range(len(groups)), [g[1] for g in groups])
    ax.set_ylim(0, 112)
    frame(ax, "accuracy, 91 questions per version (%)")
    ax.legend(handles=[Patch(color=c, label=lab) for lab, _, c in series], loc="upper center", bbox_to_anchor=(0.5, -0.1),
              ncol=3, frameon=False, fontsize=8.3)
    ax.set_title("Counterfactual diagrams: accuracy when the drawn arrows contradict the textbook", loc="left", fontsize=11, color=INK)
    mr = s["memory_rate"]["E2"]["rate_textbook"]
    fig.text(0.01, 0.01, f"16 processes × 3 versions, 273 questions; 95% CI. On changed questions the plain VLM gives the textbook answer "
             f"{100 * mr:.0f}% of the time.\nSource: results/counterfactual_eval.json", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "chart_counterfactual.png")


def arrows():
    sysd = R("graph_eval_heldout_det_ocrparts_v3.json")["systems"]["exact"]
    gold = R("graph_eval_heldout_det_v3.json")["linkers"]["v2"]
    split = R("extraction_split_pilot.json")
    steps = [("Phase 2 parts\n+ linker v1", sysd["p2: shapes + v1"]), ("+ picture\nregions", sysd["pictures + v1"]),
             ("+ linker v2\n(Phase 3)", sysd["p3: pictures + v2"])]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 5), gridspec_kw={"width_ratios": [1.25, 1]})
    xs = list(range(len(steps)))
    bars(a1, xs, [s["f1"] for _, s in steps], [s["f1_ci95"] for _, s in steps], S1, 0.6, fmt="{:.3f}")
    for y, lab in ((0.55, "target 0.55"), (gold["f1"], f"true parts + detector {gold['f1']:.3f}")):
        a1.axhline(y, color=GREY, lw=1, ls="--")
        a1.text(len(steps) - 0.55, y + 0.012, lab, ha="right", fontsize=8, color=INK2)
    a1.set_xticks(xs, [s[0] for s in steps], fontsize=8.8)
    a1.set_ylim(0, 0.85)
    frame(a1, "end-to-end arrow F1")
    a1.set_title(f"AI2D held-out (150 diagrams): only {100 * sysd['gold_edges_with_both_labels_found']:.0f}%\nof true arrows have both parts found",
                 loc="left", fontsize=9.5, color=INK)
    # Phase 2 -> Phase 3 on the two measures we have for both
    p2f1 = R("pilot_eval.json")["summary"]["extraction"]["zs"]["edges"]["f1"]  # zero-shot VLM arrow list
    p3f1 = split["summary"]["extraction"]["arrows"]["f1"]
    t2, t3 = R("grounding_eval_v2_x3_test.json"), R("grounding_eval_v2d_x3_test.json")
    cite = lambda d: d["summary"]["flow_reference_precision"]["precision"]  # noqa: E731
    meas = [("Synthetic pilot\narrow F1", p2f1, p3f1), ("AI2D test: share of\ncited arrows that are real", cite(t2), cite(t3))]
    w = 0.36
    for i, (lab, c) in enumerate((("Phase 2: VLM lists the arrows", S2), ("Phase 3: detector + linker", S1))):
        xx = [j + (i - 0.5) * w for j in range(len(meas))]
        vv = [m[1 + i] for m in meas]
        a2.bar(xx, vv, width=w * 0.92, color=c, edgecolor="white", linewidth=1.5, label=lab)
        for x, v in zip(xx, vv):
            a2.text(x, v + 0.015, f"{v:.2f}", ha="center", fontsize=8.5, color=INK)
    a2.set_xticks(range(len(meas)), [m[0] for m in meas], fontsize=8.8)
    a2.set_ylim(0, 1.3)
    frame(a2)
    a2.legend(loc="upper left", ncol=1, frameon=False, fontsize=8.3)
    a2.set_title("Arrow quality, Phase 2 → Phase 3", loc="left", fontsize=9.5, color=INK)
    fig.text(0.01, 0.01, "Left: 95% bootstrap CI; Phase 3 − Phase 2 difference CI [−0.017, +0.058] (not significant).\nSources: results/graph_eval_heldout_*.json, "
             "pilot_eval.json, extraction_split_pilot.json, grounding_eval_v2*_x3_test.json", fontsize=6.6, color=INK2)
    a2.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.2, wspace=0.22)
    save(fig, "chart_arrows.png")


def failures():
    f = R("failure_analysis.json")
    causes = sorted(f["causes"].items(), key=lambda kv: kv[1]["n"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ys = range(len(causes))
    g = [c["answered_by_graph"] for _, c in causes]
    m = [c["n"] - c["answered_by_graph"] for _, c in causes]
    ax.barh(ys, g, color=S1, edgecolor="white", linewidth=1.5, label="answered from the graph")
    ax.barh(ys, m, left=g, color=GREY, edgecolor="white", linewidth=1.5, label="passed to the image-only model")
    for y, (_, c) in zip(ys, causes):
        ax.text(c["n"] + 0.6, y, str(c["n"]), va="center", fontsize=9, color=INK)
    ax.set_yticks(list(ys), [k for k, _ in causes])
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("failures")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax.set_title(f"All {f['n_failures']} routed failures by cause (synthetic pilot + counterfactual set)", loc="left", fontsize=11, color=INK)
    tc = f["true_arrows_by_crossing"]
    fig.text(0.01, 0.01, f"{f['n_questions']['pilot'] + f['n_questions']['counterfactual']} questions. Missed arrows cross another arrow in "
             f"{tc['missed']['crossing']} of {tc['missed']['n']} cases (found arrows: {tc['found']['crossing']} of {tc['found']['n']}). "
             "Source: results/failure_analysis.json", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "chart_failures.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    headline()
    counterfactual()
    arrows()
    failures()
