"""Unit economics and capacity of StudyLens, from MEASURED latencies (docs/business.md).

Every input is tagged with where it comes from:
  measured   read from a results file in this repository (the file is named)
  derived    computed from measured values (the rule is stated)
  assumption a planning assumption: change it on the command line, check prices before quoting them

    python scripts/cost_model.py                         # default scenario
    python scripts/cost_model.py --gpu-price 0.60 --diagrams 40 --questions 6
    python scripts/cost_model.py --model 7b              # commercially licensable 7B model (assumed 2x slower)

Writes results/cost_model.json and prints a markdown summary (pasted into docs/business.md).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def measured_latencies() -> dict:
    """Latencies from the result files. T4 = Colab T4, Qwen2.5-VL-3B fp16 (fresh AI2D test diagrams);
    M4 = Apple M4 16 GB, bf16 (AI2D dev diagrams)."""
    t4 = json.loads((ROOT / "results" / "grounding_eval_v2_x3_test.json").read_text())
    dsg_t4 = [d["dsg_s"] for d in t4["per_diagram"] if isinstance(d.get("dsg_s"), (int, float))]
    m4 = json.loads((ROOT / "results" / "grounding_eval_v2_x3.json").read_text())
    dsg_m4 = [d["dsg_s"] for d in m4["per_diagram"] if isinstance(d.get("dsg_s"), (int, float))]
    pilot = json.loads((ROOT / "results" / "pilot_eval.json").read_text())
    e2 = [r["E2"]["latency_s"] for r in pilot["records"] if isinstance(r.get("E2"), dict) and "latency_s" in r["E2"]]
    out = {
        "scene_graph_t4_mean_s": round(statistics.mean(dsg_t4), 1),
        "scene_graph_t4_median_s": round(statistics.median(dsg_t4), 1),
        "scene_graph_t4_p90_s": round(sorted(dsg_t4)[int(0.9 * len(dsg_t4)) - 1], 1),
        "scene_graph_m4_median_s": round(statistics.median(dsg_m4), 1),
        "n_t4": len(dsg_t4), "n_m4": len(dsg_m4),
        "explanation_m4_median_s": 62.0,  # docs/evaluation.md section 3 (two-call explanation, M4)
        "plain_answer_e2_m4_median_s": round(statistics.median(e2), 1) if e2 else None,
        "source": "Phase 2 files (scene graph v2; explanation derived from the M4)",
    }
    out["m4_to_t4_speedup_same_pipeline"] = round(statistics.median(dsg_m4) / statistics.median(dsg_t4), 2)  # v2 on both
    # Phase 3: per-stage T4 timings of the FINAL system (scripts/latency_profile.py), when available
    lp = ROOT / "results" / "latency.json"
    if lp.exists():
        t4s = json.loads(lp.read_text())["t4"]["stages"]
        sg = t4s["scene_graph_final (v2d: OCR + grouping + detector + Qwen grounding)"]
        ex = t4s["explanation (walk-through with part references)"]
        out.update({"scene_graph_t4_mean_s": round(sg["mean_s"], 1), "scene_graph_t4_median_s": round(sg["median_s"], 1),
                    "scene_graph_t4_p90_s": round(sg["p90_s"], 1), "n_t4": sg["n"],
                    "explanation_t4_mean_s": round(ex["mean_s"], 1),
                    "source": "results/latency.json: final system (v2d, arrow detector) and explanation, both measured on a T4"})
    return out


def model(args) -> dict:
    lat = measured_latencies()
    speedup = lat["m4_to_t4_speedup_same_pipeline"]  # Phase 2 pipeline (v2) on both machines
    slow = 2.0 if args.model == "7b" else 1.0  # assumption: the 7B model is about 2x slower per call
    extract_s = lat["scene_graph_t4_mean_s"] * slow
    explain_s = (lat.get("explanation_t4_mean_s") or lat["explanation_m4_median_s"] / speedup) * slow
    gpu_s_per_student = (args.diagrams * (1 - args.cache_hit) * extract_s + args.diagrams * args.questions * explain_s)
    gpu_h = gpu_s_per_student / 3600 / args.utilisation
    gpu_cost = gpu_h * args.gpu_price
    infra = gpu_cost + args.other_cost
    free_gpu_h = (args.free_diagrams * extract_s + args.free_diagrams * args.questions * explain_s) / 3600 / args.utilisation
    free_cost = free_gpu_h * args.gpu_price + args.other_cost / 4
    blended_cost = infra + free_cost * args.free_per_paid
    margin = (args.price - blended_cost) / args.price
    per_gpu_h_extractions = 3600 / extract_s * args.utilisation
    students_per_gpu = (30 * 24 * 3600 * args.utilisation) / gpu_s_per_student  # one GPU running all month
    peak = args.peak_share  # share of a day's work that falls in the busiest hour
    return {
        "inputs": {
            "measured": lat,
            "derived": {
                "m4_to_t4_speedup": round(speedup, 2),
                "explanation_t4_s": round(explain_s / slow, 1),
                "explanation_t4_basis": "measured" if lat.get("explanation_t4_mean_s") else "M4 time / speed-up",
                "extraction_s_used (T4 mean x model factor)": round(extract_s, 1),
                "explanation_s_used": round(explain_s, 1),
            },
            "assumptions": {
                "model": args.model, "model_slowdown": slow,
                "gpu": "T4-class (16 GB)" if args.model == "3b" else "L4/A10-class (24 GB) for 7B",
                "gpu_price_per_hour_usd": args.gpu_price,
                "gpu_utilisation": args.utilisation,
                "diagrams_per_active_student_month": args.diagrams,
                "explained_questions_per_diagram": args.questions,
                "cache_hit_rate (same figure uploaded by classmates)": args.cache_hit,
                "other_cost_per_student_month_usd (hosting, storage-free, bandwidth, support)": args.other_cost,
                "price_per_month_usd": args.price,
                "free_tier_diagrams_per_month": args.free_diagrams,
                "free_users_per_paying_user": args.free_per_paid,
                "peak_hour_share_of_daily_load": peak,
            },
        },
        "per_paying_student_month": {
            "gpu_seconds": round(gpu_s_per_student),
            "gpu_hours_at_utilisation": round(gpu_h, 3),
            "gpu_cost_usd": round(gpu_cost, 3),
            "infra_cost_usd": round(infra, 3),
            "free_user_cost_usd": round(free_cost, 3),
            "blended_cost_incl_free_users_usd": round(blended_cost, 3),
            "gross_margin": round(margin, 3),
        },
        "capacity_per_gpu": {
            "extractions_per_gpu_hour": round(per_gpu_h_extractions, 1),
            "paying_students_per_gpu_month (average load)": round(students_per_gpu),
            "paying_students_per_gpu (sized for the peak hour)": round(students_per_gpu / (24 * peak)),
        },
        "unit_costs_usd": {
            "per_diagram_extraction": round(extract_s / 3600 / args.utilisation * args.gpu_price, 4),
            "per_explained_question": round(explain_s / 3600 / args.utilisation * args.gpu_price, 4),
            "per_1000_diagrams_with_questions": round(1000 * (extract_s + args.questions * explain_s) / 3600 / args.utilisation * args.gpu_price, 2),
        },
    }


def markdown(r: dict) -> str:
    a, p, c, u = r["inputs"]["assumptions"], r["per_paying_student_month"], r["capacity_per_gpu"], r["unit_costs_usd"]
    m, d = r["inputs"]["measured"], r["inputs"]["derived"]
    return "\n".join([
        f"Model {a['model']}, {a['gpu']} at ${a['gpu_price_per_hour_usd']}/h, utilisation {a['gpu_utilisation']:.0%}; "
        f"{a['diagrams_per_active_student_month']} diagrams x {a['explained_questions_per_diagram']} explained questions per student-month.",
        "",
        "| Quantity | Value | Source |",
        "|---|---|---|",
        f"| Scene graph per diagram (T4, mean / median / p90) | {m['scene_graph_t4_mean_s']} / {m['scene_graph_t4_median_s']} / {m['scene_graph_t4_p90_s']} s | measured, {m['n_t4']} AI2D test diagrams; {m['source']} |",
        f"| Explanation per question (T4) | {d['explanation_t4_s']} s | "
        + ("measured on a T4 (results/latency.json) |" if d["explanation_t4_basis"] == "measured"
           else f"derived: M4 62 s / {d['m4_to_t4_speedup']}x M4-to-T4 speed-up |"),
        f"| Cost per diagram extraction | ${u['per_diagram_extraction']} | derived |",
        f"| Cost per explained question | ${u['per_explained_question']} | derived |",
        f"| Cost per 1,000 diagrams (with questions) | ${u['per_1000_diagrams_with_questions']} | derived |",
        f"| GPU cost per paying student-month | ${p['gpu_cost_usd']} | derived |",
        f"| Total cost per paying student-month, incl. free users | ${p['blended_cost_incl_free_users_usd']} | derived |",
        f"| Price | ${a['price_per_month_usd']} | assumption (Phase 1: near Khanmigo's $4) |",
        f"| **Gross margin** | **{p['gross_margin']:.0%}** | derived |",
        f"| Paying students one GPU serves (sized for the peak hour) | {c['paying_students_per_gpu (sized for the peak hour)']} | derived |",
    ])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["3b", "7b"], default="3b")
    ap.add_argument("--gpu-price", type=float, default=0.35, help="USD per GPU-hour (assumption: check current cloud prices)")
    ap.add_argument("--utilisation", type=float, default=0.5, help="share of paid GPU time doing useful work")
    ap.add_argument("--diagrams", type=float, default=30, help="diagrams per active student per month")
    ap.add_argument("--questions", type=float, default=5, help="explained questions per diagram")
    ap.add_argument("--cache-hit", type=float, default=0.2, help="share of uploads already extracted (same figure)")
    ap.add_argument("--other-cost", type=float, default=0.25, help="USD per student-month besides GPU")
    ap.add_argument("--price", type=float, default=4.0)
    ap.add_argument("--free-diagrams", type=float, default=5, help="free-tier monthly diagram cap")
    ap.add_argument("--free-per-paid", type=float, default=4, help="free users per paying user")
    ap.add_argument("--peak-share", type=float, default=0.15, help="share of a day's load in the busiest hour")
    ap.add_argument("--out", default="results/cost_model.json")
    args = ap.parse_args(argv)
    r = model(args)
    if args.out:
        (ROOT / args.out).write_text(json.dumps(r, indent=1))
    print(markdown(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
