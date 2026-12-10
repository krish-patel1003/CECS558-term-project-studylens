# Spec: Phase 3 — Evaluation & Pitch

Status: **draft** · Due: **Dec 11, 2026** · Owner: Krish Patel

## 0. Grading rubric (30 points) and how this spec maps to it

| Rubric item | Points | Spec sections |
|---|---|---|
| Performance evaluation and analysis | **12** | §2 Graph detection improvement, §3 Evaluation |
| Business impact and scalability | **8** | §4 |
| Prototype demo and technical communication | **6** | §5 (demo, quiz/walkthrough features, docs) |
| Presentation organization and professionalism | **4** | §6 |

**Deliverables:**
1. **Pitch presentation video:** at most 10 minutes, recorded, made of slides plus a live prototype demo.
   It goes on YouTube or a similar platform, never on Canvas. Check that the link opens in an
   incognito/private window before submitting.
2. **Combined final report:** at most 8 pages, and it must include the video URL. It is the Phase 1
   and Phase 2 reports **merged**, with one cover and no duplicated material. It is *not* a new report
   (§6.2).

**Where Phase 3 is graded:** performance evaluation and business-impact evidence are assessed mainly
through the **video, the demo and the GitHub repository**, not the report. The new Phase 3 evidence
(§2–§4) must therefore appear in the video and be easy to find in the repo (§5, "Grader checklist").
The video must cover: problem, target users, solution, AI technology, working prototype demo, evidence
of results, business applicability, limitations and roadmap. The demo must show a real input-to-output
workflow; screenshots alone do not count.

**Phase 3 checklist:** a grader must be able to verify:
- what was built;
- how well it works;
- what evidence supports the claims;
- what business value it creates;
- what each team member contributed (sole member: state it in the video, README and report).

Compute: Colab is available for retraining and the test runs.

**Peer evaluation is out of scope.** The project has one team member, so it gets full credit and needs
no work.

Priorities follow the points:
- Evaluation, including the graph detection work, comes first.
- Business and scalability get real measurements, not only prose.
- New features are built only as far as they make the demo stronger.

Sources: the Phase 1 proposal (milestones 4–5, §7 business, §8 metrics), the Phase 2 report's next steps
and the open limitations in `docs/`.

## 1. Where we stand (the baseline to beat)

| Measure | Value | Source |
|---|---|---|
| Arrow F1, our parts + detector (AI2D dev) | **0.446** (P 0.544, R 0.378) | `docs/evaluation.md` §4 |
| Arrow F1, gold parts + detector (150 held-out train diagrams) | 0.729 | same |
| Arrow F1, gold parts + **true** arrow outlines | 0.798 | same |
| Gold arrows with both ends among our parts | 71% | same |
| Labels grouped exactly (learned grouping) | 86.2% | §3 |
| Fallback region for parts the box call misses | right 29% | §3 |
| Cited arrows that are gold (fresh test) | 77% (75/97) | §5 |
| Pointing (fresh test), StudyLens vs B2 | 57.3% vs 60.7% | §5 |
| Pilot structural QA, E3 vs E2 vs E3\* (gold graph) | 57.9–60.6% vs 45.3% vs 100% | §1 |
| Dense architecture diagram | 10 of 29 arrows | Phase 2 report |

What this says:
- **The graph is the bottleneck.** With the gold graph, E3 is perfect on structural questions.
- The chain loses accuracy at three points:
  - **parts**: 29% of gold arrows lose at least one endpoint;
  - **linking**: 0.729 vs 0.798 even with gold parts;
  - **detection**: precision 0.54.

  §2 attacks these three in order of cost.

## 2. Graph detection improvement (P0, scored under Evaluation)

### 2.1 Protocol (so the gain is credible)

- **Tuning set:** the 150 held-out AI2D *train* diagrams already used for the detector threshold, plus
  the 100-diagram dev set. All choices are made here.
- **Final test set:** a **new** sample of 100 AI2D test diagrams that excludes both the dev ids and the
  Phase 2 fresh-test ids (`--exclude dev_ids.txt,test1_ids.txt`). The Phase 2 test set has been
  reported, so tuning on it would be leakage. Run it **once**, after freezing.
- **Out-of-domain check:** the 27 synthetic pilot diagrams (exact gold) and the bundled
  architecture/flowchart samples. This tests the "any diagram" claim.
- **Metrics:**
  - entity F1;
  - arrow precision, recall and F1, plus direction accuracy, reported as end-to-end (our parts) and
    oracle (gold parts) so stage errors stay separate;
  - % of gold arrows with both ends found;
  - downstream: E3 structural accuracy on the pilot, cited-arrow precision on AI2D;
  - latency per image.
- **Stats:** a bootstrap 95% CI over diagrams for each F1, and a paired bootstrap for before vs after.
- **Ablation table:** each change below is switched on one at a time (G1 → G1+G2 → …), so the report
  can attribute the gain to each step.
- New script: `scripts/evaluate_graph.py`. It scores extraction only (no QA), from cached OCR and
  detector outputs, so each linking change is re-scored in seconds without a GPU.

### 2.2 Changes, cheapest first

**G1. Better arrow-end geometry (no retraining).** `arrows.arrow_ends` takes the two farthest mask
pixels, which is wrong for bent, curved or elbowed arrows (common in flowcharts).
- Skeletonise the mask (`skimage.morphology.skeletonize`) and take the skeleton's endpoints. If there
  are more than two, use the longest geodesic path.
- Get the direction from the arrowhead **overlapping or nearest an endpoint**, and use the arrowhead
  box's orientation relative to the skeleton.
- Measure on oracle parts: target to close most of the 0.729 → 0.798 linking gap.

**G2. Smarter linking to parts (no retraining).**
- Extend each end a short way along its local direction (ray-cast) before choosing the nearest part,
  instead of using pure nearest-box distance.
- Prefer the part whose shape or region the ray enters over a nearer label box.
- Allow one arrow to produce two edges when it has heads at both ends (bidirectional), and branching
  edges when its skeleton forks (one-to-many arrows in food webs).
- Tune `MAX_LINK_FRAC` and `HEAD_FRAC` on the tuning set (they are hand-set now).
- Leave out an arrow whose ends hit the same part (as now), but log it for the failure analysis.

**G3. Recover missing endpoints (no retraining).** In 29% of gold arrows at least one end has no
matching part. When a confident arrow end lands on no part:
- create an **unlabelled part** from the enclosing shape or ink blob under the end
  (`regions.enclosing_box`);
- attach it to an OCR label through a leader line (`regions.leader_tip`), if one exists;
- otherwise keep it as an unnamed node, shown in the UI as "unlabelled part" so the student can name it.

Measure it as the change in "% of gold arrows with both ends found", and the change in precision.

**G4. Detector thresholds and test-time tweaks (no retraining).**
- Use separate score thresholds for arrows and arrowheads (one shared threshold of 0.7 now).
- Use a higher inference resolution (`min_size` 800–1024) for dense diagrams.
- Merge duplicate detections with mask NMS.
- Sweep each on the tuning set.

**G5. VLM as a verifier, not a generator (inference only).** The union with the VLM's arrow list lowered
precision, so use the VLM the other way round:
- for detector edges with medium confidence (e.g. 0.4–0.7), ask Qwen a yes/no question per edge
  ("Is there an arrow from A to B?"), batched in one call;
- for a pair of parts with a detected arrow but no head, ask which direction it points.

Report the precision/recall trade-off against the added latency.

**G6. Retrain the detector (GPU, Colab T4, about 2 h).**
- Train longer (12 → 24 epochs).
- Add augmentation: scale, flips (labels are re-mapped), colour/line-width jitter.
- Train at a higher resolution.
- **Add synthetic flowchart/architecture images** made by `scripts/make_synthetic.py` with rendered
  arrow masks: elbow connectors, dashed lines, many boxes. This targets the out-of-domain failure (dense
  architectures). Keep the synthetic diagrams used in training disjoint from the 27 pilot diagrams.
- Compare with the current checkpoint on both tuning sets.

**G7. Evaluate the scene-graph LoRA (`train_dsg_lora.py`, already written, never evaluated).**
- Measure its grounding of parts outside shapes (now right 29%) and its arrow reading.
- Adopt it only if it beats G1–G6 on the tuning set.

**G8. Graph-level clean-up (no retraining).**
- Remove 2-cycles where only one direction has arrowhead evidence.
- Merge parts with the same normalised label.
- Drop edges whose endpoints are the diagram's title or caption text (large or outlying OCR lines).

### 2.3 Targets and cut line

- **Target:** end-to-end arrow F1 on the new test set ≥ **0.55** (from 0.446 on dev), at precision at
  least as high as now. Also: % of gold arrows with both ends found ≥ 80%, and synthetic pilot arrow F1
  above the Phase 2 value (0.56–0.61).
- **Order of work:** G1, G2, G4 and G8 come first (CPU, hours). Then G3, then G6 (start the Colab run on
  day 1 so it is ready). G5 and G7 are done only if time remains.
- Whatever the outcome, report it honestly. A negative result with a clear cause still earns
  analysis points.

## 3. Evaluation and analysis (P0; 12 points together with §2)

Run everything on the **frozen** system after §2, on the new test sample. Earlier numbers stay in the
report as history.

- **E-A. Headline comparison:** E1 / E2 / E3 / E3\* on the pilot (304 questions) and AI2D (new test),
  with CIs and exact McNemar tests. Report it twice: before and after §2, to show the
  graph-improvement → QA link.
- **E-B. Counterfactual consistency** (promised in Phase 1). Diagrams with reversed arrows; measure
  whether the answer follows the drawn arrow.
  - Data: extend `make_synthetic.py` from 4 to about 20 counterfactual diagrams. Optionally, edit AI2D
    arrowheads using the gold masks (kept in `external/`).
  - Compare E2 vs E3 vs E3\*. This is the clearest evidence of the value proposition ("follows *your*
    figure, not memory").
  - **Done (Dec 9):** 16 processes × 3 versions, 273 questions. With all arrows reversed: E2 11.0%,
    E3 98.9%. E2 gives the textbook answer on 80% of the changed questions. See docs/evaluation.md §6.
- **E-C. Extraction vs reasoning split:** E3\* (gold graph) vs E3 (our graph) on the same questions,
  with extraction F1 from §2. This shows how much of the remaining error is the graph.
  - **Done (Dec 9):** pilot E3\* 100% vs E3 84.8% of 277 rule-parsed questions. All 42 losses are
    extraction (37 missed arrows); arrow F1 0.943 vs 0.614 in Phase 2. AI2D held-out: 25 rule-parsed
    questions, E3\* 28% vs E3 20% (n.s.); the query layer, not extraction, is the bottleneck there.
    See docs/evaluation.md §7.
- **E-D. Ablations** (Phase 1 §8): remove the edges, the OCR text, or the coordinates from E3. Run on
  the pilot at least.
  - **Done (Dec 9):** pilot routed 83.2% full / 44.1% no edges / 47.0% no text / 83.2% no coordinates
    (E2 49.7%); an edgeless graph is worse than none. On AI2D the learned grouping is the largest
    component gain (label F1 0.649 → 0.788). See docs/evaluation.md §8.
- **E-E. Failure analysis:** 50 wrong or abstained E3 answers, each with one primary cause:
  - missing part, merged label, missing arrow, reversed arrow, spurious arrow;
  - parser misread, rule gap;
  - routed to E2;
  - explanation contradicts the fact.

  Output: a count table, 3 illustrated cases, and what each cause would need to fix. Save to
  `results/failure_analysis.json` (ids and labels only).
  - **Done (Dec 9):** all 85 failures on the pilot and counterfactual set, reviewed by hand. Routing 43,
    missing arrow 34, missing part 3, OCR misread 3, rule gap 2. All 13 missed arrows cross another
    arrow (4% of found arrows do). See docs/evaluation.md §9 and docs/figures/failure_case_*.png.
- **E-F. Hallucination audit** (P1): 50 cached explanations, each claim hand-labelled as supported,
  contradicted or absent. Re-label 10 after at least 24 h and report Cohen's κ, noting that the gap is
  shorter than Phase 1's one week.
  - **Done (Dec 9), no human re-label (author's decision; reported as a limitation):** 50 diagrams × 2 systems, 220 hand labels, every hallucination verdict
    checked against the image. Arrow claims hallucinated: StudyLens 24.7% vs B2 39.2% (flow diagrams
    24.7% vs 28.9%, CI of the difference crosses 0). Invented parts: 0 vs 1. B2 invents arrows on all
    parts diagrams. Labels by the AI assistant, checked against the
    images; no κ. See docs/evaluation.md §10.
- **E-G. Latency and cost** per stage, as medians on the M4 and T4. This feeds §4.
  - **Done (Dec 9):** T4 (measured, final run): scene graph 20.0 s median (Phase 2: 31.2 s),
    explanation 19.2 s, parse 3.2 s, E2 2.3 s. Laptop CPU: all non-model stages 5.8 s, graph query
    1 ms. Load test: one API process peaks near 200 req/s, 0 errors up to 128 users. Simulated GPU
    queue: one T4 serves about 100 peak-hour students at p95 < 80 s. The M4 is no longer available,
    so this laptop's CPU replaces it. See docs/evaluation.md §11.

Output: `docs/evaluation.md` §6–7, `results/*.json`, and 3–4 charts for the slides. The repo and the
video carry this evidence, not the report. Make the charts
with `scripts/make_figures.py`: an arrow-F1 waterfall G1→G8, E2 vs E3 vs E3\* bars with CIs, a
counterfactual chart and a failure-cause bar.
- **Done (Dec 9):** `scripts/make_charts.py` → `docs/figures/chart_{headline,counterfactual,arrows,failures}.png`,
  every value read from `results/`. The G1–G8 steps were not measured one at a time, so instead of a
  waterfall the arrow chart shows the configurations measured on the same 150 held-out AI2D diagrams
  (Phase 2 parts + linker v1 → + picture regions → + linker v2), with the 0.55 target and the
  true-parts ceiling, next to the Phase 2 → Phase 3 pilot F1 and cited-arrow precision.

## 4. Business impact and scalability (P0; 8 points)

Revisit Phase 1 §7 with **measured** numbers.

**Impact (what the evaluation proves to a buyer):**
- Where E3 beats a plain VLM: structural questions, counterfactual diagrams, cited-arrow precision,
  and zero invented references.
- Where it does not: AI2D multiple choice ties, and pointing trails. Phase 1 made viability conditional
  on the E2→E3 gain, so state plainly that the gain holds for *relationship* questions and *modified*
  diagrams. That is the market segment to target: instructor-made figures, flowcharts, CS/engineering
  diagrams.
- Positioning and pricing: freemium student plan (~$4/mo, benchmarked against Khanmigo), institutional
  per-seat licence, and an extraction API for EdTech and publishers. Name the first customer segment
  and the pilot path (e.g. a university CS/biology course, TA-prepared practice sets).

**Scalability (measured, not asserted):**
- **Cost per diagram:** GPU-seconds per scene graph and per question, from E-G, multiplied by the T4
  and A100 hourly price. Give cost per 1,000 diagrams and per active student per month at assumed
  usage (e.g. 30 diagrams and 150 questions a month), then the gross margin at $4/mo.
- **Architecture for scale:**
  - the server is already stateless, so it scales horizontally;
  - GPU workers sit behind a job queue, and the existing SSE progress events map onto it;
  - **cache by image hash**, so a figure that a whole class uploads is extracted once;
  - the detector and OCR run on CPU (~1.2 s detector), leaving the GPU for the VLM;
  - batch the VLM calls;
  - quantise (4-bit) to fit more workers per GPU.
- **Load test:** run `locust` or a simple async script against `/api/ask` and `/api/extract` with the
  annotation backend. This measures the server overhead apart from the model. Add a projected
  throughput per GPU from the measured model latency.
- **Commercial path:** Qwen2.5-VL-3B and AI2D are non-commercial. A launch needs a commercially
  licensed VLM (check the current licence of the 7B model or an alternative) and a detector retrained
  on licensed or synthetic data. G6's synthetic data supports that path. Other requirements: FERPA,
  in-memory processing (already done), and an LMS integration (LTI).
- **Risks and mitigations,** updated from Phase 1 §10 with what was actually learned.

**Where it lives:**
- the narrative is in a new `docs/business.md`;
- the cost model is `scripts/cost_model.py`, writing `results/cost_model.json` from the measured
  latencies, so the numbers can be reproduced;
- the load-test output is `results/load_test.json`;
- the summary is two slides in the video.

## 5. Prototype demo and technical communication (P0; 6 points)

**Demo flow:** a live screen recording of the running app, about 3–3.5 minutes of the 10-minute video. Record it separately and splice it in, so a retake does not mean re-recording the slides.
1. Upload an unfamiliar diagram; the progress bar shows the improved graph.
2. Fix one arrow.
3. Ask a question: computed fact plus clickable references.
4. **Compare with plain AI on a counterfactual diagram**, where E2 is wrong and E3 is right. This is
   the key moment.
5. Quiz (F1 below).
6. One slide of numbers.

Record the demo with the real model running. Where extraction or the explanation takes minutes, cut
the wait in editing and show a "sped up" or "skipped 90 s" caption. Hiding the wait would misstate the
latency, which §4 reports anyway.

**Features that strengthen the demo (P1; build the minimum):**
- **F1. Quiz generator:** questions with an answer key computed by NetworkX from the graph, never by the
  model.
  - Question types: multiple choice with near distractors, and true/false on reversed arrows.
  - After each answer, the evidence arrows are animated.
  - Deterministic and seeded; `studylens/quiz.py`, `POST /api/quiz`, `tests/test_quiz.py`.
  - Acceptance: every answer is reproduced by `graph_qa.execute`, no distractor is correct, and works
    with the `annotation` backend.
  - **Done (Dec 9).** 7 templates (4 multiple choice, 3 true/false incl. reversed arrows); near distractors; each item
    re-verified with `graph_qa.execute`, 0 rejected over the 64 synthetic + counterfactual graphs (450 items);
    UI panel "4 · Quiz yourself" animates the proving arrows and resets when the graph is edited; 79 tests.
- **F2. Guided walkthrough** (P2): parts in topological order with template captions, stepped with
  Next/Back using the existing spotlight and flow animation. Drop it if time is short.
- **F3. Claim checking** (P2): mark explanation sentences whose stated arrow contradicts the graph.

**Technical communication (the repo is graded evidence):**
- README, rewritten so that the first screen answers the grader checklist:
  - the video URL and the report link at the top;
  - **Grader checklist** table, one row each for:
    - *What was built*: the features table;
    - *How well it works*: headline numbers with CIs, linked to `docs/evaluation.md` and `results/`;
    - *Evidence*: the commands that reproduce each number;
    - *Business value*: links to `docs/business.md` and `results/cost_model.json`;
    - *Contribution*: sole member, all work, the git history;
  - a "What changed in Phase 3" section (graph detection gain, new evaluations, quiz);
  - status set to final, and new screenshots.
- `docs/architecture.md`: an updated diagram that includes the arrow-linking stages and the scaling
  architecture.
- `docs/evaluation.md`: the new sections.
- Tests stay green with no model.

## 6. Presentation organisation and professionalism (P0; 4 points)

### 6.1 Pitch video (≤ 10:00, hard limit)

This is the main graded artefact for Phase 3. It has about 12 slides (`reports/final/slides.pptx`, with
a PDF export committed) plus the demo segment. Timing budget: 9:30, leaving a 30 s margin. The
"Required topic" column covers every item the assignment lists.

| # | Segment | Required topic | Time |
|---|---|---|---|
| 1 | Title, one-line value proposition, presenter = sole team member, repo URL | (contribution) | 0:15 |
| 2 | Problem: VLMs read labels and miss arrows (Phase 1 evidence, one chart) | Problem | 0:35 |
| 3 | Who: STEM students studying alone; TAs/instructors | Target users | 0:20 |
| 4 | Solution: the scene graph as a checkable middle step; the workflow | Solution | 0:35 |
| 5 | AI stack: PaddleOCR, learned grouping, Mask R-CNN arrow detector, Qwen2.5-VL-3B (+LoRA), NetworkX; where AI is and is not used | AI technology | 0:40 |
| — | **Live demo:** upload → graph → fix arrow → ask → references → compare with plain AI on a counterfactual → quiz | Prototype demo | 3:00 |
| 6 | Evaluation design + graph detection improvement (arrow-F1 waterfall) | Evidence | 0:45 |
| 7 | Headline results E1/E2/E3/E3\* with CIs; counterfactual result | Evidence | 0:45 |
| 8 | Business: segment, pricing, unit economics (measured cost per student) | Business applicability | 0:40 |
| 9 | Scalability: architecture, throughput, licence path | Business applicability | 0:30 |
| 10 | Limitations, including the failure-analysis chart | Limitations | 0:30 |
| 11 | Roadmap: commercial model swap, PDF input, LMS integration, pilot course | Roadmap | 0:25 |
| 12 | Summary; where to verify everything (repo, README grader checklist) | (checklist) | 0:10 |

The demo must show a real input-to-output run of the app; screenshots do not count. To meet that, use
a diagram that is **not** a bundled sample, and keep the upload, progress bar and answer visible.

Production:
- 1080p screen recording (OBS or PowerPoint's recorder) with a headset mic; optional webcam inset.
- The slides show the presenter's name, the course and the repository URL.
- Captions: upload YouTube's auto-captions after correcting them (good for accessibility and
  professionalism).
- Upload as **Unlisted** (not Private, which blocks graders).
- **Open the URL in an incognito window** and play it to the end before submitting.
- Put the URL in the report, the README and the Canvas submission.

### 6.2 Combined final report (≤ 8 pages, `reports/final/final_report.tex` → `.pdf`)

This is **a merge of the Phase 1 report (4 pp) and the Phase 2 report (2 pp), not a new report.**
Plain merging is allowed; editing for consistency is optional. Plan: a light edit, about 1–2 hours.

- One LaTeX file, `reports/final/final_report.tex`, with **one** title block. Put the **video URL and
  repo URL on page 1**, under the title, and state the sole-member contribution there too.
- Body = Phase 1 §1–10, then Phase 2 §1–8, with duplicates removed:
  - one problem/value section;
  - one data section (keep Phase 2's AI2D licence correction; drop Phase 1's wrong "CC BY-SA" text);
  - one reference list.
- Small consistency edits only:
  - Phase 1's milestones and risks become "planned vs done";
  - Phase 2's "Next steps" points to the video for Phase 3 results.
- Optional, if it fits: one short paragraph or table with the Phase 3 headline numbers and links to the
  repo. Not required, since Phase 3 evidence is graded through the video and the repo.
- Budget: Phase 1 (4) + Phase 2 (2) = 6 pages before de-duplication, so there is room within the
  8-page limit. Check the page count after merging.

### 6.3 Professionalism checklist

- Consistent figure style across the slides and the report (same `make_figures.py` output).
- Every number traceable to a file in `results/`; the same numbers in the slides, report and README.
- CIs on every comparison; limitations stated.
- Two timed rehearsals; the final cut is ≤ 10:00 by the player clock.
- Video link checked in incognito; report PDF ≤ 8 pages with the link clickable.
- Repo fresh-clone check (setup → `pytest` → run).

## 7. Non-functional requirements (unchanged)

- Stateless server, uploads in memory only.
- Nothing derived from AI2D is committed; results contain ids and metrics only.
- Everything new runs with `EXTRACTOR_BACKEND=annotation` (no GPU) on the bundled samples.
- Deterministic stages stay deterministic and have unit tests.

## 8. Plan (Dec 8 → Dec 11)

| Day | Work |
|---|---|
| Dec 8 | `evaluate_graph.py` with cached OCR/detector outputs; G1, G2, G4, G8 on the tuning set. **Start the G6 retraining on Colab.** Extend the counterfactual synthetic set. |
| Dec 9 | G3; take the G6 checkpoint and decide on G5/G7; **freeze the system**; run the new test set and E-A/E-B/E-C (Colab). Build F1 quiz (minimum). |
| Dec 10 | E-D ablations (pilot), E-E failure analysis, E-G latency/cost + load test; §4 business numbers; charts. **Record the demo segment.** Start the slides and the report draft. |
| Dec 11 | Finish the slides; record the narration (two timed takes), edit and splice in the demo; upload as Unlisted and **check in incognito**; finish the report with the URL (≤ 8 pages); docs/README; fresh-clone check; submit. |

**Cut line if behind** (drop in this order): F3, F2, G7, G5, E-F, then F1 (demo the existing app only).
Never cut: the §2 protocol with at least G1/G2/G4, E-A, E-B, E-E, the §4 cost model, the video (with
its demo) and the report.

## 9. Open questions

1. Counterfactuals: synthetic only, or also edited AI2D images? Default: synthetic only, given the
   timeline.
2. Does the instructor expect particular business-model content (e.g. a TAM/SAM/SOM slide)? Default:
   include a short market-size line from Phase 1 §6.
Resolved:
- Colab is available.
- The video is recorded, ≤ 10 min, with slides and a live demo, on YouTube or similar.
- The report is the merged Phase 1 + 2 reports, ≤ 8 pages, with the video URL.
- Phase 3 evidence is graded through the video, the demo and the repo.
- Peer evaluation needs no work.
