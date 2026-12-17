# StudyLens: graph-grounded Q&A over diagrams

CECS 458/558 term project · **Final submission (Phase 3)** · Krish Patel (sole member)

| | |
|---|---|
| **Pitch video (≤ 10 min, includes the live demo)** | _URL added at submission_ |
| **Final report (≤ 8 pages)** | [`reports/final/final_report.pdf`](reports/final/final_report.pdf) |
| Repository | `https://github.com/krish-patel1003/CECS558-term-project-studylens` (branch `phase3-graph`) |

## Grader checklist

| Question | Answer | Where |
|---|---|---|
| **What was built** | A web app that turns any diagram image into an editable scene graph (parts + arrows), answers questions about it with deterministic graph queries and clickable evidence, compares itself live with plain AI, and quizzes the student with a graph-computed answer key. | [Features](#features-implemented-and-tested), [`docs/architecture.md`](docs/architecture.md), [screenshots](#screenshots) |
| **How well it works** | **Counterfactual diagrams** (arrows reversed against the textbook): StudyLens 98.9% vs plain VLM 11.0%; the VLM gives the memorised answer on 80% of changed questions (McNemar p < 0.001). **Synthetic pilot**: 83.2% vs image-only 49.7%; 84.8% [80.5, 89.2] of rule-parsed questions on our graph vs 100% on the true graph. **AI2D test**: 77% of cited arrows are real (VLM's own list: 37%), 0 invented parts; arrow hallucination 24.7% vs 39.2% for the VLM's native grounding (diff −14.5 pts, CI [−30.3, +0.8]). **Limits**: end-to-end arrow F1 on real textbook figures is 0.346 [0.23, 0.47]; pointing 57.3% vs B2's 60.7%. | [`docs/evaluation.md`](docs/evaluation.md) §1–§11, [`results/`](results/) |
| **Evidence** | Every number above comes from a committed script and results file; the commands to re-run them are listed below. | [Reproduce the evaluation](#reproduce-the-evaluation) |
| **Business value** | Study aid for diagram-heavy courses (biology, CS, engineering). At $4/month a paying student costs $1.63 in GPU and serving (59% gross margin, 3B model); a commercially licensed 7B with batching keeps 49%. One T4 serves ~100 peak-hour students (p95 < 80 s, simulated from measured latencies). Explanations are 84% of GPU time, which is the main cost lever. | [`docs/business.md`](docs/business.md), [`results/cost_model.json`](results/cost_model.json), [`results/load_test.json`](results/load_test.json) |
| **Contribution** | Sole team member: design, implementation, model training (LoRA, arrow detector, grouping model), evaluation, documentation, video and report. AI assistance (Claude) was used for code and analysis and is disclosed in the docs. | [Team](#team), git history |

## What changed in Phase 3

- **Graph extraction without the VLM.** A trained Mask R-CNN arrow detector (v3), a learned text-grouping
  model and picture regions replace the VLM's arrow list. On the synthetic pilot, arrow F1 went from
  0.614 to **0.943**; on AI2D, 77% of cited arrows are real (was 37%); a scene graph takes 20 s on a T4
  instead of 31 s. On real AI2D figures the end-to-end arrow F1 is 0.346, short of the 0.55 target:
  only 53% of gold arrows have both labels recovered by OCR + grouping ([§7](docs/evaluation.md)).
- **New evaluations** ([`docs/evaluation.md`](docs/evaluation.md) §6–§11): counterfactual consistency,
  extraction vs reasoning split, component ablations, failure analysis of all 85 errors, hallucination
  audit of explanations, latency, API load test and GPU queue simulation.
- **Business model on measured numbers** ([`docs/business.md`](docs/business.md)): per-stage T4 latency,
  cost per student-month, capacity per GPU.
- **Quiz generator**: multiple-choice and true/false questions whose answer key is computed by NetworkX
  from the graph and re-verified; after each answer the proving arrows are animated on the diagram.

## Overview

StudyLens helps students understand complex diagrams: flowcharts, system architectures, food webs,
life cycles, anatomy. Upload any diagram image and StudyLens builds a **Diagram Scene Graph**:
- the labelled parts (from OCR), each with the region to highlight;
- the arrows between them (from a vision-language model).

The student can review and correct it. Then ask anything in your own words: StudyLens explains the
diagram, and **every part or flow it mentions is a clickable reference** that spotlights that part on the
image or animates the flow. Structural facts ("what feeds into X", "is there a path…") are computed
**deterministically by NetworkX** from the graph, not guessed.

A **"Compare with plain AI"** panel runs the evaluated conditions on the same question, each drawn live
as an architecture diagram:

| | Pipeline | What answers | Evidence |
|---|---|---|---|
| **E1** | OCR baseline | PaddleOCR reads the text; Qwen answers from the text only | none |
| **E2** | Image baseline | Qwen answers from the image, like a general AI assistant | none |
| **E3** | Graph query | Question → graph query → NetworkX; model fallback with checked arrow citations; abstains when no arrow supports an answer | the arrows used |

> **Where AI is used.**
> - OCR (PaddleOCR).
> - Arrows and the regions of parts outside shapes (Qwen2.5-VL-3B).
> - Explanations.
> - Question parsing when the keyword rules do not match (Qwen, text only).
> - Fallback answers, and the E1/E2 answers.
> - The legacy extractor with our LoRA adapter fine-tuned on AI2D.
>
> **Not AI:**
> - grouping text into parts, and finding the shape around a label;
> - the NetworkX queries;
> - **linking references to parts**;
> - option matching, citation checking and the abstention rule. Details: [`docs/model_and_prompts.md`](docs/model_and_prompts.md).

## Screenshots

Captured from the running app with `scripts/make_screenshots.py` (bundled synthetic sample "Web service
architecture", question *"How does a request from the client reach the database?"*).

**1 · Diagram and scene graph.** OCR parts, regions (boxes found by image analysis), arrows, editable before asking.

![Extraction and scene graph](docs/figures/ui_1_extraction.png)

**2 · Answer with references.** The green box is computed by NetworkX. The explanation's references are linked to
graph parts and flows, and the live pipeline shows each stage.

![Answer with references](docs/figures/ui_2_answer.png)

| **3 · Click a flow reference: the arrows animate** | **4 · Click a part reference: it is spotlighted** |
|---|---|
| ![Flow highlight](docs/figures/ui_3_flow.png) | ![Part spotlight](docs/figures/ui_4_spotlight.png) |

**5 · Compare with plain AI.** E1 (OCR text only), E2 (image only) and E3 (graph query) on the same question,
each drawn live.

![Comparison pipelines](docs/figures/ui_5_compare.png)

**6 · Evaluation tab.** Results with confidence intervals, paired tests and per-question browsers.

![Evaluation tab](docs/figures/ui_6_evaluation.png)

**7 · Quiz.** The key comes from the graph; after an answer, the arrows that prove it are animated.

| | |
|---|---|
| ![Quiz panel](docs/figures/ui_7_quiz.png) | ![Quiz evidence on the diagram](docs/figures/ui_8_quiz_evidence.png) |

## Features (implemented and tested)

| Feature | Status |
|---|---|
| Upload any common image (PNG, JPEG, WebP, BMP, GIF, TIFF, HEIC; ≤ 10 MB / 40 MP), EXIF rotation, transparency, in memory only | ✅ |
| **Extract graph** button with a progress bar driven by real model events (stages, live entity/arrow counts) | ✅ |
| Graph extraction with Qwen2.5-VL-3B + **LoRA adapter trained on AI2D** (zero-shot also available) | ✅ |
| Truncated model output salvaged (complete entities/arrows kept, warning shown) | ✅ |
| Overlay of boxes and arrows; edit the graph (add/remove arrows) before asking | ✅ |
| **Diagram Scene Graph**: OCR parts (exact text and boxes), enclosing-shape regions, grounded regions for parts outside shapes; arrows from the **trained arrow detector** (else Qwen lists them by name) | ✅ |
| **Uncertain highlights hidden**: a part whose position was found only from its label text is listed but not highlighted | ✅ |
| **Explanations with clickable references**: spotlight a part on the image; animate a flow along graph arrows; references linked deterministically | ✅ |
| Free-form questions (any wording) and optional multiple-choice options; suggestions generated from the graph | ✅ |
| **E3 graph query**: rules / Qwen parser → NetworkX → answer + arrows; deterministic option matching incl. "NOT" questions; abstention | ✅ |
| E3 explanation (Qwen, from the cited arrows only) and checked-citation fallback | ✅ |
| **E1 PaddleOCR baseline** and **E2 image baseline** run on the same question | ✅ |
| **Live architecture diagrams of E1 / E2 / E3** with per-stage state, timings and intermediate outputs | ✅ |
| Evaluation tab: AI2D test-split results, synthetic pilot, training curve, per-question browsers | ✅ |
| AI2D (real data) loader, gold graphs, LoRA training script, evaluation with CIs and McNemar tests | ✅ |
| 304-question synthetic pilot (knowledge-free and counterfactual diagrams) | ✅ |
| Unit / API tests (stubs replace the models) | ✅ `pytest` |
| Grounded-explanation evaluation on AI2D (vs the same VLM's native grounding); Colab notebook for full runs | ✅ |
| **Quiz generator**: worded for the kind of diagram (food web, cycle, process, system; detected from title, labels and shape, overridable) with concept questions per kind ("which organism would run out of food?", "how many stages in one full cycle?", "single point of failure"); reasoning questions first (what if a part is removed, bottlenecks, fill the gap, step order, fewest arrows, loops, what does NOT lead to a part, merge/split points), then one-arrow questions only to fill small graphs; near distractors; answer key from NetworkX, every item re-verified (and checked by an independent brute-force oracle in the tests); proving arrows animated; save an attempted quiz as Markdown/PDF notes (`POST /api/quiz`) | ✅ Phase 3 |
| **Arrow detector** (Mask R-CNN, trained on synthetic + AI2D arrows) and **learned text grouping** in the scene graph | ✅ Phase 3 |
| **Arrow labels as relations**: short text along the middle of an arrow (yes/no, Query, task, evaporation) becomes that arrow's label instead of a part; shown and editable in the arrow list, framed on the figure, given to the model, used to tell the kind of diagram, and asked about in the quiz ("At Valid?, where does the 'no' arrow lead?", "What does User send to Agent?"). Geometry only, no AI; `ARROW_LABELS=0` turns it off. Test diagrams: `data/arrow_labels` (`scripts/make_labelled_arrows.py`) | 🧪 branch `arrow-relations` |
| Counterfactual diagram set (16 processes × 3 versions, 273 questions) and Phase 3 evaluation scripts | ✅ Phase 3 |
| Guided walkthrough | ❌ not implemented (dropped for time) |
| PDF input, learning history | ❌ not implemented (stretch goals) |

## Prerequisites

* Python 3.10+ (developed on 3.12), macOS / Linux.
* **UI, fallback backend and tests only:** about 100 MB of packages, no GPU.
* **With the AI model:** torch + transformers + peft, about 7.5 GB disk for the weights (downloaded
  once from Hugging Face) and about 10 GB free RAM/VRAM. Tested only on an Apple M4 with 16 GB
  (MPS, bf16).
* **E1 OCR baseline (optional):** PaddleOCR in a **separate** virtual environment (its numpy/PyYAML
  pins conflict with PyTorch); about 1 GB.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # web app, graph query, fallback backend, tests
pip install -r requirements-model.txt      # Qwen2.5-VL backend, LoRA, evaluation
cp .env.example .env                       # optional; no secrets are needed

# optional: E1 OCR baseline in its own venv
python3 -m venv external/venv-ocr
external/venv-ocr/bin/pip install -r requirements-ocr.txt
```

The LoRA adapter is not committed (it is a derivative of AI2D, whose licence forbids
redistribution). Train it with `scripts/get_ai2d.py --accept-license` then `scripts/train_lora.py`
(see [`docs/model_and_prompts.md`](docs/model_and_prompts.md#fine-tuning-what-we-trained)), or run
zero-shot by leaving `QWEN_ADAPTER_PATH` empty.

**Arrow detector, learned grouping and scene-graph adapter.** These models address the failures
measured on AI2D (`docs/evaluation.md`, sections 2 and 4):
- `scripts/train_arrow_detector.py` (GPU; `notebooks/colab_train_arrows_inline.ipynb` on a Colab T4, about
  1–2 h): a Mask R-CNN that finds arrows and arrowheads; `studylens/arrows.py` attaches each arrow's tail and
  head to the nearest part. Used automatically when `checkpoints/arrow_detector.pt` exists (set
  `ARROW_DETECTOR=0` to use Qwen's arrow list instead). Not committed (derived from AI2D).
- `scripts/ocr_ai2d_train.py` then `scripts/train_grouping.py`: a small classifier, trained on AI2D train,
  that decides which OCR lines form one label (`checkpoints/grouping_model.json`, used automatically when present).
- `scripts/train_dsg_lora.py` (GPU; `notebooks/colab_train_dsg.ipynb` for an A100): one LoRA adapter for
  grounding labels to parts and reading arrows. Use it with `QWEN_ADAPTER_PATH=checkpoints/dsg_lora` and
  `ADAPTER_KIND=dsg`.

## Configuration

All settings are environment variables (or a local, git-ignored `.env`). See [`.env.example`](.env.example).

| Variable | Default | Meaning |
|---|---|---|
| `EXTRACTOR_BACKEND` | `annotation` | `qwen` (AI) or `annotation` (non-AI fallback, bundled samples only) |
| `QWEN_MODEL_ID` | `Qwen/Qwen2.5-VL-3B-Instruct` | HF id or local path |
| `QWEN_ADAPTER_PATH` | empty | LoRA adapter for extraction (e.g. `checkpoints/ai2d_lora_r16`) |
| `STUDYLENS_DEVICE` | `auto` | `auto`, `cuda`, `mps` or `cpu` |
| `QWEN_MAX_NEW_TOKENS` / `QWEN_MAX_IMAGE_SIDE` | `3072` / `1024` | extraction output limit / downscale limit (the evaluations pin `1024` / `448`) |
| `OCR_PYTHON` | `external/venv-ocr/bin/python` | interpreter of the PaddleOCR venv (E1) |
| `EXTRACTION_MODE` | `dsg` | `dsg` = OCR-anchored scene graph (needs the OCR venv); `legacy` = one-call JSON extraction (uses the LoRA adapter) |
| `MAX_UPLOAD_MB` / `MAX_IMAGE_PIXELS` | `10` / `40000000` | upload limits |
| `ENABLE_DIRECT_VLM` | `1` | allow image-only answers (E2) |
| `ARROW_DETECTOR` / `ARROW_DETECTOR_PATH` | `1` / `checkpoints/arrow_detector.pt` | use the trained arrow detector when its weights exist (`0` = Qwen's arrow list) |

No API keys are needed. If you hit Hugging Face rate limits, put `HF_TOKEN` in `.env` (never commit it).

## Run the prototype

```bash
# AI backend with the fine-tuned extractor
EXTRACTOR_BACKEND=qwen QWEN_ADAPTER_PATH=checkpoints/ai2d_lora_r16 python -m uvicorn studylens.app:app --port 8000

# Non-AI fallback: bundled samples only; E3 answers rule-recognised questions, E1/E2 need the model
EXTRACTOR_BACKEND=annotation python -m uvicorn studylens.app:app --port 8000
```

Open <http://localhost:8000>. The badge in the header shows the active backend. Only one model
process fits in 16 GB, so stop the app before training or evaluating.

### Sample usage

1. **Diagram:** upload any diagram (or pick **"Pond food web"** in the sample menu) and click **Extract graph**.
   The progress bar shows OCR → parts → arrows → regions. Check the parts and arrows on the right, and fix
   any wrong arrow.
2. **Question:** e.g. **"How does energy move from the algae to the heron?"**, then **Ask**.
3. **Answer:**
   - A green box shows what NetworkX computed from the graph, if the question is structural.
   - The explanation follows with numbered references. Click a number: a part is spotlighted on the image,
     and a flow is animated arrow by arrow.
   - If the graph has a wrong arrow, the computed fact says so (e.g. "no path"). Fix the arrow and ask again.
4. **Compare with plain AI:** runs E1 / E2 / E3 on the same question and shows their live pipelines.

More test images and expected answers: [`data/demo_inputs/README.md`](data/demo_inputs/README.md).

## Reproduce the evaluation

```bash
python -m pytest                                                     # tests, no model needed
python scripts/evaluate.py --no-model                                # pilot, gold graph + rules only, seconds
python scripts/evaluate.py --adapter checkpoints/ai2d_lora_r16       # pilot E1/E2/E3 (~2.5 h on an M4, resumable)
python scripts/get_ai2d.py --accept-license                          # AI2D into external/ (git-ignored)
python scripts/evaluate_grounding.py --n-parts 60 --n-flow 40       # grounded explanations on AI2D (~6 h on an M4)
python scripts/evaluate_grounding.py --n-parts 60 --n-flow 40 --tag v2   # same, learned grouping, explain-and-box, routed E3
python scripts/evaluate_grounding.py --n-parts 60 --n-flow 40 --tag v2d  # current system: v2 + arrow detector
python scripts/evaluate_grounding.py --n-parts 60 --n-flow 40 --tag v2d \
    --exclude external/grounding_runs/dev_ids.txt                    # final: fresh test diagrams (notebooks/colab_eval_grounding.ipynb)
python scripts/evaluate_ai2d.py --adapter checkpoints/ai2d_lora_r16  # AI2D test split (several hours, resumable)
# full runs on a GPU: notebooks/colab_full_eval.ipynb

# Phase 3
python scripts/make_counterfactual.py                                # 48 counterfactual diagrams + gold answers
python scripts/evaluate_counterfactual.py --no-model                 # E3/E3* only; E2 needs the model (notebooks/colab_eval_counterfactual.ipynb)
python scripts/evaluate_extraction_split.py --set pilot              # true graph vs our graph (also --set heldout, needs AI2D)
python scripts/evaluate_ablations.py --set pilot                     # component ablations (also counterfactual, heldout)
python scripts/failure_analysis.py                                   # classify every routed failure, case figures
python scripts/hallucination_audit.py score                          # needs the local grounding cache (AI2D text, not committed)
python scripts/latency_profile.py                                    # per-stage latency: T4 from the local grounding cache, CPU measured here (needs OCR_PYTHON)
python scripts/load_test.py                                          # API load test + GPU queue simulation
python scripts/cost_model.py                                         # cost per student-month (also --model 7b --gpu-price 0.8)
```

Results go to `results/pilot_eval.json` and `results/ai2d_eval.json` and appear in the Evaluation
tab. Raw model outputs are cached in `external/` (git-ignored; AI2D text may not be
redistributed). Greedy decoding is used, but MPS/CUDA kernels are not guaranteed bit-identical.

Results and their interpretation: [`docs/evaluation.md`](docs/evaluation.md).

## Data handling and privacy

* Uploads are validated by decoding the image (format, size and pixel limits) and are **processed
  in memory**. Starlette's spool-to-disk threshold is raised to the upload limit and oversized
  requests are refused before parsing. Images sent to the OCR worker go over a pipe, not via files.
  Nothing is retained after the request; the server is stateless.
* The extracted graph and OCR lines live only in the browser. The **session history** (images, graphs,
  questions and answers, see [`docs/specs/session_history.md`](docs/specs/session_history.md)) is kept in this
  browser's IndexedDB, never sent to or stored on the server, and cleared when the browser closes or with
  "Clear history". Notes (Markdown/PDF) are built in the browser.
* No accounts, analytics, database or logs of uploaded content.
* No credentials are stored in the repository; `.env` is git-ignored.

## Licences

* **Qwen2.5-VL-3B-Instruct: Qwen Research License, non-commercial only.** Weights are not redistributed.
* **AI2D: AI2 non-commercial licence, no redistribution.** The data, raw outputs and the adapter
  trained on it are not committed; results contain ids and metrics only.
* PaddleOCR / PP-OCRv5 models: Apache-2.0. Other dependencies: Apache-2.0 / BSD / MIT-style.
* The synthetic data in `data/synthetic/` was generated for this project.

This is an academic prototype; we make no commercial-readiness claims. Details:
[`docs/model_and_prompts.md`](docs/model_and_prompts.md#licences) and [`docs/data.md`](docs/data.md).

## Limitations (summary)

* **E3 is only as good as the extracted graph.** The query is deterministic, but a missing or
  reversed arrow gives a wrong answer or an abstention. Extraction is the bottleneck on dense,
  out-of-domain diagrams (e.g. large software architectures): the adapter was trained on AI2D
  science diagrams with ≤ 30 labels.
* Diagrams made of labelled parts without arrows (cells, leaves) get no graph evidence; E3 then
  answers from the image and says so.
* The keyword rules were debugged on the synthetic pilot's questions, so pilot E3 numbers are
  optimistic; AI2D is the unbiased test. The 3B parser can misread direction.
* Dense diagrams take minutes to extract on a laptop (each box costs ~28 output tokens).
* English only; handwriting and photos of whiteboards were not systematically evaluated.
* **Real textbook figures remain hard.** On AI2D the end-to-end arrow F1 is 0.346: OCR and grouping
  recover both labels for only 53% of gold arrows, and the detector misses arrows that cross others.
* The counterfactual set is clean synthetic drawings; it isolates memory vs figure but is easier to
  extract than textbook pages.
* The routed policy passes graph abstentions to the image model, which then answers from memory on
  some counterfactual questions (E3-abs fixes this; making it confidence-aware is on the roadmap).
* The hallucination audit was labelled by one AI rater with image checks; no human second rater (no κ).
* Load beyond one GPU is simulated from measured latencies, not measured.

## Documentation

* [`docs/architecture.md`](docs/architecture.md): system diagram, data flow, deviations from Phase 1
* [`docs/code_guide.md`](docs/code_guide.md): main files, where each concern lives, OCR setup
* [`docs/model_and_prompts.md`](docs/model_and_prompts.md): models, training, prompts (verbatim), I/O, limitations, licences, team contribution
* [`docs/data.md`](docs/data.md): AI2D and synthetic data, licences
* [`docs/evaluation.md`](docs/evaluation.md): evaluation method and results
* [`docs/business.md`](docs/business.md): users, pricing, cost model, scalability, measured latency and load
* [`docs/specs/phase3_final.md`](docs/specs/phase3_final.md): Phase 3 plan and the status of each item
* [`reports/final/`](reports/final/): final report, slides and video script
* [`reports/phase2/phase2_report.pdf`](reports/phase2/phase2_report.pdf): Phase 2 progress report (≤ 2 pages)

## Team

**Krish Patel** (sole member): problem definition, design, implementation (app, scene graph, query
layer, quiz), model training (LoRA adapter, arrow detector, grouping model), all evaluations, business
model, documentation, video and report. The commit history on `phase3-graph` records the work. Claude
(Anthropic) was used as a coding and analysis assistant; where it labelled data (the hallucination
audit) this is stated in `docs/evaluation.md` §10.
