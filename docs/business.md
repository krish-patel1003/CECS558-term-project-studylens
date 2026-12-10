# Business impact and scalability

Status: **draft** (Phase 3; latencies measured on a T4 on Dec 9). The numbers marked *measured* come from files in `results/`. The cost model is
`scripts/cost_model.py`, which writes `results/cost_model.json`; rerun it with other assumptions. The
Phase 3 evaluation numbers will be added when the final runs are done (see "Still to measure").

## 1. Summary

- **Value that has been demonstrated:** for questions about *relationships* in a diagram, answers are
  computed from the diagram's own arrows and can be checked.
  - Structural questions: StudyLens is right 57.9–60.6% of the time, against 45.3% for the same VLM
    answering directly (p < 0.001).
  - It never invents a part (0 invented references, against 18 for the plain model).
  - 77% of the arrows it cites are real.
- **Where the value does not show:** on general multiple-choice questions about science diagrams,
  StudyLens and the plain model tie (90.6% each). The product should not be sold as "more accurate on
  everything". It should be sold as "checkable answers about *your* figure", including figures the
  model has never seen or that contradict textbook knowledge.
- **Unit economics:** with the current 3B model, serving a paying student costs about **$1.63 a
  month**, free users included, against a $4 price: **59% gross margin**. The 3B model is
  research-licensed, so a commercial launch needs a commercially licensed model. With the 7B model
  served the way the prototype serves the 3B one, the margin is **negative (−42%)**. Two engineering
  changes bring it back to **49%**:
  - explain only the questions a student asks for, instead of every question;
  - batch requests on the GPU (continuous batching).
  These, not the model, decide whether the business is viable.
- **Scalability:** the server is stateless, and all GPU work is per request. Capacity therefore grows
  by adding GPU workers, and caching extracted graphs by image hash removes repeated work when a whole
  class uploads the same figure.

## 2. Problem and users (from Phase 1)

- **Users:**
  - **Primary:** undergraduates and advanced high-school students in diagram-heavy STEM courses
    (biology, chemistry, earth science, CS), studying alone with a figure they don't understand.
  - **Secondary:** TAs and instructors who prepare practice material.
- **Problem:** general AI assistants read the labels in a diagram but get the arrows wrong: what
  connects to what, and in which direction. Their answers are fluent, so students rarely notice.
  - Hou et al. (ICML 2025): relation recognition averages 58.9% across nine VLMs, against 87.5% for
    entities.
  - In HEPI's 2025 survey, 92% of UK undergraduates use AI tools and 51% are put off by hallucinations
    (Phase 1 §6).
- **Market:** AI in education was USD 6.4B in 2025 and is forecast to grow 31% a year (IMARC, cited in
  Phase 1).

## 3. Value proposition, with the evidence

| Claim | Evidence | Source |
|---|---|---|
| Structural answers come from the figure, not from memory | Pilot, structural questions: E3 60.6% / 57.9% vs plain VLM 45.3% (p < 0.001); knowledge-free diagrams 48% vs 33% (p = 0.002) | `docs/evaluation.md` §1, `results/pilot_eval.json` |
| Every reference points at something real | 0 invented references vs 18 for the plain VLM (AI2D test) | `docs/evaluation.md` §5 |
| Cited arrows are mostly real | 77% of cited arrows are gold arrows (AI2D test, arrow detector) | `docs/evaluation.md` §5 |
| A wrong answer can be fixed by the student | Editable graph: fix the arrow, ask again | demo video |
| *Not claimed:* higher accuracy on general questions | AI2D multiple choice 90.6% = 90.6% | `docs/evaluation.md` §5 |
| Follows a modified figure, not the textbook | Textbook processes with every arrow reversed: StudyLens 98.9% vs plain VLM 11.0%; the plain VLM gives the textbook answer on 80% of changed questions | `docs/evaluation.md` §6, `results/counterfactual_eval.json` |
| Graph extraction improved | Synthetic pilot arrow F1 0.614 → 0.943 (no reversed arrows); QA 56.6% → 77.3% with no model call | `docs/evaluation.md` §7–8 |
| Explanations invent fewer arrows | Hallucinated arrow claims 24.7% vs 39.2% for the plain VLM (difference not significant on flow diagrams); no invented arrows on anatomy-type diagrams vs 14/14 | `docs/evaluation.md` §10 |
| *Not claimed:* better on real textbook figures overall | AI2D: only 53% of arrows have both labels recovered; the keyword rules parse 11% of questions | `docs/evaluation.md` §7 |

**Positioning:** "answers about your diagram that you can check". The strongest case is a figure the
instructor drew or changed (lecture slides, exam-style variants, flowcharts in CS courses), where a
general assistant falls back on the textbook version it memorised.

## 4. Customers and go-to-market

1. **First segment:** students in introductory courses that use many flowcharts and process diagrams
   (CS1/CS2, data structures, systems; intro biology). They pay through a freemium plan.
2. **Pilot path:** one university course.
   - The instructor shares StudyLens for a unit with many diagrams.
   - Success is measured by usage, quiz scores on diagram questions and a short survey.
   - TAs use the quiz generator, whose answer keys are computed from the graph, to prepare practice
     sets.
3. **Institutional licence:** per seat for a department, with LMS integration (LTI) so it opens inside
   the course page.
4. **Extraction API:** diagram → checkable graph for EdTech platforms and publishers (e.g.
   accessibility: text descriptions of figures for screen-reader users). Billed per call.

**Competition** (Phase 1 §6):
- ChatGPT Study Mode and Gemini are free and good enough for many questions, but they cannot show which
  arrow supports an answer.
- Khanmigo is tied to its own curriculum.
- Quizlet is text-first.

StudyLens's difference, the visible and checkable graph, is a feature that larger players could copy.
The defensible parts are the evaluation evidence, the arrow detector and the classroom workflow
(instructor-shared figures, generated quizzes).

## 5. Pricing

| Plan | Price | Limits |
|---|---|---|
| Free | $0 | 5 diagrams a month (assumption) |
| Student | $4 / month (near Khanmigo's price, Phase 1) | 30 diagrams, explanations on request |
| Course / department | per seat, by quote | LMS integration, shared figures, TA quiz tools |
| API | per 1,000 diagrams | cost ≈ $23 per 1,000 diagrams with 5 explained questions each (3B, T4) |

## 6. Unit economics (`scripts/cost_model.py`)

**Measured inputs:**
- Scene-graph extraction of the final system (arrow detector) on a Colab T4 (Qwen2.5-VL-3B, fp16):
  **mean 22.6 s**, median 20.0 s, 90th percentile 40.5 s per diagram, over 100 AI2D test diagrams.
  The Phase 2 system, where the model lists the arrows, took 33.6 s.
- An explanation on the T4: **mean 19.3 s** (median 19.2 s, p90 22.8 s), measured.
- The stages without a model (OCR, grouping, regions, arrow detector, linking, graph query) take
  5.8 s median on a laptop CPU. Most of the rest of the 20 s is Qwen locating parts that have no outline.
- Source: `results/latency.json` (`scripts/latency_profile.py`).

**Assumptions** (change them on the command line):
- **GPU:** $0.35 per hour for a T4-class GPU, $0.80 for an L4-class GPU for 7B. Check current prices
  before quoting.
- **Load:** 50% utilisation; 30 diagrams and 5 explained questions per student-month; 20% of uploads
  already extracted (cache hits).
- **Other costs:** $0.25 per student-month besides GPU.
- **Free users:** 4 for every paying user, 5 diagrams each.
- **7B model:** assumed 2x slower than 3B.

| Scenario | GPU cost / paying student-month | Total cost incl. free users | Gross margin at $4 | Paying students per GPU (peak-hour sizing) |
|---|---|---|---|---|
| 3B (current prototype, non-commercial licence) | $0.67 | $1.63 | **59%** | 105 |
| 7B, served like the prototype | $3.06 | $5.67 | **−42%** | 52 |
| 7B + batched serving (85% utilisation) | $1.80 | $3.54 | 11% | 89 |
| 7B + explanations on request (2 of 5 questions) | $1.51 | $3.10 | 22% | 106 |
| **7B + both** | **$0.89** | **$2.03** | **49%** | **180** |
| 7B + both + 40% cache hits | $0.82 | $1.96 | 51% | 196 |
| 7B + both, price $6 | $0.89 | $2.03 | 66% | 180 |
| 3B, heavy user (60 diagrams x 8 questions) | $2.01 | $3.20 | 20% | 35 |

**What this shows:**
- **Explanations, not extraction, drive cost.** At 30 diagrams and 5 questions, about 84% of GPU time
  goes to explanation calls.
  - Structural answers are computed by NetworkX, which is free.
  - The levers are to explain on request, keep explanations short, and cache them per graph and
    question.
- **The commercial model needs efficient serving.** The prototype serves one request at a time. A
  serving engine with continuous batching is the difference between a loss and a 49% margin.
- **Heavy users need a cap or a higher tier.** A student with 60 diagrams and 8 questions each costs
  about 5x the default.

## 7. Scalability

**Architecture** (from the prototype to production):

```
browser ──► stateless API (FastAPI, N replicas)
                 │  cache lookup by image hash (graph, OCR) ── hit: return at once
                 ▼
            job queue ──► CPU workers: OCR, text grouping, regions, arrow detector (~2.8 s/image on a laptop CPU)
                 │
                 └──────► GPU workers: VLM calls (grounding, explanations), batched; scale on queue length
```

- **Stateless servers:**
  - The prototype already keeps nothing between requests: uploads stay in memory and the graph lives
    in the browser.
  - API replicas scale horizontally without shared session state.
  - Server-Sent Events progress messages map onto job-status updates.
- **CPU work is separated from GPU work.**
  - CPU: OCR, grouping, picture regions, the arrow detector (2.8 s per image, median on a laptop CPU; `results/latency.json`) and NetworkX queries.
  - GPU: only the VLM calls.
  - The phases are already split in the code (`studylens/dsg.py`).
- **Caching:** a figure uploaded by 200 students in one course is extracted once (image hash → graph).
  Explanations can be cached per graph and question.
- **Capacity** (cost model): one T4-class GPU serves about **100 paying students** at peak with the 3B
  model as served now, or about **180** with 7B plus batching and on-request explanations. 10,000
  students would need about 55–95 GPUs at peak; GPU workers scale with queue length, and off-peak load
  can scale down.
- **Latency:** about 20 s per new diagram on a T4 and milliseconds for a cached one. Ways to cut it
  further: picture regions instead of grounding calls, on-request explanations, a faster GPU.
- **Load test** (`results/load_test.json`):
  - **CPU tier, measured:** one server process answered up to about **200 requests/s** (graph
    questions on an already-extracted figure), with p50 33 ms at 8 concurrent users and **0 errors** up
    to 128 concurrent users. Past saturation, latency grows (p95 4.5 s at 128 users on one laptop
    process), so the tier scales by adding worker processes. The server is never the bottleneck: one
    model call costs as much time as thousands of graph queries.
  - **GPU tier, simulated** from the measured T4 times (FIFO queue, no batching):
    - One T4 keeps the p95 time from upload to graph under 80 s up to **100 students active in the
      peak hour**, at 47% busy. At 150 students it is 79% busy and p95 rises to 7 minutes.
    - So size for 50% utilisation, as the cost model assumes. Capacity is linear: 2 GPUs for 200
      students, 4 GPUs for 400 (p95 42 s).

## 8. Commercial licence path

- **Qwen2.5-VL-3B:** under the Qwen Research Licence, non-commercial, so fine for this prototype only.
  A product needs a commercially licensed VLM. Phase 1 identified the 7B model (Apache-2.0); check its
  current licence before launch.
- **AI2D:** under the AI2 non-commercial licence. The arrow detector and grouping model trained on it
  cannot be used commercially.
  - Path: retrain on licensed or synthetic data.
  - The Phase 3 synthetic flowchart generator (`studylens/synth_arrows.py`) is a first step, since it
    produces unlimited labelled diagrams with no licence restrictions.
- **Privacy:**
  - Uploads are processed in memory and nothing is stored, which makes FERPA and institutional review
    easier.
  - History, if added later, should be opt-in, as planned in Phase 1.

## 9. Risks (updated from Phase 1)

| Risk | What Phase 2–3 showed | Mitigation |
|---|---|---|
| No advantage over free assistants | Advantage holds for structural questions and checkability, not for general multiple choice | Position on relationship questions and instructor-made figures; show evidence and abstentions |
| Wrong graph gives a wrong answer | Arrow extraction is the bottleneck; labels are lost at OCR and grouping | Editable graph, cited arrows, abstention; Phase 3 extraction work |
| Serving cost at a commercial model size | Negative margin without batching or on-request explanations | Batched serving, on-request explanations, caching; higher tier for heavy use |
| Licences | Model and dataset are both non-commercial | Licensed model; synthetic and licensed training data |
| Adoption by institutions | Not tested | One-course pilot with an instructor; LTI integration |

## 10. Still to measure (before the video)

- [x] Per-stage T4 latency of the final system, including the explanation call (19.3 s measured,
      replacing the derived 17.8 s).
- [x] API load test (`results/load_test.json`).
- [x] Final Phase 3 evidence rows in §3.
- [ ] Check GPU prices and the 7B model's licence and speed (the 2x slowdown is assumed).
