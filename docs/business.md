# Business impact and scalability

Status: **draft** (Phase 3). The numbers marked *measured* come from files in `results/`. The cost model is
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
- **Unit economics:** with the current 3B model, serving a paying student costs about **$1.65 a
  month**, free users included, against a $4 price: **59% gross margin**. The 3B model is
  research-licensed, so a commercial launch needs a commercially licensed model. With the 7B model
  served the way the prototype serves the 3B one, the margin is **negative (−44%)**. Two engineering
  changes bring it back to **45%**:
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
| *To be added (Phase 3):* follows modified figures | counterfactual (reversed-arrow) set, E2 vs E3 vs E3\* | spec §3 E-B |
| *To be added (Phase 3):* graph extraction improvement | arrow F1, Phase 2 vs Phase 3 system, held-out data | `scripts/evaluate_graph.py` |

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
| API | per 1,000 diagrams | cost ≈ $24 per 1,000 diagrams with 5 explained questions each (3B, T4) |

## 6. Unit economics (`scripts/cost_model.py`)

**Measured inputs:**
- Scene-graph extraction on a Colab T4 (Qwen2.5-VL-3B, fp16): **mean 33.6 s**, median 31.2 s,
  90th percentile 58.5 s per diagram, over 100 AI2D test diagrams.
- An explanation takes 62 s on the M4, which is **3.49x slower** than the T4 for the same
  extraction. This gives about **17.8 s per explanation on a T4**. That figure is derived and must
  be measured directly (§9).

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
| 3B (current prototype, non-commercial licence) | $0.68 | $1.65 | **59%** | 104 |
| 7B, served like the prototype | $3.09 | $5.77 | **−44%** | 52 |
| 7B + batched serving (85% utilisation) | $1.82 | $3.60 | 10% | 88 |
| 7B + explanations on request (2 of 5 questions) | $1.67 | $3.40 | 15% | 96 |
| **7B + both** | **$0.98** | **$2.20** | **45%** | **163** |
| 7B + both + 40% cache hits | $0.87 | $2.10 | 48% | 183 |
| 7B + both, price $6 | $0.98 | $2.20 | 63% | 163 |
| 3B, heavy user (60 diagrams x 8 questions) | $1.97 | $3.16 | 21% | 35 |

**What this shows:**
- **Explanations, not extraction, drive cost.** At 30 diagrams and 5 questions, about 75% of GPU time
  goes to explanation calls.
  - Structural answers are computed by NetworkX, which is free.
  - The levers are to explain on request, keep explanations short, and cache them per graph and
    question.
- **The commercial model needs efficient serving.** The prototype serves one request at a time. A
  serving engine with continuous batching is the difference between a loss and a 45% margin.
- **Heavy users need a cap or a higher tier.** A student with 60 diagrams and 8 questions each costs
  about 5x the default.

## 7. Scalability

**Architecture** (from the prototype to production):

```
browser ──► stateless API (FastAPI, N replicas)
                 │  cache lookup by image hash (graph, OCR) ── hit: return at once
                 ▼
            job queue ──► CPU workers: OCR, text grouping, regions, arrow detector (~1.2 s/image on CPU)
                 │
                 └──────► GPU workers: VLM calls (grounding, explanations), batched; scale on queue length
```

- **Stateless servers:**
  - The prototype already keeps nothing between requests: uploads stay in memory and the graph lives
    in the browser.
  - API replicas scale horizontally without shared session state.
  - Server-Sent Events progress messages map onto job-status updates.
- **CPU work is separated from GPU work.**
  - CPU: OCR, grouping, picture regions, the arrow detector (1.2 s per image) and NetworkX queries.
  - GPU: only the VLM calls.
  - The phases are already split in the code (`studylens/dsg.py`).
- **Caching:** a figure uploaded by 200 students in one course is extracted once (image hash → graph).
  Explanations can be cached per graph and question.
- **Capacity** (cost model): one T4-class GPU serves about **100 paying students** at peak with the 3B
  model as served now, or about **160** with 7B plus batching and on-request explanations. 10,000
  students would need about 60–100 GPUs at peak; GPU workers scale with queue length, and off-peak load
  can scale down.
- **Latency:** about 30 s per new diagram on a T4 (most of it model calls) and seconds for a cached
  one. Ways to cut it: use the detector instead of the VLM for arrows (already done), use picture
  regions instead of grounding calls (Phase 3), and run on a faster GPU.

**Still to measure for the video (spec E-G):**
- A load test of the API without the model (annotation backend), to show that server overhead is
  negligible next to model time.
- Per-stage latency on a T4 for the final system, including the explanation call.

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

- [ ] Per-stage T4 latency of the final system, including the explanation call. This replaces the
      derived 17.8 s.
- [ ] API load test with the annotation backend (`results/load_test.json`).
- [ ] Final Phase 3 evidence rows in §3: counterfactual set, extraction F1.
- [ ] Check GPU prices and the 7B model's licence and speed (the 2x slowdown is assumed).
