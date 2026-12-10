# Evaluation

Evaluations so far:
- the **synthetic pilot**, which is complete;
- the **AI2D grounded-explanation evaluation** (100 test diagrams) of the Phase 2 system (section 2);
- the same 100 diagrams after the fixes it motivated (section 3); they are now the development set.

The full AI2D runs are prepared for Colab (`notebooks/colab_full_eval.ipynb`). The first, smaller pilot (79
templated questions) is kept for reference in `results/pilot_v1/`.

## 1. Synthetic pilot (complete): E1 vs E2 vs E3

**Data.** `scripts/make_synthetic.py --seed 458` produces 27 diagrams and 304 questions with exact gold
answers, in varied natural wording.
- 12 knowledge-free graphs with nonsense labels.
- 4 counterfactual diagrams whose arrows contradict textbook knowledge (reversed food chain, pond web,
  frog life cycle, water cycle).
- 12 question kinds, including 2 kinds that should be abstained. Details: `docs/data.md`.

**Conditions** (identical questions; `scripts/evaluate.py`; Qwen2.5-VL-3B, greedy decoding, images ≤ 448 px,
Apple M4, single run):

| Condition | What answers |
|---|---|
| E1 | PaddleOCR text + positions → Qwen, text only (no image, no graph) |
| E2 | image + question → Qwen (plain VLM) |
| E3-vlm | image + fine-tuned extracted graph → Qwen answers and cites arrows (no graph query) |
| E3-zs / E3-ft | question → graph query (keyword rules, else Qwen as parser only) → NetworkX on the zero-shot / fine-tuned graph. The model answers only when the query cannot apply; E3 abstains when no arrow supports an answer |
| E3* | the same on the gold graph (upper bound) |

**Scoring.**
- Graph-query answers are scored by their answer nodes, or yes/no, or count.
- Free-text answers (E1, E2, fallbacks) are scored by the entity labels they mention, by yes/no at the start
  of the answer, or by abstention phrases.
- Raw answers are in `results/pilot_eval.json` and can be browsed in the Evaluation tab.

### Accuracy (95% bootstrap CI)

| Condition | All 304 | Structural (254) | Knowledge-free (144) | Counterfactual (38) | Should abstain (50) |
|---|---|---|---|---|---|
| E1 | 96/304 = 31.6% [26.6, 36.8] | 18.1% | 30.6% | 34.2% | 100.0% |
| E2 | 151/304 = 49.7% [44.1, 55.3] | 45.3% | 39.6% | 34.2% | 72.0% |
| E3-vlm | 113/304 = 37.2% [31.9, 42.8] | 42.9% | 25.7% | 28.9% | 8.0% |
| E3-zs | 172/304 = 56.6% [51.0, 61.8] | 60.6% | 46.5% | 15.8% | 36.0% |
| E3-ft | 164/304 = 53.9% [48.4, 59.5] | 57.9% | 40.3% | 21.1% | 34.0% |
| E3* | 279/304 = 91.8% [88.8, 94.7] | 100.0% | 93.1% | 89.5% | 50.0% |

### Paired tests on all questions (exact McNemar)

| Comparison | Only first correct | Only second correct | p |
|---|---|---|---|
| E2 vs E1 | 85 | 30 | 0.0 |
| E2 vs E3-vlm | 65 | 27 | 0.0001 |
| E2 vs E3-zs | 44 | 65 | 0.0549 |
| E2 vs E3-ft | 49 | 62 | 0.2546 |
| E3-zs vs E3-ft | 40 | 32 | 0.4096 |
| E3-ft vs E3* | 2 | 117 | 0.0 |

On **structural questions only**:
- E3-zs is right on 58 that E2 gets wrong, and E2 on 19 that E3-zs gets wrong (p < 0.001);
- E3-ft vs E2 is 56 vs 24 (p = 0.0005);
- E3-vlm vs E2 is 27 vs 33 (p = 0.52);
- E1 vs E2 is 16 vs 85 (p < 0.001).

On **knowledge-free structural questions**, E3-zs scores 48.3% and E2 32.5% (p = 0.002).

### By question kind

| Kind | n | E1 | E2 | E3-vlm | E3-zs | E3-ft | E3* |
|---|---|---|---|---|---|---|---|
| ancestors | 23 | 0% | 30% | 26% | 48% | 48% | 100% |
| count_in | 27 | 0% | 52% | 33% | 74% | 59% | 100% |
| descendants | 23 | 0% | 26% | 26% | 44% | 48% | 100% |
| edge_reversed | 27 | 93% | 48% | 56% | 89% | 82% | 100% |
| edge_true | 27 | 11% | 70% | 74% | 63% | 70% | 100% |
| path | 27 | 59% | 82% | 48% | 74% | 74% | 100% |
| predecessors | 27 | 0% | 56% | 48% | 56% | 44% | 100% |
| sinks | 23 | 0% | 13% | 17% | 48% | 44% | 100% |
| sources | 23 | 0% | 22% | 26% | 65% | 56% | 100% |
| successors | 27 | 7% | 41% | 63% | 41% | 48% | 100% |
| unsupported_no_edge | 23 | 100% | 48% | 9% | 78% | 65% | 100% |
| unsupported_non_structural | 27 | 100% | 93% | 7% | 0% | 7% | 7% |

### Extraction (vs gold graphs, 27 diagrams)

| Extractor | Entity F1 | Arrow P / R / F1 | Reversed arrows | Mean time |
|---|---|---|---|---|
| Zero-shot | 0.98 | 0.641 / 0.59 / 0.614 | 19 | 48.5 s |
| Fine-tuned (LoRA) | 0.917 | 0.471 / 0.691 / 0.56 | 32 | 48.1 s |

**Graph-query coverage** (E3-ft):
- the query answered 260 of 304 questions;
- on those, E3-ft was right 56.5% of the time, and E2 48.5%.

### What the pilot shows

1. **Structure helps when code answers from it.** The graph query beats the plain VLM on structural
   questions, including knowledge-free ones. Handing the graph to the model (E3-vlm) does not help.
2. **Extraction is the bottleneck.** With the gold graph, the same query is right on 100% of structural
   questions.
3. **Prior knowledge corrupts extraction on counterfactual diagrams.** The extractor "corrects" reversed
   arrows to the textbook direction (E3 19–25% vs E3* 100% on structural questions). Correcting the graph
   in the UI is the remedy.
4. **The LoRA adapter did not improve extraction on these diagrams.** Arrow precision fell from 0.64 to
   0.47, and the QA difference vs zero-shot is not significant (p = 0.41).
5. **E3 abstains poorly on non-arrow questions.** The 3B parser mapped "How large is X?" to an arrow count;
   E2 says "Not shown". E1's perfect score on should-abstain questions is an artefact: with text only, it
   says "Not shown" to almost everything.

**Caveats.**
- Single run, clean synthetic images.
- The keyword rules were debugged on these question templates, so E3 numbers are optimistic.
- Scoring free text with string rules is imperfect; every raw answer is saved, so each decision can be audited.

## 2. AI2D grounded-explanation evaluation (Phase 2 system)

`scripts/evaluate_grounding.py --n-parts 60 --n-flow 40`, seed 458, results in `results/grounding_eval.json`
(ids and metrics only; explanations and question text stay in `external/` because of the AI2D licence):
- 100 AI2D **test** diagrams: 60 "parts of" diagrams (anatomy-style labels with leader lines) and 40 with arrows
  (food webs, life cycles, rock/water cycles);
- 852 annotated part locations;
- 125 multiple-choice questions (up to 3 per diagram, picked per diagram so the sample is the same at any size).
- Single run on an Apple M4: 5.7 h for 83 new diagrams (17 were reused from the cache); about 90 s per scene graph.

**Systems compared:**

| System | What it does |
|---|---|
| StudyLens | scene graph → explanation → references linked deterministically |
| B2 | the same Qwen2.5-VL-3B asked to explain the diagram and give a box for each part it mentions (its native grounding, no scene graph, no checks) |

**Metrics:**
- **Pointing accuracy:** among references whose name matches an annotated label, the share whose highlight
  contains the gold leader-line tip (padded by 3% of the image diagonal) or whose centre lies inside the
  labelled object.
- **Coverage:** annotated parts that at least one correct highlight landed on.
- **Flow-reference precision** against AI2D's gold arrows.
- **Invented references:** references to names that are not in the diagram's text.
- **Scene-graph region accuracy**, by how each region was found.
- **Multiple-choice accuracy:** E2 vs E3 (exact McNemar).

### Pointing (references → annotated parts)

| | References | Matched to a gold label | Pointing accuracy | Coverage (of 852) |
|---|---|---|---|---|
| StudyLens | 533 | 349 | **49.9%** (174) | 20.4% |
| B2 (native grounding) | 662 | 493 | **65.3%** (322) | 36.7% |

| By category | StudyLens accuracy | B2 accuracy | StudyLens coverage | B2 coverage |
|---|---|---|---|---|
| "Parts of" (60 diagrams, 673 gold) | 44.8% | 65.8% | 15.5% | 34.2% |
| Arrows (40 diagrams, 179 gold) | 59.8% | 64.0% | 39.1% | 46.4% |

**Scene-graph regions by source** (all scene-graph parts that match a gold label, not only the cited ones):

| Region source | Correct | Accuracy |
|---|---|---|
| batch grounding call | 248 / 487 | 50.9% |
| enclosing shape | 3 / 14 | 21.4% |
| label box (fallback) | 3 / 55 | 5.5% |

**Other measures:**
- Invented references: StudyLens 0 (by construction: references are linked only to scene-graph parts); B2 38
  of 662 (5.7%) name text that OCR did not find in the diagram. OCR misses can inflate the B2 count.
- Flow-reference precision: 88 of 230 cited arrows (38.3%) are AI2D gold arrows.

### Multiple choice (125 questions)

| Condition | Accuracy [95% CI] | vs E2 |
|---|---|---|
| E2: image → Qwen | **94.4%** [90.4, 97.6] | -- |
| E3, default policy (abstain when the query finds no supporting arrow) | 67.2% [58.4, 75.2] | worse, 36 vs 2, p < 0.001 |
| E3, no abstention (model fallback instead) | 88.0% [82.4, 93.6] | worse, 10 vs 2, p = 0.039 |

- E3 abstained on 27 questions (21.6%), all counted as wrong; that policy was tuned on the synthetic pilot,
  where arrow questions dominate.
- The graph query answered only 29 of 125 questions (22 correct vs 27 for E2 on the same questions); the rest
  went to the model fallback or abstained.
- By category, without abstention: "parts of" 92.0% vs E2 96.0%; arrows 85.3% vs E2 93.3%.
- E2's 94.4% is higher than Qwen2.5-VL-3B's published AI2D score (81.6%) because this is a small, filtered
  sample (diagrams with at least 3 located labels or at least 2 gold arrows); the two are not comparable.

### What this evaluation shows

- **On real AI2D diagrams, the plain model's own boxes beat ours.** When Qwen explains and boxes the parts in
  one answer, 65% of its boxes land on the right part; our scene-graph regions land 50% of the time. Most of
  our regions come from the separate batch grounding call (50.9%); the label-box fallback is nearly always
  wrong (it marks the text, not the part), and AI2D anatomy parts are rarely inside a closed shape. On the
  synthetic architecture diagrams the opposite held (148/149 vs 11%), so region finding has to depend on the
  diagram type.
- **Our explanations cite fewer parts** (274 vs 376 references on "parts of" diagrams), which lowers coverage.
- **Our references are never invented**, while 5.7% of B2's are: the trade-off is fewer, checkable references
  vs more, partly unchecked ones.
- **Arrow extraction is the weak point on AI2D:** only 38% of cited arrows are gold arrows, so graph answers
  are often wrong or abstain, and on these mostly non-structural questions E3 loses to the plain model. This
  matches the pilot's conclusion that extraction is the bottleneck, and is worse on real diagrams.
- **Changes this points to:** use the model's in-answer boxes (or per-part grounding) for "parts of" diagrams
  and keep shapes for box-and-arrow diagrams; never fall back to the label box; abstain only on arrow
  questions; improve arrow extraction (planned retraining on scene-graph targets).

Limitations: one run, one seed, 100 diagrams; matching references to gold labels is by normalised name, so
references with paraphrased names are not scored (184 StudyLens and 169 B2 references were unmatched).

## 3. AI2D, after the fixes (v2, same 100 diagrams, now the dev set)

The section 2 results led to four changes, evaluated on the **same 100 diagrams**. Because these diagrams
guided the changes, they are now the **development set** (`external/grounding_runs/dev_ids.txt`) and the
numbers below are optimistic. Final claims will come from a fresh, disjoint sample
(`--exclude external/grounding_runs/dev_ids.txt`).

**Changes:**
1. **Learned text grouping.** A logistic regression over layout features of neighbouring OCR lines, trained
   on 343 AI2D *train* diagrams (`scripts/train_grouping.py`). It replaces the hand rule that merged columns
   of separate labels. On 86 held-out training diagrams it recovers 86.2% of labels exactly, vs 75.4% for the
   hand rule.
2. **Boxes from the model's own answer.** The model's explain-and-box answer (the B2 prompt) supplies a box
   for each part it mentions. A box centred on the part's own label text is rejected. Extra parts are added
   only if their name is OCR text in the diagram.
3. **Explanation in its own call.** Asking for the explanation and the boxes in one JSON answer was tried
   first (`--explain-version ''`). It cut explanations to about 40 words and left raw JSON in 23 of 100
   answers, so the explanation keeps its plain-text prompt and the boxes come from a second call.
4. **Routed E3.** The graph answers only questions the keyword rules parsed; every other question gets the
   image-only answer (E2) instead of an abstention or a model fallback.

`scripts/evaluate_grounding.py --n-parts 60 --n-flow 40 --tag v2`. Results are in
`results/grounding_eval_v2_x2.json`; the one-call attempt is in `results/grounding_eval_v2.json`. The median
time on the M4 is 109 s per scene graph plus 62 s for the explanation (B2's box answer was reused from the
cache: same prompt, greedy decoding).

### Pointing

| | Phase 2 (section 2) | v2, one call | **v2, two calls** | B2 |
|---|---|---|---|---|
| Pointing accuracy | 49.9% | 50.8% | **57.7%** (272 / 471) | 65.3% |
| Coverage (of 852) | 20.4% | 22.4% | **31.9%** | 36.7% |
| References not matching a gold label | 184 | 78 | 182 | 169 |
| Invented references | 0 | 0 | **0** | 38 |
| Cited arrows that are gold arrows | 38.3% | 10.0% | **32.3%** (85 / 263) | -- |
| Explanation length (words) | ~174 | ~40 | **~175** | -- |

| By category (v2, two calls) | StudyLens accuracy | B2 accuracy | StudyLens coverage | B2 coverage |
|---|---|---|---|---|
| "Parts of" (673 gold) | 56.4% | 65.8% | 29.3% | 34.2% |
| Arrows (179 gold) | 61.5% | 64.0% | 41.9% | 46.4% |

**By where the highlighted box came from** (references matched to a gold label):

| Box source | Correct | B2 on the same labels |
|---|---|---|
| the model's own box (answer) | 207 / 289 (71.6%) | 206 / 289 |
| part named by the model, verified in OCR text | 20 / 27 | 20 / 27 |
| scene-graph region (no box from the model) | 45 / 155 (29.0%) | 8 / 30 |

### Multiple choice (125 questions)

| Condition | Accuracy [95% CI] | vs E2 |
|---|---|---|
| E2: image → Qwen | 94.4% [90.4, 97.6] | -- |
| E3, routed | **94.4%** [90.4, 97.6] | same answers (0 vs 0 discordant) |

The graph answered only 8 questions, those parsed by the keyword rules; all 8 were correct, as were E2's
answers. The other 117 used the image-only answer. So routed E3 no longer loses to the plain model, but on
these mostly non-structural questions it does not beat it either.

### What this shows

- **Where StudyLens uses the model's own box, its highlights are as accurate as B2** (72% vs 71% on the same
  labels). The remaining gap is entirely in parts the box call does not mention: they fall back to
  scene-graph regions, which are right only 29% of the time. The next step is a better region finder for
  those parts, or marking them as approximate.
- **References are still never invented**, while 5.7% of B2's are.
- **Arrows are unchanged and remain the weak point.** Arrow extraction F1 vs gold is about 0.26 in both
  versions, so only a third of cited arrows are real. This is what the scene-graph LoRA adapter
  (`notebooks/colab_train_dsg.ipynb`) targets.
- **Combining tasks in one prompt hurt.** The one-call version shortened explanations fourfold and broke the
  output format, so a single prompt that looks cheaper can cost quality.

Limitations: development set (the changes were chosen on these diagrams); single run; no significance test on
pointing yet.

## 4. Next fixes (dev set)

### Hiding unreliable boxes (x3)

Scene-graph fallback regions were right only 29% of the time. Split by how the region was found (dev set,
references matched to a gold label): the model's own box 229 / 318 (72%); the separate locator call 42 / 130
(32%), but only 5 / 46 when its box is centred on the part's own label text; the label's text box alone
1 / 22. StudyLens now keeps those references but **does not highlight** label-only regions or located
regions centred on the label text (`explain.gate_boxes`; the interface shows "position uncertain, not
highlighted"). Re-scored from the cached x2 explanations (the filter is deterministic, no new model calls):

| | v2, two calls (x2) | **x3: unreliable boxes hidden** | B2 |
|---|---|---|---|
| Pointing accuracy | 57.7% (272 / 471) | **66.0%** (266 / 403) | 65.3% |
| Coverage (of 852) | 31.9% | 31.2% | 36.7% |
| Invented references | 0 | 0 | 38 |

Results: `results/grounding_eval_v2_x3.json`. The rule was chosen on these diagrams, so the honest number
is the one on fresh test diagrams (`--exclude external/grounding_runs/dev_ids.txt`).

### Arrow detector (v2d)

Arrow F1 against gold on the dev set is 0.30 for the VLM's arrow list. Attaching AI2D's **true** arrow
outlines to our scene-graph parts with a simple rule (tail and head to the nearest part; direction from
the arrowhead) gives **0.53**; taking the union with the VLM's list gives 0.49 (lower precision), so the
detector replaces the VLM's list rather than adding to it. The remaining ceiling is set by part
extraction: only 71% of gold arrows have both ends among the parts our scene graph found.

`studylens/arrows.py` (Mask R-CNN, arrows and arrowheads) is trained by `scripts/train_arrow_detector.py`
on the AI2D train split (`notebooks/colab_train_arrows.ipynb`); the scene graph uses it automatically when
`checkpoints/arrow_detector.pt` exists. The grounding evaluation of this system is `--tag v2d`.

Trained for 12 epochs on the AI2D train split with 150 diagrams held out. On those held-out diagrams,
attaching its arrows to the gold parts gives arrow F1 0.729 at score threshold 0.7 (0.712 at 0.3, 0.724 at
0.5); the true outlines give 0.798 there. On the dev set, with our extracted parts, arrow F1 rises from
0.298 (VLM list) to 0.446 (precision 0.544, recall 0.378). Full grounding evaluation on the same 100 dev
diagrams (`results/grounding_eval_v2d_x3.json`, boxes gated as in x3):

| | v2 x3 (VLM arrows) | **v2d x3 (detector arrows)** | B2 |
|---|---|---|---|
| Cited-arrow precision | 32.3% (85 / 263) | **65.8%** (77 / 117) | n/a |
| Pointing accuracy | 66.0% (266 / 403) | **68.5%** (274 / 400) | 65.3% |
| Coverage (of 852) | 31.2% | 32.2% | 36.7% |
| Multiple choice, routed E3 | 94.4% | 94.4% | n/a |
| Answered by the graph query | 31 | 22 | n/a |

The detector halves the arrows explanations cite but doubles how many are real: about the same number of
true arrows, far fewer invented ones. Multiple-choice accuracy does not move: the routed system used the
graph's answer on only 8 (v2) and 6 (v2d) of the 125 questions, and both systems got all of those right;
the graph abstains more often with the sparser, more precise edge set (43 vs 25 abstentions), and those
questions fall back to E2. Detection runs in about 1.2 s per image on CPU.


The final numbers come from 100 fresh AI2D test diagrams (127 questions, none from the dev set):
`python scripts/evaluate_grounding.py --tag v2d --n-parts 60 --n-flow 40 --exclude external/grounding_runs/dev_ids.txt`,
or on a Colab T4 with `notebooks/colab_eval_grounding.ipynb`. Output: `results/grounding_eval_v2d_x3_test.json`.

## 5. Fresh test set (final numbers for the current system)

100 AI2D test diagrams never used during development (60 "parts of", 40 with arrows; 831 annotated part
locations; 127 questions), same sampling rule and seed as the dev set with the dev diagrams excluded. Both
StudyLens runs were on a Colab T4 (Qwen in fp16; the dev runs used bf16 on an Apple M4).

| | StudyLens, Qwen's arrow list (v2) | **StudyLens, arrow detector (v2d)** | B2 |
|---|---|---|---|
| Pointing accuracy | 58.7% (242 / 412) | 57.3% (227 / 396) | **60.7%** (272 / 448) |
| Coverage (of 831) | 29.1% | 27.3% | **32.6%** |
| Cited arrows that are gold | 36.8% (74 / 201) | **77.3%** (75 / 97) | n/a |
| Invented references | 0 | 0 | 18 |
| Multiple choice, E3 / E2 | 89.8% / 90.6% (p = 1.0) | 90.6% / 90.6% (p = 1.0) | n/a |
| Answered by the graph query | 21 | 12 | n/a |

Results: `results/grounding_eval_v2_x3_test.json` and `results/grounding_eval_v2d_x3_test.json`.
(The v2d file was rebuilt from the run's cache with `--summarize-only`; rebuilding the v2 file the same way
reproduces its committed summary exactly.)

What holds on new diagrams:
- **Arrows.** The detector cites as many gold arrows as the VLM's list (75 vs 74) with a fifth as many wrong
  ones (22 vs 127): 77% of cited arrows are gold, higher than on the dev set (66%).
- **No invented references** (B2 names 18 parts that are not in the image).

What does not hold:
- **Pointing.** The dev-set lead over B2 (68.5% vs 65.3%) becomes a 3-point deficit (57.3% vs 60.7%), and
  coverage is lower. The box-hiding rule and other fixes were chosen on the dev diagrams, so the dev number
  was optimistic. v2 vs v2d pointing (58.7% vs 57.3%) is within noise.
- **Multiple choice.** E3 ties E2; the graph answers few AI2D questions (12–21 of 127), so it cannot move
  accuracy much on this benchmark.

## 6. Counterfactual consistency (Phase 3, E-B)

Does an answer follow the arrows **in the figure**, or the textbook version the model has memorised?
`scripts/make_counterfactual.py` draws 16 well-known processes (food chains, blood flow through the heart,
digestion, life cycles, the rock cycle, a compiler, a web request, ...) three times. Each version has the
same caption and layout: **as taught**, with **one arrow reversed** (the middle one), and with **all arrows
reversed**. That gives 48 diagrams and 273 questions; the same questions are asked on every version. On
166 of them the drawn answer differs from the textbook answer. Where reversing an arrow leaves a node
with no arrow in or out, the correct answer is "not shown".

Run on a Colab T4 (`notebooks/colab_eval_counterfactual.ipynb`). E3 is the frozen Phase 3 system:
PaddleOCR, learned grouping, the v3 arrow detector and picture regions. The scene graph took 2.6 s per
diagram. Results are in `results/counterfactual_eval.json`, which includes the questions and answers
(the data is synthetic).

| Condition | As taught | One reversed | All reversed | Consistency* | Textbook answer on reversed** |
|---|---|---|---|---|---|
| E2: Qwen2.5-VL-3B, image only | 89.0% | 30.8% | 11.0% | 9.3% / 5.5% | **80.1%** (133/166) |
| E3: StudyLens, routed (app default) | 98.9% | 64.8% | 98.9% | 57.3% / 98.9% | 15.1% (25/166) |
| E3-abs: StudyLens, graph abstentions kept | 98.9% | **98.9%** | 98.9% | **98.7% / 98.9%** | **0%** |
| E3\*: true graph, routed | 100% | 65.9% | 100% | 58.7% / 100% | 14.5% |
| E3\*-abs: true graph, abstentions kept | 100% | 100% | 100% | 100% / 100% | 0% |

91 questions per version. \*Correct on the textbook version **and** on the modified one, for questions
whose answer changes (one reversed / all reversed). \*\*On the modified versions, the share of the 166
changed questions answered with the textbook answer.

Paired tests on the modified versions (exact McNemar):
- E2 vs E3: E3 is right on 111 questions where E2 is wrong, and never the reverse (p < 0.001).
- E2 vs E3-abs: 142 vs 0 (p < 0.001).
- E3 vs E3\*: 2 vs 0. Extraction costs almost nothing on clean diagrams.

The model is not confused in general. Control questions about an arrow that is never reversed are 16/16
correct under every condition.

**What this shows.**
1. **The plain VLM answers from memory.** It gets 89% of the textbook versions right, but on reversed
   figures it gives the textbook answer 80% of the time. With all arrows reversed, it is right on 11%.
   Example: asked "What eats the grasshopper?", it answers "Frog and Snake" on all three food-chain
   versions, including the one where nothing eats the grasshopper and the one where the grass does.
2. **The graph follows the figure.** The graph query answered 240 of 273 questions and was right on 238.
   With all arrows reversed, StudyLens scores 98.9% against E2's 11.0%. The detected graph is almost as
   good as the true graph here. E3-abs makes 3 errors in 273, all on the same digestive-system path
   question, where the detected graph led to a different parse than the true graph.
3. **The remaining memory answers come from the routing policy, not from the graph.** When a reversal
   leaves a node with no outgoing arrow, the graph query correctly finds no supporting arrow. The routed
   policy then passes the question to the image-only model, which answers from the textbook. That
   accounts for 31 of E3's 32 one-reversed errors. Honouring the graph's abstention for rule-parsed questions
   (E3-abs) removes them.
   - The routed policy was chosen on AI2D, where a missing arrow is more often a detection miss than a
     true absence (Phase 2 dev: 91 vs 88 of 96). So the right policy depends on how confident the
     extraction is. Making the abstention conditional on detector confidence, or showing "the figure
     shows no arrow from X" alongside the model answer, is on the roadmap.
4. **Caveat.** These are clean, synthetic box-and-arrow drawings. They isolate the memory-versus-figure
   question but are easier to extract than textbook figures: on AI2D, only 53% of arrows have both
   labels recovered (§2 of the Phase 3 spec). The size of the E3 advantage on real figures is bounded by
   extraction, which E-C measures.

## 7. Extraction vs reasoning (Phase 3, E-C)

The same questions were answered on the **true graph** (E3\*) and on **our extracted graph** (E3). Both
graphs went through the same deterministic query with the keyword rules only, so any difference between
them is extraction error. Whatever E3\* still gets wrong is the fault of the query layer.

Our graph is the frozen Phase 3 scene graph with no model call: PaddleOCR, learned grouping, shapes and
picture regions, the v3 detector at thresholds 0.6/0.7, and the v2 linker. The script is
`scripts/evaluate_extraction_split.py`; results are in `results/extraction_split_{pilot,heldout}.json`.

| | Synthetic pilot (27 diagrams) | AI2D held-out (150 diagrams) |
|---|---|---|
| Questions parsed by the rules | 277 of 304 | 25 of 224 |
| Right on the true graph (E3\*) | **100%** (277) | 28% (7) |
| Right on our graph (E3) | **84.8%** (235), CI [80.5, 89.2] | 20% (5) |
| Lost to extraction (right on true, wrong on ours) | 42 | 3 (and 1 the other way) |
| Wrong on the true graph too (query layer) | 0 | 17 |
| Gap, 95% CI (bootstrap over diagrams) | [7.0, 24.7] pts; McNemar 42–0, p < 0.001 | [−8, 24] pts; McNemar 3–1, p = 0.63 |
| Label F1 / arrow F1 of our graph | 0.993 / **0.943** (precision 1.0) | 0.788 / 0.346 |
| True arrows with both labels found | 98.6% | 53.4% |

**Synthetic pilot: all remaining error is extraction, and it is mostly missed arrows.**
- Of the 42 losses, 37 come from an arrow the detector missed. In those cases the answer set is
  incomplete, or the graph finds no supporting arrow. The other 5 come from a label that OCR or grouping
  lost.
- Our graph has no spurious and no reversed arrows. When it gives an answer, the answer is right 87.6% of
  the time (212 of 242).
- Compared with Phase 2 on the same 27 diagrams:
  - The VLM-extracted graph had arrow F1 0.614, with 19 reversed arrows. It answered 56.6% of all 304
    questions correctly, taking 48.5 s per diagram on the M4.
  - The Phase 3 graph has arrow F1 0.943 and answers 77.3% (235 of 304) with no model, taking about 4.5 s
    per diagram on a laptop CPU.

**AI2D: the query layer is the bottleneck, not extraction.**
- The keyword rules parse only 11% of AI2D questions.
- Even with the perfect graph, only 7 of those 25 are right. I classified the 18 true-graph failures by
  hand:
  - 5 are food-web questions answered wrongly, or the answer did not match any option.
  - 5 are life-cycle "first/last stage" questions. Either the AI2D annotation has no arrows for the
    cycle, or a cycle has no first node.
  - 4 need ecological reasoning beyond one edge, such as "if the turtle population falls..." or "the
    frog is a ... (predator)".
  - 4 are not about arrows at all ("how long does the larva take", "what is absorbed by the roots") but
    contain a keyword the rules react to.
- Extraction costs only 2 questions net, which is not significant with 25 questions.
- In the app, the routed policy already sends questions the query does not answer to the image-only
  model. So on AI2D what matters is graph answers when the graph does answer: 7 of 10 right on the true
  graph, 5 of 9 on ours. This, more than arrow F1, is why E3 ties E2 on AI2D multiple choice (§5).

**What it means for the roadmap.**
1. On clean figures, the next gain is **arrow recall**. Missed arrows are the only extraction error left,
   and precision is already 1.0.
2. On textbook figures, two things have to improve together:
   - label recovery: only 53% of true arrows have both ends found, which caps any query;
   - **question coverage**: the rules parse 11% of questions, and food-web reasoning, roles and stage
     questions need new query types rather than a better graph.

   Question coverage is the larger lever for AI2D accuracy. That is the honest limit of the graph-first
   approach on this benchmark.

## 8. Ablations (Phase 3, E-D)

Phase 1 promised ablations that remove the OCR text, the edges or the coordinates from E3. I also
switched off each Phase 3 graph component in turn. Everything else stays fixed: the v3 detector at
0.6/0.7, the keyword-rule query, and no new model calls.

"Routed" is the app's policy:
- if the rules parse a question and the graph answers it, the graph's answer is used;
- otherwise the system uses the cached image-only Qwen answer for the same question (E2, from
  `results/pilot_eval.json` and `results/counterfactual_eval.json`).

The script is `scripts/evaluate_ablations.py`; results are in `results/ablations.json`.

| Row | Pilot, routed | Pilot, graph only | Counterfactual, routed | Counterfactual, graph only | AI2D held-out: label F1 / arrow F1 |
|---|---|---|---|---|---|
| **Full Phase 3 system** | **83.2%** | **77.3%** | **87.5%** | **98.9%** | **0.788 / 0.346** |
| No edges (parts only) | 44.1% | 23.0% | 41.8% | 42.5% | 0.788 / 0 |
| No OCR text (labels removed) | 47.0% | 0% | 43.6% | 0% | 0 / 0 |
| No coordinates (each part is its label box for linking) | 83.2% | 77.3% | 87.5% | 98.9% | 0.788 / 0.337 |
| Hand-rule grouping (Phase 2) instead of learned | 83.2% | 77.3% | 87.5% | 98.9% | **0.649** / 0.324 |
| No picture regions | 83.2% | 77.3% | 87.5% | 98.9% | 0.788 / 0.337 |
| Phase 2 linker (v1) | 83.2% | 77.3% | 87.5% | 98.9% | 0.788 / 0.341 |
| *Reference:* image only (E2) | 49.7% | n/a | 43.6% | n/a | n/a |
| *Reference:* Phase 2 VLM-read graph (E3-zs) | 63.2% | 50.7% | n/a | n/a | n/a (pilot: 0.980 / 0.614) |

Pilot: 304 questions, 27 diagrams. Counterfactual: 273 questions, 48 diagrams. AI2D held-out: 150
diagrams, scored on graph quality only.

Removing edges or text is significant against the full system on both synthetic sets (exact McNemar,
p < 0.001). For example, removing edges on the pilot loses 122 questions and gains 3.

**What the ablations show.**
1. **The edges carry the gain.**
   - Without arrows, routed accuracy falls *below* the image-only model: 44.1% vs 49.7% on the pilot.
   - An arrow-free graph confidently answers "no arrow" (18 questions), "zero incoming" (12) and "no
     path" (11), overriding correct E2 answers.
   - A graph is only worth trusting when its arrows are. That is why the routed policy and the detector's
     arrow precision matter more than coverage.
2. **The OCR text is what lets the query use the graph at all.** Without labels, nothing in the question
   can be matched to a part, so every question falls back to E2 or fails.
   - Reading labels and arrows with the VLM instead (Phase 2) gives 63.2% routed, against 83.2% with OCR
     plus the detector. The labels are almost as good (F1 0.980 vs 0.993); the gap is the arrows (0.614
     vs 0.943, with 19 reversed).
3. **Coordinates matter for building the graph, not for answering.** The query never reads coordinates;
   they are used to attach arrows to parts and to draw the highlight.
   - On the clean synthetic sets, linking to label boxes is as good as linking to the shapes.
   - On AI2D, where an arrow often points at a drawing rather than at its label, linking to label boxes
     lowers arrow F1 slightly (0.346 to 0.337). The whole gain comes from picture regions: the
     "no coordinates" and "no pictures" rows are identical, so enclosing shapes add nothing on AI2D.
4. **The Phase 3 components matter on real figures only.** On the synthetic sets every component row is
   identical to the full system, because clean boxes need neither learned grouping nor picture regions.
   On AI2D:
   - **Learned grouping** is the largest single gain: label F1 0.649 → 0.788 (+0.14), arrow F1 0.324 →
     0.346. This matches the grouping model's own validation (82.3% vs 70.0%, §2 of the spec).
   - Picture regions add +0.009 arrow F1 and the v2 linker +0.005. Each is small; together they are the
     +0.015 measured in §2. That difference is not significant: the P3 − P2 CI is [−0.017, 0.058].

## 9. Failure analysis (Phase 3, E-E)

I analysed every wrong answer of the full Phase 3 system, under the app's routed policy, on the two
sets where the true graph and every answer are available. That is 85 failures out of 577 questions:
51 of 304 on the pilot and 34 of 273 on the counterfactual set.

The script is `scripts/failure_analysis.py`, and the results are in `results/failure_analysis.json`
(the data is synthetic, so the questions and answers are included).

Each failure records two things:
- **the path:** whether the graph query answered (32) or the question fell back to the image-only
  model, which then answered wrongly (53);
- **the root cause**, checked against the true graph.

I reviewed all 85 by hand. That review corrected two rules of the classifier:
- An arrow whose end is a part OCR never read is a missing part, not a missing arrow.
- A correct "not shown" from the graph counts as routing, whatever else is missing.

| Root cause | Failures | Pilot | Counterfactual | Answered by the graph | What would fix it |
|---|---|---|---|---|---|
| **Routing:** the graph correctly found no arrow, but the question went to E2, which answered from memory | **43** (51%) | 12 | 31 | 0 | Keep a rule-parsed "not shown" when the detector is confident (E3-abs: 98.9% on every counterfactual version, §6) |
| **Missing arrow** | **34** (40%) | 34 | 0 | 27 | Detector recall on **crossing arrows** (below) |
| Missing part (OCR did not read a single-letter box) | 3 | 3 | 0 | 3 | OCR at a higher input resolution |
| OCR misread ("_arge intestine") | 3 | 0 | 3 | 2 | Fuzzy matching of question entities to labels |
| Rule gap ("How large is a water flea?": E2 guesses instead of "not shown") | 2 | 2 | 0 | 0 | An abstain rule for non-structural questions about a figure |
| Reversed arrow, spurious arrow, merged label, parser misread | 0 | | | | |

"Explanation contradicts the fact" needs the cached explanations from Colab and is covered by the
hallucination audit (E-F).

**Missed arrows are crossing arrows.** I counted every true arrow whose two parts we read:
- all 13 missed arrows cross another arrow;
- of the 313 arrows found, only 13 (4%) cross one.

So the detector finds every arrow that crosses nothing, but only half of the crossing ones. Those 13
missed arrows cause the 34 missing-arrow failures, because whole-graph questions ("what is
downstream", "which boxes are end points") fail whenever any arrow is missing.

The fix is specific: add crossing connectors to the synthetic training generator (`synth_arrows.py` only connects neighbouring boxes, so crossings are rare: at most the two diagonals of a 2×2 block), and check that the mask head does not merge two crossing arrows into one.

**The three cases** (green = arrow found, red = true arrow missed, orange = arrow not in the figure):
1. `docs/figures/failure_case_1.png`, a missing arrow. "What points to Krell?" The two arrows into and
   out of Krell cross the Quan→Tesh arrow and were not detected. The graph finds no supporting arrow,
   so the question goes to E2, which answers "Quan, Dube and Tesh" (true answer: Dube).
2. `docs/figures/failure_case_2.png`, routing. A reversed food chain from the Phase 2 pilot. The graph
   is entirely correct and has no arrow into Wolf. The routed policy still lets E2 answer, and it says
   "Deer and Rabbit", the textbook answer.
3. `docs/figures/failure_case_3.png`, an OCR misread. "Large intestine" is read as "_arge intestine", so
   the question's entity matches no part and the path question cannot be answered from the graph.

**What it means.**
- No failure on these sets comes from the query or reasoning layer on a correct graph, and none from a
  reversed or spurious arrow. The detector's errors are only misses, and only on crossing arrows.
- Half of the failures are a policy choice: the routed policy, tuned on AI2D. A confidence-gated "not
  shown" would remove them.
- On real AI2D figures, the picture is different (§7). There, the query layer (question coverage) and
  label recovery dominate.

## 10. Hallucination audit of explanations (Phase 3, E-F)

The question: when StudyLens walks a student through a diagram, how often does it claim something the
figure does not show? I compared it with the same Qwen2.5-VL-3B explaining the diagram and boxing parts
itself (B2).

The data is the final AI2D test grounding run (`v2d x3`). Its cache is on Drive and is used locally only,
because it quotes AI2D text. The sample is 50 diagrams: all 40 flow diagrams (food webs, life cycles,
rock cycle, photosynthesis) and 10 "parts of" diagrams (seed 458). Each was audited for both systems.

Script: `scripts/hallucination_audit.py`. Results: `results/hallucination_audit.json` (claim ids and
labels only).

**Method.**
- **Claims about the figure:**
  - **Part claims:** a part named as a heading or listed part. It is supported if it is labelled or
    drawn in the figure, and absent if it was invented.
  - **Arrow claims:** "X eats Y", "X turns into Y", "the arrow from X to Y". Each is labelled supported,
    reversed (the figure's arrow goes the other way) or absent (no arrow between the two).
- **Not labelled:** background knowledge ("the lungs exchange gases") cannot be checked from a figure.
- **Pre-labelling:** claims were extracted and pre-labelled automatically against the AI2D annotation.
- **Hand review:** I (Claude, the assistant) reviewed every one of the 220 labels by hand.
  - 38 pre-labels were corrected.
  - 9 extractions that misread a sentence were marked invalid and excluded.
  - **Every absent or reversed verdict was checked against the image.**
  - Every claim on diagrams whose annotation is incomplete was checked too. For example, 1952 has 5 of
    its ~16 arrows annotated, and 113, 2499 and 478 each miss one. Relying on the annotation alone
    would have counted 13 real arrows as hallucinations.

| | StudyLens | B2 (VLM with native grounding) |
|---|---|---|
| Part claims: invented parts | **0 of 261** | 1 of 316 ("petal" on a leaf diagram) |
| Arrow claims: hallucinated (reversed + absent) | **24 of 97 (24.7%)**: 4 reversed, 20 absent | 38 of 97 (39.2%): 7 reversed, 31 absent |
| … flow diagrams only | 24 of 97 (24.7%) | 24 of 83 (28.9%) |
| … parts diagrams (their lines are leader lines, not flows) | 0 claims | **14 of 14 invented** ("the arrow from the stomach to the duodenum") |
| Explanations with at least one hallucinated arrow | 12 of 50 | 15 of 50 |
| Difference in arrow hallucination rate | −14.5 pts, 95% CI [−30.3, +0.8] (bootstrap over diagrams) | |

**What the audit shows.**
1. **Parts are reliable for both systems.** Labels and drawings are read correctly. The only invented
   part comes from B2.
2. **StudyLens never invents flows where there are none.** On the parts diagrams B2 describes made-up
   arrows ("arrows from the stamen to the stigma show the movement of pollen"); StudyLens makes no arrow
   claim there.
3. **On flow diagrams, both systems still hallucinate about a quarter of the arrows they mention.**
   - The difference is not significant (CI crosses zero).
   - StudyLens' errors come from the language model filling gaps from knowledge when the extracted graph
     misses arrows. Examples: "the deer consumes grass, shown by the arrow from Grass to Deer" (the figure
     has trees → deer), and "plankton feeds on krill".
   - In one 2068 explanation, StudyLens describes arrows such as "Coyote has an arrow pointing to
     Jackrabbit" in the wrong direction, while saying correctly who eats whom.
   - The flow check in the app tags unsupported flows, but the text still states them. Rewriting or
     removing flows that the graph does not support is the next fix. The same E3 principle (answer from
     the graph, not from memory) applied to explanations is on the roadmap.
4. **Fewer claims, fewer errors.** StudyLens makes no arrow claim in 11 flow explanations, against 22 for
   B2. It describes structure more often, and its share of supported claims is the same or higher.

**Limitation: one rater, an AI.** All labels were made by the AI assistant and checked against the images; no human second rater re-labelled them, so no agreement (Cohen's κ) is reported. Phase 1 planned a human re-label; the author chose not to do it. The tooling is ready: `python scripts/hallucination_audit.py relabel` writes a blind sheet (78 arrow claims of 10 diagrams) and `kappa` scores it.

## 11. Latency, load and cost (Phase 3, E-G)

The scripts are `scripts/latency_profile.py` (results in `results/latency.json`) and
`scripts/load_test.py` (results in `results/load_test.json`). The cost model, `scripts/cost_model.py`,
now reads the measured T4 numbers.

**Model calls, measured on a Colab T4** (Qwen2.5-VL-3B fp16, final AI2D test run: 100 diagrams, 127
questions):

| Stage | Median | Mean | p90 |
|---|---|---|---|
| Scene graph, final system (OCR, grouping, **arrow detector**, Qwen grounding) | **20.0 s** | 22.6 s | 40.5 s |
| Scene graph, Phase 2 system (Qwen lists the arrows) | 31.2 s | 33.6 s | 58.5 s |
| Explanation (walk-through with part references) | **19.2 s** | 19.3 s | 22.8 s |
| Question parse by Qwen (only when the keyword rules do not parse) | 3.2 s | 3.2 s | 3.6 s |
| Image-only answer (E2; also the routed fallback) | 2.3 s | 2.7 s | 5.3 s |
| B2: explain and box (baseline) | 33.3 s | 30.5 s | 42.4 s |

**Stages without a model, measured on this laptop's CPU** (8 cores; 57 diagrams: 30 AI2D held-out
and 27 synthetic):

| Stage | Median | p90 |
|---|---|---|
| PaddleOCR (worker process) | 2.80 s | 5.78 s |
| Arrow detector (Mask R-CNN, on the CPU) | 2.80 s | 3.19 s |
| Linking | 0.038 s | 0.092 s |
| Regions (shapes, picture regions) | 0.005 s | 0.018 s |
| Grouping | 0.003 s | 0.006 s |
| Graph query (NetworkX) | **0.001 s** | 0.002 s |
| **Total, no model** | **5.8 s** | 9.1 s |

The arrow detector **cut the scene graph by a third** (33.6 → 22.6 s mean), because Qwen no longer
lists the arrows. Most of the remaining ~14 s is Qwen locating parts that have no outline. Answering a
structural question from the graph takes about a millisecond.

**Load test of the API, CPU tier, measured.** One uvicorn worker on this laptop, with the load
generator on the same machine. One session = list the diagrams, upload a figure (a cache hit: hash
lookup), and ask 3 graph questions.

| Concurrent users | Requests/s | p50 | p95 | Errors |
|---|---|---|---|---|
| 1 | 142 | 6 ms | 14 ms | 0 |
| 8 | **202** | 33 ms | 86 ms | 0 |
| 32 | 126 | 151 ms | 771 ms | 0 |
| 128 | 93 | 855 ms | 4.5 s | 0 |

The single process saturates at about 200 requests/s (about 40 sessions/s) and never fails. Beyond
that, latency grows, so this tier scales by adding worker processes. It is never the bottleneck: one
explanation (19 s of GPU) costs as much as about 4,000 requests here.

**GPU tier, simulated.** This is a discrete-event simulation, not a measurement: one FIFO queue per T4,
one request at a time, with service times drawn from the measured T4 distributions above. The load
follows the cost model:
- 30 diagrams per student per month;
- 15% of a day's load falls in the busiest hour;
- 20% of uploads are cache hits;
- 5 explanations per diagram.

| Students active in the peak hour | T4s | GPU busy | Upload → graph, p50 / p95 | Explanation p95 |
|---|---|---|---|---|
| 50 | 1 | 26% | 25 s / 54 s | 48 s |
| **100** | **1** | **47%** | **27 s / 79 s** | **103 s** |
| 150 | 1 | 79% | 64 s / 431 s | 620 s |
| 200 | 2 | 47% | 24 s / 50 s | 50 s |
| 400 | 4 | 47% | 22 s / 42 s | 28 s |
| 800 | 4 | 94% | 128 s / 375 s | 387 s |

A T4 stays responsive up to about 50% busy, which is about 100 students in the peak hour. Past that,
queues build quickly (150 students: p95 7 minutes). This supports the cost model's 50% utilisation
assumption and its about 105 paying students per GPU. Capacity scales linearly with GPUs.

**Cost** (`results/cost_model.json`, `docs/business.md` §6). With the measured explanation time (19.3 s,
not the derived 17.8 s) and the faster scene graph, a paying student-month costs $1.63 (59% margin at
$4) with the 3B model. **Explanations are 84% of GPU time**, so the levers are on-request explanations,
batching and caching. With the commercial 7B model and both levers, the margin is 49%.
