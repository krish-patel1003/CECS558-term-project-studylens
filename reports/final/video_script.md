# Pitch video script

Generated from the speaker notes in `slides.html` (`build_slides.py`). Times are the budget per segment;
the hard limit is 10:00. The demo is recorded separately and spliced in after slide 5.
**Total budget: 9:33** (spec target 9:30, leaving a 30 s margin).


## 1. StudyLens  (0:15)

Hi, I'm Krish Patel, and I built StudyLens on my own for this course. StudyLens gives students answers about their own diagrams that they can check.

## 2. AI reads the labels and guesses the arrows  (0:35)

The problem. Vision-language models read the labels in a diagram almost perfectly, but they get the arrows wrong. Across nine models, entities were recognised 87 percent of the time and relations only 59. Worse, they answer from memory. In my counterfactual test, where I reversed the arrows in well-known diagrams, the plain model gave the textbook answer 80 percent of the time. A physiology student checking an instructor's circulation figure, with one arrow reversed, asks whether you can get from the right atrium to the left ventricle. The model says yes, the textbook circuit, even though the reversed arrow breaks the path. Students can't see that happening, because the answer sounds right.

## 3. Students studying diagrams alone, and their TAs  (0:20)

Who is it for? First, students in diagram-heavy courses who study alone, and almost all of them already use AI. Second, TAs and instructors, who want answers and practice questions that follow their own figures. Third, platforms that need a checkable diagram-to-graph step.

## 4. A checkable middle step: the scene graph  (0:40)

The solution is a visible, checkable middle step. You upload, drag in or paste a figure, and StudyLens builds a scene graph: the parts and the directed arrows, drawn over the image. If an arrow is wrong, you fix it in two clicks. Then you ask anything. Structural facts are computed from the graph, the model writes the explanation, and every part it mentions is a reference you can click to see on the figure. The quiz is worded for the kind of diagram, a food web, a cycle, a process or a system, and its answer key also comes from the graph. Everything you do is kept in a session history in your browser, and you can save any diagram or quiz as study notes.

## 5. Learned models perceive; code decides  (0:40)

Under the hood, learned models do perception and deterministic code makes the decisions. PaddleOCR reads the text. A small learned model groups text lines into part labels. A Mask R-CNN arrow detector, which I trained on AI2D plus synthetic flowcharts, finds each arrow and its head, and a linker with no AI attaches the ends to parts. Qwen 2.5 VL, a 3-billion-parameter vision-language model, only locates parts without outlines and writes explanations. Answers, quiz keys and references come from NetworkX. The model never invents a coordinate or an answer key. Now let me show it running.

## 6. Upload → graph → fix → ask → compare → quiz  (3:15)

DEMO, recorded separately and spliced in. Real model running on the laptop. Use a fresh browser window, so the history starts empty. Caption every model wait as “sped up” (answers take about 40–75 s on an M4); never hide that there was a wait.

1. (0:00–0:15) App open, “Model: qwen2.5-vl-3b” badge visible. Say: “This is StudyLens running with the real model on my laptop.”

2. (0:15–0:45) Open data/demo_inputs/photo_rotated.jpg in Preview, copy it, and paste it into the app with Cmd+V. Click Extract graph. Say: “I paste a tilted phone photo of a pond food chain. It isn't a bundled sample. OCR, the grouping model and the arrow detector build the graph in about a second: four parts and three arrows, drawn on the photo.”

3. (0:45–1:05) Delete the arrow Water flea → Small fish with its ✕ and show the overlay update, then add it back with the add row. Say: “If the graph is wrong, I fix it, and everything after this uses my corrected graph.”

4. (1:05–1:45) Ask: “What does the small fish eat?” Point at the green box. Say: “The fact is computed from the graph: water flea.” Click a part reference to show the spotlight, then a flow reference to show the arrows animate. Say: “Every part the explanation mentions links to the figure.”

5. (1:45–2:25) KEY MOMENT. Drag data/counterfactual/cf_01_all_reversed.png onto the page and extract it. Say: “Here the arrows are reversed on purpose.” Ask: “What eats the grasshopper?” Point at the green fact, Grass, then open Compare with plain AI. Say: “The plain model answers frog and snake, the textbook answer from memory. StudyLens answers from the arrows that are drawn.” Do not read the explanation paragraph aloud: the 3B model's wording can drift back to the textbook, and the computed fact is the claim.

6. (2:25–2:55) Open History. Say: “My session history stays in this browser.” Click the pond food chain and show it restore instantly with no model call. Click Make a quiz. Point at “Question style: Food web (detected)”. Answer two questions, for example “Which organism is a producer?” and a “would run out of food” question, and show the proving arrows animate. Say: “The quiz is worded for a food web, and every answer key is computed from the graph.”

7. (2:55–3:15) Click Save quiz as notes → PDF and show the print preview with the app version in the header. In History, click Markdown for the reversed food chain. Say: “Any diagram, its questions, or a quiz can be saved as study notes.” Cut back to the slides.

## 7. Same questions, four conditions, paired tests  (0:45)

How I measured it. Every condition answers the same questions: the plain model alone, StudyLens, StudyLens on the true graph as an upper bound, and the model boxing its own answer. I report bootstrap confidence intervals and paired McNemar tests, and I froze the system before the final runs. The biggest Phase 3 change was graph detection: a trained arrow detector replaced the model's arrow list. Arrow F1 on the pilot went from 0.61 to 0.94, and on unseen textbook figures the share of cited arrows that are real went from 37 to 77 percent. I'll be honest that on real figures the end-to-end F1 is still 0.35, because only half the arrows have both of their parts found.

## 8. Following the figure, not the textbook  (0:45)

The results. On the synthetic pilot, StudyLens gets 83 percent against 50 for the plain model, and every remaining error is an extraction error, not a reasoning error. The key result is on the right: diagrams of well-known processes with the arrows reversed. The plain model drops from 89 to 11 percent because it answers from memory. StudyLens stays at 99 percent when it keeps the graph's "no arrow" answers. It beats the plain model on 111 questions and loses on none.

## 9. Freemium for students, licences for courses  (0:40)

The business. Students get a freemium plan at about four dollars a month, close to Khanmigo. Using measured GPU times, a paying student costs a dollar sixty-three a month with the current model, a 59 percent margin. A product needs a commercially licensed 7-billion-parameter model. Served naively it loses money, but with batching and explanations on request it keeps a 49 percent margin, because explanations are 84 percent of GPU time. The path to market is intro courses, then a pilot with one instructor, then department licences inside the LMS, and an extraction API. The edge over free assistants is checkability and following the instructor's figure.

## 10. Stateless servers, a GPU queue, linear scaling  (0:30)

Scaling. The server keeps no state. Images are processed in memory, and the graph and the session history live in the browser, so API servers scale horizontally, and one process handled about 200 requests a second with no errors. Only model calls queue for the GPU. A new diagram takes 20 seconds on a T4, and a simulation driven by the measured times puts one T4 at about 100 peak-hour students. Both the model and the dataset are non-commercial, so launch means a licensed model and retraining on synthetic data, and I've already built that generator.

## 11. Where it still fails, and why  (0:30)

Limitations. I reviewed every one of the 85 failures by hand. Half are routing: the graph correctly says there is no arrow, and the policy lets the image model answer anyway. Every missed arrow crosses another arrow. On real textbook figures, arrow extraction is still weak, and my highlights trail the model's own boxes slightly. The test diagrams are cleaner than real pages, and there is no user study yet.

## 12. From prototype to a course pilot  (0:28)

Next. In the short term: keep the graph's "no arrow" answer when the detector is confident, which removes half the failures, improve recall on crossing arrows, read arrow labels like yes and no as arrow relations, so flowcharts get questions about what flows along each arrow, and add PDF input. For a commercial product: a licensed model with batched serving, and detectors retrained on synthetic data. And to validate it: a pilot in one course with an instructor, human-rated explanations, and LMS integration.

## 13. Structure you can see, answers you can check  (0:10)

To sum up: StudyLens makes the structure of a diagram visible and its answers checkable. Every number in this video is linked from the README's grader checklist to the script that produced it. Thank you.

---

# Demo set: questions per image

Pick an image under *Demo set (real figures)* in the sample menu. The **chips** appear as suggestions;
the **type yourself** question is left out of the chips so you can type it on camera.
Expected answers follow the arrows as drawn in each figure.

## D1. Microservices (Online Boutique)

`data/demo_set/microservices_online_boutique.png` · expected quiz style: System

*Extraction:* Good: 12/12 parts, 13 of 16 arrows, ~25–40 s. payment → email is wrong (delete it), checkout → payment is missing (add it).

**Type yourself:** “If checkout went down, could payment still receive orders?”  
Expected: No: payment is only reachable through checkout (after adding checkout → payment).

| Chip | Expected answer |
|---|---|
| Which entities have no incoming arrows? | Before the fix: loadgenerator and payment (the visible error). After: loadgenerator only. |
| What does frontend point to? | ad, recommendation, productcatalog, cart, shipping, currency, checkout (ad is missing until added) |
| Which component is a single point of failure between loadgenerator and Redis cache? | frontend and cart |
| What is downstream of checkout, directly or indirectly? | payment, email, productcatalog, cart, shipping, currency, Redis cache (after the fix) |
| Which entities have no outgoing arrows? | ad, productcatalog, shipping, currency, payment, email, Redis cache (after the fix) |

## D2. Food chain with reversed arrows (key moment)

`data/demo_set/food_chain_reversed.png` · expected quiz style: Food web

*Extraction:* Good: 5 parts, 4 arrows, all right, ~2 s.

**Type yourself:** “What eats the grasshopper?”  
Expected: Computed fact: Grass (Grasshopper → Grass as drawn). Open Compare with plain AI: E2 answers Frog and Snake from memory.

| Chip | Expected answer |
|---|---|
| What does the grasshopper eat? | As drawn: Frog (Frog → Grasshopper). |
| Is there an arrow from Grass to Grasshopper? | No: the arrow goes the other way (Grasshopper → Grass). |
| Which entities have no incoming arrows? | Hawk |

## D3. Git CI/CD workflow (whiteboard drawing)

`data/demo_set/git_cicd_whiteboard.png` · expected quiz style: Process

*Extraction:* Good chain, ~15 s: FEATURE → PULL → REVIEW → CI TESTS → MERGE TO MAIN → STAGING → PRODUCTION, CODE → FEATURE. Two-line labels split (FEATURE / BRANCH, PULL / REQUEST, CODE / REVIEW).

**Type yourself:** “Is there a path from FEATURE to PRODUCTION?”  
Expected: Yes: FEATURE → PULL → REVIEW → CI TESTS → MERGE TO MAIN → STAGING → PRODUCTION (every route passes code review).

| Chip | Expected answer |
|---|---|
| What comes right after CI TESTS? | MERGE TO MAIN |
| Which entities lead to STAGING, directly or indirectly? | FEATURE, PULL, CODE, REVIEW, CI TESTS, MERGE TO MAIN |
| Is there a path from PRODUCTION to FEATURE? | No |
| Which entities have no outgoing arrows? | PRODUCTION (where the workflow ends) |

## D4. Renin–angiotensin–aldosterone system (OpenStax)

`data/demo_set/raas_openstax.png` · expected quiz style: Process

*Extraction:* Partly: the core chain Angiotensin I → Enzyme reaction → Angiotensin II → Adrenal cortex → Aldosterone is right (~27 s); long captions stay as parts.

**Type yourself:** “Is there a path from Angiotensin I to Aldosterone?”  
Expected: Yes: Angiotensin I → Enzyme reaction → Angiotensin II → Adrenal cortex → Aldosterone.

| Chip | Expected answer |
|---|---|
| What points to Aldosterone? | Adrenal cortex to secrete |
| Is there a path from Aldosterone to Angiotensin I? | No |
| Which entities lead to Aldosterone, directly or indirectly? | Angiotensin I, ACE, Angiotensin II, Adrenal cortex, … (the chain above) |
| What do ACE inhibitors block? | Image-level question: the conversion of angiotensin I to angiotensin II in pulmonary blood (the model answers from the image). |

## D5. OS process states (Wikipedia)

`data/demo_set/process_states.png` · expected quiz style: Process / state diagram

*Extraction:* Weak: ~25 s, 5 arrows, 2 right (Running → Waiting, Waiting → Swapped out and waiting). Fix arrows first or use it to show a limitation. Note: 'Waiting' here is the ready queue.

**Type yourself:** “What must happen before a Blocked process can run again?”  
Expected: It must move to Waiting (ready), i.e. its event completes, and then be scheduled to Running.

| Chip | Expected answer |
|---|---|
| Which states can a process go to directly from Running? | Waiting (= ready), Blocked, Terminated |
| Can a process go straight from Blocked to Running? | No: it goes through Waiting (ready) first. |
| Which state has no outgoing transitions? | Terminated |
| How many transitions lead into Waiting? | 4 (Created, Running, Blocked, Swapped out and waiting) |
| Which event moves a process from Running to Waiting? | Not answerable: the arrows have no labels (a good 'it says so' test). |

## D6. Compiler pipeline (slide)

`data/demo_set/compiler_pipeline.png` · expected quiz style: Process

*Extraction:* Weak: ~19 s, 6 arrows, only AST → Semantic analysis on the main chain. Add the chain arrows by hand before asking.

**Type yourself:** “If semantic analysis failed, which later phases would never run?”  
Expected: IR generator, Optimizer, Code generator (so no machine code).

| Chip | Expected answer |
|---|---|
| What does the parser produce? | AST |
| Which phases use the symbol table? | Lexer, Parser, Semantic analysis, Code generator |
| What comes right before the optimizer? | IR generator |
| How many phases lie between the lexer and the code generator? | 4 (Parser, Semantic analysis, IR generator, Optimizer) |

## D7. MAPK signalling cascade

`data/demo_set/mapk_pathway.png` · expected quiz style: Process / pathway

*Extraction:* Weak: ~13 s, 12 arrows; MEK → MAPK right but some reversed (MAPK → MEK, RAS → EGFR). Labels: ERK is 'MAPK', Raf is 'RAF'.

**Type yourself:** “If RAF were knocked out, which downstream proteins would not be activated?”  
Expected: MEK, MAPK, MNK, RSK, CREB, S6, MYC (and transcription stops).

| Chip | Expected answer |
|---|---|
| What does RAS activate? | RAF |
| Which proteins are upstream of MAPK? | EGF, EGFR, GRB2, SOS, RAS, RAF, MEK |
| Is there a path from EGFR to transcription? | Yes |
| Which component is a single point of failure between EGF and transcription? | Every link of the linear part: EGFR, GRB2, SOS, RAS, RAF, MEK, MAPK |

## D8. Nitrogen cycle (full colour)

`data/demo_set/nitrogen_cycle.png` · expected quiz style: Cycle

*Extraction:* Weak: ~29 s, 2 arrows: process names written on the arrows become parts. Good for showing a limitation (fixed on the arrow-relations branch).

**Type yourself:** “What would stop if nitrifying bacteria disappeared?”  
Expected: Ammonium → nitrite and nitrite → nitrate; then no nitrates reach plants or denitrifying bacteria.

| Chip | Expected answer |
|---|---|
| What converts ammonium into nitrite? | Nitrifying bacteria (nitrification) |
| Which forms of nitrogen can plants take up? | Nitrates (assimilation); legumes also get fixed nitrogen from root-nodule bacteria |
| Is there a path from atmospheric N2 back to atmospheric N2? | Yes: N2 → nitrogen-fixing bacteria → ammonium → nitrites → nitrates → denitrifying bacteria → N2 |
| Which steps lie between nitrogen fixation and denitrification? | Ammonium, nitrification to nitrites, then nitrates |

## D9. Git CI/CD workflow (tilted photo)

`data/demo_set/git_cicd_whiteboard_photo.png` · expected quiz style: Process

*Extraction:* Fair: ~19 s, 6 arrows; FEATURE BRANCH → PULL is missing compared with the flat drawing (add it).

**Type yourself:** “Can code reach PRODUCTION without passing code review?”  
Expected: No.

| Chip | Expected answer |
|---|---|
| What comes right after CI TESTS? | MERGE TO MAIN |
| Which steps come before STAGING? | Feature branch, Pull request, Code review, CI tests, Merge to main |
| Where does the loop back to the feature branch start? | Code review (changes requested) |
| Where does the workflow end? | PRODUCTION |

## D10. Krebs cycle (OpenStax) · SLOW, ~30 min

`data/demo_set/krebs_cycle_openstax.png` · expected quiz style: Cycle

*Extraction:* Fails: 77 junk parts from chemical formulas and about 31 minutes to extract on the M4. Do not use it live; use it only as a limitation example.

**Type yourself:** “If the α-ketoglutarate to succinyl CoA step were blocked, which intermediates could no longer be made from citrate?”  
Expected: Succinyl CoA, succinate, fumarate, malate, oxaloacetate.

| Chip | Expected answer |
|---|---|
| What does citrate turn into next? | Isocitrate |
| Is the citric acid cycle a closed cycle? | Yes |
| Which intermediates lie between isocitrate and succinyl CoA? | α-Ketoglutarate |
| How many steps from oxaloacetate back to oxaloacetate? | 8 |
