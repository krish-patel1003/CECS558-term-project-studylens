# Pitch video script

Generated from the speaker notes in `slides.html` (`build_slides.py`). Times are the budget per segment;
the hard limit is 10:00. The demo is recorded separately and spliced in after slide 5.
**Total budget: 9:47** (spec target 9:30, leaving a 30 s margin).


## 1. StudyLens  (0:17)

Hi, I'm Krish Patel. I built StudyLens by myself for this course. It's a study tool that answers questions about a diagram you give it, and it shows you which parts of the diagram each answer comes from, so you can check it.

## 2. AI reads the labels and guesses the arrows  (0:53)

When you give a diagram to an AI model, it reads the labels well, but it often gets the arrows wrong. A 2025 study of nine vision-language models found they recognised the parts of a diagram 87.5 percent of the time, but the arrows between them only 58.9 percent of the time. In my own test, with the arrows of well-known diagrams reversed, the plain model still gave the textbook answer 80 percent of the time. Here is a real case. This is the architecture of an online shop, with an arrow for every call one service makes to another. I asked a plain vision model which services checkout calls. It said payment and email. The figure shows six: payment, email, shipping, currency, cart and the product catalog. A student can't tell, because the answer sounds right.

## 3. Students studying diagrams alone, and their TAs  (0:27)

StudyLens is mainly for students in courses with a lot of diagrams, like intro biology or computer science, who study on their own. Almost all of them already use AI to study, and about half worry that it makes things up. It's also for TAs and instructors, who want practice questions built from their own figures, and for education platforms that need to turn a figure into structured data.

## 4. A checkable middle step: the scene graph  (0:40)

The idea is to add a step in the middle that you can see and check. StudyLens turns the figure into a scene graph, which is the list of parts and the arrows between them, drawn on top of the image. If an arrow is wrong, you fix it with two clicks. Questions about structure, like what feeds into a part, are answered by a query on the graph, so they are never guessed. The language model only writes the explanation, and every part it mentions links back to the figure. The quiz works the same way: its answer key comes from the graph.

## 5. Learned models perceive; code decides  (0:37)

Inside, AI models handle the reading, and plain code makes the decisions. PaddleOCR reads the text and where it sits. A small model I trained groups the lines of text into part labels. An arrow detector I trained finds each arrow and its head, and simple code attaches both ends to the nearest parts. Qwen, a three-billion-parameter vision-language model, only finds parts that have no box around them and writes the explanations. Answers and quiz keys come from a graph library called NetworkX, so the model never makes up an answer. Let me show you the app.

## 6. Upload → graph → fix → ask → compare → quiz  (3:15)

DEMO VIDEO: reports/final/studylens_app_demo.mp4 (3:09, silent). Splice it in here and talk over it. The model waits are sped up; say so once.

1. (0:00–0:10) Landing page. Say: “This is StudyLens running on my laptop with the real model. I'll try it on three real figures from three different subjects: physiology, cell biology and computer science. The waits for the model are sped up in this video.”

2. (0:10–0:45) Physiology figure is pasted in and extracted, then asked “Is there a path from Angiotensin I to Aldosterone?” Say: “First, a figure from a physiology textbook about how the body controls blood pressure. I paste it in, and StudyLens finds the parts and the arrows and draws them on the image. I ask whether there is a path from the first hormone in the chain to the last one. The green box is the answer computed from the graph, and it lists every step of the path. When I click a part in the explanation, it lights up on the figure.”

3. (0:45–0:55) Compare with plain AI. Say: “Here I run the same question through the plain model. It also says yes this time, but it can't show which arrows its answer is based on.”

4. (0:55–1:25) MAPK figure is dropped in; the backwards arrow MAPK → MEK is deleted; then “Which proteins are upstream of MAPK?” Say: “Next, a cell biology figure that shows how a signal travels from the cell surface to the nucleus. I drag it in. The detector read one arrow backwards, so I delete it. Now when I ask which proteins come before MAPK, the answer is computed from my corrected graph.”

5. (1:25–1:55) Online Boutique microservices from the menu; “Which entities have no incoming arrows?”; payment → email removed, checkout → payment added; asked again. Say: “The last figure is a computer science one, a microservices architecture. I ask which services have no incoming arrows. It says loadgenerator and payment, but that's wrong, because checkout calls payment. One arrow was read the wrong way. I remove it, add the right one, and ask again. Now the answer is only loadgenerator.”

6. (1:55–2:35) Quiz. Say: “Now the quiz. It noticed this is a system diagram, so the questions are about services and requests. The answer key comes from the graph, not from the model. When I pick a wrong answer, it shows the arrows that prove the right one. I can save the quiz as notes.”

7. (2:35–2:55) History. Say: “Everything I did is saved in my browser's history. I can open the first figure again, and its answer comes back right away, without running the model.”

8. (2:55–3:10) Evaluation tab. Say: “The app also shows my evaluation results, which I'll go through next.”

## 7. Same questions, four conditions, paired tests  (0:40)

To measure this, I asked every system the same questions: the plain vision model, StudyLens, and StudyLens given the correct graph, which shows the best it could do. The biggest change in this phase was a trained arrow detector, which replaced the model's own list of arrows. On my synthetic diagrams, arrow F1 went from 0.61 to 0.94. On textbook figures it had never seen, the share of cited arrows that really exist went from 37 to 77 percent. Real figures are still hard: end-to-end arrow F1 there is only 0.35, mostly because one end of many arrows isn't matched to a part.

## 8. Following the figure, not the textbook  (0:38)

On the synthetic questions, StudyLens was right 83 percent of the time, against 50 percent for the plain model, and every one of its remaining errors came from reading the diagram, not from reasoning. The chart on the right matters most. These are familiar processes with every arrow reversed. The plain model falls from 89 percent to 11, because it answers with the textbook instead of the figure. StudyLens stays at 99 percent when it trusts the graph's “no arrow” answers. It was right where the plain model was wrong 111 times, and never the other way around.

## 9. Freemium for students, licences for courses  (0:38)

Students would get a free tier and a paid plan at about four dollars a month, close to Khanmigo. With the GPU times I measured, a paying student costs about a dollar sixty-three a month to serve, a 59 percent margin. A real product needs a commercially licensed model, which costs more, but explanations take 84 percent of GPU time, so batching and writing explanations only on request keeps the margin at 49 percent. I would start with one course, then sell department licences. Free assistants can't show which arrow an answer came from, and that is the advantage.

## 10. Stateless servers, a GPU queue, linear scaling  (0:38)

The server doesn't store anything. Images are processed in memory, and the graph and history stay in the browser, so servers can be added freely. In a load test, one server process handled about 200 requests a second with no errors. The only bottleneck is the GPU. A new diagram takes about 20 seconds on a T4, and a simulation based on my measurements puts one T4 at about 100 students at peak hours. The current model and dataset are non-commercial, so a launch means a licensed model and retraining on synthetic data; I've already built the data generator.

## 11. Where it still fails, and why  (0:27)

I went through all 85 failures by hand. About half are a routing problem: the graph correctly says there is no arrow, but the image model is allowed to answer anyway, from memory. Every arrow the detector missed crosses another arrow. On real textbook pages, arrow extraction is still the weak point. My test diagrams are also cleaner than real pages, and I haven't tested it with students yet.

## 12. From prototype to a course pilot  (0:27)

The first fix is to trust the graph when the detector is confident there is no arrow, which removes about half the failures. After that, I would improve crossing arrows, read labels on arrows such as yes and no in flowcharts, and accept PDFs. A product needs a licensed model and detectors retrained on synthetic data. To validate it, I would run a pilot in one course with an instructor.

## 13. Structure you can see, answers you can check  (0:10)

So, StudyLens turns a diagram into a graph you can see and correct, and every answer it gives can be checked against the figure. Thank you.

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
