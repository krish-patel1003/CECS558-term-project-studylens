# Demo set

Real figures that StudyLens handles well, chosen from a test set of 9 university-level diagrams
(`data/demo_krish/diagram_test_set_2`, not committed). They're listed first in the app's
**"…or pick a bundled sample"** menu, under *Demo set (real figures)*. The suggestion chips are questions
that were checked to give a computed fact (the green box) on the extracted graph.

Checked on `main` (arrow detector + grouping model + Qwen2.5-VL-3B on an M4 Mac), 2026-12-16.
Times are extraction on that Mac. Answers marked "fact" come from the graph, not the model.

## 1. Microservices: Google *Online Boutique* (best real-figure demo)

`microservices_online_boutique.png`, about 25–40 s to extract: **12/12 parts**, 14 arrows, **13 of the 16 real arrows right**.

What extraction gets wrong, which makes a good "fix the graph" moment:

| Arrow | Extracted | Fix in the arrow list |
|---|---|---|
| payment → email | wrong (should be checkout → email, which is also found) | ✕ delete it |
| checkout → payment | missing | add checkout → payment |
| frontend → ad, checkout → cart | missing | add (optional) |

| Question (chip) | Fact before the fix | After the fix |
|---|---|---|
| Is there a path from loadgenerator to Redis cache? | Yes: loadgenerator → frontend → cart → Redis cache | same |
| What does checkout point to? | shipping, currency, email, productcatalog | + payment, cart |
| Which entities have no incoming arrows? | loadgenerator **and payment** (the visible error) | loadgenerator only |
| Which entities lead to Redis cache, directly or indirectly? | loadgenerator, frontend, cart | + checkout |
| What points to payment? | none found (it won't guess) | checkout |

How to show it on camera: ask "Which entities have no incoming arrows?", and the answer says *payment*,
which is clearly wrong for a payment service. Delete payment → email and add checkout → payment, then
ask again: now only loadgenerator. That shows the answers follow the graph you can see and fix.

The quiz is worded for a **System** (single point of failure, "if X went down…").

## 2. Food chain with reversed arrows (the key moment)

`food_chain_reversed.png` (the same file as `data/counterfactual/cf_01_all_reversed.png`), about 2 s to
extract: 5 parts, 4 arrows, all right.

| Question | Answer |
|---|---|
| What eats the grasshopper? | fact: **Grass** (Grasshopper → Grass as drawn). Qwen parses this question, so it takes about 40 s. Compare with plain AI: E2 answers Frog and Snake from memory. |
| Is there an arrow from Grass to Grasshopper? | fact: No, the arrow goes the other way (Grasshopper → Grass). Instant. |
| Which entities have no incoming arrows? | fact: Hawk. Instant. |

Point at the green fact and the comparison, not the explanation paragraph: the 3B model's wording can
drift back to the textbook answer.

## 3. Git CI/CD workflow (whiteboard drawing)

`git_cicd_whiteboard.png` (a drawn stand-in, marker style), about 15–20 s: **the whole chain of arrows is right**
(FEATURE → PULL → REVIEW → CI TESTS → MERGE TO MAIN → STAGING → PRODUCTION, plus CODE → FEATURE for
"changes requested").
Caveat: labels written over two lines become two parts ("FEATURE" + "BRANCH", "PULL" + "REQUEST",
"CODE" + "REVIEW"). Parts can't be merged in the app, so ask about the one-line labels.

| Question (chip) | Fact |
|---|---|
| Is there a path from FEATURE to PRODUCTION? | Yes, the full 7-step route |
| What comes right after CI TESTS? | MERGE TO MAIN |
| Is there a path from PRODUCTION to FEATURE? | No |
| Which entities lead to STAGING, directly or indirectly? | FEATURE, PULL, CODE, CI TESTS, REVIEW, MERGE TO MAIN |

## 4. Renin–angiotensin–aldosterone system (OpenStax A&P)

`raas_openstax.png`, about 27 s: 17 parts, 9 arrows. **The core chain is right:** Angiotensin I →
Enzyme reaction → Angiotensin II → Adrenal cortex → Aldosterone. The long captions stay as parts, and
some side arrows are wrong, so keep to the chain.

| Question (chip) | Fact |
|---|---|
| Is there a path from Angiotensin I to Aldosterone? | Yes, the 4-arrow route above |
| What points to Aldosterone? | Adrenal cortex to secrete |
| Is there a path from Aldosterone to Angiotensin I? | No |

## Weaker figures (also in the menu, for limitations or fixing arrows by hand)

All ten figures are in the menu. Each one's suggestion chips, the question left out to type on camera,
and the expected answers are in `reports/final/video_script.md` (section "Demo set"), generated from
`manifest.json`. These ones extract poorly on `main`:

| Figure | What happened |
|---|---|
| Process states (Wikipedia) | 5 arrows found, 2 right (Running → Waiting, Waiting → Swapped out and waiting); caption boxes became parts |
| Compiler pipeline (slide) | 6 arrows, only AST → Semantic analysis on the main chain; the rest attach to the symbol table or point backwards |
| MAPK pathway | MEK → MAPK right, but MAPK → MEK and RAS → EGFR also appear (reversed); EGFR → GRB2 → SOS is drawn by docking shapes, not arrows |
| Nitrogen cycle (full colour) | 2 arrows found: process names on the arrows became parts |
| Krebs cycle (OpenStax) | 77 junk parts from chemical formulas, **31 minutes** to extract. Never use it live. |
| Git CI/CD (tilted photo) | one arrow fewer than the flat drawing (FEATURE BRANCH → PULL) |

## Sources and licences

| File | Source | Licence |
|---|---|---|
| microservices_online_boutique.png | github.com/GoogleCloudPlatform/microservices-demo (docs/img) | Apache 2.0 |
| raas_openstax.png | OpenStax *Anatomy & Physiology*, via commons.wikimedia.org/wiki/File:2626_Renin_Aldosterone_Angiotensin.jpg | CC BY 3.0 (OpenStax) |
| git_cicd_whiteboard.png, git_cicd_whiteboard_photo.png, compiler_pipeline.png | drawn for this project | — |
| process_states.png | commons.wikimedia.org/wiki/File:Process_states.svg | Public domain |
| krebs_cycle_openstax.png | OpenStax *Anatomy & Physiology*, via commons.wikimedia.org/wiki/File:2507_The_Krebs_Cycle.jpg | CC BY 3.0 |
| mapk_pathway.png | commons.wikimedia.org/wiki/File:MAPKpathway_diagram.svg | CC BY-SA 4.0 |
| nitrogen_cycle.png | commons.wikimedia.org/wiki/File:Nitrogen_Cycle.svg | CC BY-SA 3.0 |
| food_chain_reversed.png | generated by `scripts/make_counterfactual.py` | project |
