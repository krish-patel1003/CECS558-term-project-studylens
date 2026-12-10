# Pitch video script

Generated from the speaker notes in `slides.html` (`build_slides.py`). Times are the budget per segment;
the hard limit is 10:00. The demo is recorded separately and spliced in after slide 5.
**Total budget: 8:55** (spec target 9:30, leaving a 30 s margin).


## 1. StudyLens

is its speaker script (start with "[m:ss]" for the time budget). --> <style> @page { size: 13.333in 7.5in; margin: 0; } :root { --ink:#14213d; --ink2:#4a5568; --amber:#f79009; --blue:#257de0; --paper:#ffffff; --mist:#f1f4f9; --line:#d9dee8; } * { box-sizing: border-box; } body { margin: 0; font-family: Calibri, Arial, sans-serif; color: var(--ink); } .slide { width: 13.333in; height: 7.5in; position: relative; overflow: hidden; page-break-after: always; background: var(--paper); padding: 0.55in 0.7in 0.5in; } .slide.dark { background: var(--ink); color: #fff; } h1 { font-family: Cambria, Georgia, serif; font-size: 34pt; margin: 0 0 0.18in; line-height: 1.08; } h2 { font-family: Cambria, Georgia, serif; font-size: 20pt; margin: 0 0 0.08in; } p, li { font-size: 16pt; line-height: 1.3; margin: 0 0 0.08in; } ul { margin: 0; padding-left: 0.3in; } .muted { color: var(--ink2); } .dark .muted { color: #b8c2d6; } .kicker { font-size: 13pt; letter-spacing: 0.12em; text-transform: uppercase; color: var(--amber); font-weight: bold; margin-bottom: 0.08in; } .foot { position: absolute; left: 0.7in; right: 0.7in; bottom: 0.25in; font-size: 10.5pt; color: var(--ink2); display: flex; justify-content: space-between; } .dark .foot { color: #8f9bb3; } .cols { display: flex; gap: 0.4in; align-items: flex-start; } .card { background: var(--mist); border-radius: 14px; padding: 0.22in 0.26in; } .dark .card { background: #1f2f52; } .stat { font-family: Cambria, Georgia, serif; font-size: 54pt; font-weight: bold; line-height: 1; color: var(--ink); } .stat.amber { color: var(--amber); } .stat.blue { color: var(--blue); } .dark .stat { color: #fff; } .statlab { font-size: 14pt; color: var(--ink2); margin-top: 0.06in; line-height: 1.25; } .dark .statlab { color: #c9d2e3; } .frame { border: 3px solid var(--amber); border-radius: 14px; padding: 4px; background: #fff; } .frame img { display: block; width: 100%; border-radius: 9px; } .frame.crop { height: 3.05in; overflow: hidden; } .frame.crop img { height: 100%; object-fit: cover; object-position: top left; } .card { flex: 1 1 0; } img.fig { display: block; max-width: 100%; } .chip { display: inline-block; background: #fff4e5; color: #9a5800; border-radius: 999px; padding: 2px 12px; font-size: 13pt; font-weight: bold; margin: 0 6px 6px 0; } .flow { display: flex; align-items: center; gap: 0.12in; margin: 0.15in 0 0.25in; } .step { flex: 1; background: var(--mist); border-radius: 14px; padding: 0.16in 0.18in; min-height: 1.45in; } .step b { display: block; font-size: 17pt; margin-bottom: 4px; } .step span { font-size: 13.5pt; color: var(--ink2); line-height: 1.25; display: block; } .step .n { display: inline-block; width: 30px; height: 30px; border-radius: 50%; background: var(--amber); color: #fff; font-weight: bold; text-align: center; line-height: 30px; font-size: 14pt; margin-bottom: 6px; } .arrow { font-size: 26pt; color: var(--amber); font-weight: bold; } table { border-collapse: collapse; width: 100%; font-size: 15pt; } th, td { text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--line); } th { color: var(--ink2); font-weight: normal; font-size: 13pt; } td.n { text-align: right; } tr.hl td { font-weight: bold; } .tag { font-size: 12pt; font-weight: bold; border-radius: 6px; padding: 1px 8px; } .ai { background: #d9ead3; } .det { background: #dbe7fb; } aside.notes { display: none; } </style> </head> <body> <!-- 1 --> <section class="slide dark"> <div style="margin-top:0.9in" class="kicker">CECS 458/558 · Final pitch</div> <h1 style="font-size:58pt">StudyLens</h1> <p style="font-size:26pt; margin-top:0.1in">Answers about <i>your</i> diagram that you can check</p> <div class="cols" style="margin-top:0.7in"> <div class="card" style="flex:1"><div class="stat" style="color:var(--amber)">98.9%</div><div class="statlab">right on diagrams whose arrows contradict the textbook (plain AI: 11.0%)</div></div> <div class="card" style="flex:1"><div class="stat">0</div><div class="statlab">invented parts on 100 unseen textbook figures (plain AI's own boxes: 18)</div></div> <div class="card" style="flex:1"><div class="stat">$1.63</div><div class="statlab">cost per paying student-month; 59% margin at $4</div></div> </div> <div class="foot"><span>Krish Patel · sole team member</span><span>github.com/krish-patel1003/CECS558-term-project-studylens</span></div> <aside class="notes">[0:15] Hi, I'm Krish Patel, and I built StudyLens on my own for this course. StudyLens gives students answers about their own diagrams that they can check. Three numbers to remember, and I'll show where each one comes from.

## 2. AI reads the labels and guesses the arrows  (0:35)

The problem. Vision-language models read the labels in a diagram almost perfectly, but they get the arrows wrong. Across nine models, entities were recognised 87 percent of the time and relations only 59. Worse, they answer from memory. In my counterfactual test, where I reversed the arrows in well-known diagrams, the plain model gave the textbook answer 80 percent of the time. Asked what eats the grasshopper, it said frog and snake on every version, even when the figure showed nothing does. Students can't see that happening, because the answer sounds right.

## 3. Students studying diagrams alone, and their TAs  (0:20)

Who is it for? First, students in diagram-heavy courses who study alone, and almost all of them already use AI. Second, TAs and instructors, who want answers and practice questions that follow their own figures. Third, platforms that need a checkable diagram-to-graph step.

## 4. A checkable middle step: the scene graph  (0:35)

The solution is a visible, checkable middle step. You upload a figure, and StudyLens builds a scene graph: the parts and the directed arrows, drawn over the image. If an arrow is wrong, you fix it in two clicks. Then you ask anything. Structural facts are computed from the graph, the model writes the explanation, and every part it mentions is a reference you can click to see on the figure. Finally, a quiz whose answer key also comes from the graph.

## 5. Learned models perceive; code decides  (0:40)

Under the hood, learned models do perception and deterministic code makes the decisions. PaddleOCR reads the text. A small learned model groups text lines into part labels. A Mask R-CNN arrow detector, which I trained on AI2D plus synthetic flowcharts, finds each arrow and its head, and a linker with no AI attaches the ends to parts. Qwen 2.5 VL, a 3-billion-parameter vision-language model, only locates parts without outlines and writes explanations. Answers, quiz keys and references come from NetworkX. The model never invents a coordinate or an answer key. Now let me show it running.

## 6. Upload → graph → fix → ask → compare → quiz  (3:00)

DEMO (recorded separately and spliced in). 1) Upload an unfamiliar diagram (not a bundled sample); show the progress bar and the extracted graph; caption the wait (“sped up”). 2) Fix one arrow: delete or add it in the arrow list and show the overlay update. 3) Ask a structural question; show the green computed fact, click a part reference (spotlight) and a flow reference (animated arrows). 4) Key moment: upload data/counterfactual/cf_01_all_reversed.png (the reversed food chain), ask “What eats the grasshopper?”, open “Compare with plain AI”: E2 answers Frog and Snake from memory, E3 answers from the drawn arrows. 5) Click “Make a quiz”, answer two questions, show the proving arrows animate and the score.

## 7. Same questions, four conditions, paired tests  (0:45)

How I measured it. Every condition answers the same questions: the plain model alone, StudyLens, StudyLens on the true graph as an upper bound, and the model boxing its own answer. I report bootstrap confidence intervals and paired McNemar tests, and I froze the system before the final runs. The biggest Phase 3 change was graph detection: a trained arrow detector replaced the model's arrow list. Arrow F1 on the pilot went from 0.61 to 0.94, and on unseen textbook figures the share of cited arrows that are real went from 37 to 77 percent. I'll be honest that on real figures the end-to-end F1 is still 0.35, because only half the arrows have both of their parts found.

## 8. Following the figure, not the textbook  (0:45)

The results. On the synthetic pilot, StudyLens gets 83 percent against 50 for the plain model, and every remaining error is an extraction error, not a reasoning error. The key result is on the right: diagrams of well-known processes with the arrows reversed. The plain model drops from 89 to 11 percent because it answers from memory. StudyLens stays at 99 percent when it keeps the graph's "no arrow" answers. It beats the plain model on 111 questions and loses on none.

## 9. Freemium for students, licences for courses  (0:40)

The business. Students get a freemium plan at about four dollars a month, close to Khanmigo. Using measured GPU times, a paying student costs a dollar sixty-three a month with the current model, a 59 percent margin. A product needs a commercially licensed 7-billion-parameter model. Served naively it loses money, but with batching and explanations on request it keeps a 49 percent margin, because explanations are 84 percent of GPU time. The path to market is intro courses, then a pilot with one instructor, then department licences inside the LMS, and an extraction API. The edge over free assistants is checkability and following the instructor's figure.

## 10. Stateless servers, a GPU queue, linear scaling  (0:30)

Scaling. The server keeps no state. Images are processed in memory and the graph lives in the browser, so API servers scale horizontally, and one process handled about 200 requests a second with no errors. Only model calls queue for the GPU. A new diagram takes 20 seconds on a T4, and a simulation driven by the measured times puts one T4 at about 100 peak-hour students. Both the model and the dataset are non-commercial, so launch means a licensed model and retraining on synthetic data, and I've already built that generator.

## 11. Where it still fails, and why  (0:30)

Limitations. I reviewed every one of the 85 failures by hand. Half are routing: the graph correctly says there is no arrow, and the policy lets the image model answer anyway. Every missed arrow crosses another arrow. On real textbook figures, arrow extraction is still weak, and my highlights trail the model's own boxes slightly. The test diagrams are cleaner than real pages, and there is no user study yet.

## 12. From prototype to a course pilot  (0:25)

Next. In the short term: keep the graph's "no arrow" answer when the detector is confident, which removes half the failures, improve recall on crossing arrows, and add PDF input. For a commercial product: a licensed model with batched serving, and detectors retrained on synthetic data. And to validate it: a pilot in one course with an instructor, human-rated explanations, and LMS integration.

## 13. Structure you can see, answers you can check  (0:10)

To sum up: StudyLens makes the structure of a diagram visible and its answers checkable. Every number in this video is linked from the README's grader checklist to the script that produced it. Thank you.
