# Spec: Session history

Status: **built** (v0.4.0) · Owner: Krish Patel · Area: front end (`studylens/static/`) · Server changes: one
additive field (`version`) in `GET /api/health`, for the notes header

## 1. Problem

Today the Ask tab holds one diagram at a time. A new upload, a bundled sample or a page reload discards:
- the image;
- its scene graph, including any arrows the student fixed by hand;
- every question asked and every answer received.

A student working through a chapter asks several questions about several figures. They cannot look back at an
earlier answer, compare two figures, or return to a diagram without uploading it again. Going back costs the
whole wait again: about 20 s for a scene graph on a T4 (about 110 s on an M4), about 20 s for an explanation on
a T4 (about 60 s on an M4). Any manual graph fixes also have to be redone.

## 2. Goal

The app keeps a history of the session:
- each **diagram** uploaded, with its image and its graph;
- each **question** asked about it, with the answer exactly as it was shown.

The student can go back to any diagram or any answer in one click. Going back calls no model and takes no
waiting time. A diagram with its questions and answers, and a finished quiz, can be saved as study notes
(Markdown or PDF).

### Non-goals (v1)
- Accounts, syncing between devices, or sharing a history with someone else.
- Storing anything on the server. The server stays stateless (spec `phase3_final.md` §7).
- Keeping quiz attempts in history. A quiz that has been attempted can be saved as notes instead (§5.7), and is
  not stored.
- Saving the Evaluation tab.
- Re-running an old question against a newer graph automatically. The student can ask it again with one click
  (§5.3).

## 3. Users and stories

| # | As a … | I want to … | so that … |
|---|---|---|---|
| U1 | student | see the diagrams I worked on in this session, newest first | I can find the one I need |
| U2 | student | reopen a diagram with the graph as I left it, including my arrow fixes | I don't wait for extraction again or redo my fixes |
| U3 | student | reopen an earlier answer with its computed fact and clickable references | I can review it while studying |
| U4 | student | ask an old question again after fixing the graph | I can see how the fix changed the answer |
| U5 | student on a shared computer | delete one item or clear everything | the next person can't see my work |
| U6 | student | upload a figure I already worked on and reuse the stored graph | I skip the extraction wait |

## 4. Where the data lives (decision)

All history stays **in the browser**, in **IndexedDB**. Nothing new is sent to the server, and the server stores
nothing.

| Option | Survives reload | Holds images | Privacy | Choice |
|---|---|---|---|---|
| JavaScript memory only | no | yes | best (gone when the tab closes) | no: loses everything on reload, which is the main pain point |
| `sessionStorage` | yes, same tab only | no (strings only, about 5 MB) | good | no: base64 images fill it quickly |
| **IndexedDB, cleared when the browser closes** | **yes** | **yes (stores Blobs directly)** | stays on this device; gone after the browser closes; user can clear it | **yes** |
| Server database | yes | yes | worse; contradicts "never stored on the server" | no |

**Retention (decided): history is cleared when the browser closes.** IndexedDB itself is permanent, so the app
marks the browser session with a session cookie (`studylens_session`, no expiry date, `SameSite=Strict`,
`path=/`). On every page load:
- if the cookie is present, this browser session already started: keep the history (reloads and other tabs
  share it);
- if it is missing, the browser was closed since the last visit: delete the whole history, then set the cookie.

Session cookies are shared by all tabs and removed when the browser quits. One caveat, stated in the drawer's
footer: a browser set to "continue where you left off" may restore session cookies, and then the history
survives the restart. "Clear history" is always available.

Consequence: the README's "Data handling and privacy" section currently says the graph and OCR lines "disappear
on reload". It must be updated (§7).

## 5. Behaviour

### 5.1 What gets recorded

| Event | What is stored |
|---|---|
| Extraction finishes (`stage: "done"`) | a new **diagram** entry: the image, a thumbnail, the graph exactly as extracted, the OCR lines when present, the extraction time |
| The student edits the graph (adds or deletes an arrow) | the diagram's **current graph** is updated (debounced 500 ms). The extracted graph is kept unchanged as `graph_extracted`. |
| An explanation finishes (the `EX` result arrives) | a new **question** entry: the question, the multiple-choice options, the full `EX` result, and a **snapshot of the graph it was answered from** |
| "Compare with plain AI" finishes | the `E3`, `E2` and `E1` results are added to the same question entry |

Not stored:
- aborted requests;
- errors (the entry shows nothing rather than a failure);
- a diagram that was only previewed and never extracted.

A bundled sample is stored with its file name instead of its image, since the server can serve it again.

### 5.2 The history panel

- A **"History"** button in the header with a count badge opens a side drawer on the right. On narrow screens the
  drawer covers the page.
- **Diagram rows**, newest first. Each row shows:
  - the thumbnail;
  - a title: the diagram's OCR title line if there is one (the top-most, largest text line), else the file name,
    else "Pasted image";
  - the time;
  - "*N* parts · *M* arrows · *K* questions";
  - an "edited" tag if the graph was changed by hand.
- Clicking a diagram row expands it to show its **question rows**: the question text (one line, cut off with an
  ellipsis), a "computed" tag if a NetworkX fact was shown, and the time.
- Each row has a delete button (×) with a confirmation, so it can't be deleted by accident.
- The drawer's footer has **"Clear history"**, with a confirmation that says how many diagrams and questions will
  be deleted.
- The drawer can be used with the keyboard. The rows are buttons, and Esc closes the drawer.

### 5.3 Going back

**Opening a diagram row:**
- restores the image, the **current** graph (with the student's edits), the OCR lines and the suggestion chips;
- sets the extraction status to "Restored from history, not re-extracted", and turns "Extract graph" into
  "Re-extract".

**Opening a question row:**
- restores the image and the **graph snapshot from when the question was asked**;
- shows the stored answer in panel 3, exactly as it was rendered: the green computed fact and the explanation.
  The references are clickable and highlight on the restored graph. The comparison results are shown if they
  were stored.
- shows a banner above the answer: "From your history · asked 14:32 · the graph may have changed since". The
  banner has two buttons:
  - **"Ask again"** puts the question into the box and runs it against the current graph. This makes a new
    question entry; the old one is kept.
  - **"Use this graph"** makes the snapshot the diagram's current graph. Use it to undo later edits.

No model is called when restoring. References depend on the node ids in the graph snapshot, which is why each
question stores its own snapshot.

### 5.4 Uploading the same image again (U6)

Each image gets a SHA-256 hash with `crypto.subtle.digest`. If an uploaded image's hash matches a stored diagram,
the page says "You worked on this image before (12 Dec, 3 questions)" and offers two buttons:
- **"Open it"**: restore the diagram as in §5.3, with no extraction;
- **"Extract again"**: run a fresh extraction, which makes a new diagram entry.

Nothing happens automatically. The student chooses.

### 5.5 Limits and eviction (see also §5.6–5.7 for exports)

- At most **30 diagrams** or about **150 MB**, whichever comes first. Past either limit, the oldest diagram and
  its questions are removed, and the page says so: "Removed the oldest diagram from history (limit 30)".
- If the browser refuses to store more (`QuotaExceededError`), evict the oldest diagram and try once more. If it
  still fails, show "History is full; clear some items" and carry on without saving. The app never breaks
  because history failed.
- If IndexedDB isn't available (some private-browsing modes), history is kept in memory for the tab, and the
  drawer says "History will be lost when this tab closes".

### 5.6 Save as notes: a diagram with its questions

Each diagram row in the drawer, and the current diagram in panel 1, has **"Save notes"** with two choices:
**Markdown** and **PDF**. The notes are built in the browser from the stored entry; no request is made.

Notes header (both formats):
- title: the diagram's title, then "StudyLens notes";
- **`app_version`**: "StudyLens *version*" from `GET /api/health`, plus the extractor (e.g. `qwen2.5-vl-3b`)
  and the graph source (e.g. `dsg: PaddleOCR + arrow detector + …`, with "+ user-edited" when edited);
- the date and time the notes were saved.

Body:
1. the image (Markdown: embedded as a `data:` JPEG, longest side 1200 px, so the file is self-contained;
   PDF: the image as shown);
2. the scene graph: the parts, and the arrows as "A → B";
3. one section per question, oldest first: the question, the options if any, the green computed fact when
   present, the explanation with its reference numbers kept as `[n]`, and the reference list
   ("[n] Label — from the scene graph"). If "Compare with plain AI" was run, its three answers follow.

**PDF** is made with the browser's print engine: the notes open in a print-styled page and the print dialog
opens with "Save as PDF". This needs no new library and renders the image and text exactly. File names:
`studylens-notes-<title>-<yyyy-mm-dd>.md` / `.pdf`.

### 5.7 Save a quiz as notes (not stored)

Once at least one quiz question has been answered, the quiz panel shows **"Save quiz as notes"** (Markdown or
PDF). The notes have the same header as §5.6, then:
- the score so far ("4 / 6"), and which questions were not answered;
- each question with its options, **your answer**, the **correct answer**, ✓ or ✗, and the arrows that prove the
  key (the item's evidence, as "A → B").

The quiz is **not** written to history: once the page moves on (new quiz, new diagram, reload), the attempt is
gone unless it was saved.

## 6. Data model (IndexedDB database `studylens`, version 1)

```text
diagrams  (keyPath "id", index "created", index "hash")
  id               string   uuid
  created          number   ms since epoch
  updated          number
  hash             string   sha-256 hex of the image bytes
  title            string
  source_kind      "upload" | "paste" | "drop" | "sample"
  sample_file      string | null          (bundled sample: name only, no image blob)
  image            Blob | null
  image_type       string                 (mime type; HEIC shows a placeholder thumbnail)
  thumb            Blob                   (JPEG, longest side 160 px)
  graph_extracted  object                 (as returned by /api/extract_stream)
  graph            object                 (current, with the student's edits)
  edited           boolean
  ocr_lines        array | null
  extract_s        number | null
  n_questions      number

questions  (keyPath "id", index "diagram_id", index "created")
  id          string   uuid
  diagram_id  string
  created     number
  question    string
  choices     string[]
  graph       object   snapshot the answer was computed from
  ex          object   the EX result exactly as received (text, references, query, checks, total_s)
  compare     object | null   {E3, E2, E1} results when "Compare with plain AI" ran
  app_version string   "StudyLens <version>" at the time of the answer (also printed in the notes)
```

Deleting a diagram also deletes its questions, in one transaction.

## 7. Implementation outline

The work is in the front end, in a new file `studylens/static/history.js` loaded before `app.js` (storage) and
`studylens/static/notes.js` (Markdown and print builders). The server only adds `version` to `/api/health`. It
exposes a small API: `History.addDiagram`, `updateGraph`, `addQuestion`, `addCompare`, `list`, `get`,
`remove`, `clear` and `findByHash`. `app.js` is hooked in at five places:

| Hook in `app.js` | Change |
|---|---|
| `extractGraph()`, on `done` | `addDiagram(...)`; remember `currentDiagramId` |
| `markEdited()` | `updateGraph(currentDiagramId, graph)` (debounced) |
| `renderResult("EX", r)`, when the result is not an error | `addQuestion(...)` with `structuredClone(graph)` |
| the compare button handler, after `runPipelines` | `addCompare(questionId, results)` |
| `loadImage()` | compute the hash; offer §5.4 when it matches |

New UI: the header button, the drawer, the restore banner, and about 60 lines of CSS. `loadImage` is split so
that a restore can set the image and graph without resetting them.

**Docs to update:**
- README "Data handling and privacy": history is stored only in this browser (IndexedDB), never on the server,
  and can be cleared from the History panel.
- The hint under the upload buttons: say the same in one line.

## 8. Acceptance criteria and tests

**Done when:**
1. After extracting 2 diagrams and asking 3 questions, then reloading the page, the drawer lists 2 diagrams and
   3 questions.
2. Opening a question restores its answer identically: the same text and the same references. Clicking each
   reference highlights the same part or arrow as before. **The network tab shows no request.**
3. An arrow fixed by hand is still fixed after a reload and a restore. The old question's snapshot keeps the
   pre-fix graph. "Ask again" makes a new entry against the fixed graph.
4. Uploading the same image again offers "Open it", and "Open it" makes no extraction request.
5. "Clear history" leaves IndexedDB empty, which can be checked in DevTools → Application.
6. A 31st diagram evicts the oldest one and shows a notice.
7. Without IndexedDB (a mocked failure), the app works and keeps history in memory.
8. The only server change is `version` in `/api/health`, and all `pytest` tests pass.
9. Closing the browser (simulated by deleting the session cookie and reloading) empties the history; a plain
   reload keeps it.
10. "Save notes → Markdown" downloads a self-contained `.md` whose header has the app version, extractor and graph
    source, and whose body has the image, graph and every question. "PDF" opens the print dialog on the same
    content.
11. After answering one quiz question, "Save quiz as notes" exports the score and each answered item; nothing
    quiz-related is written to IndexedDB.

**Tests:**
- There's no JavaScript test framework in the repo. `scripts/check_history.py` (Playwright + Chrome) covers
  criteria 1–7 and 9–11. It needs a server **with the model**, because only real explanations are recorded
  (the annotation backend writes none). `pytest` covers criterion 8 (the `version` field and script order).
- Unit-test the storage module's eviction and hash lookup through the same script, using `page.evaluate`.

## 9. Decisions (were open questions)

1. **How long to keep it:** cleared when the browser closes (§4), with the 30-diagram cap and "Clear history".
2. **Save as notes:** yes, Markdown and PDF, for a diagram with its questions (§5.6).
3. **Quiz:** not stored in history; once attempted it can be saved as notes, Markdown or PDF (§5.7).
4. **Versions:** `app_version` goes in the header of every saved note (§5.6), instead of a warning on restore.

## 10. Effort and timing

| Part | Estimate |
|---|---|
| Storage module (IndexedDB, eviction, memory fallback) | 1.5 h |
| Hooks in `app.js` and the restore paths | 1.5 h |
| Drawer, banner and CSS | 1.5 h |
| Same-image detection (§5.4) | 0.5 h |
| Browser-session clearing (§4) | 0.25 h |
| Notes: Markdown and print-to-PDF for diagrams (§5.6) and quizzes (§5.7) | 1.5 h |
| Playwright check, README update | 1 h |
| **Total** | **about 8 h** |

Risk to the evaluated system: **none**. History doesn't change extraction, answers or any number in
`docs/evaluation.md`. It changes the demo only if it is shown in the demo.
