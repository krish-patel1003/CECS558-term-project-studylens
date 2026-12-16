"""Browser check for the session history and notes (docs/specs/session_history.md §8).

Needs a running server WITH the model (explanations are what gets recorded), e.g.
    EXTRACTOR_BACKEND=qwen python -m uvicorn studylens.app:app --port 8000
and Playwright with Chrome:  pip install playwright   (uses the installed Google Chrome)
Run from the repo root:      python scripts/check_history.py <output-folder>
Takes about 2 minutes on an M4. Prints one line per acceptance criterion; screenshots, the notes and
result.json go to the output folder.
"""
import json, re, sys, time
from playwright.sync_api import sync_playwright
import os
OUT = sys.argv[1] if len(sys.argv) > 1 else "check_history_out"; os.makedirs(OUT, exist_ok=True); BASE = "http://localhost:8000"
A = "data/counterfactual/cf_01_all_reversed.png"; B = "data/demo_inputs/water_cycle.gif"
res = {}
def log(k, v): res[k] = v; print(f"{k}: {v}", flush=True)

with sync_playwright() as p:
    br = p.chromium.launch(channel="chrome")
    ctx = br.new_context(viewport={"width": 1350, "height": 950}, accept_downloads=True)
    pg = ctx.new_page(); errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.on("console", lambda m: errs.append("console: " + m.text) if m.type == "error" else None)
    pg.on("dialog", lambda d: d.accept())
    pg.goto(BASE); pg.wait_for_timeout(1500)
    count = lambda: pg.inner_text("#histCount")

    def extract(path):
        pg.set_input_files("#file", path); pg.wait_for_timeout(300)
        pg.click("#extractBtn"); pg.wait_for_function("document.getElementById('extractBtn').textContent === 'Re-extract'", timeout=300000)
        pg.wait_for_function("!document.getElementById('notesRow').hidden", timeout=20000)

    def ask(q):
        pg.fill("#q", q); pg.click("#askBtn")
        pg.wait_for_function("!document.getElementById('askBtn').disabled", timeout=400000)
        pg.wait_for_timeout(800)

    extract(A); log("1 after extracting A, history count", count())
    t = time.time(); ask("What eats the grasshopper?"); log("2 real answer A took s", round(time.time() - t))
    log("2 answer A text", pg.inner_text("#exAnswer")[:160].replace("\n", " "))
    pg.click("#compareBox summary"); t = time.time(); pg.click("#compareBtn")
    pg.wait_for_function("!document.getElementById('compareBtn').disabled", timeout=600000); log("3 compare took s", round(time.time() - t))
    # edit the graph: delete the first arrow -> stored diagram updated, the question's snapshot not
    pg.click("#edges li button"); pg.wait_for_timeout(1200)
    extract(B); ask("What comes after evaporation?")
    log("4 count before reload", count())

    # ---- reload keeps the history (same browser session)
    pg.reload(); pg.wait_for_timeout(1500); log("5 count after reload", count())
    pg.click("#histBtn"); pg.wait_for_timeout(500)
    while pg.query_selector("[data-exp][aria-expanded=false]"): pg.click("[data-exp][aria-expanded=false]"); pg.wait_for_timeout(300)
    pg.screenshot(path=f"{OUT}/drawer.png")
    log("5 drawer text", pg.inner_text("#histList").replace("\n", " | ")[:400])

    # ---- open question A: no network request, banner, references clickable
    reqs = []; pg.on("request", lambda r: reqs.append(r.url) if "/api/" in r.url else None)
    qbtn = [b for b in pg.query_selector_all(".hqopen") if "grasshopper" in b.inner_text()][0]
    qbtn.click(); pg.wait_for_timeout(1500)
    log("6 api requests during restore", [u for u in reqs])
    log("6 banner", pg.inner_text("#histBanner").replace("\n", " "))
    log("6 restored answer starts", pg.inner_text("#exAnswer")[:120].replace("\n", " "))
    log("6 graph arrows shown (snapshot, expect 4)", len(pg.query_selector_all("#edges li")))
    log("6 compare restored", pg.inner_text("#pipes")[:200].replace("\n", " ") if pg.query_selector("#pipes") else None)
    if pg.query_selector(".reflist .ref"): pg.click(".reflist .ref"); pg.wait_for_timeout(600)
    pg.screenshot(path=f"{OUT}/restored_question.png", full_page=False)
    pg.evaluate("document.getElementById('answerPanel').scrollIntoView()"); pg.screenshot(path=f"{OUT}/restored_answer.png")
    pg.click("#hbUse"); pg.wait_for_timeout(500); log("6 after 'Use this graph'", pg.inner_text("#status"))

    # ---- notes (diagram A): Markdown download, and the PDF rendering
    with pg.expect_download() as dl: pg.click("#notesMd")
    md_path = f"{OUT}/" + dl.value.suggested_filename; dl.value.save_as(md_path)
    md = open(md_path).read()
    log("7 md file", dl.value.suggested_filename)
    log("7 md header", md.split("\n\n")[0:2])
    log("7 md has image / arrows / question / compare", ["data:image/jpeg" in md, "→" in md, "grasshopper" in md.lower(), "E2, image only" in md])
    html = pg.evaluate("""async () => { const id = cur.diagramId; const d = await SLHistory.getDiagram(id);
        const doc = await SLNotes.diagramDoc(d, await SLHistory.questionsOf(id), noteMeta(), await blobOf(d)); return SLNotes.toHTML(doc); }""")
    p2 = ctx.new_page(); p2.set_content(html); p2.wait_for_timeout(500); p2.pdf(path=f"{OUT}/notes_preview.pdf"); p2.screenshot(path=f"{OUT}/notes_preview.png", full_page=True); p2.close()
    pg.click("#notesPdf"); pg.wait_for_timeout(800)
    log("7 pdf print iframe title", pg.evaluate("[...document.querySelectorAll('iframe')].map(f => f.contentDocument?.title)"))

    # ---- same image again: offer, then open without extraction
    reqs.clear(); pg.set_input_files("#file", A); pg.wait_for_timeout(1200)
    log("8 offer", pg.inner_text("#histOffer").replace("\n", " ") if pg.is_visible("#histOffer") else "NOT SHOWN")
    pg.click("#hoOpen"); pg.wait_for_timeout(1000)
    log("8 requests after Open it", [u for u in reqs if "extract" in u])

    # ---- quiz: attempt one, save notes; nothing stored
    pg.click("#quizBtn"); pg.wait_for_selector(".qzopt"); log("9 save visible before answering", pg.is_visible("#quizSave"))
    pg.click(".qzopt"); pg.wait_for_timeout(300); log("9 save visible after one answer", pg.is_visible("#quizSave"))
    with pg.expect_download() as dl: pg.click("#quizMd")
    qmd = open(dl.value.path()).read(); log("9 quiz md", dl.value.suggested_filename); log("9 quiz md head", qmd[:600])
    log("9 IndexedDB stores", pg.evaluate("new Promise(ok => { const r = indexedDB.open('studylens'); r.onsuccess = () => ok([...r.result.objectStoreNames]); })"))

    # ---- eviction at 30
    ev = pg.evaluate("""async () => { let last; for (let i = 0; i < 31; i++) last = await SLHistory.addDiagram({ title: 'filler ' + i, graph: {nodes: [], edges: []} });
        const c = await SLHistory.counts(); return { evicted: last.evicted, count: c.diagrams }; }""")
    log("10 eviction", ev)

    # ---- browser closed = session cookie gone -> history cleared
    pg.reload(); pg.wait_for_timeout(1200); before = count()
    ctx.clear_cookies(); pg.reload(); pg.wait_for_timeout(1500)
    log("11 count: reload kept / after 'browser close'", [before, count()])
    log("12 page errors", errs)

    # ---- no IndexedDB: memory fallback
    c2 = br.new_context(); c2.add_init_script("Object.defineProperty(window, 'indexedDB', { value: undefined });")
    p3 = c2.new_page(); e3 = []; p3.on("pageerror", lambda e: e3.append(str(e)))
    p3.goto(BASE); p3.wait_for_timeout(1200)
    p3.set_input_files("#file", A); p3.click("#extractBtn"); p3.wait_for_function("document.getElementById('extractBtn').textContent === 'Re-extract'", timeout=120000); p3.wait_for_timeout(800)
    p3.click("#histBtn"); p3.wait_for_timeout(400)
    log("13 memory mode: count, warning shown, errors", [p3.inner_text("#histCount"), p3.is_visible("#histMem"), e3])
    br.close()
json.dump(res, open(f"{OUT}/result.json", "w"), indent=1, default=str)
