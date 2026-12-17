// StudyLens notes: a diagram with its questions, or an attempted quiz, saved as Markdown or PDF
// (docs/specs/session_history.md §5.6-5.7). Built in the browser; no request is made. PDF uses the browser's
// print engine ("Save as PDF" in the print dialog), so no PDF library is needed.
const SLNotes = (() => {
  // ---- images
  async function scaledImage(blob, maxSide, type = "image/jpeg", quality = 0.85) {
    if (!blob) return null;
    try {
      const bmp = await createImageBitmap(blob);
      const k = Math.min(1, maxSide / Math.max(bmp.width, bmp.height));
      const c = document.createElement("canvas");
      c.width = Math.max(1, Math.round(bmp.width * k)); c.height = Math.max(1, Math.round(bmp.height * k));
      const g = c.getContext("2d");
      g.fillStyle = "#fff"; g.fillRect(0, 0, c.width, c.height); // transparent PNGs become white, not black, as JPEG
      g.drawImage(bmp, 0, 0, c.width, c.height);
      bmp.close?.();
      return c;
    } catch { return null; } // e.g. HEIC, which most browsers cannot decode
  }
  const thumbnail = async (blob) => { const c = await scaledImage(blob, 160); return c ? new Promise((ok) => c.toBlob(ok, "image/jpeg", 0.8)) : null; };
  const dataURL = async (blob) => { const c = await scaledImage(blob, 1200); return c ? c.toDataURL("image/jpeg", 0.85) : null; };

  // ---- small helpers
  const pad = (n) => String(n).padStart(2, "0");
  const stamp = (t = Date.now()) => { const d = new Date(t); return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`; };
  const slug = (s) => String(s || "diagram").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 40) || "diagram";
  const mdEsc = (s) => String(s ?? "").replace(/([\\`*_[\]<>|#])/g, "\\$1");
  const htmlEsc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const labelOf = (g, id) => (g?.nodes || []).find((n) => n.id === id)?.label ?? id;
  const arrowText = (g, e) => `${labelOf(g, e.source)} → ${labelOf(g, e.target)}` + (e.relation && e.relation !== "points_to" ? ` (labelled “${e.relation}”)` : "");
  const PROV = { graph: "from the scene graph", located: "located by the model (approximate)" };
  const refNote = (x) => x.kind === "part" ? (PROV[x.provenance] || "part") : x.kind === "flow" ? `flow of ${x.edges?.length || x.arrows?.length || 0} arrows` : "arrow";
  const opText = (q) => !q ? "" : q.op === "none" ? "" : `${q.negate ? "NOT " : ""}${q.op}(${[q.x, q.y].filter(Boolean).join(", ")})`;
  const E3TITLE = { graph_answer: "Answer from the graph (NetworkX)", abstained: "Abstained (no arrow supports an answer)", grounded: "Model answer, cites graph arrows", unsupported: "Model answer, NOT supported by the graph", image_only: "Image-only answer", error: "Error" };

  // ---- document model: a list of blocks, rendered to Markdown or HTML
  // {h:1|2|3, text} {meta:[[k,v]]} {img:dataURL|null, alt} {p:text, rich?} {fact:text} {list:[text], ordered?} {note:text}
  function header(title, meta) {
    return [
      { h: 1, text: title },
      { meta: [
        ["App version", meta.app_version],
        ["Extractor", meta.extractor],
        ["Graph source", meta.graph_source],
        ["Question style", meta.quiz_style],
        ["Saved", stamp()],
      ].filter(([, v]) => v) },
    ];
  }

  function graphBlocks(g) {
    if (!g) return [];
    const b = [{ h: 2, text: "Scene graph" }];
    b.push({ p: `Parts (${g.nodes.length}): ${g.nodes.map((n) => n.label).join(", ") || "none"}` });
    b.push({ p: `Arrows (${g.edges.length}):` });
    b.push(g.edges.length ? { list: g.edges.map((e) => arrowText(g, e)) } : { note: "No arrows." });
    return b;
  }

  function questionBlocks(q, i) {
    const b = [{ h: 3, text: `Q${i + 1}. ${q.question}` }];
    b.push({ note: `Asked ${stamp(q.created)}${q.app_version ? ` · ${q.app_version}` : ""}` });
    if (q.choices?.length) b.push({ p: "Options:" }, { list: q.choices });
    const r = q.ex || {};
    const s = r.query || {};
    if (s.status === "answered") b.push({ fact: `Computed from the graph (NetworkX): ${s.answer}${opText(s.query) ? `  [${opText(s.query)}]` : ""}` });
    if (r.text) b.push({ p: String(r.text).replace(/\[\[(\d+)\]\]/g, "[$1]"), rich: true });
    const refs = r.references || [];
    if (refs.length) b.push({ p: "References:" }, { list: refs.map((x) => `[${x.num}] ${x.label} (${refNote(x)})`) });
    const c = q.compare;
    if (c) {
      b.push({ p: "Compare with plain AI:" });
      const items = [];
      if (c.E3) items.push(`E3, graph query: ${E3TITLE[c.E3.status] || c.E3.status}. ${c.E3.answer ?? ""}${c.E3.evidence?.length ? ` Evidence: ${c.E3.evidence.map((e) => e.text).join(", ")}` : ""}`);
      if (c.E2) items.push(`E2, image only: ${c.E2.answer ?? c.E2.error ?? ""}`);
      if (c.E1) items.push(`E1, OCR text only: ${c.E1.answer ?? c.E1.error ?? ""}`);
      b.push({ list: items });
    }
    return b;
  }

  async function diagramDoc(d, questions, meta, imageBlob) {
    const title = d.title || "Diagram";
    const blocks = header(`${title} — StudyLens notes`, { ...meta, graph_source: d.graph?.source || meta.graph_source });
    blocks.push({ img: await dataURL(imageBlob), alt: title });
    blocks.push(...graphBlocks(d.graph));
    blocks.push({ h: 2, text: `Questions (${questions.length})` });
    if (!questions.length) blocks.push({ note: "No questions were asked about this diagram." });
    questions.forEach((q, i) => blocks.push(...questionBlocks(q, i)));
    blocks.push({ note: "Explanations are written by a 3B language model and may include statements the diagram does not show. Computed facts and references come from the scene graph." });
    return { title, kind: "notes", blocks };
  }

  async function quizDoc(quiz, d, meta, imageBlob) {
    const title = d?.title || "Diagram";
    const blocks = header(`${title} — StudyLens quiz`, meta);
    blocks.push({ img: await dataURL(imageBlob), alt: title });
    const answered = quiz.answers.filter((a) => a != null).length;
    blocks.push({ h: 2, text: `Score: ${quiz.score} / ${answered} answered (${quiz.items.length} questions)` });
    const skipped = quiz.items.map((_, i) => i).filter((i) => quiz.answers[i] == null);
    if (skipped.length) blocks.push({ note: `Not answered: ${skipped.map((i) => `Q${i + 1}`).join(", ")}` });
    quiz.items.forEach((it, i) => {
      const a = quiz.answers[i];
      blocks.push({ h: 3, text: `Q${i + 1}. ${it.question}` });
      blocks.push({ list: it.options.map((o, k) => `${o}${k === it.answer ? "  ← correct answer" : ""}${k === a ? "  ← your answer" : ""}`) });
      if (a == null) blocks.push({ note: "Not answered." });
      else blocks.push({ p: a === it.answer ? "✓ Correct." : `✗ Not quite: the answer is ${it.options[it.answer]}.` });
      if (it.explanation) blocks.push({ note: it.explanation });
      if (it.evidence?.length) blocks.push({ p: `Proof: ${it.evidence.map((e) => e.text || `${e.source} → ${e.target}`).join(", ")}` });
    });
    blocks.push({ note: "The answer key is computed from the diagram's scene graph (NetworkX), never by the model." });
    return { title, kind: "quiz", blocks };
  }

  // ---- renderers
  function toMarkdown(doc) {
    const out = [];
    for (const b of doc.blocks) {
      if (b.h) out.push(`${"#".repeat(b.h)} ${mdEsc(b.text)}`, "");
      else if (b.meta) { out.push(...b.meta.map(([k, v]) => `- **${k}:** ${mdEsc(v)}`), ""); }
      else if ("img" in b) out.push(b.img ? `![${mdEsc(b.alt)}](${b.img})` : "_(This image format cannot be embedded.)_", "");
      else if (b.fact) out.push(`> **${mdEsc(b.fact)}**`, "");
      else if (b.list) out.push(...b.list.map((t) => `- ${mdEsc(t)}`), "");
      else if (b.note) out.push(`_${mdEsc(b.note)}_`, "");
      else if (b.p != null) out.push(b.rich ? String(b.p) : mdEsc(b.p), "");
    }
    return out.join("\n");
  }

  const rich = (s) => htmlEsc(s).replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>").split(/\n{2,}/).map((p) => `<p>${p.replace(/\n/g, "<br>")}</p>`).join("");
  function toHTML(doc) {
    const body = doc.blocks.map((b) => {
      if (b.h) return `<h${b.h}>${htmlEsc(b.text)}</h${b.h}>`;
      if (b.meta) return `<table class="meta">${b.meta.map(([k, v]) => `<tr><th>${htmlEsc(k)}</th><td>${htmlEsc(v)}</td></tr>`).join("")}</table>`;
      if ("img" in b) return b.img ? `<img src="${b.img}" alt="${htmlEsc(b.alt)}">` : `<p class="note">(This image format cannot be embedded.)</p>`;
      if (b.fact) return `<div class="fact">${htmlEsc(b.fact)}</div>`;
      if (b.list) return `<ul>${b.list.map((t) => `<li>${htmlEsc(t)}</li>`).join("")}</ul>`;
      if (b.note) return `<p class="note">${htmlEsc(b.note)}</p>`;
      if (b.p != null) return b.rich ? rich(b.p) : `<p>${htmlEsc(b.p)}</p>`;
      return "";
    }).join("\n");
    return `<!doctype html><html><head><meta charset="utf-8"><title>${htmlEsc(fileName(doc, ""))}</title><style>
      @page { margin: 16mm; }
      body { font: 11pt/1.45 -apple-system, "Segoe UI", Roboto, Arial, sans-serif; color: #1d2330; max-width: 180mm; margin: 0 auto; }
      h1 { font-size: 18pt; margin: 0 0 6pt; } h2 { font-size: 14pt; margin: 14pt 0 4pt; border-bottom: 1px solid #d0d5dd; }
      h3 { font-size: 12pt; margin: 12pt 0 2pt; break-after: avoid; }
      table.meta { border-collapse: collapse; font-size: 9.5pt; color: #475467; margin-bottom: 8pt; }
      table.meta th { text-align: left; padding: 1pt 10pt 1pt 0; font-weight: 600; } table.meta td { padding: 1pt 0; }
      img { display: block; max-width: 100%; max-height: 120mm; margin: 6pt 0; border: 1px solid #d0d5dd; break-inside: avoid; }
      .fact { background: #e6f4ea; border: 1px solid #a6d8b8; border-radius: 4pt; padding: 5pt 8pt; margin: 4pt 0; font-weight: 600; }
      .note { color: #667085; font-size: 9.5pt; font-style: italic; } ul { margin: 2pt 0 6pt; padding-left: 16pt; } p { margin: 3pt 0; }
    </style></head><body>${body}</body></html>`;
  }

  const fileName = (doc, ext) => `studylens-${doc.kind}-${slug(doc.title)}-${stamp().slice(0, 10)}${ext}`;

  function downloadMarkdown(doc) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([toMarkdown(doc)], { type: "text/markdown;charset=utf-8" }));
    a.download = fileName(doc, ".md");
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  }

  // Print a hidden iframe; the browser's dialog offers "Save as PDF". The page title becomes the file name.
  function printPDF(doc) {
    const f = document.createElement("iframe");
    f.style.cssText = "position:fixed;right:0;bottom:0;width:0;height:0;border:0;";
    f.setAttribute("aria-hidden", "true");
    document.body.append(f);
    const w = f.contentWindow;
    w.document.open(); w.document.write(toHTML(doc)); w.document.close();
    const go = () => { w.focus(); w.print(); setTimeout(() => f.remove(), 60000); };
    const imgs = [...w.document.images].filter((i) => !i.complete);
    if (!imgs.length) setTimeout(go, 50);
    else Promise.all(imgs.map((i) => new Promise((ok) => { i.onload = i.onerror = ok; }))).then(go);
  }

  return { thumbnail, dataURL, diagramDoc, quizDoc, toMarkdown, toHTML, downloadMarkdown, printPDF, fileName, stamp };
})();
