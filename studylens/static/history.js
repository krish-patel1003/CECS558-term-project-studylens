// StudyLens session history (docs/specs/session_history.md).
// Everything stays in this browser (IndexedDB); nothing is sent to the server. The history is cleared when the
// browser closes: a session cookie marks the browser session, and a page load without it starts a new history.
// Falls back to memory for the tab when IndexedDB is unavailable.
const SLHistory = (() => {
  const DB = "studylens", VER = 1, COOKIE = "studylens_session";
  const MAX_DIAGRAMS = 30, MAX_BYTES = 150 * 1024 * 1024;
  let db = null, mem = null; // mem = {diagrams: Map, questions: Map} when IndexedDB is unavailable
  const uuid = () => (crypto.randomUUID ? crypto.randomUUID() : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`);
  const req = (r) => new Promise((ok, no) => { r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); });
  const done = (tx) => new Promise((ok, no) => { tx.oncomplete = () => ok(); tx.onerror = tx.onabort = () => no(tx.error); });

  function open() {
    return new Promise((ok, no) => {
      if (!window.indexedDB) return no(new Error("no IndexedDB"));
      const r = indexedDB.open(DB, VER);
      r.onupgradeneeded = () => {
        const d = r.result;
        const s = d.createObjectStore("diagrams", { keyPath: "id" });
        s.createIndex("created", "created"); s.createIndex("hash", "hash");
        const q = d.createObjectStore("questions", { keyPath: "id" });
        q.createIndex("diagram_id", "diagram_id"); q.createIndex("created", "created");
      };
      r.onsuccess = () => ok(r.result);
      r.onerror = () => no(r.error);
    });
  }

  const hasSessionCookie = () => document.cookie.split(";").some((c) => c.trim().startsWith(COOKIE + "="));
  const setSessionCookie = () => { document.cookie = `${COOKIE}=1; path=/; SameSite=Strict`; }; // no expiry: gone when the browser closes

  const ready = (async () => {
    const newSession = !hasSessionCookie();
    try { db = await open(); } catch { mem = { diagrams: new Map(), questions: new Map() }; }
    if (newSession) { await clear(); setSessionCookie(); }
  })();

  // ---- low-level helpers (IndexedDB or memory)
  async function all(store) {
    if (mem) return [...mem[store].values()];
    return req(db.transaction(store).objectStore(store).getAll());
  }
  async function get(store, id) {
    if (mem) return mem[store].get(id) || null;
    return (await req(db.transaction(store).objectStore(store).get(id))) || null;
  }
  async function put(store, obj) {
    if (mem) { mem[store].set(obj.id, obj); return; }
    const tx = db.transaction(store, "readwrite"); tx.objectStore(store).put(obj); await done(tx);
  }

  const sizeOf = (d) => (d.image?.size || 0) + (d.thumb?.size || 0) + JSON.stringify(d.graph || {}).length * 2;

  async function questionsOf(diagramId) {
    if (mem) return [...mem.questions.values()].filter((q) => q.diagram_id === diagramId).sort((a, b) => a.created - b.created);
    const qs = await req(db.transaction("questions").objectStore("questions").index("diagram_id").getAll(diagramId));
    return qs.sort((a, b) => a.created - b.created);
  }

  async function remove(diagramId) {
    const qs = await questionsOf(diagramId);
    if (mem) { mem.diagrams.delete(diagramId); qs.forEach((q) => mem.questions.delete(q.id)); return; }
    const tx = db.transaction(["diagrams", "questions"], "readwrite");
    tx.objectStore("diagrams").delete(diagramId);
    for (const q of qs) tx.objectStore("questions").delete(q.id);
    await done(tx);
  }

  async function removeQuestion(id) {
    const q = await get("questions", id);
    if (!q) return;
    if (mem) mem.questions.delete(id);
    else { const tx = db.transaction("questions", "readwrite"); tx.objectStore("questions").delete(id); await done(tx); }
    const d = await get("diagrams", q.diagram_id);
    if (d) { d.n_questions = Math.max(0, (d.n_questions || 1) - 1); await put("diagrams", d); }
  }

  async function clear() {
    if (mem) { mem.diagrams.clear(); mem.questions.clear(); return; }
    const tx = db.transaction(["diagrams", "questions"], "readwrite");
    tx.objectStore("diagrams").clear(); tx.objectStore("questions").clear();
    await done(tx);
  }

  async function listDiagrams() { return (await all("diagrams")).sort((a, b) => b.created - a.created); }

  // Oldest first out, past 30 diagrams or ~150 MB. Returns the titles that were removed.
  async function evict(keepId) {
    const ds = (await all("diagrams")).sort((a, b) => a.created - b.created);
    let total = ds.reduce((s, d) => s + sizeOf(d), 0), n = ds.length;
    const gone = [];
    for (const d of ds) {
      if (n <= MAX_DIAGRAMS && total <= MAX_BYTES) break;
      if (d.id === keepId) continue;
      await remove(d.id); gone.push(d.title); n--; total -= sizeOf(d);
    }
    return gone;
  }

  // A write that hits the storage quota evicts the oldest diagram and retries once.
  async function putWithRetry(store, obj) {
    try { await put(store, obj); }
    catch (e) {
      if (e?.name !== "QuotaExceededError") throw e;
      const oldest = (await all("diagrams")).filter((d) => d.id !== obj.id && d.id !== obj.diagram_id).sort((a, b) => a.created - b.created)[0];
      if (!oldest) throw e;
      await remove(oldest.id);
      await put(store, obj);
    }
  }

  async function addDiagram(d) {
    await ready;
    const now = Date.now();
    const rec = { id: uuid(), created: now, updated: now, edited: false, n_questions: 0, ...d };
    await putWithRetry("diagrams", rec);
    const evicted = await evict(rec.id);
    return { id: rec.id, evicted };
  }

  async function updateDiagram(id, patch) {
    await ready;
    const d = await get("diagrams", id);
    if (!d) return;
    await putWithRetry("diagrams", { ...d, ...patch, updated: Date.now() });
  }

  async function addQuestion(q) {
    await ready;
    const rec = { id: uuid(), created: Date.now(), compare: null, ...q };
    await putWithRetry("questions", rec);
    const d = await get("diagrams", q.diagram_id);
    if (d) { d.n_questions = (d.n_questions || 0) + 1; d.updated = Date.now(); await put("diagrams", d); }
    return rec.id;
  }

  async function updateQuestion(id, patch) {
    await ready;
    const q = await get("questions", id);
    if (q) await putWithRetry("questions", { ...q, ...patch });
  }

  async function findByHash(hash) {
    await ready;
    if (!hash) return null;
    const ds = mem ? [...mem.diagrams.values()].filter((d) => d.hash === hash)
      : await req(db.transaction("diagrams").objectStore("diagrams").index("hash").getAll(hash));
    return ds.sort((a, b) => b.created - a.created)[0] || null;
  }

  async function counts() {
    await ready;
    if (mem) return { diagrams: mem.diagrams.size, questions: mem.questions.size };
    const tx = db.transaction(["diagrams", "questions"]);
    const [d, q] = await Promise.all([req(tx.objectStore("diagrams").count()), req(tx.objectStore("questions").count())]);
    return { diagrams: d, questions: q };
  }

  return {
    ready, addDiagram, updateDiagram, addQuestion, updateQuestion, listDiagrams, questionsOf, remove, removeQuestion,
    clear: async () => { await ready; await clear(); }, findByHash, counts,
    getDiagram: async (id) => { await ready; return get("diagrams", id); },
    getQuestion: async (id) => { await ready; return get("questions", id); },
    inMemory: () => !!mem,
    limits: { MAX_DIAGRAMS, MAX_BYTES },
  };
})();
