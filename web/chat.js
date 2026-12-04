"use strict";
// MoE Atlas chat page: talk to a local GGUF (the original or a pruned export) through the app's
// llama-server. Model and user text reach the DOM only through textContent and text nodes
// (never innerHTML). Conversations live in this browser's localStorage, shared by every tab of
// the page: a save merges with what the other tabs saved (see mergeStored).

const $ = (id) => document.getElementById(id);
const LOCALE = "en-US";
const CONV_KEY = "moeatlas.chat.conversations.v1";
const SET_KEY = "moeatlas.chat.settings.v1";
const CONV_FORMAT = "moeatlas-chat/1";
const CUSTOM = "__custom__";
const CHARS_PER_TOKEN = 3.5;      // rough: English prose and code
const MSG_OVERHEAD = 8;           // template tokens around every message
const CTX_WARN = 0.85;            // the context meter warns above this share
const STATUS_EVERY = 15000;       // ms between status refreshes
const MAX_CONVS = 200;
const TOMBSTONE_MS = 30 * 24 * 3600 * 1000;   // how long a deletion is remembered for the other tabs

const DEFAULTS = { temperature: 0.7, top_p: 0.95, max_tokens: 1024, reasoning: false, parallel: false, ctx: 8192,
                   picks: ["", ""], custom: ["", ""] };

const S = {
  status: null, statusSig: "", statusErr: "",
  convs: [], cur: null,
  set: JSON.parse(JSON.stringify(DEFAULTS)),
  loads: {},          // model key -> {job, progress, message}
  loadErr: {},        // model key -> error of its last load
  gen: null,          // {conv, ctrls: [AbortController]} while answers stream
  editing: false,     // the last user message is being edited
  editDraft: null,    // what was typed into the edit box (survives re-renders)
  renaming: null,     // id of the conversation being renamed
  renameDraft: null,  // what was typed into the rename box
  dirty: new Map(),   // id -> Set of the parts ("cols", "title", "system") changed here since the last save
  deleted: new Map(), // id -> time of deletion (ms), shared with the other tabs through storage
  colSig: "",         // the part of the status the conversation columns show
  lostFocus: null,    // {fk, fallback}: a focused control that a re-render removed for a while
  storeErr: "",
  error: "",
  eventsSeen: Math.floor(Date.now() / 1000) - 600,
  lastSystem: "",
};
const live = new WeakMap();       // assistant message -> {phase, progress} while it streams
const refs = new WeakMap();       // message -> its DOM parts
// Expert usage (web/chat-experts.js, docs/chat-expert-events.md): kept for the open page only.
const XP = window.ChatExperts || null;
const xstats = new WeakMap();     // assistant message -> ExpertStats of its answer
const xpanels = new Map();        // "columns:index" -> ExpertPanel (survives re-renders)
const dirty = new Set();          // messages waiting for a repaint
let frame = 0;

// ---------------------------------------------------------------- helpers
function el(tag, props, ...kids) {
  const n = document.createElement(tag);
  if (props) for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (k === "value") n.value = v;
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat(Infinity)) if (c != null && c !== false) n.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return n;
}
function num(x, d = 0) { return Number.isFinite(x) ? new Intl.NumberFormat(LOCALE, { maximumFractionDigits: d }).format(x) : "–"; }
function fmtBytes(b) {
  if (!Number.isFinite(b)) return "–";
  if (b >= 1e9) return num(b / 1e9, 2) + " GB";
  if (b >= 1e6) return num(b / 1e6, 1) + " MB";
  return num(b / 1e3, 0) + " kB";
}
function fmtTime(ms) {
  try { return new Date(ms).toLocaleString(LOCALE, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }); }
  catch { return ""; }
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const pk = (p) => String(p || "").replace(/\//g, "\\").toLowerCase();       // Windows paths: case-insensitive
const baseName = (p) => String(p || "").split(/[\\/]/).pop() || String(p || "");
const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
function storeGet(k) { try { return localStorage.getItem(k); } catch { return null; } }
function storeSet(k, v) {
  try { localStorage.setItem(k, v); return true; } catch { return false; }
}

// Re-rendering replaces controls. Controls carry a stable data-fk key, so the focus (and the
// caret of a text field) goes back to the same control instead of falling to <body>.
function focusState(box) {
  const ae = document.activeElement;
  if (!ae || ae === document.body || !box.contains(ae)) return null;
  const fk = ae.getAttribute("data-fk") || (ae.id ? "#" + ae.id : null);
  if (!fk) return null;
  const st = { fk };
  if (typeof ae.selectionStart === "number") st.caret = [ae.selectionStart, ae.selectionEnd, ae.scrollTop];
  return st;
}
function byFk(box, fk) {
  if (!fk) return null;
  const n = fk[0] === "#" ? $(fk.slice(1)) : box.querySelector(`[data-fk="${fk}"]`);
  return n && box.contains(n) && !n.disabled && !n.hidden ? n : null;
}
function restoreFocus(box, st) {
  const n = st && byFk(box, st.fk);
  if (!n) return false;
  n.focus();
  if (st.caret && typeof n.setSelectionRange === "function") {
    try { n.setSelectionRange(st.caret[0], st.caret[1]); } catch { /* not a text field */ }
    n.scrollTop = st.caret[2];
  }
  return true;
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  let j = null;
  try { j = await r.json(); } catch { /* not JSON */ }
  if (!r.ok) {
    const err = new Error((j && j.error) || `HTTP ${r.status}`);
    err.code = j && typeof j.code === "string" ? j.code : null;
    throw err;
  }
  return j;
}
function postJSON(path, body) {
  return api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
}
function announce(text) {
  const n = $("live");
  n.textContent = "";
  setTimeout(() => { n.textContent = text; }, 30);
}
function showError(msg) {
  S.error = msg ? String(msg) : "";
  $("error").hidden = !S.error;
  $("error").textContent = S.error;
}
async function copyText(text, btn) {
  let ok = false;
  try { await navigator.clipboard.writeText(text); ok = true; } catch {
    const ta = el("textarea", { class: "sr-only", "aria-hidden": "true" });
    ta.value = text;
    document.body.append(ta);
    ta.select();
    try { ok = document.execCommand("copy"); } catch { ok = false; }
    ta.remove();
  }
  if (btn) {
    const old = btn.textContent;
    btn.textContent = ok ? "Copied" : "Copy failed";
    setTimeout(() => { btn.textContent = old; }, 1400);
  }
}
function download(name, text, type) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = el("a", { href: url, download: name, hidden: true });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

// ---------------------------------------------------------------- storage
function cleanMsg(m) {
  if (!m || typeof m !== "object" || (m.role !== "user" && m.role !== "assistant") || typeof m.content !== "string") return null;
  if (m.pending === true && !m.content && !m.reasoning) return null;   // nothing streamed yet: not worth keeping
  const out = { role: m.role, content: m.content };
  for (const k of ["reasoning", "model", "label", "error", "errorCode"]) if (typeof m[k] === "string") out[k] = m[k];
  if (Number.isFinite(m.at)) out.at = m.at;
  if (m.stopped === true || m.pending === true) out.stopped = true;   // a reload cut it off
  if (m.stats && typeof m.stats === "object") out.stats = cleanStats(m.stats);
  return out;
}
function cleanStats(st) {
  const out = {};
  for (const k of ["tokens", "prompt_tokens", "cached_tokens", "context_used", "n_ctx", "ttft", "tps", "prompt_tps",
                   "seconds", "reasoning_hidden"]) if (Number.isFinite(st[k])) out[k] = st[k];
  for (const k of ["finish", "model"]) if (typeof st[k] === "string") out[k] = st[k];
  for (const k of ["truncated", "context_full"]) if (st[k] === true) out[k] = true;
  return out;
}
function cleanConv(c) {
  if (!c || typeof c !== "object" || typeof c.id !== "string" || !Array.isArray(c.cols) || !c.cols.length) return null;
  const cols = c.cols.slice(0, 2).map((col) => ({
    messages: (col && Array.isArray(col.messages) ? col.messages : []).map(cleanMsg).filter(Boolean),
  }));
  return { id: c.id.slice(0, 40), title: typeof c.title === "string" && c.title.trim() ? c.title.slice(0, 120) : "Conversation",
           titled: c.titled === true, created: Number.isFinite(c.created) ? c.created : Date.now(),
           updated: Number.isFinite(c.updated) ? c.updated : Date.now(),
           rev: Number.isInteger(c.rev) && c.rev >= 0 ? c.rev : 0,
           system: typeof c.system === "string" ? c.system : "", compare: cols.length === 2, cols };
}
function parseStore(raw) {
  let d;
  try { d = JSON.parse(raw || "null"); } catch { return null; }
  if (!d || typeof d !== "object" || !Array.isArray(d.convs)) return null;
  const deleted = new Map();
  if (Array.isArray(d.deleted)) {
    for (const t of d.deleted) if (t && typeof t.id === "string" && Number.isFinite(t.at)) deleted.set(t.id.slice(0, 40), t.at);
  }
  const convs = d.convs.map(cleanConv).filter(Boolean);
  return { convs, byId: new Map(convs.map((c) => [c.id, c])), deleted, cur: typeof d.cur === "string" ? d.cur : null };
}
function sortConvs() {
  S.convs.sort((a, b) => b.updated - a.updated);       // most recently used first: the cap drops the oldest
  if (S.convs.length > MAX_CONVS) S.convs.length = MAX_CONVS;
}
// A conversation this tab must not take from storage right now: it is being answered, renamed,
// or its last message is being edited here.
function pinned(c) { return (S.gen && S.gen.conv === c.id) || S.renaming === c.id || (S.editing && S.cur === c.id); }
// Every tab keeps the conversations in memory and saves them all. Before a save, and whenever
// another tab saved (the storage event), this takes over what the other tabs did: conversations
// with a higher rev, ones this tab has never seen, and deletions. A conversation changed here
// since the last save (S.dirty; saveConvs merges its parts) or pinned() keeps this tab's
// version. Message objects of a kept conversation are not replaced (the stream holds them); a
// taken one is copied into the existing object. Returns {changed, curChanged}.
function mergeStored(d) {
  const res = { changed: false, curChanged: false };
  if (!d) return res;
  for (const [id, at] of d.deleted) if (!(S.deleted.get(id) >= at)) S.deleted.set(id, at);
  const mine = new Map(S.convs.map((c) => [c.id, c]));
  for (const sc of d.convs) {
    if (S.deleted.has(sc.id)) continue;
    const local = mine.get(sc.id);
    if (!local) { S.convs.push(sc); mine.set(sc.id, sc); res.changed = true; continue; }
    if (sc.rev <= (local.rev || 0) || S.dirty.has(local.id) || pinned(local)) continue;
    for (const k of Object.keys(local)) if (!(k in sc)) delete local[k];
    Object.assign(local, sc);
    res.changed = true;
    if (local.id === S.cur) res.curChanged = true;
  }
  const keep = S.convs.filter((c) => !S.deleted.has(c.id) || pinned(c));
  if (keep.length !== S.convs.length) {
    if (!keep.some((c) => c.id === S.cur)) res.curChanged = true;
    S.convs = keep;
    res.changed = true;
  }
  const old = Date.now() - TOMBSTONE_MS;
  for (const [id, at] of S.deleted) if (at < old) S.deleted.delete(id);
  sortConvs();
  return res;
}
// After a merge: a conversation to show, and fresh lists.
function fixCur() {
  if (!S.convs.length) { const n = newConv(false); touch(n); S.convs.push(n); }
  if (conv()) return false;
  S.cur = S.convs.reduce((a, b) => (b.updated > a.updated ? b : a)).id;
  S.editing = false;
  S.editDraft = null;
  return true;
}
function afterMerge(res) {
  const curChanged = fixCur() || res.curChanged;
  renderSidebar();
  if (!curChanged) return;
  const c = conv();
  if (document.activeElement !== $("system")) $("system").value = c ? c.system : "";
  $("compare").checked = !!(c && c.compare);
  updateSystemSummary();
  renderModels();
  renderColumns();
  renderComposer();
}
function loadStore() {
  try {
    const s = JSON.parse(storeGet(SET_KEY) || "null");
    if (s && typeof s === "object") {
      for (const k of ["temperature", "top_p", "max_tokens", "ctx"]) if (Number.isFinite(s[k])) S.set[k] = s[k];
      for (const k of ["reasoning", "parallel"]) if (typeof s[k] === "boolean") S.set[k] = s[k];
      for (const k of ["picks", "custom"]) if (Array.isArray(s[k])) S.set[k] = [0, 1].map((i) => (typeof s[k][i] === "string" ? s[k][i] : ""));
      if (typeof s.lastSystem === "string") S.lastSystem = s.lastSystem;
    }
  } catch { /* defaults */ }
  const d = parseStore(storeGet(CONV_KEY));
  if (d) {
    mergeStored(d);
    if (d.cur && S.convs.some((c) => c.id === d.cur)) S.cur = d.cur;
  }
  fixCur();
}
function saveSettings() {
  storeSet(SET_KEY, JSON.stringify(Object.assign({}, S.set, { lastSystem: S.lastSystem })));
}
function saveConvs() {
  const d = parseStore(storeGet(CONV_KEY));
  const res = mergeStored(d);
  for (const c of S.convs) {
    const parts = S.dirty.get(c.id);
    if (!parts) continue;
    const sc = d && d.byId.get(c.id);
    if (sc && sc.rev > (c.rev || 0)) {
      // another tab saved this conversation since this tab last had it: keep what that tab
      // changed, except the parts changed here (both changed the messages: this tab wins)
      if (!parts.has("cols") && !pinned(c)) { c.cols = sc.cols; c.compare = sc.compare; }
      if (!parts.has("title") && S.renaming !== c.id) { c.title = sc.title; c.titled = sc.titled; }
      if (!parts.has("system")) c.system = sc.system;
      c.updated = Math.max(c.updated, sc.updated);
      res.changed = true;
      if (c.id === S.cur) res.curChanged = true;
    }
    c.rev = Math.max(c.rev || 0, sc ? sc.rev : 0) + 1;     // newer than any copy another tab saved
  }
  S.dirty.clear();
  const data = JSON.stringify({ format: CONV_FORMAT, cur: S.cur, convs: S.convs.map(cleanConv).filter(Boolean),
                                deleted: [...S.deleted].map(([id, at]) => ({ id, at })) });
  const ok = storeSet(CONV_KEY, data);
  S.storeErr = ok ? "" : "Browser storage is full or blocked: the latest changes were not saved. Export or delete old conversations.";
  $("store-msg").textContent = S.storeErr;
  $("store-msg").classList.toggle("err-text", !ok);
  if (res.changed) afterMerge(res);
}
// Marks a part of a conversation as changed here: "cols" (its messages or the compare layout),
// "title" or "system". The next saveConvs() gives it a new rev. bump: it also counts as used
// now (the list is ordered by that); by default only for new messages.
function touch(c, part = "cols", bump = part === "cols") {
  if (!S.dirty.has(c.id)) S.dirty.set(c.id, new Set());
  S.dirty.get(c.id).add(part);
  if (bump) c.updated = Date.now();
}

// ---------------------------------------------------------------- conversations
function newConv(compare) {
  return { id: uid(), title: "New conversation", titled: false, created: Date.now(), updated: Date.now(), rev: 0,
           system: S.lastSystem || "", compare, cols: compare ? [{ messages: [] }, { messages: [] }] : [{ messages: [] }] };
}
function conv() { return S.convs.find((c) => c.id === S.cur) || null; }
function isEmpty(c) { return c.cols.every((col) => !col.messages.length); }
function titleFrom(text) {
  const t = text.replace(/\s+/g, " ").trim();
  return t.length > 60 ? t.slice(0, 57) + "…" : t || "Conversation";
}
function selectConv(id) {
  if (S.gen) return;
  S.cur = id;
  S.editing = false;
  S.editDraft = null;
  const c = conv();
  $("compare").checked = !!(c && c.compare);
  saveConvs();
  renderAll();
}
// True when a new conversation was started (or the current empty one fits).
function startNewConv(compare) {
  if (S.gen) return false;
  const c = conv();
  if (c && isEmpty(c) && c.compare === compare) { $("input").focus(); return true; }
  if (S.convs.length >= MAX_CONVS) {
    const old = [...S.convs].sort((a, b) => a.updated - b.updated)[0];
    if (!confirm(`This browser keeps at most ${MAX_CONVS} conversations. A new one deletes the least recently used: "${old.title}". Continue?`)) return false;
    S.convs = S.convs.filter((x) => x.id !== old.id);
    S.deleted.set(old.id, Date.now());
  }
  const n = newConv(compare);
  S.convs.unshift(n);
  touch(n);
  selectConv(n.id);
  $("input").focus();
  return true;
}
function deleteConv(id) {
  const c = S.convs.find((x) => x.id === id);
  if (!c || (S.gen && S.gen.conv === id)) return;
  if (!isEmpty(c) && !confirm(`Delete the conversation "${c.title}"? This cannot be undone.`)) return;
  S.convs = S.convs.filter((x) => x.id !== id);
  S.deleted.set(id, Date.now());       // the other tabs drop it too instead of saving it back
  if (S.renaming === id) { S.renaming = null; S.renameDraft = null; }
  if (S.cur === id) { S.cur = null; S.editing = false; S.editDraft = null; }
  fixCur();
  saveConvs();
  renderAll();
}

// ---------------------------------------------------------------- models and status
function pickPath(i) {
  const p = S.set.picks[i];
  if (p === CUSTOM) return S.set.custom[i].trim().replace(/^"(.*)"$/, "$1");
  return p || "";
}
function servers() { return (S.status && Array.isArray(S.status.servers)) ? S.status.servers : []; }
function models() { return (S.status && Array.isArray(S.status.models)) ? S.status.models : []; }
function serverFor(path) { const k = pk(path); return k ? servers().find((s) => pk(s.path) === k) || null : null; }
function modelLabel(path) {
  const s = serverFor(path);
  if (s) return s.label;
  const m = models().find((x) => pk(x.path) === pk(path));
  return m ? m.label : baseName(path);
}
function engineOk() { return !!(S.status && S.status.engine && S.status.engine.ok); }
function sameModel() { const a = pk(pickPath(0)); return !!a && a === pk(pickPath(1)); }
function defaultPicks() {
  const avail = [...servers().map((s) => s.path), ...models().map((m) => m.path)];
  const uniq = [...new Map(avail.map((p) => [pk(p), p])).values()];
  for (const i of [0, 1]) {
    const p = S.set.picks[i];
    if (p === CUSTOM || (p && uniq.some((q) => pk(q) === pk(p)))) continue;
    const other = pk(S.set.picks[1 - i]);
    S.set.picks[i] = (uniq.find((q) => pk(q) !== other) || uniq[0] || "");
  }
}
function statusSig(st) {
  if (!st) return "";
  return JSON.stringify([st.engine && st.engine.ok, st.busy, (st.servers || []).map((s) => [s.path, s.state, s.n_ctx, s.busy]),
                         (st.models || []).map((m) => m.path), (st.events || []).length]);
}
// What the conversation columns show of the status: rebuilding them only when this changes
// keeps an open edit box (and the focus) out of the way of the busy flag flipping.
function columnSig(st) {
  if (!st) return "";
  return JSON.stringify([st.engine && st.engine.ok, (st.servers || []).map((s) => [s.path, s.state, s.n_ctx, s.label]),
                         (st.models || []).map((m) => [m.path, m.label])]);
}
async function refreshStatus() {
  try {
    const st = await api("/api/chat/status");
    S.status = st;
    S.statusErr = "";
  } catch (e) {
    S.statusErr = "The MoE Atlas server is not reachable: " + e.message;
  }
  if (S.status) {
    defaultPicks();
    for (const s of servers()) {   // a load started earlier (or in another tab): follow its job
      const k = pk(s.path);
      if (s.state === "loading" && s.job && !S.loads[k]) follow(k, s.job).catch(() => {}).finally(() => refreshStatus());
    }
  }
  const sig = statusSig(S.status) + "|" + S.statusErr;
  if (sig !== S.statusSig) {
    S.statusSig = sig;
    renderModels();
    const cs = columnSig(S.status);
    if (cs !== S.colSig) { S.colSig = cs; renderColumns(); }
    renderComposer();
  } else {
    renderModelInfo();
  }
}
async function follow(key, job) {
  S.loads[key] = Object.assign({ progress: 0, message: "Starting…" }, S.loads[key] || {}, { job });
  for (;;) {
    let j;
    try { j = await api("/api/job?id=" + encodeURIComponent(job)); } catch (e) { delete S.loads[key]; throw e; }
    if (j.status !== "running") {
      delete S.loads[key];
      if (j.status !== "done") throw new Error(j.error || "Loading failed");
      return j;
    }
    S.loads[key] = { job, progress: Number(j.progress) || 0, message: j.message || "Loading…" };
    paintLoads();
    await sleep(500);
  }
}
async function loadModel(i) {
  const path = pickPath(i);
  if (!path) return;
  const key = pk(path);
  const ctx = Number($(`ctx-${i}`).value) || S.set.ctx;
  S.set.ctx = ctx;
  saveSettings();
  delete S.loadErr[key];
  S.loads[key] = { progress: 0, message: "Starting llama-server…" };
  renderModels();
  try {
    const r = await postJSON("/api/chat/start", { path, n_ctx: ctx });
    const j = await follow(key, r.job);
    announce(`${modelLabel(path)} is loaded.`);
    showError("");      // a "Load ... first" message is out of date now
    if (j && j.result && j.result.label) S.loadErr[key] = "";
  } catch (e) {
    delete S.loads[key];
    S.loadErr[key] = e.message;
    announce("Loading failed: " + e.message);
  }
  S.statusSig = "";
  await refreshStatus();
}
async function unloadModel(path) {
  try { await postJSON("/api/chat/stop", { path }); } catch (e) { showError(e.message); }
  S.statusSig = "";
  await refreshStatus();
}
async function unloadAll() {
  try { await postJSON("/api/chat/stop", { all: true }); } catch (e) { showError(e.message); }
  S.statusSig = "";
  await refreshStatus();
}

// ---------------------------------------------------------------- model panel
function modelRow(i) {
  const tag = "AB"[i];
  const path = pickPath(i);
  const key = pk(path);
  const sv = serverFor(path);
  const ld = S.loads[key];
  const loading = !!ld || (sv && sv.state === "loading");
  const ready = sv && sv.state === "ready";

  const sel = el("select", { id: `pick-${i}`, "aria-label": `Model ${tag}`, class: "pick", "data-fk": `row:${i}:pick`,
    onchange: (e) => { S.set.picks[i] = e.target.value; saveSettings(); renderModels(); renderColumns(); renderComposer();
                       if (e.target.value === CUSTOM) $(`custom-${i}`).focus(); } });
  const seen = new Set();
  const opt = (p, text) => { seen.add(pk(p)); return el("option", { value: p, text }); };
  const tagOf = (p) => { const s = serverFor(p); return s ? (s.state === "ready" ? " · loaded" : " · loading") : ""; };
  const local = models().map((m) => opt(m.path, `${m.label} · ${fmtBytes(m.size)}${m.note ? " · " + m.note : ""}${tagOf(m.path)}`));
  const extra = servers().filter((s) => !seen.has(pk(s.path))).map((s) => opt(s.path, `${s.label}${tagOf(s.path)}`));
  if (extra.length) sel.append(el("optgroup", { label: "Loaded" }, extra));
  if (local.length) sel.append(el("optgroup", { label: "Local models (LM Studio)" }, local));
  if (!local.length && !extra.length) sel.append(el("option", { value: "", text: "No local models found" }));
  sel.append(el("option", { value: CUSTOM, text: "Custom .gguf path…" }));
  sel.value = S.set.picks[i] === CUSTOM ? CUSTOM : (path && seen.has(key) ? [...sel.options].find((o) => pk(o.value) === key).value : "");

  const custom = el("input", { id: `custom-${i}`, type: "text", class: "custom-path", spellcheck: "false", autocomplete: "off",
    placeholder: "C:\\models\\model.gguf", "aria-label": `Custom .gguf path for model ${tag}`, value: S.set.custom[i],
    hidden: S.set.picks[i] !== CUSTOM, "data-fk": `row:${i}:custom`,
    oninput: (e) => { S.set.custom[i] = e.target.value; saveSettings(); },     // kept if a status refresh redraws the row
    onchange: (e) => { S.set.custom[i] = e.target.value; saveSettings(); renderModels(); renderColumns(); renderComposer(); },
    onkeydown: (e) => { if (e.key === "Enter") { e.preventDefault(); e.target.dispatchEvent(new Event("change")); } } });

  const choices = (S.status && S.status.limits && S.status.limits.ctx_choices) || [2048, 4096, 8192, 16384, 32768];
  const ctxVal = sv ? sv.n_ctx : S.set.ctx;
  const ctxOpts = [...new Set([...choices, ctxVal])].sort((a, b) => a - b);
  const ctx = el("select", { id: `ctx-${i}`, class: "ctx", "aria-label": `Context size for model ${tag}`, disabled: !!sv || loading,
                             "data-fk": `row:${i}:ctx`,
                             title: sv ? "Unload the model to change its context size" : "Context window (tokens)" },
                 ctxOpts.map((n) => el("option", { value: String(n), text: `${num(n)} ctx` })));
  ctx.value = String(ctxVal);

  const busy = S.status && S.status.busy;
  let btn;
  // Load, Cancel and Unload share data-fk: the focus stays on the row's button when one becomes the other
  if (ready) btn = el("button", { type: "button", id: `unload-${i}`, onclick: () => unloadModel(sv.path), text: "Unload", "data-fk": `row:${i}:main` });
  else if (loading) {
    btn = el("button", { type: "button", id: `unload-${i}`, onclick: () => unloadModel(sv ? sv.path : path), text: "Cancel",
                         title: "Stop loading", "data-fk": `row:${i}:main` });
  } else {
    btn = el("button", { type: "button", id: `load-${i}`, class: "primary", text: "Load", onclick: () => loadModel(i),
                         disabled: !path || !!busy || !engineOk(), "data-fk": `row:${i}:main`,
                         title: !engineOk() ? "The LM Studio runtime is not available" : busy ? busy : null });
  }
  const bar = el("div", { class: "bar", role: "progressbar", "aria-valuemin": "0", "aria-valuemax": "100",
                          "aria-label": `Loading model ${tag}`, hidden: !loading }, el("div", { class: "fill" }));
  const info = el("span", { class: "row-info muted small", id: `info-${i}` });
  const err = S.loadErr[key];
  const row = el("div", { class: "model-row", "data-col": String(i) },
    el("span", { class: "col-tag", "aria-hidden": "true", text: tag }),
    el("div", { class: "pick-wrap" }, sel, custom),
    ctx, btn,
    el("div", { class: "row-status" }, bar, info),
    // no role=alert: the row is rebuilt often, and a new failure is announced once (#live)
    err ? el("p", { class: "row-err err-text small", text: err }) : null);
  return row;
}
function rowInfo(i) {
  const path = pickPath(i);
  if (!path) return "Choose a model.";
  const sv = serverFor(path);
  const ld = S.loads[pk(path)];
  if (ld) return ld.message || "Loading…";
  if (sv && sv.state === "loading") return `Loading… ${num(sv.elapsed || 0)} s`;
  if (sv && sv.state === "ready") {
    const parts = [`Loaded · ${num(sv.n_ctx)} tokens context`];
    if (Number.isFinite(sv.memory)) parts.push(`${fmtBytes(sv.memory)} in memory`);
    if (sv.busy) parts.push("answering");
    else if (S.status && S.status.limits) parts.push(`unloads after ${num(S.status.limits.idle_minutes)} min without use`);
    return parts.join(" · ");
  }
  const m = models().find((x) => pk(x.path) === pk(path));
  return "Not loaded" + (m ? ` · ${fmtBytes(m.size)} file` : "");
}
function paintLoads() {
  const c = conv();
  const n = c && c.compare ? 2 : 1;
  for (let i = 0; i < n; i++) {
    const row = document.querySelector(`.model-row[data-col="${i}"]`);
    if (!row) continue;
    const ld = S.loads[pk(pickPath(i))];
    const bar = row.querySelector(".bar");
    if (ld && bar) {
      const p = Math.round(Math.min(1, Math.max(0, ld.progress)) * 100);
      bar.hidden = false;
      bar.setAttribute("aria-valuenow", String(p));
      bar.firstChild.style.width = p + "%";
    }
    const info = $(`info-${i}`);
    if (info) info.textContent = rowInfo(i);
  }
}
function renderModelInfo() {
  paintLoads();
  const st = S.status;
  const mem = st && st.memory;
  $("mem").textContent = mem && Number.isFinite(mem.available)
    ? `Free memory: ${fmtBytes(mem.available)}${Number.isFinite(mem.total) ? " of " + fmtBytes(mem.total) : ""}` : "";
}
function renderModels() {
  const c = conv();
  const n = c && c.compare ? 2 : 1;
  const box = $("model-rows");
  const fs = focusState(box);
  box.replaceChildren(...Array.from({ length: n }, (_, i) => modelRow(i)));
  if (fs && !restoreFocus(box, fs)) { const m = /^row:(\d+):/.exec(fs.fk); const p = m && $(`pick-${m[1]}`); if (p) p.focus(); }
  const st = S.status;
  const eng = $("engine");
  if (S.statusErr) { eng.textContent = S.statusErr; eng.className = "small err-text"; }
  else if (!st) { eng.textContent = "Checking the runtime…"; eng.className = "muted small"; }
  else if (st.engine && st.engine.ok) { eng.textContent = "Engine: " + st.engine.label; eng.className = "muted small"; }
  else { eng.textContent = (st.engine && st.engine.error) || "The LM Studio runtime is not available."; eng.className = "small err-text"; }
  $("busy").hidden = !(st && st.busy);
  $("busy").textContent = (st && st.busy) || "";
  const evs = (st && Array.isArray(st.events) ? st.events : []).filter((e) => e.at > S.eventsSeen);
  $("events").hidden = !evs.length;
  $("events").replaceChildren(...evs.slice(-3).map((e) => el("span", { class: "ev", text: e.message })),
    evs.length ? el("button", { type: "button", class: "small-btn", text: "Dismiss",
                                onclick: () => {
                                  S.eventsSeen = Math.max(...evs.map((e) => e.at));
                                  renderModels();
                                  ($("unload-all").hidden ? $("compare") : $("unload-all")).focus();   // the control before the note
                                } }) : null);
  $("unload-all").hidden = !servers().length;
  // one model in both columns has one llama-server slot: its answers always come one after the other
  $("parallel-wrap").hidden = !(c && c.compare && !sameModel());
  renderModelInfo();
}

// ---------------------------------------------------------------- settings
function readParams() {
  const t = Number($("temperature").value), p = Number($("top-p").value), m = Number($("max-tokens").value);
  const lim = (S.status && S.status.limits) || { temperature: [0, 2], top_p: [0, 1], max_tokens: [1, 8192] };
  const errs = [];
  if (!($("temperature").value !== "" && t >= lim.temperature[0] && t <= lim.temperature[1])) errs.push(`Temperature must be between ${lim.temperature[0]} and ${lim.temperature[1]}.`);
  if (!($("top-p").value !== "" && p >= lim.top_p[0] && p <= lim.top_p[1])) errs.push(`Top-p must be between ${lim.top_p[0]} and ${lim.top_p[1]}.`);
  if (!(Number.isInteger(m) && m >= lim.max_tokens[0] && m <= lim.max_tokens[1])) errs.push(`Max tokens must be a whole number between ${lim.max_tokens[0]} and ${lim.max_tokens[1]}.`);
  $("settings-msg").textContent = errs.join(" ");
  $("settings-msg").classList.toggle("err-text", errs.length > 0);
  if (errs.length) return null;
  return { temperature: t, top_p: p, max_tokens: m, reasoning: $("reasoning").checked, parallel: $("parallel").checked };
}
function renderSettings() {
  $("temperature").value = String(S.set.temperature);
  $("top-p").value = String(S.set.top_p);
  $("max-tokens").value = String(S.set.max_tokens);
  $("reasoning").checked = S.set.reasoning;
  $("parallel").checked = S.set.parallel;
  const c = conv();
  $("system").value = c ? c.system : "";
  $("compare").checked = !!(c && c.compare);
  updateSystemSummary();
}
function updateSystemSummary() {
  const c = conv();
  const s = c && c.system.trim();
  $("settings-sum").textContent = s ? `System prompt: ${s.length > 50 ? s.slice(0, 47) + "…" : s}` : "No system prompt";
}
function onSettingsInput() {
  const p = readParams();
  if (!p) return;
  Object.assign(S.set, { temperature: p.temperature, top_p: p.top_p, max_tokens: p.max_tokens, reasoning: p.reasoning,
                         parallel: p.parallel });
  saveSettings();
}

// ---------------------------------------------------------------- rendering messages
// ``` / ~~~ fences become <pre><code>; the rest becomes paragraphs with line breaks, `inline code`
// and **bold**. An unclosed fence (still streaming) renders as code up to the end; its part has
// open: true and fence: the opening line's indentation and fence, which close it.
// A fence may be indented by more than 3 spaces under a list item ("1. Install:" and then
// "    ```bash"); that indentation is removed from the code lines.
const FENCE_OPEN = /^( *)(`{3,}|~{3,})\s*([^`\s]*)[^`]*$/;
const LIST_LINE = /^ *(?:[-*+]|\d{1,9}[.)])\s|^ {2,}\S/;     // a list item or its indented continuation
function splitFences(text) {
  const out = [];
  let buf = [], fence = null, lang = "", indent = 0, prev = "";
  for (let line of text.split("\n")) {
    if (fence === null) {
      const m = FENCE_OPEN.exec(line);
      if (m && (m[1].length <= 3 || (m[1].length <= 12 && LIST_LINE.test(prev)))) {
        if (buf.length) out.push({ type: "text", text: buf.join("\n") });
        buf = []; fence = m[2]; lang = m[3].slice(0, 30); indent = m[1].length;
        continue;
      }
      if (line.trim()) prev = line;
    } else {
      const t = line.trim();
      if (t.length >= fence.length && t[0] === fence[0] && /^(`+|~+)$/.test(t)) {
        out.push({ type: "code", lang, text: buf.join("\n") });
        buf = []; fence = null; prev = "";
        continue;
      }
      if (indent) line = line.replace(new RegExp(`^ {0,${indent}}`), "");
    }
    buf.push(line);
  }
  if (fence !== null) out.push({ type: "code", lang, text: buf.join("\n"), open: true, fence: " ".repeat(indent) + fence });
  else if (buf.length) out.push({ type: "text", text: buf.join("\n") });
  return out;
}
function inline(parent, text) {
  text.split("\n").forEach((ln, i) => {
    if (i) parent.append(el("br"));
    for (const seg of ln.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*)/)) {
      if (!seg) continue;
      if (seg.length > 2 && seg[0] === "`" && seg.endsWith("`")) parent.append(el("code", { class: "inline", text: seg.slice(1, -1) }));
      else if (seg.length > 4 && seg.startsWith("**") && seg.endsWith("**")) parent.append(el("strong", { text: seg.slice(2, -2) }));
      else parent.append(document.createTextNode(seg));
    }
  });
}
// A scroll box that follows its end while text arrives, until the user scrolls up in it.
function stickToEnd(box, slack) {
  box._stick = true;
  box.addEventListener("scroll", () => { box._stick = box.scrollHeight - box.scrollTop - box.clientHeight < slack; });
  return box;
}
function codeBlock(part) {
  const code = el("code", { text: part.text });
  if (part.lang) code.setAttribute("data-lang", part.lang);
  const pre = stickToEnd(el("pre", { tabindex: "0" }, code), 24);
  const copy = el("button", { type: "button", class: "small-btn copy", text: "Copy",
                              "aria-label": `Copy the ${part.lang ? part.lang + " " : ""}code`,
                              onclick: (e) => copyText(code.textContent, e.currentTarget) });   // the text so far
  const node = el("div", { class: "code" }, el("div", { class: "code-head" },
    el("span", { class: "muted small", text: part.lang || "code" }), copy), pre);
  node._code = code;
  node._pre = pre;
  return node;
}
// Blocks of a message: its code parts and the paragraphs of its text parts.
function richBlocks(text) {
  const out = [];
  for (const part of splitFences(text)) {
    if (part.type === "code") { out.push({ type: "code", lang: part.lang, text: part.text }); continue; }
    for (const para of part.text.split(/\n[ \t]*\n/)) if (para.trim()) out.push({ type: "p", lang: "", text: para.replace(/^\n+|\n+$/g, "") });
  }
  return out;
}
// Renders text into box while it streams: blocks that did not change keep their nodes, and the
// code block that grows only gets the new text appended, so its scroll position, the focus, a
// text selection and a half-done click on Copy survive every token. Only the nodes from the
// first changed block on are replaced (replaceChildren would detach the kept ones as well).
function renderRich(box, text) {
  const prev = box._rich || [];
  const blocks = richBlocks(text).map((b, i) => {
    const old = prev[i];
    if (old && old.type === b.type && old.lang === b.lang) {
      if (old.text === b.text) return old;
      if (b.type === "code" && (b.text.startsWith(old.text) || old.text.startsWith(b.text))) {
        const blk = old.nodes[0];
        if (b.text.length > old.text.length) {
          const add = b.text.slice(old.text.length);
          const last = blk._code.childNodes[blk._code.childNodes.length - 1];
          if (last && typeof last.appendData === "function") last.appendData(add); else blk._code.append(add);
        } else {
          blk._code.textContent = b.text;      // a half-typed closing fence left the code
        }
        if (blk._pre._stick) blk._pre.scrollTop = blk._pre.scrollHeight;
        return { type: b.type, lang: b.lang, text: b.text, nodes: old.nodes };
      }
    }
    if (b.type === "code") return Object.assign(b, { nodes: [codeBlock(b)] });
    const p = el("p");
    inline(p, b.text);
    return Object.assign(b, { nodes: [p] });
  });
  box._rich = blocks;
  const nodes = blocks.flatMap((b) => b.nodes);
  let k = 0;
  while (k < nodes.length && box.childNodes[k] === nodes[k]) k++;
  while (box.childNodes.length > k) box.childNodes[box.childNodes.length - 1].remove();
  for (let j = k; j < nodes.length; j++) box.append(nodes[j]);
}
function statsText(st) {
  if (!st) return "";
  const parts = [];
  if (Number.isFinite(st.tokens)) parts.push(`${num(st.tokens)} tokens`);
  if (Number.isFinite(st.tps)) parts.push(`${num(st.tps, 1)} tokens/s`);
  if (Number.isFinite(st.ttft)) parts.push(`first token after ${num(st.ttft, 1)} s`);
  if (Number.isFinite(st.prompt_tokens)) parts.push(`prompt ${num(st.prompt_tokens)} new + ${num(st.cached_tokens || 0)} cached tokens`);
  if (st.reasoning_hidden) parts.push("hidden reasoning");
  return parts.join(" · ");
}
function phaseText(msg) {
  const lv = live.get(msg) || {};
  if (lv.phase === "waiting") return "Waiting for the other answer to finish…";
  if (lv.phase === "prompt" || lv.phase === undefined) {
    const p = lv.progress;
    if (p && Number.isFinite(p.total) && p.total > 0 && Number.isFinite(p.done)) {
      return `Reading the prompt: ${num(p.done)} / ${num(p.total)} tokens${p.cached ? ` (${num(p.cached)} cached)` : ""}`;
    }
    return "Sending…";
  }
  if (lv.phase === "thinking") return "Thinking…";
  return "";
}
function fillMessage(msg) {
  const r = refs.get(msg);
  if (!r) return;
  if (msg.role === "assistant") {
    const showReasoning = !!msg.reasoning;
    r.reasoning.hidden = !showReasoning;
    if (showReasoning) {
      if (r.reasoningText.textContent !== msg.reasoning) {
        r.reasoningText.textContent = msg.reasoning;
        if (r.reasoningText._stick) r.reasoningText.scrollTop = r.reasoningText.scrollHeight;
      }
      r.reasoningSum.textContent = msg.pending && !msg.content ? "Reasoning (streaming)…" : `Reasoning · ${num(msg.reasoning.length)} characters`;
      if (msg.pending && !msg.content && !r.reasoningTouched) r.reasoning.open = true;
    }
    r.phase.textContent = msg.pending ? phaseText(msg) : "";
    r.phase.hidden = !msg.pending || !r.phase.textContent;
  }
  renderRich(r.body, msg.content);    // also removes the previous cursor
  if (msg.pending && msg.role === "assistant") r.body.append(el("span", { class: "cursor", "aria-hidden": "true" }));
  const notes = [];
  if (msg.stopped) notes.push(el("p", { class: "msg-note", text: "Stopped." }));
  if (msg.error) notes.push(errorNote(msg));
  const st = msg.stats;
  if (st && st.context_full) notes.push(el("p", { class: "msg-note warn", text: `The context window is full (${num(st.n_ctx)} tokens): the answer was cut. Start a new conversation or shorten this one.` }));
  else if (st && st.truncated) notes.push(el("p", { class: "msg-note", text: "Cut at the max tokens limit (see Settings)." }));
  r.notes.replaceChildren(...notes);
  r.stats.textContent = statsText(st);
  r.stats.hidden = !r.stats.textContent;
}
function errorNote(msg) {
  // no role=alert: old errors are drawn again on every re-render; a new one is announced once (#live)
  const n = el("div", { class: "msg-note warn" }, el("span", { text: msg.error }));
  if (msg.errorCode === "context") n.append(" ", el("button", { type: "button", class: "small-btn", text: "New conversation",
                                                               onclick: () => startNewConv(conv() ? conv().compare : false) }));
  return n;
}
function queueRender(msg) {
  dirty.add(msg);
  if (frame) return;
  frame = requestAnimationFrame(() => {
    frame = 0;
    const cols = new Set();
    for (const m of dirty) { fillMessage(m); const r = refs.get(m); if (r) cols.add(r.list); }
    dirty.clear();
    for (const list of cols) if (list._stick) list.scrollTop = list.scrollHeight;
    renderMeters();
  });
}
function messageNode(msg, c, ci, idx) {
  const list = c.cols[ci].messages;
  const isUser = msg.role === "user";
  const lastUser = isUser && list.slice(idx + 1).every((m) => m.role !== "user");
  const lastAssistant = !isUser && idx === list.length - 1;
  // compare columns share their user messages: the edit box is shown once, in the first column
  const editHere = isUser && S.editing && lastUser && !S.gen && ci === c.cols.findIndex((col) => col.messages.some((m) => m.role === "user"));
  const fk = (what) => `m:${ci}:${idx}:${what}`;
  const who = isUser ? "You" : (msg.label || "Model");
  const art = el("article", { class: `msg ${msg.role}`, "aria-label": isUser ? "Your message" : `Answer from ${who}` });
  const head = el("div", { class: "msg-head" }, el("span", { class: "who", text: who }),
                  msg.at ? el("span", { class: "muted small", text: fmtTime(msg.at) }) : null);
  art.append(head);
  const r = { art, list: null, body: el("div", { class: "md" }), notes: el("div", { class: "notes" }),
              stats: el("p", { class: "stats muted small" }) };
  if (!isUser) {
    r.reasoningSum = el("summary");
    r.reasoningText = stickToEnd(el("div", { class: "reasoning-text" }), 24);
    r.reasoning = el("details", { class: "reasoning", ontoggle: () => { r.reasoningTouched = true; } }, r.reasoningSum, r.reasoningText);
    r.phase = el("p", { class: "phase muted small", "aria-hidden": "true" });
    art.append(r.reasoning, r.phase);
  }
  if (editHere) {
    art.append(editBox(msg));
  } else {
    art.append(r.body);
  }
  art.append(r.notes, r.stats);
  if (!msg.pending && !(isUser && S.editing && lastUser)) {
    const acts = el("div", { class: "msg-acts" });
    if (msg.content) acts.append(el("button", { type: "button", class: "small-btn", text: "Copy", "data-fk": fk("copy"),
                                                "aria-label": isUser ? "Copy your message" : `Copy the answer from ${who}`,
                                                onclick: (e) => copyText(msg.content, e.currentTarget) }));
    if (lastAssistant && !S.gen) {
      const problem = readyProblem(c, [ci]);    // nothing is removed unless the new answer can start
      acts.append(el("button", { type: "button", class: "small-btn", text: "Regenerate", "data-fk": fk("regen"),
        "aria-label": `Regenerate the answer from ${who}`, disabled: !!problem, title: problem, onclick: () => regenerate([ci]) }));
    }
    if (lastUser && !S.gen) acts.append(el("button", { type: "button", class: "small-btn", text: "Edit", "data-fk": fk("edit"),
      "aria-label": "Edit your last message and send it again",
      onclick: () => { S.editing = true; S.editDraft = null; renderColumns(); focusEdit(); } }));
    if (isUser && !S.gen) acts.append(el("button", { type: "button", class: "small-btn", text: "Delete", "data-fk": fk("delete"),
      "aria-label": c.compare ? "Delete this message and its answers in both columns" : "Delete this message and its answer",
      onclick: () => deleteTurn(ci, idx) }));
    if (acts.childNodes.length) art.append(acts);
  }
  refs.set(msg, r);
  fillMessage(msg);
  return art;
}
function cancelEdit() {
  S.editing = false;
  S.editDraft = null;
  renderColumns();
  $("input").focus();
}
function editBox(msg) {
  const ta = el("textarea", { id: "edit-text", class: "edit-text", rows: "3", "aria-label": "Edit your last message" });
  ta.value = S.editDraft ?? msg.content;
  ta.addEventListener("input", () => { S.editDraft = ta.value; });
  ta.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); saveEdit(ta.value); }
    else if (e.key === "Escape") { e.preventDefault(); cancelEdit(); }
  });
  return el("div", { class: "edit-box" }, ta, el("div", { class: "tool-row" },
    el("button", { type: "button", class: "primary small-btn", text: "Save and send", "data-fk": "edit:save", onclick: () => saveEdit(ta.value) }),
    el("button", { type: "button", class: "small-btn", text: "Cancel", "data-fk": "edit:cancel", onclick: cancelEdit })));
}
function focusEdit() { const ta = $("edit-text"); if (ta) { ta.focus(); ta.setSelectionRange(ta.value.length, ta.value.length); } }

function ctxUse(c, i, draft) {
  const msgs = c.cols[i].messages;
  let base = 0, from = 0;
  for (let k = msgs.length - 1; k >= 0; k--) {
    const st = msgs[k].stats;
    if (st && Number.isFinite(st.context_used)) { base = st.context_used; from = k + 1; break; }
  }
  let chars = 0, count = 0;
  if (!base && c.system.trim()) { chars += c.system.length; count++; }
  for (let k = from; k < msgs.length; k++) { chars += msgs[k].content.length; count++; }
  if (draft) { chars += draft.length; count++; }
  return Math.round(base + chars / CHARS_PER_TOKEN + count * MSG_OVERHEAD);
}
function colCtx(i) {
  const sv = serverFor(pickPath(i));
  return sv ? sv.n_ctx : S.set.ctx;
}
function renderMeters() {
  const c = conv();
  if (!c) return;
  const draft = $("input").value;
  c.cols.forEach((col, i) => {
    const m = document.querySelector(`.col[data-col="${i}"] .meter`);
    if (!m) return;
    const used = ctxUse(c, i, draft), max = colCtx(i);
    const share = max ? used / max : 0;
    m.setAttribute("aria-valuenow", String(Math.min(used, max)));
    m.setAttribute("aria-valuemax", String(max));
    m.setAttribute("aria-valuetext", `about ${num(used)} of ${num(max)} tokens`);
    m.querySelector(".fill").style.width = Math.min(100, share * 100).toFixed(1) + "%";
    m.classList.toggle("warn", share >= CTX_WARN);
    m.parentNode.querySelector(".meter-text").textContent = `≈ ${num(used)} / ${num(max)} tokens`;
    const note = document.querySelector(`.col[data-col="${i}"] .ctx-note`);
    const full = col.messages.length && col.messages[col.messages.length - 1].stats && col.messages[col.messages.length - 1].stats.context_full;
    note.hidden = !(share >= CTX_WARN || full);
    note.textContent = share >= 1 || full
      ? "The conversation no longer fits this model's context window. Start a new conversation or shorten this one."
      : "Close to this model's context limit: start a new conversation soon, or shorten this one.";
  });
}
function renderColumns() {
  const c = conv();
  const box = $("columns");
  if (!c) { box.replaceChildren(); box.removeAttribute("data-conv"); return; }
  box.classList.toggle("two", c.compare);
  const same = box.getAttribute("data-conv") === c.id;      // another conversation opens at its end
  const keepScroll = same ? [...box.querySelectorAll(".msgs")].map((l) => ({ top: l.scrollTop, stick: l._stick !== false })) : [];
  const fs = focusState(box);
  if (!same) S.lostFocus = null;
  const cols = c.cols.map((col, i) => {
    const tag = c.compare ? "AB"[i] : "";
    const path = pickPath(i);
    const sv = serverFor(path);
    const label = path ? modelLabel(path) : "no model chosen";
    const list = stickToEnd(el("div", { class: "msgs", tabindex: "0", "data-fk": `msgs:${i}`,
                                        "aria-label": `Messages${tag ? " of model " + tag : ""}` }), 40);
    if (!col.messages.length) {
      list.append(el("p", { class: "empty muted", text: sv && sv.state === "ready"
        ? "No messages yet. Write a message below."
        : "No messages yet. Load a model above, then write a message below." }));
    }
    col.messages.forEach((m, idx) => {
      const node = messageNode(m, c, i, idx);
      refs.get(m).list = list;
      list.append(node);
    });
    const meter = el("div", { class: "meter", role: "meter", "aria-valuemin": "0", "aria-label": `Context used${tag ? " by model " + tag : ""}` },
                     el("div", { class: "fill" }));
    const state = sv && sv.state === "ready" ? "" : (sv ? " (loading)" : " (not loaded)");
    return el("section", { class: "col", "data-col": String(i), "aria-label": `Conversation${tag ? " with model " + tag : ""}` },
      el("div", { class: "col-head" },
        el("h2", { class: "col-title" }, tag ? el("span", { class: "col-tag", "aria-hidden": "true", text: tag }) : null,
           el("span", { class: "col-label", text: label + state, title: path || null })),
        el("div", { class: "meter-wrap" }, meter, el("span", { class: "meter-text muted small" }))),
      el("p", { class: "ctx-note note warn", role: "status", hidden: true }),
      list, xpRoot(c, i));
  });
  box.replaceChildren(...cols);
  box.setAttribute("data-conv", c.id);
  box.querySelectorAll(".msgs").forEach((l, i) => {
    const k = keepScroll[i];
    if (k && !k.stick) { l.scrollTop = k.top; l._stick = false; } else l.scrollTop = l.scrollHeight;
  });
  // The focus goes back to the same control. A message button that is gone while an answer is
  // generated (Regenerate) leaves the focus on its column's list and gets it back when it
  // returns, unless the user has moved on.
  const ae = document.activeElement;
  const onBody = !ae || ae === document.body;
  if (!fs && !onBody) S.lostFocus = null;
  let back = null;
  if (S.lostFocus && (fs ? fs.fk === S.lostFocus.fallback : onBody)) {
    back = byFk(box, S.lostFocus.fk);
    if (back) { back.focus(); S.lostFocus = null; }
  }
  if (!back && fs && !restoreFocus(box, fs)) {
    const m = /^m:(\d+):/.exec(fs.fk);
    S.lostFocus = { fk: fs.fk, fallback: `msgs:${m ? m[1] : 0}` };
    const n = byFk(box, S.lostFocus.fallback);
    if (n) n.focus();
  }
  renderMeters();
}

// ---------------------------------------------------------------- expert usage
// One panel per column shows the column's latest answer (web/chat-experts.js).
function xpRoot(c, i) {
  if (!XP) return null;
  const key = `${c.cols.length}:${i}`;
  let p = xpanels.get(key);
  if (!p) {
    p = new XP.ExpertPanel({ label: c.compare ? "model " + "AB"[i] : "", collapsible: true });
    xpanels.set(key, p);
  }
  const msgs = c.cols[i].messages;
  let last = null;
  for (let k = msgs.length - 1; k >= 0 && !last; k--) if (msgs[k].role === "assistant") last = msgs[k];
  p.show(last ? xstats.get(last) || null : null);
  return p.root;
}
function xpQueue() { xpanels.forEach((p) => p.queue()); }

// ---------------------------------------------------------------- sidebar
let rebuildingSidebar = false;   // the old rename box leaves the page: its blur is not a "done"
let renameStart = false;         // the next render puts the caret into a new rename box
function renderSidebar() {
  const list = $("conv-list");
  const fs = focusState(list);
  const sorted = [...S.convs].sort((a, b) => b.updated - a.updated);
  let renameBox = null;
  const items = sorted.map((c) => {
    const cur = c.id === S.cur;
    const n = c.cols[0].messages.filter((m) => m.role === "user").length;
    if (S.renaming === c.id) {
      const inp = el("input", { type: "text", class: "rename", value: S.renameDraft ?? c.title, maxlength: "120",
                                "aria-label": "New name of the conversation", "data-fk": `conv:${c.id}:rename` });
      const done = (save) => {
        if (S.renaming !== c.id) return;
        const text = inp.value;
        S.renaming = null;
        S.renameDraft = null;
        if (save && text.trim() && text.trim().slice(0, 120) !== c.title) {
          c.title = text.trim().slice(0, 120);
          c.titled = true;
          touch(c, "title");
          saveConvs();
        }
        renderSidebar();
        const b = byFk(list, `conv:${c.id}:open`);
        if (b) b.focus();
      };
      inp.addEventListener("input", () => { S.renameDraft = inp.value; });
      inp.addEventListener("keydown", (e) => {
        if (e.key === "Enter") { e.preventDefault(); done(true); } else if (e.key === "Escape") { e.preventDefault(); done(false); }
      });
      inp.addEventListener("blur", () => { if (!rebuildingSidebar) done(true); });
      renameBox = inp;
      return el("li", { class: "conv-item renaming", "data-id": c.id }, inp);
    }
    const meta = `${fmtTime(c.updated)} · ${n} ${n === 1 ? "message" : "messages"}${c.compare ? " · compare" : ""}`;
    return el("li", { class: "conv-item" + (cur ? " cur" : ""), "data-id": c.id },
      el("button", { type: "button", class: "conv-open", "aria-current": cur ? "true" : null, disabled: !!S.gen && !cur,
                     "data-fk": `conv:${c.id}:open`, onclick: () => selectConv(c.id) },
         el("span", { class: "conv-title", text: c.title }), el("span", { class: "conv-meta muted small", text: meta })),
      el("div", { class: "conv-acts" },
        el("button", { type: "button", class: "small-btn", text: "Rename", "aria-label": `Rename "${c.title}"`,
                       "data-fk": `conv:${c.id}:rename-btn`,
                       onclick: () => { S.renaming = c.id; S.renameDraft = c.title; renameStart = true; renderSidebar(); } }),
        el("button", { type: "button", class: "small-btn danger", text: "Delete", "aria-label": `Delete "${c.title}"`,
                       "data-fk": `conv:${c.id}:delete`,
                       disabled: !!S.gen && S.gen.conv === c.id, onclick: () => deleteConv(c.id) })));
  });
  rebuildingSidebar = true;
  try { list.replaceChildren(...items); } finally { rebuildingSidebar = false; }
  if (renameBox && renameStart) {
    renameStart = false;
    const inp = renameBox;
    setTimeout(() => { inp.focus(); inp.select(); }, 0);
  } else if (fs && !restoreFocus(list, fs)) {
    const b = byFk(list, `conv:${S.cur}:open`);   // its conversation is gone (deleted here or in another tab)
    if (b) b.focus();
  }
}

// ---------------------------------------------------------------- composer
function activeCols(c) { return c.cols.map((_, i) => i); }
function readyProblem(c, cols) {
  for (const i of cols) {
    const tag = c.compare ? ` (model ${"AB"[i]})` : "";
    const path = pickPath(i);
    if (!path) return `Choose a model first${tag}.`;
    const sv = serverFor(path);
    if (!sv) return `Load ${modelLabel(path)} first${tag}.`;
    if (sv.state !== "ready") return `${modelLabel(path)} is still loading${tag}.`;
  }
  return null;   // the same model in both columns is allowed: two samples of one model
}
function canRegenerate(c) {
  return !S.gen && c.cols.some((col) => {
    const m = col.messages;
    return m.length && (m[m.length - 1].role === "user" || (m.length > 1 && m[m.length - 2].role === "user"));
  });
}
function renderComposer() {
  const c = conv();
  const gen = !!S.gen;
  const ae = document.activeElement;
  const had = ae === $("send") ? "send" : ae === $("stop") ? "stop" : ae === $("regen") ? "regen" : null;
  $("send").hidden = gen;
  $("stop").hidden = !gen;
  const problem = c ? readyProblem(c, activeCols(c)) : "No conversation.";
  $("regen").disabled = !c || !canRegenerate(c) || !!problem;     // it would only remove the answer
  $("send").disabled = !!problem;
  // Send and Stop take each other's place: the focus moves along instead of falling to <body>
  if (gen && (had === "send" || had === "regen")) $("stop").focus();
  else if (!gen && had === "stop") ($("send").disabled ? $("input") : $("send")).focus();
  $("input-info").textContent = gen ? "Generating… Stop ends the answer; the text so far is kept." : (problem || "Enter sends · Shift+Enter: new line");
  $("new-conv").disabled = gen;
  $("compare").disabled = gen;
  $("export-md").disabled = !c || isEmpty(c);
  $("export-json").disabled = !c || isEmpty(c);
}
function historyFor(c, i) {
  // the column's turns as the model sees them: failed or empty answers are left out, and
  // neighbouring messages of the same role are merged (strict templates want alternation)
  const out = [];
  if (c.system.trim()) out.push({ role: "system", content: c.system });
  for (const m of c.cols[i].messages) {
    if (m.role === "assistant" && !m.content.trim()) continue;
    const last = out[out.length - 1];
    if (last && last.role === m.role && last.role !== "system") last.content += "\n\n" + m.content;
    else out.push({ role: m.role, content: m.content });
  }
  return out;
}
// Everything an answer needs, checked before the conversation is changed: valid settings and
// loaded models. Returns the settings, or null after showing what is missing.
function preflight(c, cols) {
  const params = readParams();
  if (!params) { $("settings").open = true; $("temperature").focus(); return null; }
  const problem = readyProblem(c, cols);
  if (problem) { showError(problem); return null; }
  if (cols.length > 1 && sameModel()) params.parallel = false;   // one llama-server slot: one after the other
  return params;
}
async function generate(c, cols, checked) {
  const params = checked || preflight(c, cols);
  if (!params) return;
  showError("");
  const jobs = cols.map((i) => {
    const path = pickPath(i);
    const history = historyFor(c, i);
    const msg = { role: "assistant", content: "", reasoning: "", model: path, label: modelLabel(path), pending: true, at: Date.now() };
    c.cols[i].messages.push(msg);
    live.set(msg, { phase: undefined, progress: null });
    if (XP) xstats.set(msg, new XP.ExpertStats());
    return { msg, ctrl: new AbortController(), body: { path, messages: history, params } };
  });
  S.gen = { conv: c.id, ctrls: jobs.map((j) => j.ctrl) };
  S.editing = false;
  S.editDraft = null;
  touch(c);
  saveConvs();          // the question is kept even if the tab closes while the answer streams
  renderColumns(); renderComposer(); renderSidebar();
  announce(cols.length > 1 ? "Generating the answers…" : "Generating the answer…");
  await Promise.all(jobs.map(streamAnswer));
  S.gen = null;
  touch(c);
  saveConvs();
  renderColumns(); renderComposer(); renderSidebar();
  const msgs = jobs.map((j) => j.msg);
  if (msgs.some((m) => m.error)) announce("The answer failed: " + msgs.find((m) => m.error).error);
  else if (msgs.some((m) => m.stopped)) announce("Stopped.");
  else announce("Answer finished." + (msgs[0].stats && Number.isFinite(msgs[0].stats.tokens) ? ` ${msgs[0].stats.tokens} tokens.` : ""));
  if (msgs.some((m) => m.errorCode === "not_loaded" || m.errorCode === "crashed" || m.errorCode === "unloaded")) {
    S.statusSig = "";
    refreshStatus();
  }
}
async function streamAnswer(job) {
  const { msg } = job;
  let ended = false;
  try {
    const r = await fetch("/api/chat/send", { method: "POST", headers: { "Content-Type": "application/json" },
                                              body: JSON.stringify(job.body), signal: job.ctrl.signal });
    if (!r.ok) {
      let b = null;
      try { b = await r.json(); } catch { /* not JSON */ }
      const err = new Error((b && b.error) || `HTTP ${r.status}`);
      err.code = b && b.code;
      throw err;
    }
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let k;
      while ((k = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, k).trim();
        buf = buf.slice(k + 1);
        if (!line) continue;
        let ev;
        try { ev = JSON.parse(line); } catch { continue; }
        if (onEvent(msg, ev)) ended = true;
      }
    }
    if (!ended) throw new Error("The answer broke off: the connection to the app was lost.");
  } catch (e) {
    if (e && e.name === "AbortError") msg.stopped = true;
    else if (!ended) { msg.error = (e && e.message) || String(e); if (e && e.code) msg.errorCode = String(e.code); }
  } finally {
    delete msg.pending;
    live.delete(msg);
    const xs = xstats.get(msg);
    if (xs && !xs.ended) { xs.end(null); xpQueue(); }
    queueRender(msg);
  }
}
function onEvent(msg, ev) {
  if (!ev || typeof ev !== "object") return false;
  if (XP && XP.isRouteEvent(ev)) {
    const xs = xstats.get(msg);
    if (xs) { xs.feed(ev); xpQueue(); }
    return false;
  }
  const lv = live.get(msg) || {};
  if (typeof ev.delta === "string") { msg.content += ev.delta; lv.phase = "answer"; }
  else if (typeof ev.reasoning === "string") { msg.reasoning = (msg.reasoning || "") + ev.reasoning; if (lv.phase !== "answer") lv.phase = "thinking"; }
  else if (ev.progress && typeof ev.progress === "object") { lv.progress = ev.progress; if (!lv.phase || lv.phase === "waiting") lv.phase = "prompt"; }
  else if (typeof ev.status === "string") { lv.phase = ev.status; }
  else if (ev.done && typeof ev.done === "object") {
    msg.stats = cleanStats(ev.done);
    const xs = xstats.get(msg);
    if (xs) { xs.end(ev.done.experts); xpQueue(); }
    queueRender(msg);
    return true;
  }
  else if (ev.error) { msg.error = String(ev.error); if (typeof ev.code === "string") msg.errorCode = ev.code; queueRender(msg); return true; }
  queueRender(msg);
  return false;
}
function sendMessage() {
  const c = conv();
  if (!c || S.gen) return;
  const text = $("input").value.replace(/\s+$/, "");
  if (!text.trim()) return;
  const cols = activeCols(c);
  const params = preflight(c, cols);
  if (!params) return;
  for (const i of cols) c.cols[i].messages.push({ role: "user", content: text, at: Date.now() });
  if (!c.titled) { c.title = titleFrom(text); c.titled = true; touch(c, "title"); }
  $("input").value = "";
  generate(c, cols, params);
}
// The last answer of each column is replaced: checked first, so a model that is not loaded (for
// example after the idle unload) or an invalid setting leaves the answer where it is.
function regenerate(cols) {
  const c = conv();
  if (!c || S.gen) return;
  const todo = (cols || activeCols(c)).filter((i) => {
    const m = c.cols[i].messages;
    const k = m.length && m[m.length - 1].role === "assistant" ? m.length - 2 : m.length - 1;
    return k >= 0 && m[k].role === "user";
  });
  if (!todo.length) return;
  const params = preflight(c, todo);
  if (!params) return;
  for (const i of todo) { const m = c.cols[i].messages; if (m[m.length - 1].role === "assistant") m.pop(); }
  generate(c, todo, params);
}
// A user message and the answers after it go away in every column: compare columns share their
// user messages, so the n-th user message of one column is the n-th of the other.
function deleteTurn(ci, idx) {
  const c = conv();
  if (!c || S.gen) return;
  const ord = c.cols[ci].messages.slice(0, idx + 1).filter((m) => m.role === "user").length - 1;
  if (!confirm(c.compare ? "Delete this message and its answers in both columns?" : "Delete this message and its answer?")) return;
  for (const col of c.cols) {
    let n = -1, start = -1;
    for (let k = 0; k < col.messages.length; k++) {
      if (col.messages[k].role === "user" && ++n === ord) { start = k; break; }
    }
    if (start < 0) continue;
    let end = start + 1;
    while (end < col.messages.length && col.messages[end].role !== "user") end++;
    col.messages.splice(start, end - start);
  }
  S.editing = false;
  S.editDraft = null;
  touch(c);
  saveConvs();
  renderColumns(); renderComposer(); renderSidebar();
  announce("Message deleted.");
  $("input").focus();
}
function saveEdit(raw) {
  const c = conv();
  if (!c || S.gen) return;
  const text = raw.replace(/\s+$/, "");
  if (!text.trim()) return;
  const targets = [];        // [column, index of its last user message]
  c.cols.forEach((col, i) => {
    let k = col.messages.length - 1;
    while (k >= 0 && col.messages[k].role !== "user") k--;
    if (k >= 0) targets.push([i, k]);
  });
  if (!targets.length) { cancelEdit(); return; }
  const cols = targets.map(([i]) => i);
  S.editDraft = raw;
  const params = preflight(c, cols);
  if (!params) return;       // nothing changed: the edit box stays open with the text
  for (const [i, k] of targets) {
    c.cols[i].messages[k] = { role: "user", content: text, at: Date.now() };
    c.cols[i].messages.length = k + 1;
  }
  S.editing = false;
  S.editDraft = null;
  if (c.cols.every((col) => col.messages.filter((m) => m.role === "user").length <= 1)) { c.title = titleFrom(text); touch(c, "title"); }
  generate(c, cols, params);
  $("input").focus();
}
function stopAll() {
  if (S.gen) for (const ctrl of S.gen.ctrls) ctrl.abort();
}

// ---------------------------------------------------------------- export
function slug(t) {   // a file name: letters of any script (with their accents), digits, _ and -
  const s = t.normalize("NFC").replace(/[^\p{L}\p{M}\p{N}_\- ]+/gu, "").trim().replace(/\s+/g, "-");
  return [...s].slice(0, 60).join("") || "conversation";
}
// A stopped or cut answer can end inside a code block: close it with its own opening fence, or
// every later turn of the exported file would render as code.
function closedMd(text) {
  const parts = splitFences(text), last = parts[parts.length - 1];
  return last && last.open ? text.replace(/\n*$/, "\n") + last.fence : text;
}
// A fence that nothing inside text can close (text in it shows literally, even "</details>").
function fenceFor(text) {
  const runs = text.match(/`+/g) || [];
  return "`".repeat(Math.max(3, ...runs.map((r) => r.length + 1)));
}
function exportMarkdown() {
  const c = conv();
  if (!c) return;
  const out = [`# ${c.title}`, "", `- Exported: ${new Date().toLocaleString(LOCALE)}`];
  if (c.system.trim()) out.push("", "**System prompt:**", "", c.system.split("\n").map((l) => "> " + l).join("\n"));
  c.cols.forEach((col, i) => {
    const models = [...new Set(col.messages.filter((m) => m.label).map((m) => m.label))];
    if (c.compare) out.push("", `## Model ${"AB"[i]}: ${models.join(", ") || "–"}`);
    else if (models.length) out.push(`- Model: ${models.join(", ")}`);
    for (const m of col.messages) {
      out.push("", `### ${m.role === "user" ? "You" : (m.label || "Assistant")}`, "");
      if (m.reasoning) {
        const f = fenceFor(m.reasoning);
        out.push("<details><summary>Reasoning</summary>", "", f + "text", m.reasoning, f, "", "</details>", "");
      }
      out.push(m.content ? closedMd(m.content) : "_(no text)_");
      const notes = [];
      if (m.stopped) notes.push("stopped");
      if (m.stats && m.stats.context_full) notes.push("cut: the context window was full");
      else if (m.stats && m.stats.truncated) notes.push("cut at the max tokens limit");
      if (m.error) notes.push("error: " + m.error);
      const st = statsText(m.stats);
      if (st) notes.push(st);
      if (notes.length) out.push("", `_${notes.join(" · ")}_`);
    }
  });
  download(slug(c.title) + ".md", out.join("\n") + "\n", "text/markdown");
}
function exportJSON() {
  const c = conv();
  if (!c) return;
  const doc = Object.assign({ format: CONV_FORMAT, exported: new Date().toISOString() }, cleanConv(c));
  download(slug(c.title) + ".json", JSON.stringify(doc, null, 1) + "\n", "application/json");
}

// ---------------------------------------------------------------- wiring
function renderAll() {
  renderSettings();
  renderModels();
  renderColumns();
  renderSidebar();
  renderComposer();
}
function init() {
  loadStore();
  $("composer").addEventListener("submit", (e) => { e.preventDefault(); sendMessage(); });
  $("input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (!S.gen && !$("send").disabled) sendMessage();
    }
  });
  let meterTimer = 0;
  $("input").addEventListener("input", () => { clearTimeout(meterTimer); meterTimer = setTimeout(renderMeters, 200); });
  $("stop").addEventListener("click", stopAll);
  $("regen").addEventListener("click", () => regenerate(null));
  $("new-conv").addEventListener("click", () => startNewConv($("compare").checked));
  $("export-md").addEventListener("click", exportMarkdown);
  $("export-json").addEventListener("click", exportJSON);
  $("unload-all").addEventListener("click", unloadAll);
  $("compare").addEventListener("change", (e) => {
    const c = conv();
    if (!c || S.gen) return;
    if (isEmpty(c)) {
      c.compare = e.target.checked;
      c.cols = c.compare ? [c.cols[0], { messages: [] }] : [c.cols[0]];
      touch(c, "cols", false);
      saveConvs();
      renderAll();
    } else if (startNewConv(e.target.checked)) {
      $("store-msg").textContent = e.target.checked ? "Started a new conversation for the comparison." : "Started a new single-model conversation.";
    } else {
      e.target.checked = c.compare;
    }
  });
  for (const id of ["temperature", "top-p", "max-tokens", "reasoning", "parallel"]) $(id).addEventListener("change", onSettingsInput);
  let sysTimer = 0;
  $("system").addEventListener("input", () => {
    const c = conv();
    if (!c) return;
    c.system = $("system").value;
    S.lastSystem = c.system;
    touch(c, "system");
    updateSystemSummary();
    renderMeters();
    clearTimeout(sysTimer);
    sysTimer = setTimeout(() => { sysTimer = 0; saveConvs(); saveSettings(); }, 400);
  });
  // Every change is saved when it happens. Leaving the page only saves what is still pending
  // (a system prompt being typed, an answer still streaming): a blind save of this tab's copy
  // could otherwise undo what another tab saved meanwhile.
  window.addEventListener("pagehide", () => {
    if (sysTimer) { clearTimeout(sysTimer); sysTimer = 0; saveConvs(); saveSettings(); }
    if (S.gen) { const c = S.convs.find((x) => x.id === S.gen.conv); if (c) { touch(c, "cols", false); saveConvs(); } }
  });
  // another tab saved: take over its conversations and deletions
  window.addEventListener("storage", (e) => {
    if (e.key !== CONV_KEY && e.key !== null) return;
    const res = mergeStored(parseStore(e.key === null ? storeGet(CONV_KEY) : e.newValue));
    if (res.changed) afterMerge(res);
  });
  document.addEventListener("visibilitychange", () => { if (!document.hidden) refreshStatus(); });
  renderAll();
  refreshStatus();
  setInterval(() => { if (!document.hidden) refreshStatus(); }, STATUS_EVERY);
  $("input").focus();
}
init();
