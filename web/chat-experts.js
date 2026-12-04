/* MoE Atlas chat: live expert-usage panel. Event format: docs/chat-expert-events.md.
   ExpertStats (no DOM) aggregates the routing events of one answer; ExpertPanel draws one
   ExpertStats: heatmap (layers x experts), token strip, working-set curve and a top-experts table. */
(function (root) {
"use strict";

const TOKEN_DETAIL_MAX = 4096;    // generated tokens whose experts are kept for the token strip
const STRIP_MAX = 400;            // token chips drawn (the latest ones)
const TABLE_ROWS = 30;
const LOCALE = "en-US";
// The atlas heatmap ramp (web/app.js): blue 100..700, reversed in dark mode so "rarely used"
// recedes toward the surface and "most used" stands out in both themes.
const HEAT_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
                   "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"];
const SCOPES = [["gen", "Answer"], ["prompt", "Prompt"], ["both", "Both"]];

function isRouteEvent(ev) {
  return !!ev && typeof ev === "object" &&
    ("experts_meta" in ev || "route" in ev || "route_sum" in ev || "route_note" in ev);
}
const isInt = (x, lo, hi) => Number.isInteger(x) && x >= lo && x <= hi;
function num(x, d = 0) { return Number.isFinite(x) ? new Intl.NumberFormat(LOCALE, { maximumFractionDigits: d }).format(x) : "–"; }
function pct(x, d = 1) { return Number.isFinite(x) ? num(100 * x, d) + "%" : "–"; }
function tokenText(t) {
  if (typeof t !== "string") return null;
  if (t === "") return "∅";
  return t.replace(/\r?\n/g, "↵").replace(/\t/g, "⇥");
}

// ---------------------------------------------------------------- data
class ExpertStats {
  constructor() {
    this.meta = null;
    this.notes = [];
    this.ended = false;
    this.summary = null;       // done.experts from the server
    this.rev = 0;
  }
  get L() { return this.meta ? this.meta.layers.length : 0; }
  get E() { return this.meta ? this.meta.n_experts : 0; }
  get K() { return this.meta ? this.meta.top_k : 0; }

  /** Takes any routing event of the chat stream; returns true when it was one. */
  feed(ev) {
    if (!isRouteEvent(ev)) return false;
    if ("experts_meta" in ev) this.setMeta(ev.experts_meta);
    if ("route_sum" in ev) this.addSum(ev.route_sum);
    if ("route" in ev) this.addRoute(ev.route);
    if (typeof ev.route_note === "string") this.note(ev.route_note);
    return true;
  }
  /** The answer ended; summary is done.experts (null when the engine reported nothing). */
  end(summary) {
    this.ended = true;
    this.summary = summary && typeof summary === "object" ? summary : null;
    this.rev++;
  }
  note(text) {
    const t = String(text).slice(0, 300);
    if (!this.notes.includes(t) && this.notes.length < 5) { this.notes.push(t); this.rev++; }
  }
  setMeta(m) {
    if (this.meta) return false;
    if (!m || !isInt(m.n_experts, 1, 1024) || !isInt(m.top_k, 1, Math.min(64, m.n_experts)) ||
        !Array.isArray(m.layers) || !m.layers.length || m.layers.length > 512 ||
        !m.layers.every((b, i) => isInt(b, 0, 4095) && (i === 0 || b > m.layers[i - 1]))) {
      this.note("The engine sent an expert layout the panel cannot read.");
      return false;
    }
    this.meta = { n_experts: m.n_experts, top_k: m.top_k, layers: m.layers.slice(), weights: m.weights === true,
                  source: typeof m.source === "string" ? m.source.slice(0, 100) : null };
    const n = this.L * this.E;
    this.gen = new Uint32Array(n);
    this.prompt = new Uint32Array(n);
    this.wsum = this.meta.weights ? new Float64Array(n) : null;
    this.wcnt = this.meta.weights ? new Uint32Array(n) : null;
    this.removed = new Uint8Array(n);
    this.nRemoved = 0;
    const rowOf = new Map(this.meta.layers.map((b, r) => [b, r]));
    if (m.removed && typeof m.removed === "object") {
      for (const [key, ids] of Object.entries(m.removed)) {
        const r = rowOf.get(Number(key));
        if (r === undefined || !Array.isArray(ids)) continue;
        for (const x of ids) {
          if (isInt(x, 0, this.E - 1) && !this.removed[r * this.E + x]) { this.removed[r * this.E + x] = 1; this.nRemoved++; }
        }
      }
    }
    this.genTokens = 0;
    this.promptTokens = 0;
    this.seen = new Uint8Array(n);        // touched by a generated token
    this.distinct = 0;
    this.growth = [];                     // [generated tokens, distinct pairs] after each step
    this.tokens = [];                     // {i, t, e: Uint16Array(L*K), 0xffff = none}
    this.detailFull = false;
    this.rev++;
    return true;
  }
  _rows(e) {
    if (!Array.isArray(e) || e.length !== this.L) return false;
    return e.every((row) => Array.isArray(row) && row.length >= 1 && row.length <= this.K &&
                            row.every((x) => isInt(x, 0, this.E - 1)));
  }
  addRoute(r) {
    if (Array.isArray(r)) { r.forEach((x) => this.addRoute(x)); return; }
    if (!this.meta || !r || (r.phase !== "gen" && r.phase !== "prompt") || !this._rows(r.e)) return;
    const { L, E, K } = this;
    const gen = r.phase === "gen";
    const arr = gen ? this.gen : this.prompt;
    const w = gen && this.wsum && Array.isArray(r.w) && r.w.length === L ? r.w : null;
    let det = null;
    if (gen) {
      if (this.tokens.length < TOKEN_DETAIL_MAX) det = new Uint16Array(L * K).fill(0xffff);
      else this.detailFull = true;
    }
    for (let l = 0; l < L; l++) {
      const row = r.e[l];
      const wr = w && Array.isArray(w[l]) && w[l].length === row.length ? w[l] : null;
      for (let j = 0; j < row.length; j++) {
        const idx = l * E + row[j];
        arr[idx]++;
        if (gen) {
          if (!this.seen[idx]) { this.seen[idx] = 1; this.distinct++; }
          if (wr && Number.isFinite(wr[j])) { this.wsum[idx] += wr[j]; this.wcnt[idx]++; }
          if (det) det[l * K + j] = row[j];
        }
      }
    }
    if (gen) {
      this.genTokens++;
      this.growth.push([this.genTokens, this.distinct]);
      if (det) this.tokens.push({ i: r.i, t: typeof r.t === "string" ? r.t : null, e: det });
    } else this.promptTokens++;
    this.rev++;
  }
  addSum(s) {
    if (!this.meta || !s || (s.phase !== "gen" && s.phase !== "prompt") || !isInt(s.tokens, 1, 1e9) ||
        !Array.isArray(s.c) || s.c.length !== this.L) return;
    const gen = s.phase === "gen";
    const arr = gen ? this.gen : this.prompt;
    for (let l = 0; l < this.L; l++) {
      const row = s.c[l];
      if (!Array.isArray(row)) continue;
      for (const p of row) {
        if (!Array.isArray(p) || !isInt(p[0], 0, this.E - 1) || !isInt(p[1], 1, s.tokens)) continue;
        const idx = l * this.E + p[0];
        arr[idx] += p[1];
        if (gen && !this.seen[idx]) { this.seen[idx] = 1; this.distinct++; }
      }
    }
    if (gen) { this.genTokens += s.tokens; this.growth.push([this.genTokens, this.distinct]); }
    else this.promptTokens += s.tokens;
    this.rev++;
  }
  tokensOf(scope) {
    if (!this.meta) return 0;
    return scope === "gen" ? this.genTokens : scope === "prompt" ? this.promptTokens : this.genTokens + this.promptTokens;
  }
  /** Counts of a scope ("gen", "prompt", "both"); "both" is cached per revision. */
  counts(scope) {
    if (!this.meta) return null;
    if (scope === "gen") return this.gen;
    if (scope === "prompt") return this.prompt;
    if (this._bothRev !== this.rev) {
      const b = this._both && this._both.length === this.gen.length ? this._both : new Uint32Array(this.gen.length);
      for (let i = 0; i < b.length; i++) b[i] = this.gen[i] + this.prompt[i];
      this._both = b;
      this._bothRev = this.rev;
    }
    return this._both;
  }
  /** Layer/expert/count/share/avg-weight of one cell. */
  cell(scope, row, expert) {
    const c = this.counts(scope);
    if (!c || row < 0 || row >= this.L || expert < 0 || expert >= this.E) return null;
    const idx = row * this.E + expert;
    const n = this.tokensOf(scope);
    const avgW = this.wcnt && scope !== "prompt" && this.wcnt[idx] ? this.wsum[idx] / this.wcnt[idx] : null;
    return { row, block: this.meta.layers[row], expert, count: c[idx], tokens: n, share: n ? c[idx] / n : 0,
             avgW, removed: !!this.removed[idx] };
  }
  maxShare(scope) {
    const c = this.counts(scope);
    const n = this.tokensOf(scope);
    if (!c || !n) return 0;
    let m = 0;
    for (let i = 0; i < c.length; i++) if (c[i] > m) m = c[i];
    return m / n;
  }
  /** The most used cells of a scope, most used first (ties: lower layer, then lower expert). */
  top(scope, limit = TABLE_ROWS) {
    const c = this.counts(scope);
    if (!c || limit < 1) return [];
    const best = [];
    const worse = (a, b) => c[a] < c[b] || (c[a] === c[b] && a > b);   // a ranks below b
    for (let i = 0; i < c.length; i++) {
      if (!c[i]) continue;
      if (best.length === limit && !worse(best[limit - 1], i)) continue;
      if (best.length === limit) best.pop();
      let k = best.length;
      while (k > 0 && worse(best[k - 1], i)) k--;
      best.splice(k, 0, i);
    }
    return best.map((i) => this.cell(scope, Math.floor(i / this.E), i % this.E));
  }
  /** Distinct experts used in a scope: total and the per-layer mean. */
  used(scope) {
    const c = this.counts(scope);
    if (!c) return { pairs: 0, perLayer: 0 };
    let pairs = 0;
    for (let i = 0; i < c.length; i++) if (c[i]) pairs++;
    return { pairs, perLayer: pairs / this.L };
  }
}

// ---------------------------------------------------------------- DOM helpers
function el(tag, props, ...kids) {
  const n = document.createElement(tag);
  if (props) {
    for (const [k, v] of Object.entries(props)) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") n.className = v;
      else if (k === "text") n.textContent = v;
      else if (k === "on") for (const [ev, fn] of Object.entries(v)) n.addEventListener(ev, fn);
      else if (k === "hidden") n.hidden = true;
      else n.setAttribute(k, v === true ? "" : String(v));
    }
  }
  for (const c of kids) if (c !== null && c !== undefined && c !== false) n.append(c);
  return n;
}
const SVGNS = "http://www.w3.org/2000/svg";
function svg(tag, attrs) {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, String(v));
  return n;
}
const darkQuery = root.matchMedia ? root.matchMedia("(prefers-color-scheme: dark)") : null;
function ramp() { return darkQuery && darkQuery.matches ? HEAT_RAMP.slice().reverse() : HEAT_RAMP; }
function rampGradient() { return `linear-gradient(90deg, ${ramp().join(", ")})`; }
function hexRGB(h) {
  const m = /^#?([0-9a-f]{6})$/i.exec(String(h).trim());
  if (!m) return null;
  const v = parseInt(m[1], 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}
function cssColor(node, name, fallback) {
  const v = getComputedStyle(node).getPropertyValue(name).trim();
  return v || fallback;
}

// ---------------------------------------------------------------- panel
const M = { left: 38, top: 16, right: 6, bottom: 4 };    // heatmap margins (CSS px)

class ExpertPanel {
  /** opts.label: whose panel it is, e.g. "model A" (used in the accessible names).
      opts.collapsible: the panel sits in a <details> whose summary carries the state; it opens by
      itself when the first routing arrives, unless the user has opened or closed it. */
  constructor(opts = {}) {
    this.label = opts.label || "";
    this.collapsible = !!opts.collapsible;
    this.userToggled = false;
    this.stats = null;
    this.scope = "gen";
    this.hoverTok = -1;
    this.pinTok = -1;
    this.cursor = null;        // {row, expert} from the keyboard or the mouse
    this.drawnRev = -1;
    this.chips = 0;
    this.chipBase = 0;
    this.frame = 0;
    this.tableOpen = false;
    const of = this.label ? ` of ${this.label}` : "";

    this.state = el("span", { class: "xp-state muted small" });
    this.scopeBtns = SCOPES.map(([key, text]) => el("button", {
      type: "button", class: "xp-scope small-btn", "data-scope": key, "aria-pressed": key === this.scope ? "true" : "false",
      text, on: { click: () => this.setScope(key) } }));
    this.tableBtn = el("button", { type: "button", class: "xp-table-btn small-btn", "aria-pressed": "false", text: "Table",
                                   on: { click: () => { this.tableOpen = !this.tableOpen; this.drawnRev = -1; this.queue(); } } });
    this.summary = el("p", { class: "xp-summary small" });
    this.notes = el("p", { class: "xp-notes note warn small", role: "status", hidden: true });
    this.empty = el("p", { class: "xp-empty muted small" });
    this.canvas = el("canvas", { class: "xp-heat", tabindex: "0", role: "img", "aria-label": `Expert heatmap${of}` });
    this.tip = el("div", { class: "xp-tip small", role: "tooltip", hidden: true });
    this.cursorText = el("div", { class: "sr-only", role: "status", "aria-live": "polite" });
    this.legend = el("div", { class: "xp-legend small muted" });
    this.heatWrap = el("div", { class: "xp-heat-wrap" }, this.canvas, this.tip, this.cursorText);
    this.strip = el("div", { class: "xp-strip", role: "group", "aria-label": `Generated tokens${of}: hover or focus one to outline its experts` });
    this.tokInfo = el("p", { class: "xp-tok-info small muted" });
    this.growthBox = el("div", { class: "xp-growth" });
    this.table = el("table", { class: "xp-table small", hidden: true });
    this.body = el("div", { class: "xp-body" },
      this.summary, this.notes, this.heatWrap, this.legend,
      el("h4", { class: "xp-sub", text: "Tokens" }), this.strip, this.tokInfo,
      el("h4", { class: "xp-sub", text: "Working set: distinct layer–expert pairs the answer has used" }), this.growthBox,
      this.table);
    this.section = el("section", { class: "xp", "aria-label": `Expert usage${of}` },
      el("div", { class: "xp-head" },
        this.collapsible ? null : el("h3", { class: "xp-title", text: "Experts" }), this.collapsible ? null : this.state,
        el("div", { class: "xp-tools", role: "group", "aria-label": "Which tokens to count" }, ...this.scopeBtns, this.tableBtn)),
      this.empty, this.body);
    if (this.collapsible) {
      this.sumState = el("span", { class: "xp-sum-state muted small" });
      this.root = el("details", { class: "xp-box" },
        el("summary", { class: "xp-sum" }, el("span", { class: "xp-sum-title", text: "Experts" }), " ", this.sumState),
        this.section);
      this.root.addEventListener("toggle", () => {
        if (this.autoOpening) { this.autoOpening = false; return; }
        this.userToggled = true;
        if (this.root.open) { this.drawnRev = -1; this.queue(); }
      });
    } else this.root = this.section;

    this.canvas.addEventListener("mousemove", (e) => this.onMove(e));
    this.canvas.addEventListener("mouseleave", () => { this.cursor = null; this.tip.hidden = true; this.drawnRev = -1; this.queue(); });
    this.canvas.addEventListener("keydown", (e) => this.onKey(e));
    this.canvas.addEventListener("blur", () => { this.tip.hidden = true; });
    this.strip.addEventListener("mouseover", (e) => this.onTok(e, false));
    this.strip.addEventListener("focusin", (e) => this.onTok(e, false));
    this.strip.addEventListener("mouseleave", () => this.setHover(-1));
    this.strip.addEventListener("focusout", (e) => { if (!this.strip.contains(e.relatedTarget)) this.setHover(-1); });
    this.strip.addEventListener("click", (e) => this.onTok(e, true));
    if (root.ResizeObserver) {
      this.ro = new ResizeObserver(() => { this.drawnRev = -1; this.queue(); });
      this.ro.observe(this.heatWrap);
    }
    this.onTheme = () => { this.drawnRev = -1; this.queue(); };
    if (darkQuery && darkQuery.addEventListener) darkQuery.addEventListener("change", this.onTheme);
    this.render();
  }
  destroy() {
    if (this.ro) this.ro.disconnect();
    if (darkQuery && darkQuery.removeEventListener) darkQuery.removeEventListener("change", this.onTheme);
    if (this.frame) cancelAnimationFrame(this.frame);
    this.frame = 0;
  }
  /** Shows one answer's ExpertStats (null: nothing yet). Call queue() after feeding it. */
  show(stats) {
    if (stats !== this.stats) {
      this.stats = stats || null;
      this.hoverTok = this.pinTok = -1;
      this.cursor = null;
      this.chips = 0;
      this.chipBase = 0;
      this.strip.replaceChildren();
      this.tip.hidden = true;
      this.drawnRev = -1;
    }
    this.queue();
  }
  queue() {
    if (this.frame) return;
    const raf = root.requestAnimationFrame ? root.requestAnimationFrame.bind(root) : ((f) => setTimeout(f, 16));
    this.frame = raf(() => { this.frame = 0; this.render(); });
  }
  setScope(key) {
    this.scope = key;
    this.scopeBtns.forEach((b) => b.setAttribute("aria-pressed", b.dataset.scope === key ? "true" : "false"));
    this.cursor = null;
    this.tip.hidden = true;
    this.drawnRev = -1;
    this.queue();
  }
  setHover(i) {
    if (i === this.hoverTok) return;
    this.hoverTok = i;
    this.drawnRev = -1;
    this.queue();
  }

  render() {
    const st = this.stats;
    const has = !!(st && st.meta);
    let state = "";
    if (st && !has) state = st.ended ? "not reported" : "waiting for the engine…";
    else if (has) state = st.ended ? "finished" : "live";
    if (this.state.textContent !== state) this.state.textContent = state;
    if (this.collapsible) {
      let line = "";
      if (st && !has) line = st.ended ? "· not reported by this engine" : "· waiting for the engine…";
      else if (has) {
        const u = st.used("gen"), total = st.L * st.E - st.nRemoved;
        line = `· ${state} · ${num(st.genTokens)} tokens` + (st.genTokens ? ` · ${pct(total ? u.pairs / total : 0)} of the layer–expert pairs used` : "");
      }
      if (this.sumState.textContent !== line) this.sumState.textContent = line;
      if (has && !this.root.open && !this.userToggled) { this.autoOpening = true; this.root.open = true; }
      if (!this.root.open) return;           // nothing to draw while closed
    }
    this.body.hidden = !has;
    this.empty.hidden = has;
    this.scopeBtns.concat(this.tableBtn).forEach((b) => { b.hidden = !has; });
    if (!has) {
      this.empty.textContent = !st ? "Which experts the model uses shows here while it answers. It is kept only while this page is open."
        : st.ended ? "This engine does not report which experts it uses. llama-server (the engine LM Studio ships) streams text only; an engine that follows docs/chat-expert-events.md fills this panel."
        : "Waiting for the first routing event…";
      return;
    }
    if (this.drawnRev === st.rev && this.drawnScope === this.scope) return;
    this.drawnRev = st.rev;
    this.drawnScope = this.scope;
    this.scopeBtns.forEach((b) => { b.disabled = !st.tokensOf(b.dataset.scope) && b.dataset.scope !== this.scope; });
    this.tableBtn.setAttribute("aria-pressed", this.tableOpen ? "true" : "false");
    this.renderSummary();
    this.renderNotes();
    this.drawHeat();
    this.renderLegend();
    this.renderStrip();
    this.renderGrowth();
    this.renderTable();
  }
  renderSummary() {
    const st = this.stats;
    const n = st.tokensOf(this.scope);
    const u = st.used(this.scope);
    const total = st.L * st.E - st.nRemoved;
    const what = this.scope === "gen" ? "answer tokens" : this.scope === "prompt" ? "prompt tokens" : "tokens (prompt + answer)";
    const parts = [`${num(n)} ${what}`];
    if (n) parts.push(`${num(u.pairs)} of ${num(total)} layer–expert pairs used (${pct(total ? u.pairs / total : 0)})`,
                      `${num(u.perLayer, 1)} of ${num(total / st.L, 0)} experts per layer on average`);
    parts.push(`${num(st.L)} layers × ${num(st.E)} experts, top-${st.K}`);
    if (st.meta.source) parts.push(st.meta.source);
    this.summary.textContent = parts.join(" · ");
    this.canvas.setAttribute("aria-label", `Expert heatmap${this.label ? " of " + this.label : ""}: ${this.summary.textContent}. ` +
                             "Arrow keys read the cells; the Table button lists the most used experts.");
  }
  renderNotes() {
    const st = this.stats;
    const lines = st.notes.slice();
    if (st.detailFull) lines.push(`The token strip keeps the first ${num(TOKEN_DETAIL_MAX)} tokens; the heatmap counts all of them.`);
    this.notes.hidden = !lines.length;
    this.notes.textContent = lines.join(" ");
  }
  geometry() {
    const st = this.stats;
    const width = Math.max(160, Math.floor(this.heatWrap.clientWidth || 600));
    const rowH = st.L <= 24 ? 10 : st.L <= 48 ? 6 : st.L <= 100 ? 4 : st.L <= 200 ? 2 : 1;
    const plotW = width - M.left - M.right;
    const height = M.top + st.L * rowH + M.bottom;
    return { width, height, rowH, plotW, colW: plotW / st.E };
  }
  drawHeat() {
    const st = this.stats;
    const g = this.geometry();
    const dpr = Math.min(3, root.devicePixelRatio || 1);
    const cv = this.canvas;
    if (cv.width !== Math.round(g.width * dpr) || cv.height !== Math.round(g.height * dpr)) {
      cv.width = Math.round(g.width * dpr);
      cv.height = Math.round(g.height * dpr);
      cv.style.width = g.width + "px";
      cv.style.height = g.height + "px";
    }
    this.geo = g;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const card = cssColor(this.root, "--card", "#ffffff");
    const text = cssColor(this.root, "--text", "#1f1e1c");
    const muted = cssColor(this.root, "--muted", "#6b6a65");
    const line = cssColor(this.root, "--line", "#e4e2da");
    const gone = cssColor(this.root, "--line", "#e4e2da");      // removed experts recede in both themes
    ctx.clearRect(0, 0, g.width, g.height);
    ctx.fillStyle = card;
    ctx.fillRect(0, 0, g.width, g.height);
    // cells at native size (E x L), then scaled up without smoothing
    const c = st.counts(this.scope);
    const n = st.tokensOf(this.scope);
    const mx = st.maxShare(this.scope);
    const R = ramp().map(hexRGB);
    const bg = hexRGB(card) || [255, 255, 255];
    const gr = hexRGB(gone) || [228, 226, 218];
    if (!this.off) this.off = document.createElement("canvas");
    const off = this.off;
    if (off.width !== st.E || off.height !== st.L) { off.width = st.E; off.height = st.L; }
    const octx = off.getContext("2d");
    const img = octx.createImageData(st.E, st.L);
    const px = img.data;
    for (let i = 0; i < c.length; i++) {
      let rgb = bg;
      if (st.removed[i]) rgb = gr;
      else if (c[i] && n && mx) {
        const x = (c[i] / n) / mx;
        rgb = R[Math.max(0, Math.min(R.length - 1, Math.round(x * (R.length - 1))))];
      }
      px[4 * i] = rgb[0]; px[4 * i + 1] = rgb[1]; px[4 * i + 2] = rgb[2]; px[4 * i + 3] = 255;
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, M.left, M.top, g.plotW, st.L * g.rowH);
    ctx.strokeStyle = line;
    ctx.lineWidth = 1;
    ctx.strokeRect(M.left - 0.5, M.top - 0.5, g.plotW + 1, st.L * g.rowH + 1);
    // axes: experts on top, layers on the left
    ctx.fillStyle = muted;
    ctx.font = "10px 'Segoe UI', system-ui, sans-serif";
    ctx.textBaseline = "alphabetic";
    const xt = this.expertTicks(st.E);
    xt.forEach((e, k) => {
      ctx.textAlign = xt.length > 1 && k === 0 ? "left" : xt.length > 1 && k === xt.length - 1 ? "right" : "center";
      const x = k === 0 && xt.length > 1 ? M.left + e * g.colW : k === xt.length - 1 && xt.length > 1 ? M.left + (e + 1) * g.colW : M.left + (e + 0.5) * g.colW;
      ctx.fillText(String(e), x, M.top - 4);
    });
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const every = Math.max(1, Math.ceil(12 / g.rowH));
    for (let r = 0; r < st.L; r += every) ctx.fillText("L" + st.meta.layers[r], M.left - 4, M.top + (r + 0.5) * g.rowH);
    if ((st.L - 1) % every >= every / 2) ctx.fillText("L" + st.meta.layers[st.L - 1], M.left - 4, M.top + (st.L - 0.5) * g.rowH);
    // outlines: the hovered or pinned token's experts, then the cursor cell
    const tok = this.tokenAt(this.hoverTok >= 0 ? this.hoverTok : this.pinTok);
    if (tok) {
      ctx.strokeStyle = text;
      ctx.lineWidth = 1.5;
      const w = Math.max(3, g.colW);
      for (let l = 0; l < st.L; l++) {
        for (let j = 0; j < st.K; j++) {
          const x = tok.e[l * st.K + j];
          if (x === 0xffff) continue;
          ctx.strokeRect(M.left + (x + 0.5) * g.colW - w / 2 - 1, M.top + l * g.rowH - 0.5, w + 2, g.rowH + 1);
        }
      }
    }
    if (this.cursor) {
      const { row, expert } = this.cursor;
      const w = Math.max(5, g.colW + 4);
      ctx.strokeStyle = text;
      ctx.lineWidth = 2;
      ctx.strokeRect(M.left + (expert + 0.5) * g.colW - w / 2, M.top + row * g.rowH - 2, w, g.rowH + 4);
    }
  }
  expertTicks(E) {
    if (E <= 1) return [0];
    const step = E > 128 ? 64 : E > 32 ? 16 : E > 8 ? 4 : 1;
    const t = [];
    for (let e = 0; e < E - 1; e += step) t.push(e);
    if (t.length > 1 && E - 1 - t[t.length - 1] < step / 2) t.pop();
    t.push(E - 1);
    return t;
  }
  renderLegend() {
    const st = this.stats;
    const mx = st.maxShare(this.scope);
    const kids = [el("span", { class: "xp-key" }, "Share of tokens routed to the expert: 0 ",
                     el("i", { class: "xp-ramp", style: `background:${rampGradient()}` }), ` ${pct(mx)}`)];
    if (st.nRemoved) kids.push(el("span", { class: "xp-key" }, el("i", { class: "xp-swatch xp-removed" }), " removed from this model"));
    kids.push(el("span", { class: "xp-key" }, el("i", { class: "xp-swatch xp-outline" }), " experts of the hovered token"));
    this.legend.replaceChildren(...kids);
  }
  tokenAt(i) {
    const st = this.stats;
    return st && st.meta && i >= 0 && i < st.tokens.length ? st.tokens[i] : null;
  }
  renderStrip() {
    const st = this.stats;
    const total = st.tokens.length;
    if (!total) {
      this.strip.replaceChildren(el("span", { class: "muted small",
        text: st.genTokens ? "The engine sent only totals for this answer, no per-token routing." : "No generated tokens yet." }));
      this.chips = 0;
      this.tokInfo.textContent = "";
      return;
    }
    const base = Math.max(0, total - STRIP_MAX);
    if (base !== this.chipBase || !this.chips) {          // the window moved: rebuild
      this.strip.replaceChildren();
      this.chipBase = base;
      this.chips = 0;
    }
    const frag = document.createDocumentFragment();
    for (let i = base + this.chips; i < total; i++) {
      const tk = st.tokens[i];
      const shown = tokenText(tk.t);
      frag.append(el("button", { type: "button", class: "xp-tok", "data-tok": String(i), "aria-pressed": "false",
                                 "aria-label": `Token ${tk.i + 1}${shown ? ": " + shown : ""}`,
                                 text: shown === null ? "#" + (tk.i + 1) : shown }));
    }
    if (frag.childNodes.length) {
      const stick = this.strip.scrollHeight - this.strip.scrollTop - this.strip.clientHeight < 8;
      this.strip.append(frag);
      if (stick) this.strip.scrollTop = this.strip.scrollHeight;
    }
    this.chips = total - base;
    for (const b of this.strip.children) {
      const i = Number(b.dataset.tok);
      b.classList.toggle("hot", i === this.hoverTok);
      b.setAttribute("aria-pressed", i === this.pinTok ? "true" : "false");
    }
    const sel = this.hoverTok >= 0 ? this.hoverTok : this.pinTok;
    const tk = this.tokenAt(sel);
    if (tk) {
      const shown = tokenText(tk.t);
      this.tokInfo.textContent = `Token ${num(tk.i + 1)}${shown ? " “" + shown + "”" : ""}: its experts in each of the ${st.L} layers are outlined on the heatmap` +
        (this.pinTok === sel ? " (pinned; click it again to release)." : ".");
    } else {
      this.tokInfo.textContent = base ? `The latest ${num(STRIP_MAX)} of ${num(total)} tokens. Click a token to pin it.` : "Click a token to pin it.";
    }
  }
  renderGrowth() {
    const st = this.stats;
    const box = this.growthBox;
    const pts = st.growth;
    const total = st.L * st.E - st.nRemoved;
    if (!pts.length) { box.replaceChildren(el("span", { class: "muted small", text: "No generated tokens yet." })); return; }
    const W = Math.max(200, Math.floor(box.clientWidth || 600)), H = 56, padL = 4, padR = 130, padT = 6, padB = 6;
    const xMax = Math.max(1, pts[pts.length - 1][0]);
    const yMax = Math.max(1, pts[pts.length - 1][1]);
    const sx = (x) => padL + (W - padL - padR) * (x / xMax);
    const sy = (y) => padT + (H - padT - padB) * (1 - y / yMax);
    const k = Math.max(1, Math.ceil(pts.length / 600));          // at most ~600 points
    const keep = pts.filter((_, i) => i % k === 0 || i === pts.length - 1);
    const d = [[0, 0]].concat(keep).map(([x, y]) => `${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(" ");
    const s = svg("svg", { class: "xp-growth-svg", width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img",
                           "aria-label": `Working set: ${num(yMax)} distinct layer–expert pairs after ${num(xMax)} tokens (${pct(total ? yMax / total : 0)} of the model's experts).` });
    s.append(svg("line", { class: "xp-base", x1: padL, x2: W - padR, y1: H - padB + 0.5, y2: H - padB + 0.5 }));
    s.append(svg("polyline", { class: "xp-line", points: d, fill: "none" }));
    const end = keep[keep.length - 1];
    s.append(svg("circle", { class: "xp-dot", cx: sx(end[0]), cy: sy(end[1]), r: 4 }));
    const lab = svg("text", { class: "xp-end", x: sx(end[0]) + 8, y: Math.max(12, sy(end[1]) + 4) });
    lab.textContent = `${num(end[1])} (${pct(total ? end[1] / total : 0)})`;
    s.append(lab);
    const hair = svg("line", { class: "xp-hair", y1: padT, y2: H - padB, x1: 0, x2: 0, visibility: "hidden" });
    const hint = svg("text", { class: "xp-hint", x: W - padR + 8, y: H - padB });
    s.append(hair, hint);
    const hit = svg("rect", { x: 0, y: 0, width: W - padR, height: H, fill: "transparent" });
    hit.addEventListener("mousemove", (e) => {
      const r = s.getBoundingClientRect();
      const x = Math.max(0, Math.min(xMax, ((e.clientX - r.left - padL) / (W - padL - padR)) * xMax));
      let best = pts[0];
      for (const p of pts) { if (p[0] <= x) best = p; else break; }
      hair.setAttribute("x1", sx(best[0])); hair.setAttribute("x2", sx(best[0])); hair.setAttribute("visibility", "visible");
      hint.textContent = `after ${num(best[0])} tokens: ${num(best[1])}`;
    });
    hit.addEventListener("mouseleave", () => { hair.setAttribute("visibility", "hidden"); hint.textContent = ""; });
    s.append(hit);
    box.replaceChildren(s);
  }
  renderTable() {
    const st = this.stats;
    this.table.hidden = !this.tableOpen;
    if (!this.tableOpen) return;
    const rows = st.top(this.scope, TABLE_ROWS);
    const head = el("tr", null, ...["Layer", "Expert", "Tokens", "Share", "Avg gate weight"].map((h) => el("th", { scope: "col", text: h })));
    const body = rows.map((r) => el("tr", null,
      el("td", { text: "L" + r.block }), el("td", { text: String(r.expert) }),
      el("td", { text: num(r.count) }), el("td", { text: pct(r.share) }),
      el("td", { text: r.avgW === null ? "–" : num(r.avgW, 3) })));
    const scopeName = SCOPES.find((s) => s[0] === this.scope)[1].toLowerCase();
    this.table.replaceChildren(el("caption", { text: `The ${rows.length} most used experts (${scopeName} tokens)` }),
                               el("thead", null, head), el("tbody", null, ...body));
  }

  // ------------------------------------------------------------ interaction
  cellText(cell) {
    if (!cell) return "";
    const parts = [`Layer ${cell.block} · expert ${cell.expert}`];
    if (cell.removed) parts.push("removed from this model");
    else {
      parts.push(`${num(cell.count)} of ${num(cell.tokens)} tokens (${pct(cell.share)})`);
      if (cell.avgW !== null) parts.push(`average gate weight ${num(cell.avgW, 3)}`);
    }
    return parts.join(" — ");
  }
  showTip(cell, x, y) {
    this.tip.textContent = this.cellText(cell);
    this.tip.hidden = false;
    const wrapW = this.heatWrap.clientWidth || 600;
    const tw = this.tip.offsetWidth || 220;
    let left = x + 12;
    if (left + tw > wrapW) left = Math.max(0, x - tw - 12);
    this.tip.style.left = left + "px";
    this.tip.style.top = Math.max(0, y + 12) + "px";
  }
  onMove(e) {
    const st = this.stats;
    if (!st || !st.meta || !this.geo) return;
    const r = this.canvas.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    const expert = Math.floor((x - M.left) / this.geo.colW);
    const row = Math.floor((y - M.top) / this.geo.rowH);
    if (expert < 0 || expert >= st.E || row < 0 || row >= st.L) {
      if (this.cursor) { this.cursor = null; this.drawnRev = -1; this.queue(); }
      this.tip.hidden = true;
      return;
    }
    if (!this.cursor || this.cursor.row !== row || this.cursor.expert !== expert) {
      this.cursor = { row, expert };
      this.drawnRev = -1;
      this.queue();
    }
    this.showTip(st.cell(this.scope, row, expert), x, y);
  }
  onKey(e) {
    const st = this.stats;
    if (!st || !st.meta) return;
    const moves = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] };
    if (e.key === "Escape") { this.cursor = null; this.tip.hidden = true; this.drawnRev = -1; this.queue(); return; }
    if (!(e.key in moves) && e.key !== "Home" && e.key !== "End") return;
    e.preventDefault();
    if (!this.cursor) {
      const t = st.top(this.scope, 1)[0];
      this.cursor = t ? { row: t.row, expert: t.expert } : { row: 0, expert: 0 };
    } else if (e.key === "Home") this.cursor = { row: this.cursor.row, expert: 0 };
    else if (e.key === "End") this.cursor = { row: this.cursor.row, expert: st.E - 1 };
    else {
      const [dr, de] = moves[e.key];
      const step = e.shiftKey ? 8 : 1;
      this.cursor = { row: Math.max(0, Math.min(st.L - 1, this.cursor.row + dr * step)),
                      expert: Math.max(0, Math.min(st.E - 1, this.cursor.expert + de * step)) };
    }
    const cell = st.cell(this.scope, this.cursor.row, this.cursor.expert);
    this.cursorText.textContent = this.cellText(cell);
    this.drawnRev = -1;
    this.render();
    const g = this.geo;
    this.showTip(cell, M.left + (this.cursor.expert + 1) * g.colW, M.top + (this.cursor.row + 1) * g.rowH);
  }
  onTok(e, click) {
    const b = e.target && e.target.closest ? e.target.closest(".xp-tok") : null;
    if (!b) return;
    const i = Number(b.dataset.tok);
    if (click) { this.pinTok = this.pinTok === i ? -1 : i; this.drawnRev = -1; this.queue(); }
    else this.setHover(i);
  }
}

const api = { ExpertStats, ExpertPanel, isRouteEvent, tokenText, TOKEN_DETAIL_MAX, STRIP_MAX };
if (typeof module === "object" && module && module.exports) module.exports = api;
else root.ChatExperts = api;
})(typeof window !== "undefined" ? window : globalThis);
