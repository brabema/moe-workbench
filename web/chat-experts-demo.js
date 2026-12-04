/* Synthetic routing events for web/chat-experts-demo.html (no model runs). The events follow
   docs/chat-expert-events.md and go through the same ExpertStats.feed() the chat uses. */
(function () {
"use strict";
const { ExpertStats, ExpertPanel } = window.ChatExperts;
const $ = (id) => document.getElementById(id);

const E = 256, K = 8;
const LAYERS = Array.from({ length: 75 }, (_, i) => i + 3);       // GLM-5.3-like: MoE blocks 3..77
const PROMPT_TOKENS = 300;
const ANSWER = "Mixture-of-experts models send every token to a few experts in each layer. " +
  "This panel shows which ones: a bright cell means that many tokens of the answer were routed to that expert. " +
  "Hover a token below to outline its experts. The working-set curve counts the distinct experts the answer has touched, " +
  "which is what an on-demand weight loader has to fetch. Pruned experts stay grey because the router can no longer choose them. " +
  "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n";

function rng(seed) {                      // mulberry32
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gauss(r) { return Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r()); }
function pieces(text) {                   // word-ish tokens, long words split in two
  const out = [];
  for (const m of text.match(/\s*[^\s]+|\s+/g) || []) {
    if (m.trim().length > 7) { const h = Math.ceil(m.length / 2); out.push(m.slice(0, h), m.slice(h)); }
    else out.push(m);
  }
  return out;
}

// one router: per-layer log-preferences; "removed" experts can never be chosen
function makeRouter(seed, keep) {
  const r = rng(seed);
  const pref = LAYERS.map(() => Float64Array.from({ length: E }, () => 2.0 * gauss(r)));
  const removed = {};
  if (keep < E) {
    LAYERS.forEach((b, l) => {
      const order = Array.from({ length: E }, (_, e) => e).sort((x, y) => pref[l][x] - pref[l][y]);
      const gone = order.slice(0, E - keep).sort((x, y) => x - y);
      removed[String(b)] = gone;
      for (const e of gone) pref[l][e] = -Infinity;
    });
  }
  const noise = rng(seed * 7 + 1);
  let topic = LAYERS.map(() => new Float64Array(E));
  return {
    removed,
    shift() { topic = LAYERS.map(() => Float64Array.from({ length: E }, () => (noise() < 0.06 ? 2.2 : 0))); },
    route() {
      const e = [], w = [];
      for (let l = 0; l < LAYERS.length; l++) {
        const s = new Float64Array(E);
        for (let x = 0; x < E; x++) s[x] = pref[l][x] + topic[l][x] + 0.6 * gauss(noise);
        const idx = Array.from({ length: E }, (_, x) => x).sort((a, b) => s[b] - s[a]).slice(0, K);
        const g = idx.map((x) => 1 / (1 + Math.exp(-s[x])));
        const sum = g.reduce((a, b) => a + b, 0) || 1;
        e.push(idx);
        w.push(g.map((v) => Math.round((v / sum) * 1e4) / 1e4));
      }
      return { e, w };
    },
  };
}

const cols = [
  { tag: "A", title: "A · full model (synthetic, 256 experts)", keep: E, seed: 11 },
  { tag: "B", title: "B · pruned to 128 experts per layer (synthetic)", keep: 128, seed: 11 },
];
let timer = 0, paused = false, step = 0;
const toks = pieces(ANSWER);

function build() {
  const box = $("columns");
  box.replaceChildren();
  for (const c of cols) {
    c.panel = c.panel || new ExpertPanel({ label: "model " + c.tag });
    c.text = document.createElement("div");
    c.text.className = "demo-answer";
    const head = document.createElement("div");
    head.className = "col-head";
    const h = document.createElement("h2");
    h.className = "col-title";
    h.textContent = c.title;
    head.append(h);
    const sec = document.createElement("section");
    sec.className = "col";
    sec.setAttribute("aria-label", c.title);
    sec.append(head, c.text, c.panel.root);
    box.append(sec);
  }
}

function start() {
  clearInterval(timer);
  step = 0;
  paused = false;
  $("pause").textContent = "Pause";
  for (const c of cols) {
    c.router = makeRouter(c.seed, c.keep);
    c.stats = new ExpertStats();
    c.text.textContent = "";
    c.panel.show(c.stats);
    const meta = { format: "moeatlas-route/1", n_experts: E, top_k: K, layers: LAYERS, weights: true,
                   removed: c.router.removed, source: "synthetic demo router" };
    c.stats.feed({ experts_meta: meta });
    // the prompt as one route_sum
    const counts = LAYERS.map(() => new Map());
    for (let t = 0; t < PROMPT_TOKENS; t++) {
      if (t % 60 === 0) c.router.shift();
      c.router.route().e.forEach((row, l) => row.forEach((x) => counts[l].set(x, (counts[l].get(x) || 0) + 1)));
    }
    c.stats.feed({ route_sum: { phase: "prompt", tokens: PROMPT_TOKENS, c: counts.map((m) => [...m.entries()].sort((a, b) => a[0] - b[0])) } });
    c.panel.queue();
  }
  tick();
}

function tick() {
  clearInterval(timer);
  const rate = Number($("speed").value) || 10;
  timer = setInterval(() => {
    if (paused) return;
    if (step >= toks.length) {
      clearInterval(timer);
      for (const c of cols) {
        c.stats.end({ tokens: c.stats.genTokens, prompt_tokens: c.stats.promptTokens, dropped: 0, source: "synthetic demo router" });
        c.panel.queue();
      }
      $("demo-status").textContent = `Finished: ${toks.length} tokens.`;
      return;
    }
    if (step % 25 === 0) cols.forEach((c) => c.router.shift());
    for (const c of cols) {
      const { e, w } = c.router.route();
      c.stats.feed({ route: { i: step, phase: "gen", t: toks[step], e, w } });
      c.text.textContent += toks[step];
      c.panel.queue();
    }
    step++;
    $("demo-status").textContent = `${step} of ${toks.length} tokens`;
  }, 1000 / rate);
}

$("replay").addEventListener("click", start);
$("pause").addEventListener("click", () => {
  paused = !paused;
  $("pause").textContent = paused ? "Resume" : "Pause";
});
$("speed").addEventListener("change", () => { if (step < toks.length) tick(); });
build();
start();
})();
