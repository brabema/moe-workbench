// node tests/js/chat_experts.test.js : the DOM-free part of web/chat-experts.js (ExpertStats).
"use strict";
const assert = require("assert");
const path = require("path");
const X = require(path.join(__dirname, "..", "..", "web", "chat-experts.js"));

const tests = [];
const test = (name, fn) => tests.push([name, fn]);
const meta = (o = {}) => ({ format: "moeatlas-route/1", n_experts: 4, top_k: 2, layers: [3, 5], weights: true,
                            removed: {}, source: "fake", ...o });

test("isRouteEvent tells routing lines from the others", () => {
  assert.ok(X.isRouteEvent({ route: {} }));
  assert.ok(X.isRouteEvent({ experts_meta: {} }));
  assert.ok(X.isRouteEvent({ route_sum: {} }));
  assert.ok(X.isRouteEvent({ route_note: "x" }));
  assert.ok(!X.isRouteEvent({ delta: "x" }));
  assert.ok(!X.isRouteEvent(null));
  assert.ok(!X.isRouteEvent("route"));
});

test("routes before experts_meta are ignored", () => {
  const s = new X.ExpertStats();
  assert.strictEqual(s.feed({ route: { i: 0, phase: "gen", e: [[0, 1], [2, 3]] } }), true);
  assert.strictEqual(s.meta, null);
  assert.strictEqual(s.tokensOf("gen"), 0);
  assert.strictEqual(s.counts("gen"), null);
});

test("generated routes are counted, weighted and kept per token", () => {
  const s = new X.ExpertStats();
  s.feed({ experts_meta: meta() });
  s.feed({ route: { i: 0, phase: "gen", t: " a", e: [[0, 1], [2, 3]], w: [[0.6, 0.4], [0.5, 0.5]] } });
  s.feed({ route: [{ i: 1, phase: "gen", t: "\n", e: [[0, 2], [3]], w: [[0.8, 0.2], [1]] }] });
  assert.strictEqual(s.genTokens, 2);
  assert.deepStrictEqual(Array.from(s.gen), [2, 1, 1, 0, 0, 0, 1, 2]);
  const c = s.cell("gen", 0, 0);
  assert.strictEqual(c.block, 3);
  assert.strictEqual(c.count, 2);
  assert.strictEqual(c.share, 1);
  assert.ok(Math.abs(c.avgW - 0.7) < 1e-9);
  assert.strictEqual(s.distinct, 5);
  assert.deepStrictEqual(s.growth, [[1, 4], [2, 5]]);
  assert.strictEqual(s.tokens.length, 2);
  assert.deepStrictEqual(Array.from(s.tokens[1].e), [0, 2, 3, 0xffff]);
  assert.strictEqual(X.tokenText(s.tokens[1].t), "↵");
  assert.strictEqual(s.maxShare("gen"), 1);
});

test("prompt sums and both-scope counts", () => {
  const s = new X.ExpertStats();
  s.feed({ experts_meta: meta() });
  s.feed({ route_sum: { phase: "prompt", tokens: 10, c: [[[0, 10], [3, 4]], [[1, 6]]] } });
  s.feed({ route: { i: 0, phase: "gen", e: [[3, 1], [1, 2]] } });
  assert.strictEqual(s.tokensOf("prompt"), 10);
  assert.strictEqual(s.tokensOf("both"), 11);
  assert.strictEqual(s.cell("both", 0, 3).count, 5);
  assert.strictEqual(s.cell("both", 1, 1).count, 7);
  assert.strictEqual(s.cell("prompt", 0, 1).count, 0);
  assert.strictEqual(s.distinct, 4, "prompt tokens do not grow the generated working set");
  // the both-scope cache follows new events
  s.feed({ route: { i: 1, phase: "gen", e: [[3, 0], [1, 0]] } });
  assert.strictEqual(s.cell("both", 0, 3).count, 6);
  assert.strictEqual(s.cell("prompt", 0, 0).avgW, null);
});

test("top() ranks by count, then layer, then expert", () => {
  const s = new X.ExpertStats();
  s.feed({ experts_meta: meta({ weights: false }) });
  s.feed({ route: { i: 0, phase: "gen", e: [[2, 1], [0, 1]] } });
  s.feed({ route: { i: 1, phase: "gen", e: [[2, 3], [0, 3]] } });
  s.feed({ route: { i: 2, phase: "gen", e: [[2, 0], [1, 2]] } });
  const t = s.top("gen", 3).map((c) => [c.block, c.expert, c.count]);
  assert.deepStrictEqual(t, [[3, 2, 3], [5, 0, 2], [5, 1, 2]]);
  assert.strictEqual(s.top("gen", 0).length, 0);
  assert.strictEqual(s.top("gen", 100).length, 8);
  assert.deepStrictEqual(s.used("gen"), { pairs: 8, perLayer: 4 });
});

test("malformed routes and sums are skipped", () => {
  const s = new X.ExpertStats();
  s.feed({ experts_meta: meta() });
  const bad = [
    { i: 0, phase: "gen", e: [[0, 1]] },                 // one layer missing
    { i: 0, phase: "gen", e: [[0, 1, 2], [0, 1]] },      // more than top_k
    { i: 0, phase: "gen", e: [[0, 4], [0, 1]] },         // id out of range
    { i: 0, phase: "gen", e: [[], [0, 1]] },             // empty row
    { i: 0, phase: "x", e: [[0, 1], [0, 1]] },
    null,
  ];
  bad.forEach((r) => s.feed({ route: r }));
  s.feed({ route_sum: { phase: "prompt", tokens: 2, c: [[[0, 3]], []] } });     // count > tokens: pair skipped
  s.feed({ route_sum: { phase: "prompt", tokens: 2, c: [[]] } });               // wrong shape: skipped
  assert.strictEqual(s.genTokens, 0);
  assert.strictEqual(s.tokensOf("prompt"), 2);
  assert.strictEqual(s.cell("prompt", 0, 0).count, 0);
});

test("removed experts, layout errors, notes and end()", () => {
  const s = new X.ExpertStats();
  assert.strictEqual(s.setMeta({ n_experts: 4, top_k: 9, layers: [1] }), false);
  assert.strictEqual(s.meta, null);
  assert.strictEqual(s.notes.length, 1);
  assert.strictEqual(s.setMeta({ n_experts: 4, top_k: 2, layers: [2, 1] }), false);
  assert.ok(s.setMeta(meta({ removed: { "5": [3, 3, 9], "4": [0] } })));
  assert.strictEqual(s.nRemoved, 1);
  assert.ok(s.cell("gen", 1, 3).removed);
  assert.strictEqual(s.setMeta(meta()), false, "a second layout is ignored");
  s.feed({ route_note: "dropped" });
  s.feed({ route_note: "dropped" });
  assert.deepStrictEqual(s.notes.slice(1), ["dropped"]);
  const rev = s.rev;
  s.end({ tokens: 0, prompt_tokens: 0, dropped: 0, source: "fake" });
  assert.ok(s.ended && s.rev > rev);
  assert.strictEqual(s.summary.source, "fake");
});

test("the token strip keeps at most TOKEN_DETAIL_MAX tokens", () => {
  const s = new X.ExpertStats();
  s.feed({ experts_meta: meta({ weights: false }) });
  for (let i = 0; i < X.TOKEN_DETAIL_MAX + 3; i++) s.feed({ route: { i, phase: "gen", e: [[0, 1], [2, 3]] } });
  assert.strictEqual(s.tokens.length, X.TOKEN_DETAIL_MAX);
  assert.ok(s.detailFull);
  assert.strictEqual(s.genTokens, X.TOKEN_DETAIL_MAX + 3);
  assert.strictEqual(s.cell("gen", 0, 0).count, X.TOKEN_DETAIL_MAX + 3);
});

let failed = 0;
for (const [name, fn] of tests) {
  try { fn(); console.log("ok   " + name); }
  catch (e) { failed++; console.log("FAIL " + name + "\n     " + (e && e.stack || e)); }
}
console.log(`${tests.length - failed}/${tests.length} passed`);
process.exit(failed ? 1 : 0);
