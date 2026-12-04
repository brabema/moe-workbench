"use strict";
// Regression tests for web/chat.js in a fake DOM (tests/js/fakedom.js). Run: node tests/js/chat_page.test.js
// tests/test_chat_page.py runs this file as part of the unittest suite when node is installed.
const assert = require("assert");
const path = require("path");
const { loadTab, makeStorage, controlledStream, tick, mkEvent } = require("./fakedom");

const SRC = path.join(__dirname, "..", "..", "web", "chat.js");
const CONV_KEY = "moeatlas.chat.conversations.v1";
const SET_KEY = "moeatlas.chat.settings.v1";
const A = "C:\\models\\model-a.gguf", B = "C:\\models\\model-b.gguf";

function server(path, over) {
  return Object.assign({ path, label: path === A ? "model-a.gguf" : "model-b.gguf", state: "ready", n_ctx: 8192, busy: false }, over || {});
}
function status(over) {
  return Object.assign({
    engine: { ok: true, label: "llama.cpp" }, busy: null, events: [], memory: { total: 16e9, available: 8e9 },
    servers: [server(A), server(B)],
    models: [{ path: A, label: "model-a.gguf", size: 1e9 }, { path: B, label: "model-b.gguf", size: 1e9 }],
    limits: { max_servers: 2, ctx_choices: [2048, 4096, 8192], temperature: [0, 2], top_p: [0, 1], max_tokens: [1, 8192], idle_minutes: 15 },
  }, over || {});
}
function json(obj, code) { return new Response(JSON.stringify(obj), { status: code || 200, headers: { "Content-Type": "application/json" } }); }
const user = (content) => ({ role: "user", content });
const answer = (content, extra) => Object.assign({ role: "assistant", content, label: "model-a.gguf" }, extra || {});
function conv(id, title, messages, updated, extra) {
  return Object.assign({ id, title, titled: true, created: 1, updated, system: "", cols: [{ messages }] }, extra || {});
}
function seed(shared, convs, cur, settings) {
  shared.set(CONV_KEY, JSON.stringify({ format: "moeatlas-chat/1", cur, convs }));
  shared.set(SET_KEY, JSON.stringify(Object.assign({ picks: [A, B] }, settings || {})));
}
const stored = (shared) => JSON.parse(shared.get(CONV_KEY));
const summary = (shared) => stored(shared).convs.map((c) => `${c.title}: ${c.cols[0].messages.map((m) => m.content).join(" | ")}`).sort();

// A fake app server: /api/chat/status answers with st(), every /api/chat/send gets a stream the
// test pushes lines into (srv.sends: [{body, stream}]).
function app(st) {
  const srv = { st: st || (() => status()), sends: [], starts: [] };
  srv.fetch = async (url, init) => {
    if (url.startsWith("/api/chat/status")) return json(srv.st());
    if (url === "/api/chat/send") {
      const stream = controlledStream();
      srv.sends.push({ body: JSON.parse(init.body), stream });
      return stream.response;
    }
    if (url === "/api/chat/start") { srv.starts.push(JSON.parse(init.body)); return json({ job: "j1" }); }
    if (url.startsWith("/api/job")) return json({ status: "running", progress: 0.1, message: "Loading" });
    if (url === "/api/chat/stop") return json({ ok: true, stopped: 1 });
    throw new Error("unexpected request " + url);
  };
  srv.last = () => srv.sends[srv.sends.length - 1];
  return srv;
}
async function open(srv, storage, extra) {
  const tab = loadTab(Object.assign({ src: SRC, fetch: srv.fetch, storage }, extra || {}));
  await tick(20);
  return tab;
}
async function finish(tab, srv, text) {
  for (const s of srv.sends.filter((x) => !x.closed)) {
    s.stream.push({ delta: text || "answer" });
    s.stream.push({ done: { tokens: 3 } });
    s.stream.close();
    s.closed = true;
  }
  await tick(40);
  tab.flush();
}
async function turn(tab, srv, text) {
  tab.$("input").value = text;
  tab.T.sendMessage();
  await tick(20);
  await finish(tab, srv, "answer to " + text);
}
const buttons = (tab, text, root) => (root || tab.doc).querySelectorAll("button").filter((b) => b.textContent === text);
// Deep equality through JSON: arrays made inside the page's vm context have another prototype.
const same = (actual, expected, msg) => assert.deepStrictEqual(JSON.parse(JSON.stringify(actual)), expected, msg);

const tests = [];
const test = (name, fn) => tests.push({ name, fn });

// ---------------------------------------------------------------- several tabs
test("a stale tab that closes or edits its system prompt keeps what another tab saved", async () => {
  const shared = new Map();
  seed(shared, [conv("old1", "Old", [user("q1"), answer("a1")], 1000)], "old1");
  const srv = app();
  const tabB = await open(srv, makeStorage(shared));     // no storage events: B never hears of A's saves
  const tabA = await open(srv, makeStorage(shared));
  await turn(tabA, srv, "q2");
  tabA.$("new-conv").click();
  await turn(tabA, srv, "fresh");
  const before = summary(shared);
  same(before, ["Old: q1 | a1 | q2 | answer to q2", "fresh: fresh | answer to fresh"]);
  tabB.fire("pagehide");
  same(summary(shared), before);
  tabB.$("system").value = "Be brief.";
  tabB.$("system").dispatchEvent(mkEvent("input"));
  await tick(450);                                        // the debounced save
  same(summary(shared), before);
  assert.strictEqual(stored(shared).convs.find((c) => c.id === "old1").system, "Be brief.");
  // B has taken over A's work meanwhile
  assert.strictEqual(JSON.stringify(tabB.T.S.convs.map((c) => c.title).sort()), JSON.stringify(["Old", "fresh"]));
});

test("a conversation deleted in one tab is not saved back by another", async () => {
  const shared = new Map();
  seed(shared, [conv("c1", "Keep", [user("k"), answer("k")], 2000), conv("c2", "Drop", [user("d"), answer("d")], 1000)], "c1");
  const srv = app();
  const tabB = await open(srv, makeStorage(shared));
  const tabA = await open(srv, makeStorage(shared));
  tabA.T.deleteConv("c2");
  same(stored(shared).convs.map((c) => c.id), ["c1"]);
  await turn(tabB, srv, "more");                          // B still has c2 in memory and saves
  same(stored(shared).convs.map((c) => c.id), ["c1"]);
  assert.ok(!tabB.T.S.convs.some((c) => c.id === "c2"));
});

test("tabs follow each other's saves through the storage event", async () => {
  const shared = new Map(), hub = [];
  seed(shared, [conv("c1", "First", [user("q"), answer("a")], 1000)], "c1");
  const srv = app();
  const tabA = await open(srv, makeStorage(shared, hub), { hub });
  const tabB = await open(srv, makeStorage(shared, hub), { hub });
  await turn(tabA, srv, "second question");
  await tick(10);
  const c1 = tabB.T.S.convs.find((c) => c.id === "c1");
  assert.strictEqual(c1.cols[0].messages.length, 4);
  assert.ok(tabB.doc.querySelector("#columns").textContent.includes("answer to second question"));
  tabA.T.deleteConv("c1");
  await tick(10);
  assert.ok(!tabB.T.S.convs.some((c) => c.id === "c1"));
  assert.strictEqual(tabB.T.S.convs.length, 1);           // a fresh empty conversation took its place
});

// ---------------------------------------------------------------- regenerate / edit preflight
for (const variant of ["model not loaded", "invalid temperature"]) {
  test(`Regenerate changes nothing when it cannot start (${variant})`, async () => {
    const shared = new Map();
    const msgs = [user("Write the summary"), answer("A long answer that took minutes")];
    seed(shared, [conv("c1", "t", msgs, 2)], "c1", { picks: [A, ""] });
    const srv = app(() => (variant === "model not loaded" ? status({ servers: [] }) : status()));
    const tab = await open(srv, makeStorage(shared));
    if (variant === "invalid temperature") tab.$("temperature").value = "";
    const btn = buttons(tab, "Regenerate", tab.$("columns"))[0];
    if (variant === "model not loaded") {
      assert.ok(btn.disabled, "the per-answer Regenerate is disabled");
      assert.ok(tab.$("regen").disabled, "the composer Regenerate is disabled");
    }
    tab.T.regenerate([0]);
    tab.T.regenerate(null);
    await tick(20);
    assert.strictEqual(srv.sends.length, 0);
    same(tab.T.conv().cols[0].messages.map((m) => m.content), msgs.map((m) => m.content));
    tab.fire("pagehide");
    same(stored(shared).convs[0].cols[0].messages.map((m) => m.content), msgs.map((m) => m.content));
    assert.ok(tab.$("error").textContent || tab.$("settings-msg").textContent, "the reason is shown");
  });
}

test("Save and send with the model unloaded keeps the edit box and the conversation", async () => {
  const shared = new Map();
  seed(shared, [conv("c1", "t", [user("old question"), answer("old answer")], 2)], "c1", { picks: [A, ""] });
  const srv = app(() => status({ servers: [] }));
  const tab = await open(srv, makeStorage(shared));
  buttons(tab, "Edit")[0].click();
  const ta = tab.$("edit-text");
  ta.value = "new question";
  ta.dispatchEvent(mkEvent("input"));
  buttons(tab, "Save and send")[0].click();
  assert.strictEqual(srv.sends.length, 0);
  assert.ok(tab.$("edit-text"), "the edit box is still open");
  assert.strictEqual(tab.$("edit-text").value, "new question");
  same(tab.T.conv().cols[0].messages.map((m) => m.content), ["old question", "old answer"]);
});

// ---------------------------------------------------------------- re-renders keep what is typed
test("a status refresh keeps the edit box text, the caret and the focus", async () => {
  let st = status();
  const srv = app(() => st);
  const tab = await open(srv, makeStorage());
  tab.$("input").value = "Explain MoE routing";
  tab.T.sendMessage();
  await tick(20);
  st = status({ servers: [server(A, { busy: true }), server(B)] });
  await tab.T.refreshStatus();
  await finish(tab, srv);
  buttons(tab, "Edit")[0].click();
  const ta = tab.$("edit-text");
  ta.value = "Explain MoE routing with the top-k math";
  ta.dispatchEvent(mkEvent("input"));
  ta.setSelectionRange(8, 12);
  st = status();                                          // busy flips back: the old code rebuilt the columns
  await tab.T.refreshStatus();
  assert.ok(tab.$("edit-text") === ta, "the columns were not rebuilt for a busy flag");
  st = status({ servers: [server(A, { n_ctx: 4096 }), server(B)] });   // a real change: rebuilt, draft kept
  await tab.T.refreshStatus();
  const ta2 = tab.$("edit-text");
  assert.ok(ta2 !== ta, "rebuilt");
  assert.strictEqual(ta2.value, "Explain MoE routing with the top-k math");
  assert.ok(tab.doc.activeElement === ta2, "focus");
  same([ta2.selectionStart, ta2.selectionEnd], [8, 12]);
});

test("a re-render keeps the rename text, its focus and the rename itself", async () => {
  const shared = new Map();
  seed(shared, [conv("c1", "Old name", [user("q"), answer("a")], 2)], "c1");
  const srv = app();
  const tab = await open(srv, makeStorage(shared));
  tab.doc.querySelector('[data-fk="conv:c1:rename-btn"]').click();
  await tick(5);
  const inp = tab.doc.querySelector(".rename");
  assert.ok(tab.doc.activeElement === inp, "focus");
  inp.value = "My better name";
  inp.dispatchEvent(mkEvent("input"));
  tab.T.renderSidebar();                                  // e.g. an answer ends or another tab saved
  const inp2 = tab.doc.querySelector(".rename");
  assert.ok(inp2, "still renaming");
  assert.strictEqual(inp2.value, "My better name");
  assert.ok(tab.doc.activeElement === inp2, "focus");
  inp2.dispatchEvent(Object.assign(mkEvent("keydown"), { key: "Enter" }));
  assert.strictEqual(tab.T.conv().title, "My better name");
  assert.strictEqual(stored(shared).convs[0].title, "My better name");
  assert.strictEqual(tab.doc.activeElement.getAttribute("data-fk"), "conv:c1:open");
});

test("a status refresh keeps a custom path being typed", async () => {
  let st = status();
  const srv = app(() => st);
  const tab = await open(srv, makeStorage());
  const pick = tab.$("pick-0");
  pick.value = "__custom__";
  pick.dispatchEvent(mkEvent("change"));
  const cp = tab.$("custom-0");
  assert.ok(tab.doc.activeElement === cp, "focus");
  cp.value = "D:\\exports\\olmoe-k32.gguf";
  cp.dispatchEvent(mkEvent("input"));
  st = status({ busy: "A routing measurement is running." });
  await tab.T.refreshStatus();
  assert.strictEqual(tab.$("custom-0").value, "D:\\exports\\olmoe-k32.gguf");
  assert.ok(tab.doc.activeElement === tab.$("custom-0"), "focus");
});

// ---------------------------------------------------------------- streaming code blocks
test("a streaming code block keeps its element, scroll position and Copy button", async () => {
  const srv = app();
  const tab = await open(srv, makeStorage());
  tab.$("input").value = "write code";
  tab.T.sendMessage();
  await tick(20);
  const s = srv.last().stream;
  s.push({ delta: "Here:\n```python\n" });
  for (let i = 0; i < 40; i++) s.push({ delta: `line_${i} = ${i}\n` });
  await tick(20);
  tab.flush();
  const pre = tab.doc.querySelector(".msg.assistant pre");
  const copy = tab.doc.querySelector(".msg.assistant .copy");
  pre.scrollTop = 0;
  pre.dispatchEvent(mkEvent("scroll"));                   // the user scrolled up inside the code box
  copy.focus();
  let created = 0;
  const orig = tab.doc.createElement.bind(tab.doc);
  tab.doc.createElement = (t) => { if (t === "pre") created++; return orig(t); };
  for (let i = 40; i < 60; i++) { s.push({ delta: `line_${i} = ${i}\n` }); await tick(1); tab.flush(); }
  assert.strictEqual(created, 0, "no new <pre> while the block grows");
  assert.ok(tab.doc.querySelector(".msg.assistant pre") === pre, "the same <pre>");
  assert.strictEqual(pre.scrollTop, 0, "a box the user scrolled up in does not jump");
  assert.ok(tab.doc.activeElement === copy, "Copy keeps the focus");
  copy.click();
  await tick(5);
  assert.ok(tab.clipboard[0].endsWith("line_59 = 59\n") || tab.clipboard[0].endsWith("line_59 = 59"));
  s.push({ delta: "``" });                              // half a closing fence is code for a moment
  await tick(5);
  tab.flush();
  s.push({ delta: "`\nDone." });
  await tick(5);
  tab.flush();
  assert.ok(tab.doc.querySelector(".msg.assistant pre") === pre, "closing the fence keeps the block");
  assert.ok(!pre.textContent.includes("``"), "the half fence left the code");
  assert.ok(tab.doc.querySelector(".msg.assistant .md").textContent.includes("Done."));
  s.push({ done: { tokens: 300 } });
  s.close();
  await tick(30);
  tab.flush();
});

test("a code block indented under a list item is code", () => {
  const tab = loadTab({ src: SRC, fetch: async () => json(status()), storage: makeStorage() });
  const parts = tab.T.splitFences("1. Install:\n    ```bash\n    pip install x\n      --upgrade\n    ```\n2. Run it.");
  same(parts.map((p) => p.type), ["text", "code", "text"]);
  assert.strictEqual(parts[1].text, "pip install x\n  --upgrade");
  assert.strictEqual(parts[1].lang, "bash");
  const plain = tab.T.splitFences("Text\n\n    ```\n    not a fence\n");    // indented code outside a list
  same(plain.map((p) => p.type), ["text"]);
});

// ---------------------------------------------------------------- export
test("Markdown export closes cut code blocks, fences the reasoning and keeps the title's letters", async () => {
  const shared = new Map();
  seed(shared, [conv("c1", "Árvíztűrő kód – 日本語", [
    user("Write a parser"),
    answer("Sure:\n~~~python\ndef parse(s):\n    return s.split()", { stopped: true }),
    user("Now explain it"),
    answer("It splits on whitespace.", { reasoning: "think ``` </details> <img src=x>" }),
    user("Longer"),
    answer("cut", { stats: { tokens: 5, truncated: true } })], 2)], "c1");
  const tab = await open(app(), makeStorage(shared));
  tab.T.exportMarkdown();
  const blob = tab.downloads[0];
  const text = await blob.text();
  const lines = text.split("\n");
  const fenceLines = lines.filter((l) => /^ {0,3}(`{3,}|~{3,})/.test(l));
  assert.strictEqual(fenceLines.length % 2, 0, "every fence is closed");
  assert.ok(lines.includes("~~~"), "a ~~~ block is closed with ~~~");
  assert.ok(text.includes("````text\nthink ``` </details> <img src=x>\n````"), "the reasoning is in a longer fence");
  assert.ok(text.includes("cut at the max tokens limit"));
  assert.strictEqual(tab.T.slug("Árvíztűrő kód – 日本語"), "Árvíztűrő-kód-日本語");
  assert.strictEqual(tab.T.slug("snake_case name"), "snake_case-name");
  // a fence indented under a list item is closed with the same indentation (an unindented one
  // would end the list item and open a new block)
  assert.strictEqual(tab.T.closedMd("1. Run:\n    ```bash\n    ls"), "1. Run:\n    ```bash\n    ls\n    ```");
});

// ---------------------------------------------------------------- compare
test("one model in both columns: no parallel option and no parallel request", async () => {
  const shared = new Map();
  seed(shared, [conv("c1", "t", [], 2, { cols: [{ messages: [] }, { messages: [] }] })], "c1", { picks: [A, A], parallel: true });
  const srv = app();
  const tab = await open(srv, makeStorage(shared));
  tab.$("parallel").checked = true;
  assert.ok(tab.$("parallel-wrap").hidden);
  tab.$("input").value = "hello";
  tab.T.sendMessage();
  await tick(20);
  assert.strictEqual(srv.sends.length, 2);
  assert.ok(srv.sends.every((s) => s.body.params.parallel === false));
  srv.sends[1].stream.push({ status: "waiting" });
  await tick(10);
  tab.flush();
  assert.ok(tab.$("columns").textContent.includes("Waiting for the other answer to finish"));
  await finish(tab, srv);
});

test("compare mode shows one edit box", async () => {
  const shared = new Map();
  seed(shared, [conv("c1", "t", [], 2, { cols: [{ messages: [user("q"), answer("a")] }, { messages: [user("q"), answer("b")] }] })], "c1");
  const tab = await open(app(), makeStorage(shared));
  buttons(tab, "Edit")[0].click();
  assert.strictEqual(tab.doc.querySelectorAll("textarea").filter((t) => t.id === "edit-text").length, 1);
});

// ---------------------------------------------------------------- focus and announcements
test("keyboard focus stays on a control after the re-render it causes", async () => {
  const shared = new Map();
  seed(shared, [conv("c1", "first", [user("q"), answer("a")], 3), conv("c2", "second", [user("q"), answer("a")], 2)], "c1",
       { picks: [A, ""] });
  const srv = app();
  const tab = await open(srv, makeStorage(shared));
  const open2 = tab.doc.querySelector('[data-fk="conv:c2:open"]');
  open2.focus();
  open2.click();
  assert.strictEqual(tab.doc.activeElement.getAttribute("data-fk"), "conv:c2:open");
  const regen = buttons(tab, "Regenerate", tab.$("columns"))[0];
  regen.focus();
  regen.click();
  await tick(20);
  assert.strictEqual(tab.doc.activeElement.getAttribute("data-fk"), "msgs:0", "the column keeps the focus while it answers");
  await finish(tab, srv);
  assert.strictEqual(tab.doc.activeElement.getAttribute("data-fk"), "m:0:1:regen", "Regenerate gets the focus back");
  tab.$("send").focus();
  tab.$("input").value = "next";
  tab.T.sendMessage();
  await tick(20);
  assert.ok(tab.doc.activeElement === tab.$("stop"), "Send hides: focus on Stop");
  await finish(tab, srv);
  assert.ok(tab.doc.activeElement === tab.$("send"), "Stop hides: focus on Send");
});

test("Load becoming Cancel keeps the focus on the row's button", async () => {
  const srv = app(() => status({ servers: [] }));
  const tab = await open(srv, makeStorage());
  const load = tab.$("load-0");
  load.focus();
  load.click();
  await tick(5);
  const btn = tab.doc.activeElement;
  assert.strictEqual(btn.getAttribute("data-fk"), "row:0:main");
  assert.strictEqual(btn.textContent, "Cancel");
});

test("old errors are not live regions and a switched conversation opens at its end", async () => {
  const shared = new Map();
  seed(shared, [conv("c1", "t", [user("q1"), answer("", { error: "The connection was lost.", errorCode: "server" }), user("q2"), answer("ok")], 3),
                conv("c2", "u", [user("x"), answer("y")], 2)], "c1");
  const tab = await open(app(), makeStorage(shared));
  assert.strictEqual(tab.doc.querySelectorAll("#columns [role]").filter((n) => n.getAttribute("role") === "alert").length, 0);
  const list = tab.doc.querySelector(".msgs");
  list.scrollTop = 10;
  list.dispatchEvent(mkEvent("scroll"));                  // scrolled up in c1
  tab.T.selectConv("c2");
  assert.strictEqual(tab.doc.querySelector(".msgs").scrollTop, tab.doc.querySelector(".msgs").scrollHeight);
});

test("at the limit a new conversation replaces the least recently used one, after a confirmation", async () => {
  const shared = new Map();
  const tab0 = loadTab({ src: SRC, fetch: async () => json(status()), storage: makeStorage() });
  const max = tab0.T.MAX_CONVS;
  const convs = Array.from({ length: max }, (_, i) => conv("c" + i, "conv " + i, [user("q"), answer("a")], i === 0 ? 1e13 : 1000 + i));
  seed(shared, convs, "c0");                              // c0 was created first but used last
  const asked = [];
  const tab = await open(app(), makeStorage(shared), { confirm: (q) => { asked.push(q); return asked.length > 1; } });
  assert.strictEqual(tab.T.startNewConv(false), false);   // declined: nothing changes
  assert.strictEqual(tab.T.S.convs.length, max);
  assert.ok(asked[0].includes('"conv 1"'));
  assert.strictEqual(tab.T.startNewConv(false), true);
  const ids = stored(shared).convs.map((c) => c.id);
  assert.strictEqual(ids.length, max);
  assert.ok(ids.includes("c0") && !ids.includes("c1"));
});

(async () => {
  let failed = 0;
  const only = process.argv[2];
  for (const t of tests) {
    if (only && !t.name.includes(only)) continue;
    const t0 = Date.now();
    try {
      await Promise.race([t.fn(), new Promise((_, no) => setTimeout(() => no(new Error("timed out after 20 s")), 20000).unref())]);
      console.log(`ok - ${t.name} (${Date.now() - t0} ms)`);
    } catch (e) {
      failed++;
      console.log("not ok - " + t.name + "\n" + String((e && e.stack) || e).split("\n").map((l) => "    " + l).join("\n"));
    }
  }
  console.log(`${tests.length - failed} of ${tests.length} passed`);
  process.exit(failed ? 1 : 0);
})();
