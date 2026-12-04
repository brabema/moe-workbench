"use strict";
// A small fake DOM, just enough to run web/chat.js under node for tests/js/chat_page.test.js.
// Not a browser: no layout, no CSS. What matters for the tests is kept close to Chrome:
// document.activeElement falls back to <body> when the focused node leaves the page, removing a
// focused node fires "blur" on it first, and a localStorage write fires "storage" in the other
// tabs (asynchronously) when they share a hub.
const fs = require("fs");
const vm = require("vm");

class FakeNode {
  constructor(doc) { this.ownerDocument = doc; this.parentNode = null; this.childNodes = []; }
  get firstChild() { return this.childNodes[0] || null; }
  get lastChild() { return this.childNodes[this.childNodes.length - 1] || null; }
  get isConnected() {
    for (let n = this; n; n = n.parentNode) if (n === this.ownerDocument.documentElement) return true;
    return false;
  }
  _detach() {
    const p = this.parentNode;
    if (!p) return;
    const doc = this.ownerDocument;
    const act = doc._active;
    if (act && this.contains(act) && act.isConnected) {     // Chrome: blur before the node leaves
      doc._active = null;
      act.dispatchEvent(mkEvent("blur"));
    }
    p.childNodes.splice(p.childNodes.indexOf(this), 1);
    this.parentNode = null;
    doc._mut.push({ type: "remove", node: this, parent: p });
  }
  append(...ns) {
    for (let n of ns) {
      if (!(n instanceof FakeNode)) n = this.ownerDocument.createTextNode(String(n));
      n._detach();
      n.parentNode = this;
      this.childNodes.push(n);
      this.ownerDocument._mut.push({ type: "add", node: n, parent: this });
    }
  }
  replaceChildren(...ns) { for (const c of [...this.childNodes]) c._detach(); this.append(...ns); }
  remove() { this._detach(); }
  contains(n) { for (; n; n = n.parentNode) if (n === this) return true; return false; }
  get textContent() { return this.childNodes.map((c) => c.textContent).join(""); }
  set textContent(v) { this.replaceChildren(); if (v !== "" && v != null) this.append(this.ownerDocument.createTextNode(String(v))); }
}
class FakeText extends FakeNode {
  constructor(doc, t) { super(doc); this.data = String(t); this.nodeType = 3; }
  get textContent() { return this.data; }
  set textContent(v) { this.data = String(v); }
  appendData(s) { this.data += s; }
}
const TEXT_FIELDS = new Set(["INPUT", "TEXTAREA"]);
class FakeElement extends FakeNode {
  constructor(doc, tag) {
    super(doc);
    this.nodeType = 1;
    this.tagName = tag.toUpperCase();
    this.attrs = new Map();
    this.listeners = {};
    this.style = {};
    this._value = "";
    this._sel = -1;
    this._caret = null;
    this.checked = false;
    this.open = false;
    this.scrollTop = 0;
    this.scrollHeight = 1000;
    this.clientHeight = 300;
  }
  get children() { return this.childNodes.filter((c) => c instanceof FakeElement); }
  setAttribute(k, v) { this.attrs.set(k, String(v)); }
  getAttribute(k) { return this.attrs.has(k) ? this.attrs.get(k) : null; }
  hasAttribute(k) { return this.attrs.has(k); }
  removeAttribute(k) { this.attrs.delete(k); }
  get id() { return this.getAttribute("id") || ""; }
  set id(v) { this.setAttribute("id", v); }
  get className() { return this.getAttribute("class") || ""; }
  set className(v) { this.setAttribute("class", v); }
  get classList() {
    const self = this;
    const get = () => self.className.split(/\s+/).filter(Boolean);
    return {
      contains: (c) => get().includes(c),
      add: (c) => { const s = new Set(get()); s.add(c); self.className = [...s].join(" "); },
      remove: (c) => { self.className = get().filter((x) => x !== c).join(" "); },
      toggle: (c, f) => {
        const has = get().includes(c);
        const want = f === undefined ? !has : !!f;
        if (want && !has) self.classList.add(c);
        if (!want && has) self.classList.remove(c);
        return want;
      },
    };
  }
  get hidden() { return this.attrs.has("hidden"); }
  set hidden(v) { if (v) this.setAttribute("hidden", ""); else this.removeAttribute("hidden"); }
  get disabled() { return this.attrs.has("disabled"); }
  set disabled(v) { if (v) this.setAttribute("disabled", ""); else this.removeAttribute("disabled"); }
  get options() { return this.querySelectorAll("option"); }
  get value() {
    if (this.tagName === "SELECT") { const o = this.options; return this._sel >= 0 && o[this._sel] ? o[this._sel].value : ""; }
    if (this.tagName === "OPTION") return this.attrs.has("value") ? this.getAttribute("value") : this.textContent;
    return this._value;
  }
  set value(v) {
    if (this.tagName === "SELECT") { this._sel = this.options.findIndex((x) => x.value === String(v)); return; }
    if (this.tagName === "OPTION") { this.setAttribute("value", v); return; }
    this._value = String(v);
    this._caret = null;
  }
  get selectionStart() { return TEXT_FIELDS.has(this.tagName) ? (this._caret ? this._caret[0] : this._value.length) : undefined; }
  get selectionEnd() { return TEXT_FIELDS.has(this.tagName) ? (this._caret ? this._caret[1] : this._value.length) : undefined; }
  setSelectionRange(a, b) { this._caret = [a, b]; }
  select() { this._caret = [0, this._value.length]; }
  addEventListener(t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); }
  removeEventListener() {}
  dispatchEvent(ev) {
    ev.target = ev.target || this;
    ev.currentTarget = this;
    for (const f of this.listeners[ev.type] || []) f.call(this, ev);
    return !ev.defaultPrevented;
  }
  click() {
    if (this.disabled) return;
    this.dispatchEvent(mkEvent("click"));
    if (this.tagName === "BUTTON" && this.getAttribute("type") === "submit") {
      let f = this.parentNode;
      while (f && f.tagName !== "FORM") f = f.parentNode;
      if (f) f.dispatchEvent(mkEvent("submit"));
    }
  }
  focus() {
    const doc = this.ownerDocument;
    const old = doc._active;
    if (old === this) return;
    doc._active = this;
    if (old && old.isConnected) old.dispatchEvent(mkEvent("blur"));
  }
  blur() { if (this.ownerDocument._active === this) { this.ownerDocument._active = null; this.dispatchEvent(mkEvent("blur")); } }
  matches(sel) { return matchCompound(this, sel); }
  querySelectorAll(sel) {
    const out = [];
    const parts = sel.trim().split(/\s+(?![^\[]*\])/);
    walk(this, (n) => { if (matchChain(n, parts, this)) out.push(n); });
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}
function mkEvent(type, extra) {
  return Object.assign({ type, defaultPrevented: false, preventDefault() { this.defaultPrevented = true; } }, extra || {});
}
function walk(n, f) { for (const c of n.childNodes) if (c instanceof FakeElement) { f(c); walk(c, f); } }
function matchCompound(n, sel) {
  const re = /\[([\w-]+)(?:="([^"]*)")?\]|([#.]?)([\w-]+)/g;
  let m, any = false;
  while ((m = re.exec(sel))) {
    any = true;
    if (m[1]) {
      if (!n.hasAttribute(m[1])) return false;
      if (m[2] !== undefined && n.getAttribute(m[1]) !== m[2]) return false;
    } else if (m[3] === "#") { if (n.id !== m[4]) return false; }
    else if (m[3] === ".") { if (!n.classList.contains(m[4])) return false; }
    else if (n.tagName !== m[4].toUpperCase()) return false;
  }
  return any;
}
function matchChain(n, parts, root) {
  if (!matchCompound(n, parts[parts.length - 1])) return false;
  let i = parts.length - 2;
  for (let p = n.parentNode; i >= 0 && p && p !== root; p = p.parentNode) if (p instanceof FakeElement && matchCompound(p, parts[i])) i--;
  return i < 0;
}
class FakeDocument {
  constructor() {
    this._mut = [];
    this._active = null;
    this.hidden = false;
    this.listeners = {};
    this.documentElement = new FakeElement(this, "html");
    this.body = new FakeElement(this, "body");
    this.documentElement.append(this.body);
  }
  createElement(t) { return new FakeElement(this, t); }
  createTextNode(t) { return new FakeText(this, t); }
  getElementById(id) { let f = null; walk(this.documentElement, (n) => { if (!f && n.id === id) f = n; }); return f; }
  querySelectorAll(s) { return this.documentElement.querySelectorAll(s); }
  querySelector(s) { return this.documentElement.querySelector(s); }
  get activeElement() { return this._active && this._active.isConnected ? this._active : this.body; }
  addEventListener(t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); }
  execCommand() { return true; }
}

// The static part of web/chat.html that chat.js uses (ids, tags, types).
function buildPage(doc) {
  const E = (tag, id, attrs, parent) => {
    const n = doc.createElement(tag);
    if (id) n.id = id;
    for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, v);
    (parent || doc.body).append(n);
    return n;
  };
  E("div", "error", { hidden: "" });
  const side = E("aside", null, { class: "conv-side" });
  E("button", "new-conv", { type: "button" }, side);
  E("ul", "conv-list", {}, side);
  E("button", "export-md", { type: "button" }, side);
  E("button", "export-json", { type: "button" }, side);
  E("p", "store-msg", {}, side);
  const main = E("main", "main");
  E("span", "engine", {}, main);
  E("div", "model-rows", {}, main);
  E("input", "compare", { type: "checkbox" }, main);
  E("span", "mem", {}, main);
  E("button", "unload-all", { type: "button", hidden: "" }, main);
  E("div", "events", { hidden: "" }, main);
  E("p", "busy", { hidden: "" }, main);
  const det = E("details", "settings", {}, main);
  E("span", "settings-sum", {}, det);
  E("textarea", "system", {}, det);
  E("input", "temperature", { type: "number" }, det);
  E("input", "top-p", { type: "number" }, det);
  E("input", "max-tokens", { type: "number" }, det);
  E("input", "reasoning", { type: "checkbox" }, det);
  const pw = E("label", "parallel-wrap", { hidden: "" }, det);
  E("input", "parallel", { type: "checkbox" }, pw);
  E("p", "settings-msg", {}, det);
  E("section", "columns", {}, main);
  const form = E("form", "composer", {}, main);
  E("textarea", "input", {}, form);
  E("span", "input-info", {}, form);
  E("button", "regen", { type: "button" }, form);
  E("button", "stop", { type: "button", hidden: "" }, form);
  E("button", "send", { type: "submit" }, form);
  E("div", "live", {}, main);
}

// localStorage of one tab. Tabs that share `shared` (a Map) see the same data; with a hub (an
// array the tabs register in), a write fires "storage" in every other tab of the hub.
function makeStorage(shared, hub) {
  const m = shared || new Map();
  const st = {
    _m: m,
    getItem: (k) => (m.has(k) ? m.get(k) : null),
    setItem: (k, v) => {
      const old = m.has(k) ? m.get(k) : null;
      m.set(k, String(v));
      if (hub) for (const tab of hub) if (tab.storage !== st) setTimeout(() => tab.fire("storage", { key: k, newValue: String(v), oldValue: old }), 0);
    },
    removeItem: (k) => m.delete(k),
  };
  return st;
}

const EXPOSE = ["S", "conv", "renderColumns", "renderSidebar", "renderModels", "renderAll", "refreshStatus", "saveConvs",
                "regenerate", "sendMessage", "saveEdit", "generate", "exportMarkdown", "splitFences", "renderRich",
                "startNewConv", "selectConv", "deleteConv", "slug", "closedMd", "MAX_CONVS"];

// Loads chat.js into a fresh "tab". opts: src, fetch(url, init) -> Response, storage, hub, confirm.
function loadTab(opts) {
  const doc = new FakeDocument();
  buildPage(doc);
  const rafq = [];
  const winListeners = {};
  const downloads = [];
  const ctx = {
    console, document: doc, localStorage: opts.storage || makeStorage(),
    fetch: opts.fetch, Intl, Number, Math, JSON, Date, Promise, Map, Set, WeakMap, Array, Object, String, RegExp, Error,
    TextDecoder, TextEncoder, AbortController, Blob, Response, ReadableStream,
    setTimeout, clearTimeout, setInterval: () => 0,
    requestAnimationFrame: (f) => { rafq.push(f); return rafq.length; },
    confirm: opts.confirm || (() => true),
    navigator: { clipboard: { writeText: async (t) => { tab.clipboard.push(t); } } },
    URL: { createObjectURL: (b) => { downloads.push(b); return "blob:x"; }, revokeObjectURL() {} },
    Node: FakeNode,
    Event: function (t) { return mkEvent(t); },
  };
  ctx.window = { addEventListener: (t, f) => { (winListeners[t] = winListeners[t] || []).push(f); } };
  const tab = {
    ctx, doc, downloads, clipboard: [], storage: ctx.localStorage,
    flush: () => { while (rafq.length) rafq.shift()(); },
    fire: (t, ev) => (winListeners[t] || []).forEach((f) => f(ev || {})),
    $: (id) => doc.getElementById(id),
  };
  if (opts.hub) opts.hub.push(tab);
  vm.createContext(ctx);
  const src = fs.readFileSync(opts.src, "utf8");
  const expose = EXPOSE.map((n) => `${n}: typeof ${n} === "undefined" ? undefined : ${n}`).join(", ");
  vm.runInContext(src + `\n;globalThis.__T = { ${expose} };`, ctx, { filename: "chat.js" });
  tab.T = ctx.__T;
  return tab;
}

// An NDJSON response whose lines the test pushes.
function controlledStream() {
  let ctrl;
  const enc = new TextEncoder();
  const body = new ReadableStream({ start(c) { ctrl = c; } });
  return {
    response: new Response(body, { status: 200, headers: { "Content-Type": "application/x-ndjson" } }),
    push: (obj) => ctrl.enqueue(enc.encode(JSON.stringify(obj) + "\n")),
    close: () => ctrl.close(),
  };
}
const tick = (ms = 5) => new Promise((r) => setTimeout(r, ms));

module.exports = { loadTab, makeStorage, controlledStream, tick, mkEvent };
