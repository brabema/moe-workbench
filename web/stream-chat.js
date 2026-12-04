"use strict";

const $ = (id) => document.getElementById(id);
const endpoint = "/api/chat/streamed";
const archiveEndpoint = `${endpoint}/chats`;
const defaultChatUrl = new URL("http://127.0.0.1:18765/stream-chat.html");
const legacyKey = "moe-atlas-stream-chat-v1";
const migrationKey = "moe-atlas-stream-chat-migration-v1";
const selectionKey = "moe-atlas-stream-chat-selected-v2";
const draftKey = "moe-atlas-stream-chat-draft-v2";
const limitFields = ["n-ctx", "max-tokens", "download-gib"];
const state = {
  ready: false, archiveReady: false, loadingChat: false, readOnly: false, request: null,
  chatId: null, chats: [], source: null, turns: [], layers: [], defaults: {},
};
const empty = $("empty");
const number = new Intl.NumberFormat("en-US");
const decimal = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });

function showError(message, recoveryUrl) {
  $("error").textContent = message;
  $("error").hidden = !message;
  if (recoveryUrl) {
    const link = document.createElement("a");
    link.href = recoveryUrl.href;
    link.textContent = "Open streamed chat on port 18765.";
    $("error").append(" ", link);
  }
}

function showMissingEndpoint() {
  const loopback = ["127.0.0.1", "localhost", "[::1]"].includes(location.hostname);
  const alternate = loopback && location.port !== defaultChatUrl.port ? defaultChatUrl : null;
  if (alternate && location.protocol === "http:" && location.port === "8766") {
    $("input-info").textContent = "Opening streamed chat…";
    location.replace(alternate.href);
    return true;
  }
  showError("Streamed chat requires the updated Linux or WSL server.", alternate);
  return false;
}

function renderControls() {
  const archiveDisabled = !state.archiveReady || state.loadingChat || state.request !== null;
  const disabled = !state.ready || archiveDisabled || state.readOnly;
  for (const id of [...limitFields, "input", "send"]) {
    $(id).disabled = disabled;
  }
  $("source").disabled = disabled || state.source !== null;
  $("saved-chats").disabled = archiveDisabled;
  $("new-chat").disabled = archiveDisabled;
  $("stop").hidden = state.request === null;
}

function message(author, text, progress) {
  empty.hidden = true;
  const article = document.createElement("article");
  article.className = `msg ${author === "You" ? "user" : "assistant"}`;
  const header = document.createElement("header");
  header.className = "msg-head";
  const label = document.createElement("span");
  label.className = "who";
  label.textContent = author;
  header.append(label);
  const body = document.createElement("div");
  body.style.whiteSpace = "pre-wrap";
  const content = document.createTextNode(text);
  body.append(content);
  article.append(header, body);
  if (progress) article.append(progress);
  const list = $("messages");
  list.append(article);
  list.scrollTop = list.scrollHeight;
  return content;
}

function createReplyProgress() {
  const element = document.createElement("div");
  element.className = "stream-status";
  element.setAttribute("role", "status");
  const spinner = document.createElement("span");
  spinner.className = "stream-status-spinner";
  spinner.setAttribute("aria-hidden", "true");
  const label = document.createElement("span");
  label.textContent = "Starting the streamed model…";
  element.append(spinner, label);
  return { element, label };
}

function appendDelta(answer, text) {
  const list = $("messages");
  const atBottom = list.scrollHeight - list.scrollTop - list.clientHeight < 24;
  answer.appendData(text);
  if (atBottom) list.scrollTop = list.scrollHeight;
}

function readSession(key) {
  try {
    return sessionStorage.getItem(key);
  } catch {
    return null;
  }
}

function writeSession(key, value) {
  try {
    if (value === null) sessionStorage.removeItem(key);
    else sessionStorage.setItem(key, value);
  } catch {
    // Server-side history is still available when browser storage is blocked.
  }
}

function sessionObject(key) {
  try {
    return JSON.parse(readSession(key));
  } catch {
    return null;
  }
}

function isChatId(id) { return typeof id === "string" && /^[0-9a-f]{32}$/.test(id); }

function idFromBytes(bytes) {
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

function newChatId() {
  if (typeof crypto.randomUUID === "function") return crypto.randomUUID().replaceAll("-", "");
  return idFromBytes(crypto.getRandomValues(new Uint8Array(16)));
}

function isTurn(turn) { return typeof turn?.prompt === "string" && typeof turn.reply === "string"; }

function readDraft() {
  const draft = sessionObject(draftKey);
  return isChatId(draft?.id) && typeof draft.source === "string" && typeof draft.prompt === "string" ? draft : null;
}

function readLegacy() {
  const saved = sessionObject(legacyKey);
  if (!Array.isArray(saved?.turns) || !saved.turns.every(isTurn)) return null;
  const attempt = isTurn(saved.attempt) && typeof saved.attempt.source === "string" ? saved.attempt : null;
  const source = saved.source || attempt?.source;
  return typeof source === "string" && source && (saved.turns.length || attempt) ? { ...saved, source, attempt } : null;
}

function showArchiveStatus(message) {
  $("archive-status").hidden = !message;
  $("archive-status").textContent = message;
}

function replyNote(text) {
  const note = document.createElement("p");
  note.className = "msg-note muted small";
  note.textContent = text;
  return note;
}

function updateInputInfo() {
  const draft = readDraft();
  const unfinished = state.turns.at(-1)?.status === "incomplete";
  $("input-info").textContent = !state.ready ? "Streamed runtime unavailable."
    : !state.archiveReady && draft?.id === state.chatId ? "Unsubmitted prompt restored. Reconnect to send."
    : !state.archiveReady ? "Saved chats unavailable."
    : draft?.id === state.chatId ? "Unsubmitted prompt restored. Send to retry."
    : unfinished ? "Previous response incomplete. Send to retry."
    : "Ready.";
}

function renderChat({ id = null, source = null, limits, turns = [] } = {}) {
  state.chatId = id;
  state.source = source;
  state.turns = turns;
  state.readOnly = false;
  const draft = readDraft();
  let pending = draft?.id === id ? draft : null;
  if (pending && Number.isSafeInteger(pending.previousTurns)
    && turns.slice(pending.previousTurns).some(({ prompt }) => prompt === pending.prompt)) {
    writeSession(draftKey, null);
    pending = null;
  }
  $("source").value = source ?? pending?.source ?? state.defaults.source ?? "";
  for (const field of limitFields) {
    const value = pending?.limits?.[field] ?? limits?.[field] ?? state.defaults[field];
    $(field).value = Number.isSafeInteger(value) && value > 0 ? String(value) : "";
  }
  const last = turns.at(-1);
  $("input").value = pending?.prompt ?? (last?.status === "incomplete" ? last.prompt : "");
  empty.hidden = false;
  $("messages").replaceChildren(empty);
  for (const { prompt, reply, status } of turns) {
    message("You", prompt);
    if (status === "incomplete") {
      message("Assistant", reply || "Response interrupted.", reply ? replyNote("Incomplete response") : null);
    } else message("Assistant", reply || "No reply text.");
  }
  const lastReport = [...turns].reverse().find((turn) => turn.report);
  renderReport(lastReport?.report, lastReport?.status === "incomplete");
  updateInputInfo();
}

function renderPicker() {
  const blank = document.createElement("option");
  blank.value = "";
  blank.disabled = true;
  blank.textContent = state.chats.length ? "No saved chat selected" : "No saved chats yet";
  const options = [blank];
  for (const { id, title } of state.chats) {
    const option = document.createElement("option");
    option.value = id;
    option.textContent = title;
    options.push(option);
  }
  const draft = readDraft();
  if (draft && !state.chats.some(({ id }) => id === draft.id)) {
    const option = document.createElement("option");
    option.value = draft.id;
    option.textContent = state.request && draft.id === state.chatId ? "Current chat" : "Unsubmitted prompt";
    options.push(option);
  }
  const select = $("saved-chats");
  select.replaceChildren(...options);
  select.value = options.some(({ value }) => value === state.chatId) ? state.chatId : "";
}

async function archiveRequest(path = "", options) {
  const response = await fetch(`${archiveEndpoint}${path}`, { cache: "no-store", ...options });
  const result = await response.json().catch(() => null);
  if (!response.ok || !result) {
    throw new Error(response.status === 404 && !path
      ? "Saved chats require the updated server."
      : result?.error || `Saved chats request failed (HTTP ${response.status}).`);
  }
  return result;
}

function checkedChat(chat, id) {
  if (chat?.id !== id || typeof chat.source !== "string" || !Array.isArray(chat.turns)
    || !chat.turns.every((turn) => isTurn(turn) && ["complete", "incomplete"].includes(turn.status))) {
    throw new Error("The server returned an invalid saved chat.");
  }
  return chat;
}

async function refreshPicker() {
  const { chats } = await archiveRequest();
  if (!Array.isArray(chats) || !chats.every((chat) => isChatId(chat?.id) && typeof chat.title === "string")) {
    throw new Error("The server returned an invalid saved chat list.");
  }
  state.chats = chats;
  state.archiveReady = true;
  renderPicker();
}

async function openChat(id) {
  if (state.request !== null || state.loadingChat || !isChatId(id)) return;
  state.loadingChat = true;
  showArchiveStatus("Loading saved chat…");
  renderControls();
  try {
    if (readDraft()?.id === id && !state.chats.some((chat) => chat.id === id)) {
      renderChat({ id });
    } else {
      const { chat } = await archiveRequest(`/${id}`);
      renderChat(checkedChat(chat, id));
    }
    writeSession(selectionKey, id);
    if (state.ready) showError("");
    showArchiveStatus("");
  } catch (error) {
    showArchiveStatus(`Could not open the saved chat. ${error.message}`);
  } finally {
    state.loadingChat = false;
    renderPicker();
    renderControls();
  }
}

async function migrateLegacy(legacy) {
  let id = readSession(migrationKey);
  if (!isChatId(id)) {
    if (crypto.subtle) {
      const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(JSON.stringify(legacy)));
      id = idFromBytes(new Uint8Array(digest, 0, 16));
    } else {
      id = newChatId();
      writeSession(migrationKey, id);
      if (readSession(migrationKey) !== id) throw new Error("Browser storage is required to retry the import safely.");
    }
  }
  const { chat } = await archiveRequest("/import", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...legacy, id }) });
  checkedChat(chat, id);
  writeSession(legacyKey, null);
  if (readSession(legacyKey) === null) writeSession(migrationKey, null);
  return chat;
}

function showLegacy(legacy) {
  if (!legacy) return;
  const { source, limits, attempt, report } = legacy;
  const turns = legacy.turns.map((turn) => ({ ...turn, status: "complete" }));
  if (attempt) turns.push({ prompt: attempt.prompt, reply: attempt.reply, status: "incomplete" });
  const reported = attempt ? turns.at(-2) : turns.at(-1);
  if (reported) reported.report = report;
  renderChat({ source, limits, turns });
  state.readOnly = true;
}

function bytes(value) {
  if (!Number.isFinite(value) || value < 0) return "–";
  if (value >= 2 ** 30) return `${decimal.format(value / 2 ** 30)} GiB`;
  if (value >= 2 ** 20) return `${decimal.format(value / 2 ** 20)} MiB`;
  if (value >= 2 ** 10) return `${decimal.format(value / 2 ** 10)} KiB`;
  return `${number.format(value)} B`;
}

function expertCounts(counts) {
  if (!counts || typeof counts !== "object") return [];
  return Object.entries(counts).filter(([id, n]) => /^\d+$/.test(id) && Number.isSafeInteger(n) && n > 0);
}

function reportLayer(id, data) {
  const prompt = new Map(expertCounts(data.experts));
  const generated = new Map(expertCounts(data.generated_experts));
  const rows = [...new Set([...prompt.keys(), ...generated.keys()])]
    .map((expert) => [expert, prompt.get(expert) || 0, generated.get(expert) || 0]);
  rows.sort((a, b) => b[1] + b[2] - a[1] - a[2] || Number(a[0]) - Number(b[0]));
  return { id, rows };
}

function reportLayers(layers) {
  if (!layers || typeof layers !== "object") return [];
  return Object.entries(layers).filter(([id, data]) => /^\d+$/.test(id) && data && typeof data === "object")
    .map(([id, data]) => reportLayer(id, data)).filter((layer) => layer.rows.length).sort((a, b) => Number(a.id) - Number(b.id));
}

function renderExperts() {
  const layer = state.layers.find(({ id }) => id === $("layer").value);
  const rows = (layer?.rows || []).map(([expert, prompt, generated]) => {
    const row = document.createElement("tr");
    for (const [text, cls] of [[`#${expert}`, "name"], [number.format(prompt), "num"], [number.format(generated), "num"]]) {
      const cell = document.createElement("td");
      cell.className = cls;
      cell.textContent = text;
      row.append(cell);
    }
    return row;
  });
  $("expert-rows").replaceChildren(...rows);
}

function layerLabel({ id, rows }) { return `Layer ${id} · ${rows.length} selected`; }

function renderLayers() {
  const select = $("layer");
  const previous = select.value;
  select.replaceChildren(...state.layers.map((layer) => {
    const option = document.createElement("option");
    option.value = layer.id;
    option.textContent = layerLabel(layer);
    return option;
  }));
  if (state.layers.some(({ id }) => id === previous)) select.value = previous;
  $("layer-controls").hidden = !state.layers.length;
  $("expert-table").hidden = !state.layers.length;
  renderExperts();
}

function updateLiveRoute(event) {
  if (!Number.isSafeInteger(event.layer) || event.layer < 0) return;
  const layer = reportLayer(String(event.layer), event);
  if (!layer.rows.length) return;
  const index = state.layers.findIndex(({ id }) => id === layer.id);
  if (index === -1) {
    state.layers.push(layer);
    state.layers.sort((a, b) => Number(a.id) - Number(b.id));
    renderLayers();
  } else {
    state.layers[index] = layer;
    const select = $("layer");
    select.options[index].textContent = layerLabel(layer);
    if (select.value === layer.id) renderExperts();
  }
  $("experts-summary").textContent = "Live prompt selections so far.";
}

function renderReport(report, incomplete = false) {
  state.layers = reportLayers(report?.layers);
  renderLayers();
  const traced = report?.routed_completion_tokens;
  const generated = report?.completion_tokens;
  const summary = $("experts-summary");
  if (!report) summary.textContent = "Expert selections will appear as the model processes your prompt.";
  else if (!state.layers.length) summary.textContent = "This request returned no expert selections.";
  else if (incomplete) summary.textContent = "Partial selections from an incomplete response.";
  else if (Number.isSafeInteger(traced) && Number.isSafeInteger(generated) && traced < generated) {
    summary.textContent = `Selections from the prompt and ${number.format(traced)} of ${number.format(generated)} reply tokens.`;
  } else summary.textContent = "Selections in the last completed request.";
  const transfer = report?.transfer;
  $("transfer").hidden = !transfer;
  if (transfer) {
    const revision = typeof transfer.revision === "string" ? ` · revision ${transfer.revision.slice(0, 12)}` : "";
    $("transfer").textContent = `Read ${bytes(transfer.bytes_downloaded)} · model size ${bytes(transfer.model_bytes)}${revision}`;
  }
}

async function consume(response, onEvent) {
  if (!response.ok) {
    const result = await response.json().catch(() => null);
    throw new Error(result?.error || `Streamed chat request failed (HTTP ${response.status}).`);
  }
  if (!response.body) throw new Error("This browser did not provide a response stream.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      const lines = (pending + decoder.decode(value, { stream: !done })).split("\n");
      pending = done ? "" : lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        const event = JSON.parse(line);
        if (!event || typeof event !== "object") throw new Error("The streamed runtime returned an invalid event.");
        if (typeof event.error === "string") throw new Error(event.error);
        if (event.done && typeof event.done === "object") return event.done;
        onEvent(event);
      }
      if (done) break;
    }
  } finally {
    reader.cancel().catch(() => {});
    reader.releaseLock();
  }
  throw new Error("The streamed response ended before the routing result arrived.");
}

async function send() {
  if (!state.ready || !state.archiveReady || state.loadingChat || state.readOnly || state.request !== null) return;
  const source = $("source").value.trim();
  const text = $("input").value.trim();
  const n_ctx = $("n-ctx").valueAsNumber;
  const download_gib = $("download-gib").valueAsNumber;
  const max_tokens = $("max-tokens").valueAsNumber;
  if (!source || !text) {
    showError("Choose a GGUF source and write a message.");
    $(source ? "input" : "source").focus();
    return;
  }
  for (const [id, label, value] of [["n-ctx", "Context tokens", n_ctx], ["max-tokens", "Reply tokens", max_tokens], ["download-gib", "Download limit", download_gib]]) {
    const min = Number($(id).min);
    const max = $(id).max ? Number($(id).max) : Number.MAX_SAFE_INTEGER;
    if (Number.isSafeInteger(value) && value >= min && value <= max) continue;
    const range = $(id).max ? `between ${number.format(min)} and ${number.format(max)}` : `of at least ${min}`;
    showError(`${label} must be a whole number ${range}.`);
    $(id).focus();
    return;
  }
  if (state.source !== null && state.source !== source) {
    showError("Start a new chat to change the model source.");
    return;
  }

  const chatId = state.chatId ?? newChatId();
  const request = new AbortController();
  const limits = { "n-ctx": n_ctx, "max-tokens": max_tokens, "download-gib": download_gib };
  const messages = state.turns.filter(({ reply, status }) => status === "complete" && reply.trim()).flatMap(({ prompt, reply }) => [
    { role: "user", content: prompt }, { role: "assistant", content: reply },
  ]);
  messages.push({ role: "user", content: text });
  state.request = request;
  state.chatId = chatId;
  writeSession(selectionKey, chatId);
  writeSession(draftKey, JSON.stringify({ id: chatId, source, prompt: text, limits, previousTurns: state.turns.length }));
  $("input").value = "";
  showError("");
  renderPicker();
  renderControls();
  renderReport(null);
  message("You", text);
  const progress = createReplyProgress();
  const answer = message("Assistant", "", progress.element);
  $("input-info").textContent = "";
  let accepted = false;
  const partialLayers = {};
  try {
    const response = await fetch(endpoint, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ chat_id: chatId, source, messages, n_ctx, download_gib, params: { max_tokens } }),
      signal: request.signal });
    if (response.ok) {
      accepted = true;
      state.source = source;
      writeSession(draftKey, null);
    }
    const report = await consume(response, (event) => {
      if (event.event === "delta" && typeof event.text === "string" && event.text) {
        if (!answer.data) progress.label.textContent = "Generating reply…";
        appendDelta(answer, event.text);
      }
      if (event.event === "status" && typeof event.message === "string") progress.label.textContent = event.message;
      if (event.event === "route" && Number.isSafeInteger(event.layer) && event.layer >= 0) {
        partialLayers[event.layer] = { experts: event.experts, generated_experts: event.generated_experts };
        updateLiveRoute(event);
      }
    });
    const reply = answer.data.trim() ? answer.data : "";
    state.turns.push({ prompt: text, reply, status: "complete", report });
    if (!reply) answer.data = "No reply text.";
    renderReport(report);
    $("input-info").textContent = Number.isSafeInteger(report.prompt_tokens) && Number.isSafeInteger(report.completion_tokens)
      ? `${number.format(report.prompt_tokens)} prompt tokens · ${number.format(report.completion_tokens)} generated tokens`
      : "Request complete.";
  } catch (error) {
    const stopped = request.signal.aborted;
    if (accepted) {
      const report = state.layers.length ? { layers: partialLayers } : null;
      state.turns.push({ prompt: text, reply: answer.data, status: "incomplete", report });
    }
    if (!answer.data.trim()) answer.data = stopped ? "Stopped." : "No reply received.";
    $("input").value = text;
    $("input-info").textContent = stopped ? "Stopped. Send again to retry." : "Request failed. Send again to retry.";
    $("experts-summary").textContent = state.layers.length
      ? `Partial prompt selections from the ${stopped ? "stopped" : "failed"} request.`
      : "This request returned no expert selections.";
    if (!stopped) showError(error.message);
  } finally {
    progress.element.remove();
    state.request = null;
    state.loadingChat = true;
    renderControls();
    try {
      await refreshPicker();
      showArchiveStatus("");
    } catch (error) {
      showArchiveStatus(`Could not refresh the saved chat list. ${error.message}`);
    }
    state.loadingChat = false;
    renderControls();
    $("input").focus();
  }
}

function clearChat() {
  if (state.request !== null || state.loadingChat) return;
  writeSession(selectionKey, "");
  renderChat();
  if (state.ready) showError("");
  renderPicker();
  renderControls();
}

async function init() {
  $("composer").addEventListener("submit", (event) => { event.preventDefault(); send(); });
  $("stop").addEventListener("click", () => state.request?.abort());
  $("new-chat").addEventListener("click", clearChat);
  $("saved-chats").addEventListener("change", (event) => { openChat(event.target.value); });
  $("layer").addEventListener("change", renderExperts);
  window.addEventListener("pagehide", () => state.request?.abort());
  const legacy = readLegacy();
  try {
    const response = await fetch(endpoint, { cache: "no-store" });
    if (response.status === 404) {
      if (showMissingEndpoint()) return;
    } else {
      const info = await response.json();
      state.ready = response.ok && info.ok === true;
      state.defaults = {
        source: typeof info.source === "string" ? info.source : "",
        "n-ctx": info.n_ctx, "max-tokens": info.max_tokens, "download-gib": info.download_gib,
      };
      for (const [id, value] of [["n-ctx", info.ctx_max], ["max-tokens", info.tokens_max]]) {
        if (Number.isSafeInteger(value)) $(id).max = String(value);
      }
      if (!state.ready) showError(info.error || "The streamed runtime is unavailable.");
    }
  } catch {
    showError("Could not check the streamed runtime. Reload the page after starting the MoE Atlas server.");
  }

  renderChat();
  showArchiveStatus("Loading saved chats…");
  try {
    await refreshPicker();
  } catch (error) {
    const selected = readSession(selectionKey);
    const draft = readDraft();
    if (draft && (selected === null || selected === draft.id)) renderChat({ id: draft.id });
    else showLegacy(legacy);
    showArchiveStatus(error.message);
    renderControls();
    return;
  }

  let migrated = null;
  let migrationError = "";
  if (legacy) {
    try {
      migrated = await migrateLegacy(legacy);
      await refreshPicker();
    } catch (error) {
      migrationError = migrated ? error.message : `Could not save this tab's earlier chat. ${error.message}`;
    }
  }
  const selected = readSession(selectionKey);
  const known = id => state.chats.some((chat) => chat.id === id) || readDraft()?.id === id;
  if (selected === null && migrated) {
    renderChat(migrated);
    writeSession(selectionKey, migrated.id);
    showArchiveStatus("");
  } else {
    const id = selected === "" ? null : known(selected) ? selected : state.chats[0]?.id ?? readDraft()?.id;
    if (id) await openChat(id);
    else showArchiveStatus("");
  }
  if (migrationError) {
    if (!migrated && selected === null && state.chatId === null) showLegacy(legacy);
    showArchiveStatus([$("archive-status").textContent, migrationError].filter(Boolean).join(" "));
  }
  updateInputInfo();
  renderPicker();
  renderControls();
}

init();
