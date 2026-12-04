# Expert-routing events in the chat stream

Status: draft 1 (`moeatlas-route/1`). Producer: any chat engine that can see the router of a
mixture-of-experts model (the MoE Atlas runner). Consumer: `moeatlas/expert_events.py` (validation)
and `web/chat-experts.js` (the expert panel of the chat page).

The chat page shows, live, which experts every generated token was routed to. llama-server (the
engine LM Studio ships) streams text only, so with it the panel says that the engine does not
report routing. Nothing here changes how an engine without routing works.

## 1. Engine → MoE Atlas

The engine serves the usual OpenAI-compatible `POST /v1/chat/completions` with `"stream": true`
(server-sent events, one JSON object per `data:` line). An engine that reports routing adds a
top-level `"moeatlas"` object to some chunks. A chunk may carry only this object (no `choices`).

```json
data: {"moeatlas": {"experts_meta": {"format": "moeatlas-route/1", "n_experts": 256, "top_k": 8,
       "layers": [3, 4, 5, 77], "weights": true, "removed": {"5": [200, 201]},
       "source": "moeatlas-runner/0.1"}}}

data: {"moeatlas": {"route_sum": {"phase": "prompt", "tokens": 412,
       "c": [[[17, 90], [3, 41]], [[0, 12]], [], [[255, 400]]]}}}

data: {"choices": [{"delta": {"content": " the"}}],
       "moeatlas": {"route": {"i": 0, "phase": "gen", "t": " the",
                              "e": [[17, 3, 44, 9, 120, 7, 61, 2], ...],
                              "w": [[0.21, 0.18, 0.15, 0.12, 0.11, 0.09, 0.08, 0.06], ...]}}}
```

### `experts_meta` (exactly once per answer, before any `route` or `route_sum`)

| key | type | meaning |
|---|---|---|
| `format` | string | `"moeatlas-route/1"` |
| `n_experts` | int 1..1024 | experts per MoE layer (E) |
| `top_k` | int 1..64, ≤ E | experts chosen per token and layer |
| `layers` | int list, 1..512 entries, strictly ascending, each 0..4095 | the block indices the engine reports, in the order every `e`/`w`/`c` list uses. A layer the engine does not run (for example the GLM NextN block during normal decoding) is left out. |
| `weights` | bool, optional (default false) | `route` events carry `w` |
| `removed` | object, optional | `{"<block index>": [expert ids]}`: experts pruned or masked out of this model, drawn greyed out |
| `source` | string ≤ 100 chars, optional | engine name and version, shown in the panel |

A second `experts_meta` in the same answer is ignored when it is identical and otherwise ends the
routing of that answer (the panel says so).

### `route` (one per token)

`"route"` is one object or a list of at most 64 objects (several tokens in one chunk).

| key | type | meaning |
|---|---|---|
| `i` | int ≥ 0 | position: for `"gen"` the index of the generated token in this answer (0, 1, 2, …, strictly increasing); for `"prompt"` its index in the prompt |
| `phase` | `"gen"` or `"prompt"` | generated token or prompt token |
| `t` | string ≤ 64 chars, optional | the token's text piece (shown in the token strip) |
| `e` | list of lists | one list per entry of `layers`, each 1..`top_k` distinct expert ids 0..E-1 in the router's order (highest gate weight first when known) |
| `w` | list of lists, optional | the gate weights, same shape as `e`, finite and ≥ 0 (only when `weights` is true) |

Engines should send prompt tokens as `route_sum` rather than as thousands of `route` events.

### `route_sum` (aggregate of many tokens, mainly the prompt)

| key | type | meaning |
|---|---|---|
| `phase` | `"gen"` or `"prompt"` | which tokens were counted |
| `tokens` | int ≥ 1 | number of tokens counted |
| `c` | list of lists | one list per entry of `layers`: `[expert id, count]` pairs with distinct ids and `1 ≤ count ≤ tokens` |

## 2. MoE Atlas → browser

`POST /api/chat/send` streams NDJSON (one JSON object per line). The server checks every engine
event against section 1, rebuilds it from the known keys only and forwards it as a top-level line:

```json
{"experts_meta": {"format": "moeatlas-route/1", "n_experts": 256, "top_k": 8, "layers": [3, 4], "weights": true, "removed": {}, "source": "moeatlas-runner/0.1"}}
{"route_sum": {"phase": "prompt", "tokens": 412, "c": [[[17, 90]], [[0, 12]]]}}
{"route": {"i": 0, "phase": "gen", "t": " the", "e": [[17, 3]], "w": [[0.21, 0.18]]}}
{"route_note": "Some expert-routing events were malformed and were left out."}
```

- Weights are rounded to 4 decimals.
- An invalid event is dropped; the first drop of an answer adds one `route_note` line.
- At most 32768 `route` events (and 64 `route_sum` events) per answer; later ones are dropped.
- The final `done` object gains `"experts"`: `null` when the engine reported no routing, otherwise
  `{"tokens": generated tokens with a route, "prompt_tokens": prompt tokens counted, "dropped": n,
  "source": str or null}`.
- `GET /api/chat/status` gives every server `"routing"`: `null` before its first answer, then
  `true` or `false` (did the last answer carry `experts_meta`).

## 3. What the panel shows

Per answer, per model column: a heatmap (rows = reported layers, columns = experts, colour = share
of tokens routed to that expert in that layer), a token strip (hovering a token outlines its
experts), the working set (distinct layer–expert pairs touched as the answer grows; this is what an
on-demand weight loader has to fetch) and a table of the most used experts. The data stays in the
browser's memory for the open page; conversations are saved without it.
