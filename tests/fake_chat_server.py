"""Stand-in for llama-server.exe in the chat tests: the command-line shape ChatManager uses and
the endpoints a chat needs, streamed like the real server (server-sent events, a ": ping"
comment, prompt_progress chunks, the timings in the last chunk, "data: [DONE]").

Own options (before the --host / --port / --api-key that LlamaServer appends):

    -m PATH          model path (echoed by /props)
    -c N             context size (echoed by /props as default_generation_settings.n_ctx)
    --max-ctx N      the model's own context length: a larger -c is served as N, like the real
                     server does with the GGUF's context_length
    --serial         one completion at a time, like -np 1: a second request gets no byte (no
                     headers, no ping) until the first one has finished
    --log FILE       one JSON line per event: {"event": "request", "body"}, {"event": "aborted",
                     "phase": "prompt" | "stream", "sent"}, {"event": "finished", "sent"}
    --mode MODE      ok (ready after --load-delay s), die (exits while loading), hang (never ready)
    --load-delay S   seconds of 503 "Loading model" before /health is ok (default 0.2)
    --delay S        pause between streamed chunks (default 0.005)

The answer depends on markers in the last user message:

    TOOLONG      400 exceed_context_size_error, like the real server
    FAILREQ      500 with an error object
    STREAMERROR  one piece, then a streamed error object
    SLOW         200 pieces 0.05 s apart (cancel tests); a dropped client is logged as aborted
    LONGISH      40 pieces 0.05 s apart (about 2 s)
    WAITPROMPT   up to 10 s of silence ("reading the prompt") that watches for a dropped client
    FILL         the answer fills the context: finish_reason "length", prompt_n + predicted_n = n_ctx
    CRASH        one piece, then the process exits
    THINKANYWAY  reasoning_content even when enable_thinking is false
    ROUTED       expert-routing events (docs/chat-expert-events.md): experts_meta + a prompt
                 route_sum in a chunk of their own, one route per answer piece, and one malformed
                 route (dropped by the app with a route_note)

Otherwise: reasoning_content pieces first when chat_template_kwargs.enable_thinking is true, then
"Echo: <last user message> [turns=<number of messages>]" word by word.
"""
import json
import os
import select
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]


def opt(name, default=None):
    return args[args.index(name) + 1] if name in args else default


port = int(opt("--port"))
key = opt("--api-key")
model = opt("-m")
n_ctx = int(opt("-c", "4096"))
if opt("--max-ctx"):
    n_ctx = min(n_ctx, int(opt("--max-ctx")))
serial = "--serial" in args
SLOT = threading.Lock()
log = opt("--log")
mode = opt("--mode", "ok")
load_delay = float(opt("--load-delay", "0.2"))
delay = float(opt("--delay", "0.005"))
T0 = time.time()

if mode == "die":
    sys.stderr.write("llama_model_load: error loading model: tensor 'blk.0.ffn_down_exps.weight' has wrong shape\n")
    sys.stderr.flush()
    sys.exit(1)


def write_log(obj):
    if log:
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj) + "\n")


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def authorized(self):
        if self.headers.get("Authorization") != "Bearer " + key:
            self.reply(401, {"error": {"code": 401, "message": "Invalid API Key"}})
            return False
        return True

    def client_gone(self, wait):
        """True when the client closed the connection within wait seconds."""
        try:
            r, _, _ = select.select([self.connection], [], [], wait)
            if not r:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def do_GET(self):
        if self.path == "/health":
            if mode == "hang" or time.time() - T0 < load_delay:
                return self.reply(503, {"error": {"code": 503, "message": "Loading model"}})
            return self.reply(200, {"status": "ok"})
        if not self.authorized():
            return
        if self.path == "/props":
            return self.reply(200, {"model_path": model, "model_alias": "moeatlas-chat",
                                    "default_generation_settings": {"n_ctx": n_ctx}})
        self.reply(404, {"error": "not found"})

    def chunk(self, delta=None, finish=None, **extra):
        obj = {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}],
               "object": "chat.completion.chunk", "model": "moeatlas-chat"}
        obj.update(extra)
        return obj

    def do_POST(self):
        if not self.authorized():
            return
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        write_log({"event": "request", "path": self.path, "body": body, "model": model})
        if self.path != "/v1/chat/completions":
            return self.reply(404, {"error": "not found"})
        if serial:
            with SLOT:
                return self.complete(body)
        return self.complete(body)

    def complete(self, body):
        messages = body.get("messages") or []
        last = messages[-1]["content"] if messages else ""
        thinking = (body.get("chat_template_kwargs") or {}).get("enable_thinking") is True
        prompt_n = sum(len(m.get("content", "").split()) + 4 for m in messages)
        if "TOOLONG" in last:
            return self.reply(400, {"error": {"code": 400, "type": "exceed_context_size_error",
                                              "message": f"request (10014 tokens) exceeds the available context "
                                                         f"size ({n_ctx} tokens), try increasing it",
                                              "n_prompt_tokens": 10014, "n_ctx": n_ctx}})
        if "FAILREQ" in last:
            return self.reply(500, {"error": {"code": 500, "type": "server_error", "message": "boom"}})
        if "WAITPROMPT" in last:
            t_end = time.time() + 10
            while time.time() < t_end:
                if self.client_gone(0.05):
                    write_log({"event": "aborted", "phase": "prompt", "sent": 0})
                    return
        events = [self.chunk({"role": "assistant", "content": None},
                             prompt_progress={"total": prompt_n, "cache": 0, "processed": 0, "time_ms": 0}),
                  self.chunk({"role": "assistant", "content": None},
                             prompt_progress={"total": prompt_n, "cache": 0, "processed": prompt_n, "time_ms": 40})]
        if thinking or "THINKANYWAY" in last:
            events += [self.chunk({"reasoning_content": p}) for p in ("Let me", " think", " about it.")]
        pause = delay
        finish = "stop"
        if "SLOW" in last:
            words, pause = [f"w{i}" for i in range(200)], 0.05
        elif "LONGISH" in last:
            words, pause = [f"w{i}" for i in range(40)], 0.05
        elif "FILL" in last:
            words, finish = ["x"] * 12, "length"
        else:
            words = (f"Echo: {last} [turns={len(messages)}]").split(" ")
        max_tokens = body.get("max_tokens")
        if isinstance(max_tokens, int) and len(words) > max_tokens:
            words, finish = words[:max_tokens], "length"
        if "ROUTED" in last:
            events.append({"moeatlas": {
                "experts_meta": {"format": "moeatlas-route/1", "n_experts": 8, "top_k": 2, "layers": [1, 2],
                                 "weights": True, "removed": {"2": [7]}, "source": "fake-router/1"},
                "route_sum": {"phase": "prompt", "tokens": prompt_n, "c": [[[0, prompt_n]], [[1, prompt_n]]]}}})
            for i, w in enumerate(words):
                piece = w if i == 0 else " " + w
                events.append(self.chunk({"content": piece}, moeatlas={"route": {
                    "i": i, "phase": "gen", "t": piece, "e": [[i % 7, (i + 1) % 7], [(i + 2) % 7, (i + 3) % 7]],
                    "w": [[0.6, 0.4], [0.5, 0.5]]}}))
            events.append({"moeatlas": {"route": {"i": 0, "phase": "gen", "e": [[9]]}}})
        else:
            events += [self.chunk({"content": w if i == 0 else " " + w}) for i, w in enumerate(words)]
        if "FILL" in last:
            timings = {"cache_n": 0, "prompt_n": n_ctx - len(words), "prompt_ms": 100.0,
                       "predicted_n": len(words), "predicted_ms": 120.0, "predicted_per_second": 100.0}
        else:
            timings = {"cache_n": 2, "prompt_n": prompt_n - 2, "prompt_ms": 40.0, "predicted_n": len(words),
                       "predicted_ms": 50.0 * len(words), "predicted_per_second": 20.0}
        events.append(self.chunk({}, finish, timings=timings))

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        sent = 0
        try:
            self.wfile.write(b": ping\n\n")
            for k, ev in enumerate(events):
                self.wfile.write(b"data: " + json.dumps(ev, ensure_ascii=False).encode("utf-8") + b"\n\n")
                self.wfile.flush()
                sent += 1
                if "CRASH" in last and k == 2:
                    os._exit(3)
                if "STREAMERROR" in last and k == 2:
                    self.wfile.write(b'data: {"error": {"code": 500, "message": "mid-stream failure"}}\n\n')
                    self.wfile.flush()
                    return
                if pause:
                    time.sleep(pause)
                if "SLOW" in last and self.client_gone(0):
                    raise ConnectionAbortedError()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except OSError:
            write_log({"event": "aborted", "phase": "stream", "sent": sent})
            return
        write_log({"event": "finished", "sent": sent})


srv = ThreadingHTTPServer(("127.0.0.1", port), H)
srv.daemon_threads = True
srv.serve_forever()
