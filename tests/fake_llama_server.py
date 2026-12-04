"""Stand-in for llama-server.exe in tests: the same command-line shape and the few endpoints
evaluate.py uses, streamed like the real server (server-sent events, a ": ping" comment, the
timings in the last chunk, "data: [DONE]"). Behaviour is picked with FAKE_SERVER_MODE:

    ok         ready after ~0.3 s (503 "Loading model" before that)
    die        prints an error line and exits during loading
    hang       never becomes ready
    crash      ready, but exits on the first chat request
    midcrash   ready, exits in the middle of the first streamed answer
    slow       ready, every request takes 30 s (for cancel tests)
    stall      ready, a streamed answer stops sending after its first chunk
    probestall ready, a speed probe (/completion) stops sending after its first chunk
    notimings  ready, the stream carries no timings
    foreign    ready, but /props refuses the key (another program on the port)
    othermodel ready, but /props names another model file
    busyonce   the first start fails with a "couldn't bind" error, later starts work
               (FAKE_SERVER_COUNTER names the file that remembers the first start)
    nobreakdown  like ok, without the debug log's memory breakdown lines

At start it prints the memory breakdown of the real server's debug log (-lv 4): 1010 MiB mapped
weights + 512 + 72 MiB on the host, 3006 MiB repacked weights.

A prompt containing TOOLONG gets the real server's 400 "exceeds the available context size".
An answer longer than max_tokens words is cut with finish_reason "length". Every request but
/health must carry "Authorization: Bearer <--api-key>". Each POST body is logged to
FAKE_SERVER_LOG (one JSON line) when that variable is set.
"""
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
key = args[args.index("--api-key") + 1]
model = args[args.index("-m") + 1] if "-m" in args else None
mode = os.environ.get("FAKE_SERVER_MODE", "ok")
log = os.environ.get("FAKE_SERVER_LOG")
T0 = time.time()

if mode == "die":
    sys.stderr.write("llama_model_load: error loading model: tensor 'blk.0.ffn_down_exps.weight' has wrong shape\n")
    sys.stderr.flush()
    sys.exit(1)
if mode == "busyonce":
    counter = os.environ["FAKE_SERVER_COUNTER"]
    if not os.path.exists(counter):
        open(counter, "w").close()
        sys.stderr.write(f"couldn't bind HTTP server socket, hostname: 127.0.0.1, port: {port}\n")
        sys.stderr.flush()
        sys.exit(1)

if mode != "nobreakdown":
    sys.stderr.write("\x1b[34m0.00.115.405\x1b[0m \x1b[32mI \x1b[0mcommon_memory_breakdown_print: "
                     "|   - Host               |                 1594 =  1010 +     512 +      72                |\n")
    sys.stderr.write("common_memory_breakdown_print: |   - CPU_REPACK         |                 3006 =  3006 +       0 +       0                |\n")
    sys.stderr.flush()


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

    def sse(self, events, after_first=None):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(b": ping\n\n")
        for k, ev in enumerate(events):
            self.wfile.write(b"data: " + json.dumps(ev, ensure_ascii=False).encode("utf-8") + b"\n\n")
            self.wfile.flush()
            if k == 0 and after_first:
                after_first()
        self.wfile.write(b"data: [DONE]\n\n")

    def do_GET(self):
        if self.path == "/health":
            if mode == "hang" or time.time() - T0 < 0.3:
                return self.reply(503, {"error": {"code": 503, "message": "Loading model"}})
            return self.reply(200, {"status": "ok"})
        if mode == "foreign":
            return self.reply(401, {"error": {"code": 401, "message": "Invalid API Key"}})
        if not self.authorized():
            return
        if self.path == "/props":
            mp = "C:\\elsewhere\\other.gguf" if mode == "othermodel" else model
            return self.reply(200, {"model_path": mp, "model_alias": "moeatlas-eval"})
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        if not self.authorized():
            return
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if log:
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"path": self.path, "body": body, "model": model}) + "\n")
        if mode == "slow":
            time.sleep(30)
        timings = None if mode == "notimings" else {}
        if self.path == "/completion":
            n = body.get("n_predict", 1)
            if timings is not None:
                timings = {"prompt_n": 500, "prompt_ms": 10000.0, "predicted_n": n, "predicted_ms": 1600.0}
            events = [{"content": "x", "stop": False} for _ in range(n)] + [dict({"content": "", "stop": True},
                                                                               **({"timings": timings} if timings else {}))]
            return self.sse(events, after_first=(lambda: time.sleep(30)) if mode == "probestall" else None)
        if self.path == "/v1/chat/completions":
            if mode == "crash":
                os._exit(3)
            prompt = body["messages"][0]["content"]
            if "TOOLONG" in prompt:
                return self.reply(400, {"error": {"code": 400, "type": "exceed_context_size_error",
                                                  "message": "request (10014 tokens) exceeds the available context "
                                                             "size (4096 tokens), try increasing it"}})
            words = ("Answer: " + prompt).split(" ")
            cut = len(words) > body.get("max_tokens", 10 ** 9)
            words = words[:body["max_tokens"]] if cut else words
            events = [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": None}, "finish_reason": None}]}]
            events += [{"choices": [{"index": 0, "delta": {"content": w if i == 0 else " " + w}, "finish_reason": None}]}
                       for i, w in enumerate(words)]
            last = {"choices": [{"index": 0, "delta": {}, "finish_reason": "length" if cut else "stop"}]}
            if timings is not None:
                last["timings"] = {"prompt_n": 20, "prompt_ms": 400.0, "predicted_n": len(words), "predicted_ms": 500.0}
            events.append(last)
            after = None
            if mode == "midcrash":
                def after():
                    os._exit(3)
            elif mode == "stall":
                def after():
                    time.sleep(30)
            return self.sse(events, after_first=after)
        self.reply(404, {"error": "not found"})


ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
