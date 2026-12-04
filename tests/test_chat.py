"""Tests for the chat: moeatlas/chat.py (input validation, ChatManager against
tests/fake_chat_server.py) and moeatlas/chat_api.py (the /api/chat/* endpoints over real HTTP,
through a subclass of server.Handler that dispatches the way server.py will).
"""
import http.client
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from unittest import mock
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import server  # noqa: E402
from moeatlas import chat, chat_api  # noqa: E402
from moeatlas.stream_chat_store import ChatStore  # noqa: E402

FAKE = os.path.join(HERE, "fake_chat_server.py")
ECHO_WORDS = lambda text, turns: f"Echo: {text} [turns={turns}]".split(" ")  # noqa: E731


def wait_for(cond, timeout=5.0, step=0.02):
    deadline = time.time() + timeout
    while time.time() < deadline:
        v = cond()
        if v:
            return v
        time.sleep(step)
    return cond()


class _ChatCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="moeatlas-chat-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.log = os.path.join(self.tmp, "fake.log")
        self.modes = {}          # model path -> fake server --mode
        self.load_delay = {}     # model path -> fake server --load-delay (seconds of "Loading model")
        self.extra = {}          # model path -> more fake server options (--serial, --max-ctx N)

    def model(self, name="olmoe.gguf", size=1000):
        path = os.path.join(self.tmp, name)
        with open(path, "wb") as f:
            f.write(b"GGUF" + bytes(max(0, size - 4)))
        return path

    def gguf_model(self, name, kvs):
        """A model file with a real GGUF header (metadata only, no tensors)."""
        import gguf_build
        path = os.path.join(self.tmp, name)
        gguf_build.write(path, kvs, [])
        return path

    def cmd(self, exe, path, n_ctx, threads):
        return [sys.executable, FAKE, "-m", path, "-c", str(n_ctx), "--log", self.log,
                "--mode", self.modes.get(path, "ok"), "--load-delay", str(self.load_delay.get(path, 0.2))] \
            + list(self.extra.get(path, []))

    def manager(self, **kw):
        kw.setdefault("ram_reader", None)
        m = chat.ChatManager(exe=lambda: sys.executable, cmd_factory=self.cmd, **kw)
        self.addCleanup(m.close)
        return m

    def log_events(self, kind=None):
        try:
            with open(self.log, encoding="utf-8") as f:
                rows = [json.loads(x) for x in f if x.strip()]
        except FileNotFoundError:
            return []
        return [r for r in rows if kind is None or r["event"] == kind]

    def requests(self):
        return [r["body"] for r in self.log_events("request")]


# ---------------------------------------------------------------- validation

class ValidationTests(_ChatCase):
    def test_model_path(self):
        path = self.model()
        self.assertEqual(chat.check_model_path(path), os.path.abspath(path))
        self.assertEqual(chat.check_model_path("file:" + os.path.normcase(path)), os.path.abspath(os.path.normcase(path)))
        self.assertEqual(chat.check_model_path(f'  "{path}" '), os.path.abspath(path))
        first = self.model("big-00001-of-00002.gguf")
        self.model("big-00002-of-00002.gguf", size=500)
        self.assertEqual(chat.check_model_path(first), os.path.abspath(first))
        self.assertEqual(chat.model_size(first), 1500)
        other = self.model("notes.txt")
        cases = [(None, "Choose a model"), ("", "Choose a model"), ("olmoe.gguf", "full path"),
                 (other, ".gguf file"), (os.path.join(self.tmp, "missing.gguf"), "not found"),
                 (os.path.join(self.tmp, "big-00002-of-00002.gguf"), "first part"), (42, "Choose a model")]
        for raw, msg in cases:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError) as cm:
                    chat.check_model_path(raw)
                self.assertIn(msg, str(cm.exception))

    @unittest.skipUnless(os.name == "nt", "Windows path forms")
    def test_unc_and_device_paths_are_refused(self):
        # like every other path the user types (sources._check_local_path): no SMB attempt, no
        # second spelling of a local file
        path = os.path.abspath(self.model())
        drive, tail = os.path.splitdrive(path)
        for raw in ("\\\\?\\" + path, "//?/" + path.replace("\\", "/"), "\\\\.\\" + path,
                    "\\\\localhost\\" + drive[0] + "$" + tail, "\\\\127.0.0.1\\nosuchshare\\m.gguf"):
            with self.subTest(raw=raw):
                t0 = time.time()
                with self.assertRaises(ValueError) as cm:
                    chat.check_model_path(raw)
                self.assertIn("UNC", str(cm.exception))
                self.assertLess(time.time() - t0, 1.0)
                with self.assertRaises(ValueError):
                    chat.stop_key(raw)

    @unittest.skipUnless(os.name == "nt", "directory junctions")
    def test_aliases_of_one_file_share_one_entry(self):
        import _winapi
        real = os.path.join(self.tmp, "Long Folder Name")
        os.makedirs(real)
        path = os.path.join(real, "Model-A.gguf")
        with open(path, "wb") as f:
            f.write(b"GGUF" + bytes(996))
        alias = os.path.join(self.tmp, "junction")
        try:
            _winapi.CreateJunction(real, alias)
        except OSError as e:
            self.skipTest(f"no junction here: {e}")
        via = os.path.join(alias, "model-a.GGUF")
        self.assertEqual(chat.model_key(via), chat.model_key(path))
        mgr = self.manager()
        first = mgr.reserve(chat.check_model_path(path), 4096)
        second = mgr.reserve(chat.check_model_path(via), 4096)
        self.assertIs(first, second)
        self.assertEqual(len(mgr.status()), 1)
        self.assertEqual(first.label, "Model-A.gguf")
        self.assertTrue(mgr.stop(via))
        self.assertEqual(mgr.status(), [])

    def test_kv_figure_from_the_header(self):
        olmoe = {"general.architecture": "olmoe", "olmoe.block_count": 16, "olmoe.embedding_length": 2048,
                 "olmoe.attention.head_count": 16, "olmoe.attention.head_count_kv": 16}
        self.assertEqual(chat.kv_from_metadata(olmoe), 128 << 10)        # 16 x 16 x (128 + 128) x 2 bytes
        gqa = dict(olmoe, **{"olmoe.attention.head_count_kv": 4, "olmoe.attention.key_length": 64,
                             "olmoe.attention.value_length": 64})
        self.assertEqual(chat.kv_from_metadata(gqa), 16 * 4 * 128 * 2)
        per_layer = dict(olmoe, **{"olmoe.attention.head_count_kv": [16, 0] * 8})
        self.assertEqual(chat.kv_from_metadata(per_layer), 64 << 10)
        hybrid = dict(olmoe, **{"olmoe.full_attention_interval": 4})   # attention in every 4th layer
        self.assertEqual(chat.kv_from_metadata(hybrid), 32 << 10)
        mla = {"general.architecture": "deepseek2", "deepseek2.block_count": 27, "deepseek2.attention.kv_lora_rank": 512,
               "deepseek2.rope.dimension_count": 64, "deepseek2.attention.head_count": 16}
        self.assertEqual(chat.kv_from_metadata(mla), 27 * (512 + 64) * 2)
        for meta in ({}, {"general.architecture": "x"}, {"general.architecture": "x", "x.block_count": 4}):
            self.assertIsNone(chat.kv_from_metadata(meta))
        import gguf_build as g
        path = self.gguf_model("small.gguf", [
            ("general.architecture", g.STRING, "olmoe"), ("olmoe.block_count", g.U32, 16),
            ("olmoe.embedding_length", g.U32, 2048), ("olmoe.attention.head_count", g.U32, 16),
            ("olmoe.attention.head_count_kv", g.U32, 4)])
        self.assertEqual(chat.kv_bytes_per_token(path), 32 << 10)
        self.assertEqual(chat.kv_bytes_per_token(self.model()), chat.RAM_CTX_BYTES)   # not a readable header
        self.assertEqual(chat.ram_margin(2048), (256 << 20) + 2048 * (128 << 10))
        self.assertEqual(chat.ram_margin(2048, 32 << 10), (256 << 20) + 2048 * (32 << 10))

    def test_messages(self):
        good = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "2+2?\x00"}]
        out = chat.check_messages(good)
        self.assertEqual([m["role"] for m in out], ["system", "user", "assistant", "user"])
        self.assertEqual(out[-1]["content"], "2+2?")           # NUL removed
        self.assertEqual(chat.check_messages([{"role": "system", "content": " "}, {"role": "user", "content": "x"}]),
                         [{"role": "user", "content": "x"}])  # an empty system prompt is dropped
        cases = [
            ([], "empty"), ("hi", "empty"), ([{"role": "tool", "content": "x"}], "role"),
            ([{"role": "user", "content": 5}], "role"), (["x"], "role"),
            ([{"role": "user", "content": "a"}, {"role": "system", "content": "b"}, {"role": "user", "content": "c"}],
             "first message"),
            ([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}], "last message"),
            ([{"role": "user", "content": "   "}], "empty"),
            ([{"role": "user", "content": "x"}] * (chat.MAX_MESSAGES + 1), "Start a new conversation"),
            ([{"role": "system", "content": "s" * (chat.MAX_SYSTEM_CHARS + 1)}, {"role": "user", "content": "x"}],
             "system prompt"),
        ]
        for messages, msg in cases:
            with self.subTest(messages=str(messages)[:50]):
                with self.assertRaises(ValueError) as cm:
                    chat.check_messages(messages)
                self.assertIn(msg, str(cm.exception))
        with mock.patch.object(chat, "MAX_CHAT_CHARS", 10):
            with self.assertRaises(ValueError) as cm:
                chat.check_messages([{"role": "user", "content": "x" * 11}])
            self.assertIn("shorten", str(cm.exception))

    def test_params(self):
        self.assertEqual(chat.check_params(None), chat.DEFAULT_PARAMS)
        p = chat.check_params({"temperature": 0, "top_p": 1, "max_tokens": 8192, "reasoning": True, "other": 1})
        self.assertEqual(p, {"temperature": 0.0, "top_p": 1.0, "max_tokens": 8192, "reasoning": True, "parallel": False})
        bad = [({"temperature": 2.5}, "Temperature"), ({"temperature": -0.1}, "Temperature"),
               ({"temperature": "1"}, "Temperature"), ({"temperature": float("nan")}, "Temperature"),
               ({"temperature": True}, "Temperature"), ({"top_p": 1.5}, "Top-p"), ({"max_tokens": 0}, "Max tokens"),
               ({"max_tokens": 8193}, "Max tokens"), ({"max_tokens": 10.5}, "Max tokens"),
               ({"reasoning": "yes"}, "reasoning"), ({"parallel": 1}, "parallel")]
        for params, msg in bad:
            with self.subTest(params=params):
                with self.assertRaises(ValueError) as cm:
                    chat.check_params(params)
                self.assertIn(msg, str(cm.exception))
        with self.assertRaises(ValueError):
            chat.check_params([1])

    def test_ctx_and_threads(self):
        self.assertEqual(chat.check_ctx(None), chat.CHAT_CTX)
        self.assertEqual(chat.check_ctx(4096), 4096)
        for v in (100, 10 ** 7, "4096", True, 4096.0):
            with self.assertRaises(ValueError):
                chat.check_ctx(v)
        self.assertIsNone(chat.check_threads(None))
        self.assertEqual(chat.check_threads(4), 4)
        for v in (0, -1, "4", False):
            with self.assertRaises(ValueError):
                chat.check_threads(v)

    def test_payload_reasoning_switch(self):
        msgs = [{"role": "user", "content": "x"}]
        off = chat.build_payload(msgs, chat.check_params({}))
        self.assertEqual(off["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(off["reasoning_budget_tokens"], 0)
        self.assertTrue(off["stream"] and off["cache_prompt"])
        on = chat.build_payload(msgs, chat.check_params({"reasoning": True}))
        self.assertEqual(on["chat_template_kwargs"], {"enable_thinking": True})
        self.assertNotIn("reasoning_budget_tokens", on)
        self.assertNotIn("--reasoning-budget", chat.CHAT_FLAGS)   # switched per request instead

    def test_context_error_messages(self):
        e = chat.upstream_error(400, {"error": {"type": "exceed_context_size_error", "message": "x",
                                                "n_prompt_tokens": 9000, "n_ctx": 8192}})
        self.assertEqual(e.code, "context")
        self.assertIn("9,000", str(e))
        self.assertIn("Start a new conversation", str(e))
        e = chat.upstream_error(400, {"error": {"message": "request (5000 tokens) exceeds the available context "
                                                           "size (4096 tokens), try increasing it"}})
        self.assertEqual(e.code, "context")
        self.assertIn("4,096", str(e))
        e = chat.upstream_error(500, {"error": {"message": "boom"}})
        self.assertEqual((e.code, str(e)), ("server", "llama-server returned an error (500): boom"))


# ---------------------------------------------------------------- manager

class ManagerTests(_ChatCase):
    def collect(self, mgr, path, messages, params=None, cancel=None, stop_after=None):
        events = []

        def on(ev):
            events.append(ev)
            if stop_after is not None and sum(1 for e in events if "delta" in e) >= stop_after:
                cancel.set()
        stats = mgr.send(path, messages, params or {}, on, cancel)
        return events, stats

    def test_start_send_stop(self):
        path = self.model()
        # long enough that a health poll sees "Loading model" (a refused connect on Windows retries
        # for about a second, so a short delay can be over before the first answer)
        self.load_delay[path] = 3
        mgr = self.manager()
        progress = []
        info = mgr.start(path, n_ctx=4096, progress=progress.append)
        self.assertEqual((info["state"], info["n_ctx"], info["label"]), ("ready", 4096, "olmoe.gguf"))
        self.assertTrue(progress)
        st = mgr.status()
        self.assertEqual([s["state"] for s in st], ["ready"])
        self.assertIn("idle_seconds", st[0])
        proc = mgr.get(path).srv.proc
        events, stats = self.collect(mgr, path, [{"role": "user", "content": "hello there"}])
        self.assertEqual(stats["finish"], "stop")
        self.assertTrue(mgr.stop(path))
        self.assertIsNotNone(proc.poll())
        self.assertEqual(mgr.status(), [])
        self.assertFalse(mgr.stop(path))
        with self.assertRaises(chat.ChatError) as cm:
            mgr.send(path, [{"role": "user", "content": "x"}], {}, lambda ev: None)
        self.assertEqual(cm.exception.code, "not_loaded")
        self.assertIn("Load it first", str(cm.exception))

    def test_relay_order_and_summary(self):
        path = self.model()
        mgr = self.manager()
        mgr.start(path, n_ctx=4096)
        events, stats = self.collect(mgr, path, [{"role": "user", "content": "what is MoE"}])
        kinds = [next(iter(e)) for e in events]
        self.assertEqual(events[0], {"status": "prompt"})
        first_delta = kinds.index("delta")
        self.assertEqual(set(kinds[1:first_delta]), {"progress"})
        self.assertEqual(set(kinds[first_delta:]), {"delta"})
        progress = [e["progress"] for e in events if "progress" in e]
        self.assertEqual(progress[0]["done"], 0)
        self.assertEqual(progress[-1]["done"], progress[-1]["total"])
        words = ECHO_WORDS("what is MoE", 1)
        self.assertEqual("".join(e["delta"] for e in events if "delta" in e), " ".join(words))
        self.assertEqual(stats["tokens"], len(words))
        self.assertEqual(stats["tps"], 20.0)
        self.assertEqual(stats["finish"], "stop")
        self.assertFalse(stats["truncated"])
        self.assertFalse(stats["context_full"])
        self.assertIsNotNone(stats["ttft"])
        self.assertEqual(stats["n_ctx"], 4096)
        self.assertEqual(stats["context_used"], stats["cached_tokens"] + stats["prompt_tokens"] + stats["tokens"])
        self.assertNotIn("reasoning_hidden", stats)

    def test_history_is_sent_in_full(self):
        path = self.model()
        mgr = self.manager()
        mgr.start(path, n_ctx=4096)
        history = [{"role": "system", "content": "You are terse."},
                   {"role": "user", "content": "first question"},
                   {"role": "assistant", "content": "first answer"},
                   {"role": "user", "content": "second question"},
                   {"role": "assistant", "content": "second answer"},
                   {"role": "user", "content": "third question"}]
        events, stats = self.collect(mgr, path, history, {"temperature": 0.2, "top_p": 0.5, "max_tokens": 300})
        body = self.requests()[-1]
        self.assertEqual(body["messages"], history)
        self.assertEqual((body["temperature"], body["top_p"], body["max_tokens"]), (0.2, 0.5, 300))
        self.assertTrue(body["stream"])
        self.assertTrue(body["cache_prompt"])
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(body["reasoning_budget_tokens"], 0)
        self.assertIn("[turns=6]", "".join(e["delta"] for e in events if "delta" in e))

    def test_reasoning_relay(self):
        path = self.model()
        mgr = self.manager()
        mgr.start(path, n_ctx=4096)
        events, stats = self.collect(mgr, path, [{"role": "user", "content": "think"}], {"reasoning": True})
        kinds = [next(iter(e)) for e in events]
        self.assertEqual("".join(e["reasoning"] for e in events if "reasoning" in e), "Let me think about it.")
        self.assertLess(max(i for i, k in enumerate(kinds) if k == "reasoning"), kinds.index("delta"))
        self.assertEqual(self.requests()[-1]["chat_template_kwargs"], {"enable_thinking": True})
        # reasoning off, but the model thinks anyway: nothing relayed, only counted
        events, stats = self.collect(mgr, path, [{"role": "user", "content": "THINKANYWAY"}])
        self.assertFalse([e for e in events if "reasoning" in e])
        self.assertEqual(stats["reasoning_hidden"], len("Let me think about it."))

    def test_truncation_and_full_context(self):
        path = self.model()
        mgr = self.manager()
        mgr.start(path, n_ctx=4096)
        _, stats = self.collect(mgr, path, [{"role": "user", "content": "a long answer please"}], {"max_tokens": 2})
        self.assertEqual((stats["finish"], stats["truncated"], stats["context_full"]), ("length", True, False))
        _, stats = self.collect(mgr, path, [{"role": "user", "content": "FILL"}])
        self.assertTrue(stats["context_full"])
        self.assertEqual(stats["context_used"], 4096)

    def test_context_overflow_message(self):
        path = self.model()
        mgr = self.manager()
        mgr.start(path, n_ctx=4096)
        with self.assertRaises(chat.ChatError) as cm:
            self.collect(mgr, path, [{"role": "user", "content": "TOOLONG"}])
        self.assertEqual(cm.exception.code, "context")
        self.assertIn("Start a new conversation", str(cm.exception))
        self.assertIn("10,014", str(cm.exception))
        self.assertTrue(mgr.is_ready(path))     # the server is fine, only the request was refused

    def test_server_errors(self):
        path = self.model()
        mgr = self.manager()
        mgr.start(path, n_ctx=4096)
        for text, part in (("FAILREQ", "boom"), ("STREAMERROR", "mid-stream failure")):
            with self.subTest(text=text):
                with self.assertRaises(chat.ChatError) as cm:
                    self.collect(mgr, path, [{"role": "user", "content": text}])
                self.assertEqual(cm.exception.code, "server")
                self.assertIn(part, str(cm.exception))

    def test_cancel_stops_upstream(self):
        path = self.model()
        mgr = self.manager()
        mgr.start(path, n_ctx=4096)
        cancel = threading.Event()
        t0 = time.time()
        events = []
        with self.assertRaises(chat.ChatCancelled):
            events, _ = self.collect(mgr, path, [{"role": "user", "content": "SLOW"}], cancel=cancel, stop_after=3)
        self.assertLess(time.time() - t0, 3)
        aborted = wait_for(lambda: self.log_events("aborted"))
        self.assertTrue(aborted, "the fake server did not see the connection close")
        self.assertEqual(aborted[0]["phase"], "stream")
        self.assertLess(aborted[0]["sent"], 50)          # generation stopped early (200 pieces planned)
        self.assertFalse(self.log_events("finished"))
        # the server is still usable afterwards
        _, stats = self.collect(mgr, path, [{"role": "user", "content": "again"}])
        self.assertEqual(stats["finish"], "stop")

    def test_on_delta_raising_cancels(self):
        path = self.model()
        mgr = self.manager()
        mgr.start(path, n_ctx=4096)

        def gone(ev):
            if "delta" in ev:
                raise chat.ChatCancelled("The browser closed the connection.")
        with self.assertRaises(chat.ChatCancelled):
            mgr.send(path, [{"role": "user", "content": "SLOW"}], {}, gone)
        self.assertTrue(wait_for(lambda: self.log_events("aborted")))

    def test_cancel_while_reading_prompt(self):
        path = self.model()
        mgr = self.manager()
        mgr.start(path, n_ctx=4096)
        cancel = threading.Event()
        sent = []

        def on(ev):   # the request is with the server: cancel while it is still silent
            if ev == {"status": "prompt"}:
                sent.append(time.time())
                threading.Timer(0.3, cancel.set).start()
        with self.assertRaises(chat.ChatCancelled):
            mgr.send(path, [{"role": "user", "content": "WAITPROMPT"}], {}, on, cancel)
        self.assertEqual(len(sent), 1)
        self.assertLess(time.time() - sent[0], 3)
        aborted = wait_for(lambda: self.log_events("aborted"))
        self.assertTrue(aborted)
        self.assertEqual(aborted[0]["phase"], "prompt")

    def test_two_model_limit(self):
        a, b, c = self.model("a.gguf"), self.model("b.gguf"), self.model("c.gguf")
        mgr = self.manager()
        mgr.start(a, n_ctx=4096)
        mgr.start(b, n_ctx=4096)
        with self.assertRaises(chat.ChatError) as cm:
            mgr.start(c, n_ctx=4096)
        self.assertEqual(cm.exception.code, "limit")
        for part in ("a.gguf", "b.gguf", "Unload"):
            self.assertIn(part, str(cm.exception))
        procs = [s.srv.proc.pid for s in (mgr.get(a), mgr.get(b))]
        self.assertEqual(mgr.start(a, n_ctx=4096)["state"], "ready")   # already loaded: no new process
        self.assertEqual([mgr.get(a).srv.proc.pid, mgr.get(b).srv.proc.pid], procs)
        mgr.stop(b)
        self.assertEqual(mgr.start(c, n_ctx=4096)["state"], "ready")
        self.assertEqual(sorted(s["label"] for s in mgr.status()), ["a.gguf", "c.gguf"])

    def test_context_size_mismatch(self):
        a = self.model("a.gguf")
        mgr = self.manager()
        mgr.start(a, n_ctx=4096)
        with self.assertRaises(chat.ChatError) as cm:
            mgr.start(a, n_ctx=8192)
        self.assertEqual(cm.exception.code, "loaded")
        self.assertIn("4,096", str(cm.exception))

    def test_ram_refusal(self):
        a, b = self.model("a.gguf"), self.model("b.gguf")
        mgr = self.manager(ram_reader=lambda: 100 << 20)
        with self.assertRaises(chat.ChatError) as cm:
            mgr.start(a, n_ctx=4096)
        self.assertEqual(cm.exception.code, "memory")
        self.assertIn("Not enough memory", str(cm.exception))
        self.assertEqual(mgr.status(), [])
        # enough for one model with its margin, not for two
        one = 1000 + chat.ram_margin(4096)
        mgr = self.manager(ram_reader=lambda: int(one * 1.5), held_reader=lambda e: 0)
        mgr.start(a, n_ctx=4096)
        with self.assertRaises(chat.ChatError) as cm:
            mgr.start(b, n_ctx=4096)
        self.assertEqual(cm.exception.code, "memory")
        self.assertIn("the two chat models need", str(cm.exception))
        # what the running chat server holds counts as available for the check
        mgr2 = self.manager(ram_reader=lambda: int(one * 1.5), held_reader=lambda e: one)
        mgr2.start(a, n_ctx=4096)
        mgr2.start(b, n_ctx=4096)
        # no reading (not Windows): no check
        mgr3 = self.manager(ram_reader=lambda: None)
        self.assertEqual(mgr3.start(a, n_ctx=4096)["state"], "ready")

    def test_ram_check_uses_the_models_kv_size(self):
        import gguf_build as g

        def header(name, kv_heads):
            return self.gguf_model(name, [
                ("general.architecture", g.STRING, "olmoe"), ("olmoe.block_count", g.U32, 16),
                ("olmoe.embedding_length", g.U32, 2048), ("olmoe.attention.head_count", g.U32, 16),
                ("olmoe.attention.head_count_kv", g.U32, kv_heads)])
        full, gqa = header("Full-KV.gguf", 16), header("small-kv.gguf", 4)      # 128 KiB and 32 KiB per token
        avail = (3 << 30) + (256 << 20)                        # 3.25 GiB; margins are 256 MiB + n_ctx x kv
        mgr = self.manager(ram_reader=lambda: avail, held_reader=lambda e: 0)
        with self.assertRaises(chat.ChatError) as cm:          # 32,768 x 128 KiB = 4 GiB of KV cache
            mgr.reserve(full, 32768)
        self.assertEqual(cm.exception.code, "memory")
        self.assertIn("Full-KV.gguf", str(cm.exception))
        e = mgr.reserve(gqa, 32768)                            # 1.25 GiB: fits
        self.assertEqual(e.kv_tok, 32 << 10)
        with self.assertRaises(chat.ChatError) as cm:          # 2.25 + 1.25 GiB
            mgr.reserve(full, 16384)
        self.assertIn("the two chat models need", str(cm.exception))
        # 1.75 + 1.25 GiB fits only because the running model counts with its own figure
        self.assertEqual(mgr.reserve(full, 12288).kv_tok, 128 << 10)

    def test_messages_use_the_file_names_own_case(self):
        path = self.model("Model-A.gguf")
        lower = os.path.normcase(path)          # what the page sends for a local preset
        mgr = self.manager(ram_reader=lambda: 100 << 20)
        with self.assertRaises(chat.ChatError) as cm:
            mgr.reserve(lower, 4096)
        self.assertIn("Model-A.gguf", str(cm.exception))
        with self.assertRaises(chat.ChatError) as cm:
            mgr.send(lower, [{"role": "user", "content": "x"}], {}, lambda ev: None)
        self.assertEqual(cm.exception.code, "not_loaded")
        self.assertIn("Model-A.gguf", str(cm.exception))

    def test_served_context_counts_as_loaded(self):
        # the GGUF allows 4,096 tokens: llama-server serves that much when 8,192 is asked
        a = self.model("a.gguf")
        self.extra[a] = ["--max-ctx", "4096"]
        mgr = self.manager()
        info = mgr.start(a, n_ctx=8192)
        self.assertEqual(info["n_ctx"], 4096)
        self.assertEqual(mgr.start(a, n_ctx=4096)["state"], "ready")      # the value the status shows
        self.assertEqual(mgr.start(a, n_ctx=8192)["state"], "ready")      # the value asked for
        with self.assertRaises(chat.ChatError) as cm:
            mgr.start(a, n_ctx=2048)
        self.assertEqual(cm.exception.code, "loaded")
        self.assertIn("context of 4,096 tokens (8,192 asked; the model allows 4,096)", str(cm.exception))

    def test_same_model_in_parallel_waits_in_the_app(self):
        # llama-server runs with one slot (-np 1): a second request for the same model gets no byte
        # (not even a ping) until the first one ends, so it must not wait inside llama-server
        # where the read timeout runs
        a = self.model("a.gguf")
        self.extra[a] = ["--serial"]
        mgr = self.manager(read_timeout=1)
        mgr.start(a, n_ctx=4096)
        started = threading.Event()
        first = {}

        def run_first():
            try:
                first["stats"] = mgr.send(a, [{"role": "user", "content": "LONGISH"}], {"parallel": True},
                                          lambda ev: "delta" in ev and started.set())
            except chat.ChatError as e:
                first["error"] = e
        t = threading.Thread(target=run_first)
        t.start()
        self.assertTrue(started.wait(5))
        events, stats = self.collect(mgr, a, [{"role": "user", "content": "hi"}], {"parallel": True})
        t.join(10)
        self.assertEqual(events[0], {"status": "waiting"})
        self.assertEqual(stats["finish"], "stop")
        self.assertEqual(first.get("stats", {}).get("finish"), "stop", first)
        kinds = [r["event"] for r in self.log_events() if r["event"] in ("request", "finished")]
        self.assertEqual(kinds, ["request", "finished", "request", "finished"])   # never queued in the server

    def test_load_failure(self):
        path = self.model()
        self.modes[path] = "die"
        mgr = self.manager()
        with self.assertRaises(chat.ChatError) as cm:
            mgr.start(path, n_ctx=4096)
        self.assertEqual(cm.exception.code, "load")
        self.assertIn("wrong shape", str(cm.exception))
        self.assertEqual(mgr.status(), [])

    def test_engine_missing(self):
        def no_exe():
            raise chat.RoutingError("The LM Studio llama.cpp CPU runtime could not be found.", "no_engine")
        mgr = chat.ChatManager(exe=no_exe, cmd_factory=self.cmd, ram_reader=None)
        self.addCleanup(mgr.close)
        with self.assertRaises(chat.ChatError) as cm:
            mgr.start(self.model(), n_ctx=4096)
        self.assertEqual(cm.exception.code, "engine")
        self.assertEqual(mgr.status(), [])

    def test_stop_while_loading(self):
        path = self.model()
        self.modes[path] = "hang"
        mgr = self.manager()
        out = {}

        def run():
            try:
                mgr.start(path, n_ctx=4096)
            except chat.ChatError as e:
                out["error"] = e
        t = threading.Thread(target=run)
        t.start()
        self.assertTrue(wait_for(lambda: mgr.get(path) is not None and mgr.get(path).srv is not None))
        time.sleep(0.3)
        self.assertEqual([s["state"] for s in mgr.status()], ["loading"])
        self.assertTrue(mgr.stop(path))
        t.join(10)
        self.assertFalse(t.is_alive())
        self.assertIsInstance(out.get("error"), chat.ChatCancelled)
        self.assertEqual(mgr.status(), [])

    def test_crash_while_answering(self):
        path = self.model()
        mgr = self.manager()
        mgr.start(path, n_ctx=4096)
        with self.assertRaises(chat.ChatError) as cm:
            self.collect(mgr, path, [{"role": "user", "content": "CRASH"}])
        self.assertEqual(cm.exception.code, "crashed")
        self.assertIn("Load the model again", str(cm.exception))
        self.assertEqual(mgr.status(), [])
        self.assertEqual([e["reason"] for e in mgr.events()], ["crashed"])

    def test_idle_shutdown(self):
        path = self.model()
        mgr = self.manager(idle_timeout=0.4)
        mgr.start(path, n_ctx=4096)
        proc = mgr.get(path).srv.proc
        self.assertTrue(wait_for(lambda: mgr.status() == [], timeout=5))
        self.assertIsNotNone(wait_for(lambda: proc.poll(), timeout=5))
        ev = mgr.events()
        self.assertEqual([e["reason"] for e in ev], ["idle"])
        self.assertIn("without use", ev[0]["message"])

    def test_busy_server_is_not_reaped(self):
        path = self.model()
        mgr = self.manager(idle_timeout=0.3)
        mgr.start(path, n_ctx=4096)
        cancel = threading.Event()
        errors = []

        def run():
            try:
                self.collect(mgr, path, [{"role": "user", "content": "SLOW"}], cancel=cancel)
            except chat.ChatError as e:
                errors.append(e)
        t = threading.Thread(target=run)
        t.start()
        time.sleep(1.2)                       # four idle periods while it answers
        self.assertEqual([s["busy"] for s in mgr.status()], [True])
        cancel.set()
        t.join(5)
        self.assertIsInstance(errors[0], chat.ChatCancelled)
        self.assertTrue(wait_for(lambda: mgr.status() == [], timeout=5))   # idle after the answer

    def test_answers_take_turns_unless_parallel(self):
        a, b = self.model("a.gguf"), self.model("b.gguf")
        mgr = self.manager()
        mgr.start(a, n_ctx=4096)
        mgr.start(b, n_ctx=4096)
        cancel_a = threading.Event()
        started = threading.Event()

        def run_a():
            try:
                mgr.send(a, [{"role": "user", "content": "SLOW"}], {}, lambda ev: "delta" in ev and started.set(),
                         cancel_a)
            except chat.ChatCancelled:
                pass
        t = threading.Thread(target=run_a)
        t.start()
        self.assertTrue(started.wait(5))
        threading.Timer(0.4, cancel_a.set).start()
        events, stats = self.collect(mgr, b, [{"role": "user", "content": "hi"}])
        self.assertEqual(events[0], {"status": "waiting"})
        self.assertEqual(stats["finish"], "stop")
        t.join(5)
        # parallel: no waiting
        cancel_a.clear()
        started.clear()
        t = threading.Thread(target=run_a)
        t.start()
        self.assertTrue(started.wait(5))
        events, stats = self.collect(mgr, b, [{"role": "user", "content": "hi"}], {"parallel": True})
        self.assertNotIn({"status": "waiting"}, events)
        cancel_a.set()
        t.join(5)

    def test_stop_all(self):
        a, b = self.model("a.gguf"), self.model("b.gguf")
        mgr = self.manager()
        mgr.start(a, n_ctx=4096)
        mgr.start(b, n_ctx=4096)
        procs = [mgr.get(a).srv.proc, mgr.get(b).srv.proc]
        self.assertEqual(mgr.stop_all(reason="measurement"), 2)
        self.assertTrue(all(p.poll() is not None for p in procs))
        self.assertEqual(mgr.status(), [])
        ev = mgr.events()
        self.assertEqual([e["reason"] for e in ev], ["measurement", "measurement"])
        self.assertIn("measurement", ev[0]["message"])
        mgr.close()
        with self.assertRaises(chat.ChatError):
            mgr.start(a, n_ctx=4096)


# ---------------------------------------------------------------- HTTP

class ChatHandler(server.Handler):
    """server.Handler plus the dispatch lines the integrator adds to server.py."""
    api = None

    def do_GET(self):
        u = urlparse(self.path)
        if u.path.startswith("/api/chat/"):
            return self.api.handle_get(self, u.path)
        return super().do_GET()

    def do_POST(self):
        u = urlparse(self.path)
        if u.path.startswith("/api/chat/"):
            return self.api.handle_post(self, u.path)
        return super().do_POST()


class HttpTests(_ChatCase):
    def setUp(self):
        super().setUp()
        self.path = self.model("olmoe.gguf")
        self.mgr = self.manager()
        presets = [{"id": "file:" + os.path.normcase(self.path), "label": "olmoe.gguf", "size": 1000, "parts": 1},
                   {"id": "hf:x/y", "label": "remote"}]
        self.api = chat_api.ChatAPI(chat_api.ServerHost.from_module(server), manager=self.mgr,
                                    presets=lambda: presets, engine=lambda: {"ok": True, "label": "fake engine"},
                                    memory=lambda: {"total": 16 << 30, "available": 8 << 30},
                                    archive=ChatStore(os.path.join(self.tmp, "streamed-chats.sqlite3")))
        ChatHandler.api = self.api
        self._stderr = mock.patch("sys.stderr", io.StringIO())
        self._stderr.start()
        self.addCleanup(self._stderr.stop)
        with server.LOCK:
            server.JOBS.clear()
            server._FINISHED.clear()
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), ChatHandler)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        self.addCleanup(self._close)

    def _close(self):
        self.srv.shutdown()
        self.srv.server_close()
        with server.LOCK:
            server.JOBS.clear()
            server._FINISHED.clear()

    def conn(self, timeout=10):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)

    def get(self, path, headers=None):
        c = self.conn()
        try:
            c.request("GET", path, headers=headers or {})
            r = c.getresponse()
            return r.status, json.loads(r.read() or b"null")
        finally:
            c.close()

    def post(self, path, payload, headers=None):
        c = self.conn()
        try:
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
            c.request("POST", path, body=body, headers=dict({"Content-Type": "application/json"}, **(headers or {})))
            r = c.getresponse()
            return r.status, json.loads(r.read() or b"null")
        finally:
            c.close()

    def wait_job(self, job, timeout=10):
        def done():
            status, j = self.get("/api/job?id=" + job)
            self.assertEqual(status, 200)
            return j if j["status"] != "running" else None
        j = wait_for(done, timeout=timeout, step=0.05)
        self.assertIsNotNone(j, "job did not finish")
        return j

    def load(self):
        status, r = self.post("/api/chat/start", {"path": self.path, "n_ctx": 4096})
        self.assertEqual(status, 200, r)
        j = self.wait_job(r["job"])
        self.assertEqual(j["status"], "done", j)
        return j

    def stream(self, payload, path="/api/chat/send"):
        """POST a chat request; (status, content type, parsed lines)."""
        c = self.conn()
        try:
            c.request("POST", path, body=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
            r = c.getresponse()
            ctype = r.getheader("Content-Type")
            if r.status != 200:
                return r.status, ctype, json.loads(r.read())
            lines = [json.loads(x) for x in r.read().decode("utf-8").splitlines() if x.strip()]
            return r.status, ctype, lines
        finally:
            c.close()

    def msg(self, text):
        return {"path": self.path, "messages": [{"role": "user", "content": text}], "params": {"max_tokens": 64}}

    # ---- tests
    def test_streamed_chat_reports_prompt_experts_with_the_answer(self):
        from moeatlas import stream_chat

        path = "/api/chat/streamed"
        chat_id = "a" * 32
        archived = path + "/chats/" + chat_id
        layers = {"3": {"experts": {"11": 2}}}

        def fake_chat(source, request, limit, emit, cancel):
            self.assertEqual(source, stream_chat.DEFAULT_SOURCE)
            self.assertEqual(request["messages"], [{"role": "user", "content": "Hello"}])
            self.assertEqual(request["max_tokens"], stream_chat.DEFAULT_TOKENS)
            self.assertEqual(limit, 2 << 30)
            code, saved = self.get(archived)
            self.assertEqual(code, 200)
            self.assertEqual(saved["chat"]["turns"], [
                {"prompt": "Hello", "reply": "", "status": "incomplete", "report": None},
            ])
            emit({"event": "route", "layer": 3, "experts": {"11": 2}})
            emit({"event": "delta", "text": "Hi"})
            self.assertEqual(self.get(archived)[1]["chat"]["turns"], [
                {"prompt": "Hello", "reply": "Hi", "status": "incomplete", "report": {"layers": layers}},
            ])
            return {"layers": layers, "transfer": {"bytes_downloaded": 4096}}

        with mock.patch.object(stream_chat, "runtime_problem", return_value=None), \
             mock.patch.object(stream_chat, "stream_chat", side_effect=fake_chat):
            status, state = self.get(path)
            self.assertEqual(status, 200)
            self.assertTrue(state["ok"])
            self.assertEqual(state["ctx_max"], stream_chat.MAX_CTX)
            body = {"chat_id": chat_id, "messages": [{"role": "user", "content": "Hello"}], "download_gib": 2, "params": {}}
            invalid, err = self.post(path, dict(body, n_ctx=state["ctx_max"] + 1))
            self.assertEqual(invalid, 400)
            self.assertIn("context tokens", err["error"])
            status, ctype, events = self.stream(body, path)
        self.assertEqual(status, 200)
        self.assertIn("ndjson", ctype)
        self.assertEqual(events, [{"event": "route", "layer": 3, "experts": {"11": 2}},
                                  {"event": "delta", "text": "Hi"},
                                  {"done": {"layers": layers, "transfer": {"bytes_downloaded": 4096}}}])
        self.assertEqual(self.get(archived)[1]["chat"]["turns"], [
            {"prompt": "Hello", "reply": "Hi", "status": "complete", "report": events[-1]["done"]},
        ])
        self.assertEqual(self.mgr.status(), [])

    def test_imported_streamed_chat_keeps_history_and_a_failed_turn(self):
        from moeatlas import stream_chat

        path = "/api/chat/streamed"
        archive = path + "/chats"
        chat_id = "b" * 32
        source = stream_chat.DEFAULT_SOURCE
        body = {"id": chat_id, "source": source, "turns": [{"prompt": "Earlier", "reply": "Saved"}],
                "attempt": {"source": source, "prompt": "Interrupted", "reply": "Partial"}}
        invalid = dict(body, report={"text": "\ud800"})
        self.assertEqual(self.post(archive + "/import", invalid)[0], 400)
        self.assertEqual(self.get(f"{archive}/{chat_id}")[0], 404)
        self.assertEqual(self.post(archive + "/import", body)[0], 200)
        self.assertEqual(self.post(archive + "/import", body)[0], 200)
        self.assertEqual([row["id"] for row in self.get(archive)[1]["chats"]], [chat_id])

        def fake_chat(source, request, limit, emit, cancel):
            self.assertEqual([message["content"] for message in request["messages"]], ["Earlier", "Saved", "Next"])
            emit({"event": "delta", "text": "Started"})
            raise stream_chat.StreamChatError("Test interruption")

        with mock.patch.object(stream_chat, "runtime_problem", return_value=None), \
             mock.patch.object(stream_chat, "stream_chat", side_effect=fake_chat):
            reply = self.stream({"chat_id": chat_id, "messages": [{"role": "user", "content": "Next"}]}, path)
        self.assertEqual(reply[2][-1]["error"], "Test interruption")
        saved = self.get(f"{archive}/{chat_id}")[1]["chat"]
        self.assertEqual([(t["prompt"], t["reply"], t["status"]) for t in saved["turns"]],
                         [("Earlier", "Saved", "complete"), ("Interrupted", "Partial", "incomplete"),
                          ("Next", "Started", "incomplete")])

    def test_status(self):
        status, s = self.get("/api/chat/status")
        self.assertEqual(status, 200)
        self.assertEqual(s["servers"], [])
        self.assertEqual(s["engine"], {"ok": True, "label": "fake engine"})
        self.assertEqual(s["models"], [{"path": os.path.normcase(self.path), "label": "olmoe.gguf", "size": 1000,
                                        "parts": 1}])
        self.assertIsNone(s["busy"])
        self.assertEqual(s["limits"]["max_servers"], 2)
        self.assertEqual(s["limits"]["max_tokens"], [1, 8192])
        self.assertEqual(s["defaults"], chat.DEFAULT_PARAMS)
        status, j = self.get("/api/chat/nothing")
        self.assertEqual(status, 404)

    def test_start_poll_and_stream(self):
        j = self.load()
        self.assertEqual((j["kind"], j["result"]["state"]), ("chat", "ready"))
        status, s = self.get("/api/chat/status")
        self.assertEqual([x["state"] for x in s["servers"]], ["ready"])
        # loading again: an already finished job, no second server
        status, r = self.post("/api/chat/start", {"path": self.path, "n_ctx": 4096})
        self.assertEqual((status, r.get("ready")), (200, True))
        self.assertEqual(self.wait_job(r["job"])["message"], "Already loaded")
        payload = {"path": self.path, "params": {"temperature": 0.1},
                   "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "one"},
                                {"role": "assistant", "content": "1"}, {"role": "user", "content": "two"}]}
        status, ctype, lines = self.stream(payload)
        self.assertEqual(status, 200)
        self.assertTrue(ctype.startswith("application/x-ndjson"))
        self.assertEqual(lines[0], {"status": "prompt"})
        self.assertIn("done", lines[-1])
        self.assertTrue(all("done" not in x for x in lines[:-1]))
        text = "".join(x["delta"] for x in lines if "delta" in x)
        self.assertEqual(text, " ".join(ECHO_WORDS("two", 4)))
        done = lines[-1]["done"]
        self.assertEqual((done["finish"], done["tokens"], done["n_ctx"]), ("stop", len(ECHO_WORDS("two", 4)), 4096))
        self.assertEqual(self.requests()[-1]["messages"], payload["messages"])

    def test_expert_routing_is_checked_and_forwarded(self):
        self.load()
        status, s = self.get("/api/chat/status")
        self.assertIsNone(s["servers"][0]["routing"], "unknown before the first answer")
        status, ctype, lines = self.stream(self.msg("plain"))
        self.assertEqual(status, 200)
        self.assertIsNone(lines[-1]["done"]["experts"])
        self.assertFalse(any(k in x for x in lines for k in ("experts_meta", "route", "route_sum", "route_note")))
        self.assertIs(self.get("/api/chat/status")[1]["servers"][0]["routing"], False)

        status, ctype, lines = self.stream(self.msg("ROUTED"))
        self.assertEqual(status, 200)
        kinds = [next(iter(x)) for x in lines]
        self.assertLess(kinds.index("experts_meta"), kinds.index("route"))
        meta = lines[kinds.index("experts_meta")]["experts_meta"]
        self.assertEqual(meta, {"format": "moeatlas-route/1", "n_experts": 8, "top_k": 2, "layers": [1, 2],
                                "weights": True, "removed": {"2": [7]}, "source": "fake-router/1"})
        routes = [x["route"] for x in lines if "route" in x]
        pieces = [x["delta"] for x in lines if "delta" in x]
        self.assertEqual([r["t"] for r in routes], pieces, "one route per answer piece, with its text")
        self.assertEqual([r["i"] for r in routes], list(range(len(pieces))))
        self.assertEqual(routes[1]["e"], [[1, 2], [3, 4]])
        self.assertEqual(routes[1]["w"], [[0.6, 0.4], [0.5, 0.5]])
        sums = [x["route_sum"] for x in lines if "route_sum" in x]
        self.assertEqual([x["phase"] for x in sums], ["prompt"])
        self.assertEqual(sum(1 for k in kinds if k == "route_note"), 1, "the malformed route gives one note")
        done = lines[-1]["done"]
        self.assertEqual(done["experts"], {"tokens": len(pieces), "prompt_tokens": sums[0]["tokens"],
                                           "dropped": 1, "source": "fake-router/1"})
        self.assertIs(self.get("/api/chat/status")[1]["servers"][0]["routing"], True)

    def test_send_validation_and_not_loaded(self):
        status, _, body = self.stream(self.msg("hi"))
        self.assertEqual((status, body["code"]), (409, "not_loaded"))
        self.assertIn("Load it first", body["error"])
        self.load()
        cases = [({"messages": []}, "empty"), ({"messages": [{"role": "bot", "content": "x"}]}, "role"),
                 ({"params": {"temperature": 3}}, "Temperature"), ({"params": {"max_tokens": 9000}}, "Max tokens"),
                 ({"path": "relative.gguf"}, "full path"), ({"path": os.path.join(self.tmp, "nope.gguf")}, "not found")]
        for extra, part in cases:
            with self.subTest(extra=extra):
                status, ctype, body = self.stream(dict(self.msg("hi"), **extra))
                self.assertEqual((status, body["code"]), (400, "invalid"))
                self.assertIn(part, body["error"])
        with mock.patch.object(chat_api, "MAX_SEND_BODY", 100):
            status, _, body = self.stream(dict(self.msg("x" * 200)))
        self.assertEqual(status, 413)

    def test_context_overflow_over_http(self):
        self.load()
        status, _, lines = self.stream(self.msg("TOOLONG"))
        self.assertEqual(status, 200)
        self.assertEqual(lines[-1]["code"], "context")
        self.assertIn("Start a new conversation", lines[-1]["error"])

    def _abort_after(self, text, lines_before_close):
        c = self.conn()
        c.request("POST", "/api/chat/send", body=json.dumps(self.msg(text)).encode("utf-8"),
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        self.assertEqual(r.status, 200)
        got = [json.loads(r.readline()) for _ in range(lines_before_close)]
        r.close()
        c.close()                       # what a fetch abort / closed tab does to the connection
        return got

    def test_browser_abort_stops_upstream(self):
        self.load()
        got = self._abort_after("SLOW", 6)
        self.assertTrue(any("delta" in x for x in got))
        aborted = wait_for(lambda: self.log_events("aborted"), timeout=5)
        self.assertTrue(aborted, "llama-server kept generating after the browser left")
        self.assertEqual(aborted[0]["phase"], "stream")
        self.assertLess(aborted[0]["sent"], 100)
        # the relay has let go of the model: the next answer is not kept waiting
        status, _, lines = self.stream(self.msg("next"))
        self.assertEqual(lines[0], {"status": "prompt"})
        self.assertIn("done", lines[-1])

    def test_browser_abort_while_reading_prompt(self):
        self.load()
        got = self._abort_after("WAITPROMPT", 1)
        self.assertEqual(got, [{"status": "prompt"}])
        aborted = wait_for(lambda: self.log_events("aborted"), timeout=5)
        self.assertTrue(aborted, "the upstream request stayed open after the browser left")
        self.assertEqual(aborted[0]["phase"], "prompt")

    def test_guard(self):
        status, body = self.post("/api/chat/start", {"path": self.path}, headers={"Origin": "http://evil.example"})
        self.assertEqual(status, 403)
        status, body = self.post("/api/chat/send", self.msg("x"), headers={"Content-Type": "text/plain"})
        self.assertEqual(status, 403)
        status, body = self.get("/api/chat/status", headers={"Host": "evil.example"})
        self.assertEqual(status, 403)
        # the handler's own guard is re-checked even when a dispatcher skipped parse_request
        handler = mock.Mock()
        handler._guard_ok.return_value = False
        self.api.handle_post(handler, "/api/chat/start")
        handler.send_json.assert_called_once_with({"error": "Forbidden request"}, 403)
        handler._read_json.assert_not_called()
        self.assertEqual(self.mgr.status(), [])

    def test_heavy_job_refuses_start(self):
        with server.LOCK:
            server.JOBS["m1"] = {"id": "m1", "kind": "measure", "status": "running", "key": "file:x"}
        status, body = self.post("/api/chat/start", {"path": self.path})
        self.assertEqual((status, body["code"]), (409, "busy"))
        self.assertIn("measurement is running", body["error"])
        status, s = self.get("/api/chat/status")
        self.assertIn("measurement", s["busy"])
        with server.LOCK:
            server.JOBS["m1"]["status"] = "done"
        self.load()

    def test_heavy_job_registered_during_start(self):
        # the measurement registers (and runs its unload of the chat models) between the busy
        # check and reserve(): the new entry must not go on loading next to it
        real_reserve = self.mgr.reserve

        def reserve(*a, **kw):
            entry = real_reserve(*a, **kw)
            with server.LOCK:
                server.JOBS["m2"] = {"id": "m2", "kind": "measure", "status": "running", "key": "file:x"}
            return entry
        with mock.patch.object(self.mgr, "reserve", side_effect=reserve):
            status, body = self.post("/api/chat/start", {"path": self.path, "n_ctx": 4096})
        self.assertEqual((status, body["code"]), (409, "busy"))
        self.assertIn("measurement is running", body["error"])
        self.assertEqual(self.mgr.status(), [])
        time.sleep(0.5)
        self.assertEqual((self.mgr.status(), self.api._loading), ([], {}))    # no load was started
        with server.LOCK:
            server.JOBS["m2"]["status"] = "done"
        self.load()

    def test_not_loaded_reply_uses_the_file_names_own_case(self):
        path = self.model("Model-B.gguf")
        status, _, body = self.stream(dict(self.msg("hi"), path="file:" + os.path.normcase(path)))
        self.assertEqual((status, body["code"]), (409, "not_loaded"))
        self.assertIn("Model-B.gguf is not loaded", body["error"])

    def test_start_errors_and_stop(self):
        status, body = self.post("/api/chat/start", {"path": os.path.join(self.tmp, "nope.gguf")})
        self.assertEqual((status, body["code"]), (400, "invalid"))
        status, body = self.post("/api/chat/start", {"path": self.path, "n_ctx": 5})
        self.assertEqual((status, body["code"]), (400, "invalid"))
        self.load()
        other = self.model("other.gguf")
        with mock.patch.object(self.mgr, "max_servers", 1):
            status, body = self.post("/api/chat/start", {"path": other, "n_ctx": 4096})
        self.assertEqual((status, body["code"]), (409, "limit"))
        status, body = self.post("/api/chat/stop", {"path": "file:" + self.path})
        self.assertEqual((status, body), (200, {"ok": True, "stopped": 1}))
        status, body = self.post("/api/chat/stop", {"all": True})
        self.assertEqual((status, body), (200, {"ok": True, "stopped": 0}))
        status, body = self.post("/api/chat/stop", {"path": "x"})
        self.assertEqual((status, body["code"]), (400, "invalid"))

    def test_load_failure_job(self):
        self.modes[self.path] = "die"
        status, r = self.post("/api/chat/start", {"path": self.path, "n_ctx": 4096})
        self.assertEqual(status, 200)
        j = self.wait_job(r["job"])
        self.assertEqual((j["status"], j["code"]), ("error", "load"))
        self.assertIn("wrong shape", j["error"])
        status, s = self.get("/api/chat/status")
        self.assertEqual(s["servers"], [])


if __name__ == "__main__":
    unittest.main()
