"""Tests for the chat wiring in server.py: /api/chat/* reaches server.CHAT through the real
server.Handler, a measurement or verification unloads the chat models first, shutdown stops the
chat servers, and the main page links to the chat page.
"""
import http.client
import io
import json
import os
import sys
import threading
import types
import unittest
from http.server import ThreadingHTTPServer
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import server  # noqa: E402
from moeatlas import chat, chat_api  # noqa: E402


class StubChat:
    """Stands in for server.CHAT: records the dispatched paths."""

    def __init__(self):
        self.calls = []

    def handle_get(self, handler, path):
        self.calls.append(("GET", path))
        return handler.send_json({"stub": path})

    def handle_post(self, handler, path):
        self.calls.append(("POST", path))
        body = handler._read_json(1 << 16)
        if body is None:
            return None
        return handler.send_json({"stub": path, "body": body})


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.stub = StubChat()
        p = mock.patch.object(server, "CHAT", self.stub)
        p.start()
        self.addCleanup(p.stop)
        err = mock.patch("sys.stderr", io.StringIO())
        err.start()
        self.addCleanup(err.stop)
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)

    def request(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            c.request(method, path, body=body, headers=headers or {})
            r = c.getresponse()
            return r.status, json.loads(r.read() or b"null")
        finally:
            c.close()

    def test_get_and_post_reach_the_chat_api(self):
        self.assertEqual(self.request("GET", "/api/chat/status"), (200, {"stub": "/api/chat/status"}))
        status, r = self.request("POST", "/api/chat/start", b'{"path": "x"}', {"Content-Type": "application/json"})
        self.assertEqual((status, r), (200, {"stub": "/api/chat/start", "body": {"path": "x"}}))
        self.assertEqual(self.stub.calls, [("GET", "/api/chat/status"), ("POST", "/api/chat/start")])

    def test_other_routes_unchanged(self):
        self.assertEqual(self.request("GET", "/api/nope"), (404, {"error": "Unknown endpoint"}))
        status, _ = self.request("POST", "/api/nope", b"{}", {"Content-Type": "application/json"})
        self.assertEqual(status, 404)
        self.assertEqual(self.stub.calls, [])

    def test_guard_runs_before_the_chat_api(self):
        status, r = self.request("POST", "/api/chat/start", b"{}", {"Content-Type": "text/plain"})
        self.assertEqual((status, r), (403, {"error": "Forbidden request"}))
        status, _ = self.request("GET", "/api/chat/status", headers={"Origin": "http://evil.example"})
        self.assertEqual(status, 403)
        self.assertEqual(self.stub.calls, [])

    def test_pages_cannot_be_framed(self):
        # another site must not put the chat page (Load, Unload all) under a decoy: click-jacking
        for path in ("/chat.html", "/index.html", "/api/chat/status"):
            with self.subTest(path=path):
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
                try:
                    c.request("GET", path)
                    r = c.getresponse()
                    r.read()
                    self.assertEqual(r.status, 200)
                    self.assertEqual(r.getheader("X-Frame-Options"), "DENY")
                    self.assertEqual(r.getheader("Content-Security-Policy"), "frame-ancestors 'none'")
                finally:
                    c.close()


class ChatObjectTests(unittest.TestCase):
    def test_chat_uses_the_server_job_table(self):
        self.assertIsInstance(server.CHAT, chat_api.ChatAPI)
        self.assertIs(server.CHAT.host.jobs, server.JOBS)
        self.assertIs(server.CHAT.host.lock, server.LOCK)

    def test_small_prompt_batches(self):
        # Stop while llama-server reads a long prompt only takes effect between batches
        flags = chat.CHAT_FLAGS
        self.assertEqual(flags[flags.index("-b") + 1], "256")
        self.assertEqual(flags[flags.index("-ub") + 1], "256")

    def test_index_links_to_chat(self):
        with open(os.path.join(server.WEB, "index.html"), encoding="utf-8") as f:
            self.assertIn('href="chat.html"', f.read())
        self.assertTrue(os.path.isfile(os.path.join(server.WEB, "chat.html")))


class HeavyJobTests(unittest.TestCase):
    """run_measure / run_eval_job unload the chat models before they start working."""

    def setUp(self):
        self.order = []
        stop = mock.patch.object(server.CHAT.manager, "stop_all",
                                 side_effect=lambda reason=None: self.order.append(("stop_all", reason)) or 0)
        self.stop_all = stop.start()
        self.addCleanup(stop.stop)
        err = mock.patch("sys.stderr", io.StringIO())
        err.start()
        self.addCleanup(err.stop)
        self.addCleanup(self._clear)

    def _clear(self):
        with server.LOCK:
            for jid in ("chat-wiring-m", "chat-wiring-e"):
                server.JOBS.pop(jid, None)
                server._FINISHED.pop(jid, None)
                server.CANCELS.pop(jid, None)

    def _job(self, jid, kind):
        with server.LOCK:
            server.JOBS[jid] = {"id": jid, "kind": kind, "status": "running", "progress": 0.0,
                                "message": "Starting", "key": "file:x"}

    def _fake_routing(self):
        def measure(*a, **kw):
            self.order.append(("measure",))
            raise RuntimeError("boom")
        return types.SimpleNamespace(measure=measure, RoutingError=type("RoutingError", (Exception,), {}))

    def test_measurement_unloads_chat_first(self):
        self._job("chat-wiring-m", "measure")
        with mock.patch.object(server, "_routing_module", self._fake_routing):
            server.run_measure("chat-wiring-m", "file:x", "x.gguf", None, 8, ["t"], False, threading.Event())
        self.assertEqual(self.order, [("stop_all", "measurement"), ("measure",)])
        self.assertEqual(server.JOBS["chat-wiring-m"]["status"], "error")

    def test_verification_unloads_chat_first(self):
        self._job("chat-wiring-e", "eval")

        def run_eval(*a, **kw):
            self.order.append(("eval",))
            raise RuntimeError("boom")
        fake = types.SimpleNamespace(run_eval=run_eval, save_cached=lambda *a: None)
        with mock.patch.object(server, "_evaluate_module", lambda: fake), \
                mock.patch.object(server, "_routing_module", self._fake_routing):
            server.run_eval_job("chat-wiring-e", "file:x", None, {"models": []}, {}, threading.Event())
        self.assertEqual(self.order, [("stop_all", "verification"), ("eval",)])
        self.assertEqual(server.JOBS["chat-wiring-e"]["status"], "error")

    def test_failed_unload_does_not_block_the_job(self):
        self.stop_all.side_effect = RuntimeError("unload failed")
        self._job("chat-wiring-m", "measure")
        with mock.patch.object(server, "_routing_module", self._fake_routing):
            server.run_measure("chat-wiring-m", "file:x", "x.gguf", None, 8, ["t"], False, threading.Event())
        self.assertEqual(server.JOBS["chat-wiring-m"]["status"], "error")   # finished, not stuck


class ShutdownTests(unittest.TestCase):
    def test_shutdown_closes_the_chat(self):
        self.addCleanup(server.SHUTDOWN.clear)
        with mock.patch.object(server.CHAT.manager, "close") as close:
            server.shutdown_exports(timeout=1)
        close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
