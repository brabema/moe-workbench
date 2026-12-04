"""Tests for the bounded HTTP Range fetch in moeatlas.remote (fetch_range, HttpRangeReader) and
its users (imatrix.read, safetensors_reader.read_header), against a local http.server on
127.0.0.1 that sends honest, oversize, wrong-range, trickling, stalled and cut-short answers.

The deadline and the socket timeout are shortened per test, so the whole module runs in a few
seconds. No internet.
"""
import http.client
import json
import os
import struct
import sys
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import imatrix_build as ib  # noqa: E402
from moeatlas import imatrix, remote, safetensors_reader  # noqa: E402

DATA = bytes(range(256)) * 64       # 16 KiB
PAD = 8 << 20                       # what an oversize answer adds


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False          # a trickling handler must not hold up the test teardown


class _Handler(BaseHTTPRequestHandler):
    """GET /m/<mode>/<name>: a Range answer of the given kind over self.data."""
    data = DATA

    def log_message(self, *a):
        pass

    def _send(self, code, headers, body=b"", trickle=None):
        try:
            self.send_response(code)
            for k, v in headers:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.flush()
            if trickle:
                for i in range(len(body)):
                    self.wfile.write(body[i:i + 1])
                    self.wfile.flush()
                    time.sleep(trickle)
            elif body:
                self.wfile.write(body)
        except OSError:      # the client hung up (that is what the bounded reader does)
            pass

    def do_GET(self):
        parts = self.path.split("/")
        mode = parts[2] if len(parts) > 3 and parts[1] == "m" else "ok"
        n = len(self.data)
        rng = self.headers.get("Range", "")
        if mode == "plain" or not rng.startswith("bytes="):
            return self._send(200, [("Content-Length", str(n))], self.data)
        a, b = (int(x) for x in rng[6:].split("-"))
        b = min(b, n - 1)
        body = self.data[a:b + 1]
        cr = ("Content-Range", f"bytes {a}-{b}/{n}")
        cl = ("Content-Length", str(len(body)))
        if mode == "ok":
            self._send(206, [cr, cl], body)
        elif mode == "oversize_cl":            # says (and sends) more than asked
            self._send(206, [cr, ("Content-Length", str(len(body) + PAD))], body + bytes(PAD))
        elif mode == "oversize_nocl":          # no length: the body ends when the connection does
            self._send(206, [cr], body + bytes(PAD))
        elif mode == "wrong_range":            # same length, other bytes
            self._send(206, [("Content-Range", f"bytes {a + 1}-{b + 1}/{n}"), cl], self.data[a + 1:b + 2])
        elif mode == "no_cr":
            self._send(206, [cl], body)
        elif mode == "fake_clamp":             # shorter, but not at the end of the file
            self._send(206, [("Content-Range", f"bytes {a}-{b - 1}/{n}"), ("Content-Length", str(len(body) - 1))],
                       body[:-1])
        elif mode == "trickle":
            self._send(206, [cr, cl], body[:100], trickle=0.05)
        elif mode == "stall":
            self._send(206, [cr, cl])
            time.sleep(2)
        elif mode == "short":
            self._send(206, [cr, cl], body[:len(body) // 2])
        else:
            self._send(404, [("Content-Length", "0")])


class _LocalServerCase(unittest.TestCase):
    def serve(self, data=DATA):
        handler = type("H", (_Handler,), {"data": data})
        srv = _Server(("127.0.0.1", 0), handler)
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        patch = mock.patch.object(urllib.request, "_opener", no_proxy)
        patch.start()
        self.addCleanup(patch.stop)
        return f"http://127.0.0.1:{srv.server_address[1]}"

    def counting_open(self):
        """Patch remote._open so the bytes handed out by each response's read1 are counted."""
        got = []
        real = remote._open

        def opener(*a, **kw):
            resp = real(*a, **kw)
            orig = resp.read1
            got.append(0)
            i = len(got) - 1

            def read1(n=-1):
                b = orig(n)
                got[i] += len(b)
                return b
            resp.read1 = read1
            return resp
        p = mock.patch.object(remote, "_open", opener)
        p.start()
        self.addCleanup(p.stop)
        return got


class FetchRangeTests(_LocalServerCase):
    def test_honest_range_and_clamp_at_eof(self):
        base = self.serve()
        self.assertEqual(remote.fetch_range(base + "/m/ok/f", 100, 199), (DATA[100:200], len(DATA)))
        self.assertEqual(remote.fetch_range(base + "/m/ok/f", 0, 0), (DATA[:1], len(DATA)))
        # a range past the end is clamped by the server: fewer bytes are fine at EOF
        self.assertEqual(remote.fetch_range(base + "/m/ok/f", len(DATA) - 10, 10 ** 9), (DATA[-10:], len(DATA)))
        with self.assertRaises(remote.RangeNotSupported):
            remote.fetch_range(base + "/m/plain/f", 0, 9)
        with self.assertRaises(ValueError):
            remote.fetch_range(base + "/m/ok/f", 10, 9)

    def test_oversize_content_length_is_refused_before_reading(self):
        base = self.serve()
        got = self.counting_open()
        t0 = time.monotonic()
        with self.assertRaisesRegex(remote.BadRangeResponse, "would send"):
            remote.fetch_range(base + "/m/oversize_cl/f", 0, 15)
        self.assertEqual(got, [0], "no body byte was read")
        self.assertLess(time.monotonic() - t0, 5.0)

    def test_oversize_body_without_length_reads_at_most_one_extra_byte(self):
        base = self.serve()
        got = self.counting_open()
        with mock.patch.object(remote, "RANGE_PIECE", 7):
            with self.assertRaisesRegex(remote.BadRangeResponse, "more than"):
                remote.fetch_range(base + "/m/oversize_nocl/f", 0, 15)
        self.assertEqual(got, [17])
        got.clear()
        with self.assertRaises(remote.BadRangeResponse):
            remote.fetch_range(base + "/m/oversize_nocl/f", 0, 4095)
        self.assertLessEqual(got[0], 4097)

    def test_content_range_must_answer_the_request(self):
        base = self.serve()
        for mode, needle in (("wrong_range", "sent range"), ("no_cr", "Content-Range"),
                             ("fake_clamp", "sent range")):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(remote.BadRangeResponse, needle):
                    remote.fetch_range(base + f"/m/{mode}/f", 64, 127)

    def test_content_range_parser(self):
        cr = remote._content_range
        self.assertEqual(cr("bytes 10-19/100", 10, 19, "u"), (19, 100))
        self.assertEqual(cr("BYTES  10-19/*", 10, 19, "u"), (19, None))
        self.assertEqual(cr("bytes 90-99/100", 90, 150, "u"), (99, 100))        # clamped at EOF
        bad = [("bytes 11-20/100", 10, 19), ("bytes 10-18/100", 10, 19), ("bytes 10-20/100", 10, 19),
               ("bytes 10-19/19", 10, 19), ("bytes 10-15/*", 10, 19), ("bytes 90-98/100", 90, 150),
               ("bytes 10-19", 10, 19), ("items 10-19/100", 10, 19), ("", 10, 19), (None, 10, 19),
               ("bytes -5-19/100", 10, 19), ("bytes 19-10/100", 19, 19)]
        for header, start, end in bad:
            with self.subTest(header=header):
                with self.assertRaises(remote.BadRangeResponse):
                    cr(header, start, end, "u")

    def test_trickling_body_hits_the_deadline(self):
        base = self.serve()
        with mock.patch.object(remote, "RANGE_DEADLINE", 0.3), mock.patch.object(remote, "RANGE_MIN_RATE", 1 << 40):
            t0 = time.monotonic()
            with self.assertRaisesRegex(TimeoutError, "timed out"):
                remote.fetch_range(base + "/m/trickle/f", 0, 63)
            self.assertLess(time.monotonic() - t0, 2.5)     # the whole trickle would take 3.2 s

    def test_deadline_grows_with_the_requested_length(self):
        base = self.serve()
        with mock.patch.object(remote, "RANGE_DEADLINE", 0.0), mock.patch.object(remote, "RANGE_MIN_RATE", 4):
            # 0 s + 8 bytes / 4 B/s = 2 s: 8 bytes trickled at ~0.05 s each fit (a flat 0 s would not)
            self.assertEqual(remote.fetch_range(base + "/m/trickle/f", 0, 7)[0], DATA[:8])
        with mock.patch.object(remote, "RANGE_DEADLINE", 0.0), mock.patch.object(remote, "RANGE_MIN_RATE", 1 << 40):
            with self.assertRaises(TimeoutError):
                remote.fetch_range(base + "/m/trickle/f", 0, 7)

    def test_stalled_body_hits_the_socket_timeout(self):
        base = self.serve()
        with mock.patch.object(remote, "RANGE_TIMEOUT", 0.3):
            t0 = time.monotonic()
            with self.assertRaises(OSError):
                remote.fetch_range(base + "/m/stall/f", 0, 63)
            self.assertLess(time.monotonic() - t0, 1.5)

    def test_cut_short_body_is_a_network_error(self):
        base = self.serve()
        with self.assertRaises(http.client.IncompleteRead):
            remote.fetch_range(base + "/m/short/f", 0, 99)

    def test_hosts_check_the_final_url(self):
        base = self.serve()
        with self.assertRaisesRegex(remote.BadRangeResponse, "disallowed"):
            remote.fetch_range(base + "/m/ok/f", 0, 9, hosts=("example.com",))
        self.assertEqual(remote.fetch_range(base + "/m/ok/f", 0, 9, hosts=("127.0.0.1",))[0], DATA[:10])


class _FakeResp:
    """remote._open stand-in: a 206 whose final URL (after redirects) is `final` (no read1)."""

    def __init__(self, final, body=b"0123456789", cr="bytes 0-9/100"):
        self.status, self._final, self._body = 206, final, body
        self.headers = {"Content-Range": cr, "Content-Length": str(len(body))}

    def geturl(self):
        return self._final

    def read(self, n=-1):
        out, self._body = (self._body, b"") if n < 0 else (self._body[:n], self._body[n:])
        return out

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class RedirectPolicyTests(unittest.TestCase):
    def fetch(self, url, final, **kw):
        with mock.patch.object(remote, "_open", lambda u, headers=None, timeout=60: _FakeResp(final)):
            return remote.fetch_range(url, 0, 9, **kw)

    def test_https_must_not_drop_to_http(self):
        with self.assertRaisesRegex(remote.BadRangeResponse, "unencrypted"):
            self.fetch("https://huggingface.co/x", "http://cdn.example/x")
        self.assertEqual(self.fetch("https://huggingface.co/x", "https://cdn.example/x"), (b"0123456789", 100))
        self.assertEqual(self.fetch("http://127.0.0.1/x", "http://cdn.example/x")[1], 100)

    def test_hf_hosts(self):
        hf = imatrix.HF_HOSTS
        for host in ("huggingface.co", "hf.co", "us.aws.cdn.hf.co", "cas-bridge.xethub.hf.co", "cdn-lfs-us-1.hf.co",
                     "cdn-lfs.huggingface.co", "HF.CO."):
            with self.subTest(host=host):
                self.assertTrue(remote.host_allowed(host, hf))
        for host in ("huggingface.co.evil.example", "evilhf.co", "hf.co.evil", "", None, "example.com"):
            with self.subTest(host=host):
                self.assertFalse(remote.host_allowed(host, hf))
        self.assertEqual(self.fetch("https://huggingface.co/x", "https://us.aws.cdn.hf.co/x?sig=1", hosts=hf)[0],
                         b"0123456789")
        with self.assertRaisesRegex(remote.BadRangeResponse, "evil.example"):
            self.fetch("https://huggingface.co/x", "https://evil.example/x", hosts=hf)
        self.assertIsNone(remote.redirect_problem("https://huggingface.co/x", "https://us.aws.cdn.hf.co/y", hf))
        self.assertIn("unencrypted", remote.redirect_problem("https://huggingface.co/x", "http://hf.co/y", hf))


class ReaderUsersTests(_LocalServerCase):
    """HttpRangeReader (model headers in sources), imatrix and safetensors_reader all go through
    the bounded fetch."""

    def test_http_range_reader(self):
        base = self.serve()
        rd = remote.HttpRangeReader(base + "/m/ok/f", chunk=1 << 20)
        self.assertEqual(rd.read(len(DATA) + 50), DATA)     # one clamped chunk
        self.assertEqual((rd.size, rd.bytes_fetched), (len(DATA), len(DATA)))
        for mode in ("oversize_cl", "oversize_nocl", "wrong_range"):
            with self.subTest(mode=mode):
                rd = remote.HttpRangeReader(base + f"/m/{mode}/f", chunk=1024)
                with self.assertRaises(remote.BadRangeResponse):
                    rd.read(10)
                self.assertEqual(rd.bytes_fetched, 0)
        rd = remote.HttpRangeReader(base + "/m/ok/f", chunk=1024, hosts=("example.com",))
        with self.assertRaises(remote.BadRangeResponse):
            rd.read(10)

    def test_imatrix_read_against_bad_servers(self):
        data, expect = ib.build()
        base = self.serve(data)
        with mock.patch.object(imatrix, "HEADER_CHUNK", 2048), mock.patch.object(imatrix, "RETRY_DELAY", 0.0):
            r = imatrix.read(base + "/m/ok/imatrix.gguf", max_bytes=64 << 10)
            self.assertEqual(r["layers"]["2"]["count"], expect["count"][2])
            got = self.counting_open()
            for mode in ("oversize_cl", "oversize_nocl", "wrong_range"):
                with self.subTest(mode=mode):
                    got.clear()
                    t0 = time.monotonic()
                    with self.assertRaisesRegex(imatrix.ImatrixError, "server"):
                        imatrix.read(base + f"/m/{mode}/imatrix.gguf", max_bytes=64 << 10)
                    self.assertLess(time.monotonic() - t0, 5.0)
                    self.assertLessEqual(sum(got), 2049, "never more than a chunk + 1 byte buffered")

    def test_safetensors_header(self):
        hdr = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
        data = struct.pack("<Q", len(hdr)) + hdr + bytes(8)
        base = self.serve(data)
        got, start, total = safetensors_reader.read_header(base + "/m/ok/model.safetensors")
        self.assertEqual((list(got), start, total), (["w"], 8 + len(hdr), len(data)))
        with self.assertRaises(remote.RangeNotSupported):
            safetensors_reader.read_header(base + "/m/oversize_cl/model.safetensors")


if __name__ == "__main__":
    unittest.main()
