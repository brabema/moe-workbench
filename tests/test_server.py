"""Tests for server.py: request guard, body handling, jobs, map LRU, API errors, export.

The server runs in a thread on an ephemeral port. sources.normalize/load and
modelmap.summary are stubbed, and moeatlas.prune is replaced by a fake module,
so no network and no model files are touched; exports go to a temp dir.
"""
import contextlib
import errno
import hashlib
import http.client
import io
import json
import math
import os
import re
import shutil
import socket
import struct
import sys
import tempfile
import threading
import time
import types
import unittest
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import moeatlas  # noqa: E402
import server  # noqa: E402
from moeatlas import gguf_reader, remote  # noqa: E402

_REAL_NORMALIZE = server.sources.normalize


def _fake_normalize(s):
    s = s.strip()
    if not s or s == "bad":
        raise ValueError("Unknown source")
    return s if s.startswith(("hf:", "hf-gguf:", "file:")) else "hf:" + s


def _fake_map(key):
    return {"name": key, "layers": [{"index": 0, "kind": "dense"}, {"index": 1, "kind": "moe"}]}


class _ServerCase(unittest.TestCase):
    def setUp(self):
        self.calls = []          # (src, use_cache) per sources.load call
        self.gates = {}          # src -> Event; load blocks until set
        self.errors = {}         # src -> exception to raise
        self.fetched = {}        # src -> fetched bytes to report
        self.calls_lock = threading.Lock()

        def fake_load(src, progress=None, use_cache=True):
            with self.calls_lock:
                self.calls.append((src, use_cache))
            if progress:
                progress("dolgozik", 0.5)
            gate = self.gates.get(src)
            if gate is not None:
                gate.wait(10)
            if src in self.errors:
                raise self.errors[src]
            return src, _fake_map(src), self.fetched.get(src, 0)

        self.tmp = tempfile.mkdtemp(prefix="moeatlas-srv-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self._tmp_cache = mock.patch.object(remote, "CACHE_DIR", os.path.join(self.tmp, "cache"))
        self._tmp_cache.start()
        patches = [
            mock.patch.object(server.sources, "load", fake_load),
            mock.patch.object(server.sources, "normalize", _fake_normalize),
            mock.patch.object(server.sources, "local_presets", lambda: [{"id": "file:x.gguf", "label": "x", "size": 1, "parts": 1}]),
            mock.patch.object(server.modelmap, "summary", lambda m: {"name": m["name"], "n_layers": len(m["layers"])}),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.stderr = io.StringIO()
        self._stderr_patch = mock.patch("sys.stderr", self.stderr)
        self._stderr_patch.start()

        with server.LOCK:
            server.JOBS.clear()
            server._FINISHED.clear()
            server.MAPS.clear()
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()

    def tearDown(self):
        for gate in self.gates.values():
            gate.set()
        self.srv.shutdown()
        self.srv.server_close()
        self.thread.join(5)
        self._stderr_patch.stop()
        self._tmp_cache.stop()
        with server.LOCK:
            server.JOBS.clear()
            server._FINISHED.clear()
            server.MAPS.clear()

    # ---------- helpers ----------
    def request(self, method, path, body=None, headers=None):
        """Send a request with full control over headers. A header set to None is omitted."""
        hdrs = {"Host": f"127.0.0.1:{self.port}"}
        if body is not None:
            hdrs["Content-Length"] = str(len(body))
        hdrs.update(headers or {})
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
            for k, v in hdrs.items():
                if v is not None:
                    conn.putheader(k, v)
            conn.endheaders(body)
            r = conn.getresponse()
            data = r.read()
            return r.status, data
        finally:
            conn.close()

    def get_json(self, path, headers=None):
        status, data = self.request("GET", path, headers=headers)
        return status, json.loads(data.decode("utf-8"))

    def post_load(self, payload, headers=None):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        hdrs = {"Content-Type": "application/json"}
        hdrs.update(headers or {})
        status, data = self.request("POST", "/api/load", body=body, headers=hdrs)
        return status, json.loads(data.decode("utf-8"))

    def wait_job(self, job_id, timeout=5):
        deadline = time.time() + timeout
        while time.time() < deadline:
            status, j = self.get_json("/api/job?id=" + job_id)
            self.assertEqual(status, 200)
            if j["status"] != "running":
                return j
            time.sleep(0.02)
        self.fail("job did not finish: " + job_id)

    def load_done(self, source, **extra):
        status, r = self.post_load(dict(source=source, **extra))
        self.assertEqual(status, 200, r)
        return self.wait_job(r["job"])


class GuardTests(_ServerCase):
    def test_static_and_api_with_valid_host(self):
        status, _ = self.request("GET", "/")
        self.assertEqual(status, 200)
        status, j = self.get_json("/api/presets", headers={"Host": f"localhost:{self.port}"})
        self.assertEqual(status, 200)
        self.assertIn("remote", j)

    def test_bad_host_is_forbidden(self):
        for host in ("evil.example:%d" % self.port, "127.0.0.1:1", "rebind.evil.example", None):
            with self.subTest(host=host):
                status, j = self.get_json("/api/presets", headers={"Host": host})
                self.assertEqual(status, 403)
                self.assertEqual(j, {"error": "Forbidden request"})
        status, _ = self.request("GET", "/", headers={"Host": "evil.example:%d" % self.port})
        self.assertEqual(status, 403)

    def test_bad_origin_is_forbidden(self):
        for origin in ("http://evil.example", "null", f"https://127.0.0.1:{self.port}", "http://127.0.0.1:1"):
            with self.subTest(origin=origin):
                status, j = self.get_json("/api/presets", headers={"Origin": origin})
                self.assertEqual(status, 403)
                status, j = self.post_load({"source": "org/a"}, headers={"Origin": origin})
                self.assertEqual((status, j), (403, {"error": "Forbidden request"}))
        self.assertEqual(self.calls, [])
        self.assertEqual(server.JOBS, {})

    def test_same_origin_post_allowed(self):
        for origin in (f"http://127.0.0.1:{self.port}", f"http://localhost:{self.port}"):
            status, r = self.post_load({"source": "org/a"}, headers={"Origin": origin})
            self.assertEqual(status, 200, r)
            self.wait_job(r["job"])

    def test_post_requires_json_content_type(self):
        body = b'{"source": "org/a"}'
        for ctype in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x", None):
            with self.subTest(ctype=ctype):
                status, data = self.request("POST", "/api/load", body=body, headers={"Content-Type": ctype})
                self.assertEqual(status, 403)
                self.assertEqual(json.loads(data), {"error": "Forbidden request"})
        self.assertEqual(self.calls, [])
        status, r = self.post_load(body, headers={"Content-Type": "application/json; charset=utf-8"})
        self.assertEqual(status, 200)
        self.wait_job(r["job"])

    def test_error_responses_are_sent(self):
        # S4: send_error() used to crash in log_message and drop the response
        status, _ = self.request("GET", "/favicon.ico")
        self.assertEqual(status, 404)
        status, _ = self.request("OPTIONS", "/api/load")
        self.assertEqual(status, 501)
        status, _ = self.request("HEAD", "/api/presets")
        self.assertEqual(status, 404)
        self.assertNotIn("Traceback", self.stderr.getvalue())

    def test_malformed_request_line_gets_400(self):
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
            # four words with a valid version: the 400 is sent before self.path exists
            s.sendall(b"A B C HTTP/1.0\r\n\r\n")
            data = b""
            while chunk := s.recv(4096):
                data += chunk
        self.assertTrue(data.startswith(b"HTTP/1.0 400"), data[:80])
        self.assertNotIn("Traceback", self.stderr.getvalue())

    def test_log_message_accepts_non_string_args(self):
        out = io.StringIO()
        with contextlib.redirect_stderr(out):
            server.Handler.log_message(None, "code %d, message %s", HTTPStatus.NOT_FOUND, "File not found")
            server.Handler.log_message(None, '"%s" %s %s', "GET /api/job?id=x HTTP/1.1", "200", "-")
        self.assertIn("404", out.getvalue())
        self.assertNotIn("/api/job", out.getvalue())


class BodyTests(_ServerCase):
    def test_bad_content_length(self):
        body = b'{"source": "org/a"}'
        for value, code in (("abc", 400), ("-1", 400), ("1.5", 400), (str(server.MAX_BODY + 1), 413)):
            with self.subTest(value=value):
                t0 = time.time()
                status, data = self.request("POST", "/api/load", body=body,
                                            headers={"Content-Type": "application/json", "Content-Length": value})
                self.assertEqual(status, code)
                self.assertIn("error", json.loads(data))
                self.assertLess(time.time() - t0, 3)
        self.assertEqual(self.calls, [])

    def test_missing_content_length_is_empty_body(self):
        status, data = self.request("POST", "/api/load", headers={"Content-Type": "application/json"})
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(data), {"error": "Unknown source"})

    def test_invalid_json_and_shapes(self):
        for payload, err in ((b"{not json", "Invalid JSON"), (b"\xff\xfe", "Invalid JSON"),
                             (b"[1, 2]", "Invalid request"), (b'{"source": 5}', "Invalid source")):
            with self.subTest(payload=payload):
                status, j = self.post_load(payload)
                self.assertEqual((status, j), (400, {"error": err}))

    def test_normalize_error_is_400(self):
        status, j = self.post_load({"source": "bad"})
        self.assertEqual((status, j), (400, {"error": "Unknown source"}))

    def test_real_normalize_rejects_empty(self):
        with mock.patch.object(server.sources, "normalize", _REAL_NORMALIZE):
            status, j = self.post_load({"source": ""})
        self.assertEqual(status, 400)
        self.assertTrue(j["error"])

    def test_unknown_post_path(self):
        status, data = self.request("POST", "/api/nope", body=b"{}", headers={"Content-Type": "application/json"})
        self.assertEqual(status, 404)


class JobTests(_ServerCase):
    def test_load_done_shape(self):
        self.fetched["hf:org/a"] = 1234
        j = self.load_done("org/a")
        self.assertEqual(j["status"], "done")
        self.assertEqual(j["key"], "hf:org/a")
        self.assertEqual(j["fetched"], 1234)
        self.assertIs(j["cached"], False)
        self.assertEqual(j["progress"], 1)
        self.assertEqual(j["message"], "Done")
        j = self.load_done("org/b")
        self.assertIs(j["cached"], True)
        j = self.load_done("file:C:/m/x.gguf")
        self.assertIs(j["cached"], False)
        status, m = self.get_json("/api/model?key=hf%3Aorg%2Fa")
        self.assertEqual((status, m["name"]), (200, "hf:org/a"))

    def test_reload_flag_passthrough(self):
        self.load_done("org/a")
        self.load_done("org/a", reload=True)
        self.load_done("org/a", reload="yes")
        self.load_done("org/a", reload=False)
        self.assertEqual([c[1] for c in self.calls], [True, False, True, True])

    def test_running_job_is_deduplicated(self):
        gate = self.gates["hf:org/a"] = threading.Event()
        s1, r1 = self.post_load({"source": "org/a"})
        s2, r2 = self.post_load({"source": " hf:org/a "})
        s3, r3 = self.post_load({"source": "org/a", "reload": True})
        self.assertEqual((s1, s2, s3), (200, 200, 200))
        self.assertEqual(r1["job"], r2["job"])
        self.assertEqual(r1["job"], r3["job"])
        self.assertEqual(r2["source"], "hf:org/a")
        s4, r4 = self.post_load({"source": "org/b"})
        self.assertNotEqual(r4["job"], r1["job"])
        gate.set()
        self.assertEqual(self.wait_job(r1["job"])["status"], "done")
        self.wait_job(r4["job"])
        self.assertEqual(sum(1 for c in self.calls if c[0] == "hf:org/a"), 1)
        # finished jobs are not reused
        s5, r5 = self.post_load({"source": "org/a"})
        self.assertNotEqual(r5["job"], r1["job"])
        self.wait_job(r5["job"])

    def test_job_error_hides_os_paths(self):
        self.errors["file:C:/secret/x.gguf"] = FileNotFoundError(2, "No such file", "C:/secret/x.gguf")
        self.errors["hf:org/bad"] = ValueError("Invalid GGUF header")
        self.errors["hf:org/perm"] = PermissionError(13, "Permission denied", "C:/Users/someone/x")
        self.errors["hf:org/own"] = OSError("Short read")
        j = self.load_done("file:C:/secret/x.gguf")
        self.assertEqual(j["status"], "error")
        self.assertNotIn("secret", j["error"])
        self.assertEqual(j["error"], "File not found")
        self.assertEqual(self.load_done("org/bad")["error"], "Invalid GGUF header")
        self.assertNotIn("someone", self.load_done("org/perm")["error"])
        self.assertEqual(self.load_done("org/own")["error"], "Short read")
        # an errored source can be retried
        del self.errors["hf:org/bad"]
        self.assertEqual(self.load_done("org/bad")["status"], "done")

    def test_unknown_job(self):
        status, j = self.get_json("/api/job?id=nope")
        self.assertEqual(status, 404)
        self.assertEqual(j["status"], "error")

    def test_finished_jobs_are_pruned(self):
        with server.LOCK:
            for i in range(60):
                server.JOBS[f"old{i:02d}"] = {"id": f"old{i:02d}", "status": "done", "source": "x", "key": "x"}
            server.JOBS["busy"] = {"id": "busy", "status": "running", "source": "hf:org/busy"}
        j = self.load_done("org/a")
        with server.LOCK:
            finished = [k for k, v in server.JOBS.items() if v["status"] != "running"]
            self.assertLessEqual(len(finished), server.MAX_FINISHED_JOBS)
            self.assertIn("busy", server.JOBS)
            self.assertIn(j["id"], server.JOBS)
            self.assertNotIn("old00", server.JOBS)
            self.assertIn("old59", server.JOBS)


class MapTests(_ServerCase):
    def test_maps_lru(self):
        for s in ("org/a", "org/b", "org/c"):
            self.load_done(s)
        self.assertEqual(self.get_json("/api/model?key=hf:org/a")[0], 200)  # a becomes most recent
        self.load_done("org/d")
        self.assertEqual(len(server.MAPS), server.MAX_MAPS)
        self.assertEqual(self.get_json("/api/model?key=hf:org/b"), (404, {"error": "Model is not loaded"}))
        for s in ("a", "c", "d"):
            self.assertEqual(self.get_json(f"/api/model?key=hf:org/{s}")[0], 200)
        # /api/layer also refreshes recency
        self.assertEqual(self.get_json("/api/layer?key=hf:org/a&i=0")[0], 200)
        self.load_done("org/e")
        self.assertEqual(self.get_json("/api/model?key=hf:org/c")[0], 404)
        self.assertEqual(self.get_json("/api/model?key=hf:org/a")[0], 200)

    def test_layer_errors_are_distinct(self):
        self.load_done("org/a")
        self.assertEqual(self.get_json("/api/layer?key=hf:org/zzz&i=0"), (404, {"error": "Model is not loaded"}))
        self.assertEqual(self.get_json("/api/layer?i=0"), (404, {"error": "Model is not loaded"}))
        self.assertEqual(self.get_json("/api/layer?key=hf:org/a&i=7"), (404, {"error": "Layer not found"}))
        self.assertEqual(self.get_json("/api/layer?key=hf:org/a&i=x"), (404, {"error": "Layer not found"}))
        status, L = self.get_json("/api/layer?key=hf:org/a&i=1")
        self.assertEqual((status, L["kind"]), (200, "moe"))
        self.assertEqual(self.get_json("/api/model?key=nope"), (404, {"error": "Model is not loaded"}))
        self.assertEqual(self.get_json("/api/nope")[0], 404)


class PresetTests(_ServerCase):
    def test_presets_survive_local_scan_failure(self):
        def boom():
            raise FileNotFoundError(2, "broken symlink", "C:/x/link.gguf")
        with mock.patch.object(server.sources, "local_presets", boom):
            status, j = self.get_json("/api/presets")
        self.assertEqual(status, 200)
        self.assertEqual(j, {"remote": json.loads(json.dumps(server.sources.PRESETS)), "local": []})

    def test_presets_ok(self):
        status, j = self.get_json("/api/presets")
        self.assertEqual(status, 200)
        self.assertEqual(j["local"][0]["size"], 1)


_MISSING = object()
_EXPORTED = b"GGUF" + bytes(60)  # what the fake exporter writes


def _local_map(key, size):
    """Minimal map of a loaded single-file local GGUF (only the fields the server reads)."""
    return {"source": key, "format": "gguf", "name": "fake",
            "_source_fingerprint": gguf_reader.file_fingerprint(os.stat(key[len("file:"):])),
            "files": [{"name": key.rsplit(os.sep, 1)[-1], "size": size, "header_bytes": 8}],
            "layers": [{"index": 0, "kind": "dense", "n_experts": 0},
                       {"index": 1, "kind": "moe", "n_experts": 4},
                       {"index": 2, "kind": "moe", "n_experts": 4}]}


class ExportTests(_ServerCase):
    """POST /api/export. moeatlas.prune is replaced by a fake module in sys.modules, and
    MOEATLAS_EXPORT_DIR points into the temp dir, so no model file is read or written."""

    def setUp(self):
        super().setUp()
        self.export_dir = os.path.join(self.tmp, "exports")
        self.src_dir = os.path.join(self.tmp, "models")
        os.makedirs(self.src_dir)
        env = mock.patch.dict(os.environ, {"MOEATLAS_EXPORT_DIR": self.export_dir})
        env.start()
        self.addCleanup(env.stop)
        self.plan_calls = []      # (model_map, remove) per normalize_plan call
        self.export_calls = []    # kwargs per export_gguf call
        self.plan_result = {"keep": {1: [0, 2], 2: [1, 3]}, "n_keep": 2, "n_experts": 4,
                            "removed": 4, "identity": False}
        self.plan_error = None    # raised by normalize_plan
        self.export_error = None  # raised by export_gguf after it wrote the partial file
        self.prune = self._install_fake_prune()

    def _install_fake_prune(self):
        fake = types.ModuleType("moeatlas.prune")

        class PlanError(ValueError):
            pass

        def normalize_plan(model_map, remove):
            self.plan_calls.append((model_map, remove))
            if self.plan_error is not None:
                raise self.plan_error
            return json.loads(json.dumps(self.plan_result), object_hook=lambda d: {
                (int(k) if k.isdigit() else k): v for k, v in d.items()})

        def export_gguf(src_path, out_path, keep, progress=None, provenance=None, overwrite=False,
                        *, expected_fingerprint=None, cancel=None):
            self.assertIs(cancel, server.SHUTDOWN)
            self.export_calls.append({"src": src_path, "out": out_path, "keep": keep,
                                      "provenance": provenance, "overwrite": overwrite,
                                      "fingerprint": expected_fingerprint})
            if os.path.exists(out_path) and not overwrite:
                raise PlanError("Already exists")
            if progress:
                progress("Writing", 0.5)
            partial = None
            try:
                with tempfile.NamedTemporaryFile(mode="wb", dir=os.path.dirname(out_path),
                                                 suffix=".partial", delete=False) as f:
                    partial = f.name
                    f.write(_EXPORTED)
                gate = self.gates.get("export")
                if gate is not None:
                    gate.wait(10)
                if self.export_error is not None:
                    raise self.export_error
                os.replace(partial, out_path)
                partial = None
            finally:
                if partial is not None:
                    os.unlink(partial)
            return {"path": out_path, "size": len(_EXPORTED), "sha256": hashlib.sha256(_EXPORTED).hexdigest(),
                    "n_experts": 2, "n_tensors": 3, "identity": self.plan_result["identity"]}

        fake.PlanError = PlanError
        fake.normalize_plan = normalize_plan
        fake.export_gguf = export_gguf

        old = sys.modules.get("moeatlas.prune", _MISSING)
        sys.modules["moeatlas.prune"] = fake

        def restore():
            if old is _MISSING:
                sys.modules.pop("moeatlas.prune", None)
            else:
                sys.modules["moeatlas.prune"] = old
        self.addCleanup(restore)
        p = mock.patch.object(moeatlas, "prune", fake, create=True)
        p.start()
        self.addCleanup(p.stop)
        return fake

    # ---------- helpers ----------
    def add_source(self, filename="OLMoE-Mini-Q4_K_M.gguf", data=b"GGUF" + bytes(28)):
        path = os.path.join(self.src_dir, filename)
        with open(path, "wb") as f:
            f.write(data)
        key = "file:" + os.path.normcase(os.path.abspath(path))  # same form as sources._file_key
        m = _local_map(key, len(data))
        with server.LOCK:
            server.MAPS[key] = m
        return key, m

    def post_export(self, payload, headers=None):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        hdrs = {"Content-Type": "application/json"}
        hdrs.update(headers or {})
        status, data = self.request("POST", "/api/export", body=body, headers=hdrs)
        return status, json.loads(data.decode("utf-8"))

    @staticmethod
    def payload(key, name="mini-pruned-k2", **extra):
        return dict(key=key, remove={"1": [1, 3], "2": [0, 2]}, name=name, **extra)

    def out_path(self, name):
        return os.path.join(self.export_dir, name, name + ".gguf")

    def partial_files(self):
        found = []
        for _, _, files in os.walk(self.export_dir):
            found += [f for f in files if f.endswith(".partial")]
        return found

    def export_done(self, payload):
        status, r = self.post_export(payload)
        self.assertEqual(status, 200, r)
        return r, self.wait_job(r["job"])

    def wait_for(self, cond, timeout=5):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if cond():
                return
            time.sleep(0.01)
        self.fail("condition not reached")

    # ---------- tests ----------
    def test_guard_covers_export(self):
        key, _ = self.add_source()
        for hdrs in ({"Origin": "http://evil.example"}, {"Origin": "null"},
                     {"Host": "evil.example:%d" % self.port}, {"Host": None},
                     {"Content-Type": "text/plain"}, {"Content-Type": None}):
            with self.subTest(headers=hdrs):
                status, j = self.post_export(self.payload(key), headers=hdrs)
                self.assertEqual((status, j), (403, {"error": "Forbidden request"}))
        self.assertEqual(self.plan_calls, [])
        self.assertEqual(server.JOBS, {})
        self.assertFalse(os.path.exists(self.export_dir))
        status, r = self.post_export(self.payload(key), headers={"Origin": f"http://localhost:{self.port}"})
        self.assertEqual(status, 200, r)
        self.assertEqual(self.wait_job(r["job"])["status"], "done")

    def test_unknown_key_is_404(self):
        self.add_source()
        for key in ("file:c:\\nope.gguf", "", "hf:org/a"):
            with self.subTest(key=key):
                self.assertEqual(self.post_export(self.payload(key)), (404, {"error": "Model is not loaded"}))
        self.assertEqual(self.post_export({"remove": {}, "name": "x"}), (404, {"error": "Model is not loaded"}))
        self.assertEqual(self.post_export(self.payload(5)), (400, {"error": "Invalid request"}))
        self.assertEqual(self.plan_calls, [])

    def test_only_local_gguf_can_be_exported(self):
        maps = {"hf:org/a": {"source": "hf:org/a", "format": "safetensors"},
                "hf-gguf:org/a-GGUF/x.gguf": {"source": "hf-gguf:org/a-GGUF/x.gguf", "format": "gguf"},
                "file:c:\\m\\x.gguf": {"source": "file:c:\\m\\x.gguf", "format": "safetensors"},
                "odd": {"format": "gguf"}}
        with server.LOCK:
            server.MAPS.update(maps)
        for key in maps:
            with self.subTest(key=key):
                self.assertEqual(self.post_export(self.payload(key)),
                                 (400, {"error": "Only local GGUF models can be exported"}))
        self.assertEqual(self.plan_calls, [])

    def test_split_map_checks_every_part(self):
        # split sets can be exported now (milestone 5); a map whose parts do not match the files
        # on disk (here: one plain file named like no part) is a changed source
        key, m = self.add_source()
        m["files"] = m["files"] * 2
        status, j = self.post_export(self.payload(key))
        self.assertEqual((status, j.get("code")), (409, "source_changed"))
        self.assertEqual(self.export_calls, [])

    def test_bad_names_are_400(self):
        key, _ = self.add_source()
        bad = ["", ".gguf", "-x", ".hidden", "_x", "a/b", "a\\b", "..", "../x", "a b", " x", "\u00e9xport",
               "x" * 81, "x" * 81 + ".gguf", "CON", "nul.txt", "com1", "Lpt9.gguf", "aux.x.gguf",
               "abc.", "abc..gguf", "a:b", "abc\n", 5, None, ["a"]]
        for name in bad:
            with self.subTest(name=name):
                self.assertEqual(self.post_export(self.payload(key, name=name)), (400, {"error": "Invalid name"}))
        self.assertEqual(self.plan_calls, [])
        self.assertEqual(self.export_calls, [])
        self.assertFalse(os.path.exists(self.export_dir))

    def test_good_names_and_output_path(self):
        key, _ = self.add_source()
        for raw, name in (("Mini-1.gguf", "Mini-1"), ("mini.v2_K8.GGUF", "mini.v2_K8"), ("x" * 80, "x" * 80),
                          ("y" * 80 + ".gguf", "y" * 80), ("console", "console"), ("7", "7")):
            with self.subTest(name=raw):
                r, j = self.export_done(self.payload(key, name=raw))
                self.assertEqual(r["path"], self.out_path(name))
                self.assertEqual(j["status"], "done", j)
                self.assertIsNone(j["result"]["lmstudio_id"])  # custom export dir
                self.assertTrue(os.path.isfile(self.out_path(name)))

    def test_plan_errors_are_400(self):
        key, m = self.add_source()
        msg = "Remove the same number of experts from every layer (1: 2, 2: 1)"
        self.plan_error = self.prune.PlanError(msg)
        self.assertEqual(self.post_export(self.payload(key)), (400, {"error": msg}))
        model_map, remove = self.plan_calls[-1]
        self.assertIs(model_map, m)  # the full loaded map, not the summary
        self.assertEqual(remove, {"1": [1, 3], "2": [0, 2]})
        self.plan_error = TypeError("unhashable type: 'list'")
        self.assertEqual(self.post_export(self.payload(key)), (400, {"error": "Invalid plan"}))
        self.plan_error = None
        n_calls = len(self.plan_calls)
        for remove in ([1, 2], "1:3", None, 5):
            with self.subTest(remove=remove):
                p = self.payload(key)
                p["remove"] = remove
                self.assertEqual(self.post_export(p), (400, {"error": "Invalid plan"}))
        p = self.payload(key)
        del p["remove"]
        self.assertEqual(self.post_export(p), (400, {"error": "Invalid plan"}))
        self.assertEqual(len(self.plan_calls), n_calls)
        self.assertEqual(self.export_calls, [])
        self.assertEqual(server.JOBS, {})

    def test_successful_export_job(self):
        key, _ = self.add_source(filename="OLMoE-Mini-Q4_K_M.gguf")
        out = self.out_path("olmoe-mini-pruned-k2")
        r, j = self.export_done(self.payload(key, name="olmoe-mini-pruned-k2"))
        self.assertEqual(r, {"job": r["job"], "path": out})
        self.assertEqual(j["status"], "done", j)
        self.assertEqual(j["progress"], 1)
        self.assertEqual(j["message"], "Done")
        self.assertEqual(j["result"], {"path": out, "size": len(_EXPORTED),
                                       "sha256": hashlib.sha256(_EXPORTED).hexdigest(), "n_experts": 2,
                                       "identity": False, "lmstudio_id": None})
        with open(out, "rb") as f:
            self.assertEqual(f.read(), _EXPORTED)
        self.assertEqual(self.partial_files(), [])
        call, = self.export_calls
        self.assertEqual(call["src"], key[len("file:"):])
        self.assertEqual(call["out"], out)
        self.assertEqual(call["keep"], {1: [0, 2], 2: [1, 3]})
        self.assertEqual(call["fingerprint"], gguf_reader.file_fingerprint(os.stat(call["src"])))
        self.assertIs(call["overwrite"], False)
        # the on-disk spelling, although the source key is normcased
        self.assertEqual(call["provenance"], {"version": "0.2", "source": "OLMoE-Mini-Q4_K_M.gguf"})

    def test_identity_plan_is_exported_too(self):
        key, _ = self.add_source()
        self.plan_result = {"keep": {1: [0, 1, 2, 3], 2: [0, 1, 2, 3]}, "n_keep": 4, "n_experts": 4,
                            "removed": 0, "identity": True}
        _, j = self.export_done(dict(key=key, remove={}, name="full-copy"))
        self.assertEqual(j["status"], "done", j)
        self.assertIs(j["result"]["identity"], True)
        self.assertEqual(self.plan_calls[-1][1], {})

    def test_one_export_at_a_time(self):
        key, _ = self.add_source()
        gate = self.gates["export"] = threading.Event()
        s1, r1 = self.post_export(self.payload(key, name="first"))
        self.assertEqual(s1, 200, r1)
        self.wait_for(self.partial_files)
        self.assertEqual(self.post_export(self.payload(key, name="second")), (409, {"error": "An export is already running"}))
        status, j = self.get_json("/api/job?id=" + r1["job"])
        self.assertEqual((j["status"], j["progress"], j["message"]), ("running", 0.5, "Writing"))
        # loading the same source is its own job, never merged into the running export
        s3, r3 = self.post_load({"source": key})
        self.assertEqual(s3, 200, r3)
        self.assertNotEqual(r3["job"], r1["job"])
        self.assertEqual(self.wait_job(r3["job"])["status"], "done")
        gate.set()
        self.assertEqual(self.wait_job(r1["job"])["status"], "done")
        key, _ = self.add_source()  # the fake load replaced the map
        _, j = self.export_done(self.payload(key, name="second"))
        self.assertEqual(j["status"], "done", j)
        self.assertEqual(len(self.export_calls), 2)

    def test_existing_output_needs_overwrite(self):
        key, _ = self.add_source()
        out = self.out_path("mini")
        os.makedirs(os.path.dirname(out))
        with open(out, "wb") as f:
            f.write(b"old")
        for extra in ({}, {"overwrite": False}, {"overwrite": "yes"}, {"overwrite": 1}):
            with self.subTest(extra=extra):
                self.assertEqual(self.post_export(self.payload(key, name="mini", **extra)),
                                 (409, {"error": "Already exists: mini"}))
        self.assertEqual(self.post_export(self.payload(key, name="mini.gguf")), (409, {"error": "Already exists: mini"}))
        if os.name == "nt":  # case-insensitive file system: same file
            self.assertEqual(self.post_export(self.payload(key, name="MINI")), (409, {"error": "Already exists: MINI"}))
        self.assertEqual(self.export_calls, [])
        _, j = self.export_done(self.payload(key, name="mini", overwrite=True))
        self.assertEqual(j["status"], "done", j)
        self.assertIs(self.export_calls[-1]["overwrite"], True)
        with open(out, "rb") as f:
            self.assertEqual(f.read(), _EXPORTED)

    def test_failure_leaves_no_partial_file(self):
        key, _ = self.add_source()
        secret = os.path.join("C:", os.sep, "secret", "out.gguf")
        cases = [(ValueError("Invalid tensor"), "Invalid tensor"),
                 (self.prune.PlanError("Not enough free disk space (5 GB needed)"), "Not enough free disk space (5 GB needed)"),
                 (OSError(errno.ENOSPC, "No space left on device", secret), "Not enough free disk space"),
                 (PermissionError(errno.EACCES, "Permission denied", secret), "Access to the file was denied"),
                 (OSError(errno.EIO, "I/O error", secret), "File error during export")]
        for i, (exc, msg) in enumerate(cases):
            with self.subTest(exc=exc):
                self.export_error = exc
                name = f"fail{i}"
                _, j = self.export_done(self.payload(key, name=name))
                self.assertEqual((j["status"], j["error"]), ("error", msg))
                self.assertNotIn("secret", json.dumps(j))
                self.assertEqual(self.partial_files(), [])
                self.assertFalse(os.path.exists(self.out_path(name)))
                # the folder made for this export is removed again
                self.assertFalse(os.path.exists(os.path.dirname(self.out_path(name))))
        # a folder that existed before (with other files) is kept
        kept_dir = os.path.dirname(self.out_path("kept"))
        os.makedirs(kept_dir)
        with open(os.path.join(kept_dir, "notes.txt"), "w") as f:
            f.write("x")
        _, j = self.export_done(self.payload(key, name="kept"))
        self.assertEqual(j["status"], "error")
        self.assertEqual(os.listdir(kept_dir), ["notes.txt"])
        self.assertEqual(self.partial_files(), [])
        # a later export works
        self.export_error = None
        _, j = self.export_done(self.payload(key, name="ok"))
        self.assertEqual(j["status"], "done", j)

    def test_source_file_checks(self):
        key, _ = self.add_source()
        path = key[len("file:"):]
        with open(path, "ab") as f:
            f.write(b"x")
        self.assertEqual(self.post_export(self.payload(key)),
                         (409, {"error": "The source file changed. Reload the model.", "code": "source_changed"}))
        os.remove(path)
        self.assertEqual(self.post_export(self.payload(key)), (400, {"error": "Source file not found"}))
        self.assertEqual(self.export_calls, [])
        self.assertEqual(server.JOBS, {})

    def test_source_cannot_be_overwritten(self):
        # a previous export, loaded again and exported under its own name
        out = self.out_path("again")
        os.makedirs(os.path.dirname(out))
        with open(out, "wb") as f:
            f.write(_EXPORTED)
        key = "file:" + os.path.normcase(os.path.abspath(out))
        with server.LOCK:
            server.MAPS[key] = _local_map(key, len(_EXPORTED))
        names = ["again", "again.gguf"] + (["AGAIN"] if os.name == "nt" else [])
        for name in names:
            for overwrite in (True, False):
                with self.subTest(name=name, overwrite=overwrite):
                    self.assertEqual(self.post_export(self.payload(key, name=name, overwrite=overwrite)),
                                     (400, {"error": "The source file cannot be overwritten"}))
        self.assertEqual(self.export_calls, [])
        _, j = self.export_done(self.payload(key, name="again-k2"))
        self.assertEqual(j["status"], "done", j)

    def test_export_body_limits(self):
        key, _ = self.add_source()
        p = self.payload(key)
        p["note"] = "x" * (server.MAX_BODY + 10)  # over the /api/load limit, fine for an export plan
        _, j = self.export_done(p)
        self.assertEqual(j["status"], "done", j)
        status, data = self.request("POST", "/api/export", body=b"{}", headers={
            "Content-Type": "application/json", "Content-Length": str(server.MAX_EXPORT_BODY + 1)})
        self.assertEqual(status, 413)
        self.assertIn("error", json.loads(data))
        self.assertEqual(self.post_export(b"{nope"), (400, {"error": "Invalid JSON"}))
        self.assertEqual(self.post_export(b"[]"), (400, {"error": "Invalid request"}))
        status, data = self.request("POST", "/api/export", body=b"{}", headers={
            "Content-Type": "application/json", "Transfer-Encoding": "chunked"})
        self.assertEqual(status, 400)

    def test_missing_prune_module_is_500(self):
        key, _ = self.add_source()

        def boom():
            raise ImportError("No module named 'moeatlas.prune'")
        with mock.patch.object(server, "_prune_module", boom):
            self.assertEqual(self.post_export(self.payload(key)), (500, {"error": "The pruning module is unavailable"}))
        self.assertEqual(server.JOBS, {})

    def test_export_root(self):
        self.assertEqual(server.export_root(), os.path.abspath(self.export_dir))
        default = os.path.join(os.path.expanduser("~"), ".lmstudio", "models", "moe-atlas")
        with mock.patch.dict(os.environ, {"MOEATLAS_EXPORT_DIR": "  "}):
            self.assertEqual(server.export_root(), default)
        with mock.patch.dict(os.environ):
            os.environ.pop("MOEATLAS_EXPORT_DIR", None)
            self.assertEqual(server.export_root(), default)

    def test_lmstudio_id(self):
        self.assertIsNone(server.lmstudio_id("tiny"))
        with mock.patch.dict(os.environ, {"MOEATLAS_EXPORT_DIR": "  "}):
            self.assertEqual(server.lmstudio_id("tiny"), "moe-atlas/tiny")
        with mock.patch.dict(os.environ):
            os.environ.pop("MOEATLAS_EXPORT_DIR", None)
            self.assertEqual(server.lmstudio_id("tiny-k48"), "moe-atlas/tiny-k48")

    def test_export_name_helper(self):
        self.assertEqual(server.export_name("a.gguf"), "a")
        self.assertEqual(server.export_name("a.GgUf"), "a")
        self.assertIsNone(server.export_name("prn"))
        self.assertIsNone(server.export_name("a\u00e9"))


_REAL_LOAD = server.sources.load
_HAVE_PRUNE = os.path.isfile(os.path.join(server.ROOT, "moeatlas", "prune.py"))


def _gstr(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_tiny_olmoe(path, n_layers=2, n_experts=4, top_k=2, embd=8, ff=4, align=32):
    """Tiny F32 GGUF shaped like OLMoE (arch "olmoe"), standard llama.cpp layout.

    Returns {tensor name: (shape, data)}; every expert slice has its own byte pattern."""
    kvs = [("general.architecture", 8, _gstr("olmoe")), ("general.name", 8, _gstr("tiny")),
           ("olmoe.block_count", 4, struct.pack("<I", n_layers)),
           ("olmoe.embedding_length", 4, struct.pack("<I", embd)),
           ("olmoe.expert_count", 4, struct.pack("<I", n_experts)),
           ("olmoe.expert_used_count", 4, struct.pack("<I", top_k))]
    specs = [("token_embd.weight", [embd, 16], False)]
    for i in range(n_layers):
        specs += [(f"blk.{i}.attn_q.weight", [embd, embd], False),
                  (f"blk.{i}.ffn_gate_inp.weight", [embd, n_experts], True),
                  (f"blk.{i}.ffn_gate_exps.weight", [embd, ff, n_experts], True),
                  (f"blk.{i}.ffn_up_exps.weight", [embd, ff, n_experts], True),
                  (f"blk.{i}.ffn_down_exps.weight", [ff, embd, n_experts], True)]
    specs.append(("output_norm.weight", [embd], False))

    def pattern(tag, n):
        unit = f"<{tag}>".encode("utf-8")
        return (unit * (n // len(unit) + 1))[:n]

    pad = lambda n: -n % align
    tensors, infos, blob = {}, b"", b""
    for name, shape, experts in specs:
        nbytes = 4 * math.prod(shape)
        if experts:
            per = nbytes // shape[-1]
            data = b"".join(pattern(f"{name}#e{e}", per) for e in range(shape[-1]))
        else:
            data = pattern(name, nbytes)
        tensors[name] = (shape, data)
        infos += _gstr(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape)
        infos += struct.pack("<IQ", 0, len(blob))  # type F32, offset relative to the data start
        blob += data + bytes(pad(len(data)))
    head = b"GGUF" + struct.pack("<IQQ", 3, len(specs), len(kvs))
    head += b"".join(_gstr(k) + struct.pack("<I", t) + v for k, t, v in kvs) + infos
    with open(path, "wb") as f:
        f.write(head + bytes(pad(len(head))) + blob)
    return tensors


@unittest.skipUnless(_HAVE_PRUNE, "moeatlas/prune.py is not there yet")
class ExportEndToEndTests(_ServerCase):
    """Real loader and real moeatlas.prune on a tiny synthetic file; output goes to a temp dir."""

    def setUp(self):
        super().setUp()
        self.export_dir = os.path.join(self.tmp, "exports")
        self.src = os.path.join(self.tmp, "models", "Tiny-OLMoE.gguf")
        os.makedirs(os.path.dirname(self.src))
        self.tensors = _write_tiny_olmoe(self.src)
        for p in (mock.patch.object(server.sources, "load", _REAL_LOAD),
                  mock.patch.object(server.sources, "normalize", _REAL_NORMALIZE),
                  mock.patch.dict(os.environ, {"MOEATLAS_EXPORT_DIR": self.export_dir})):
            p.start()
            self.addCleanup(p.stop)
        j = self.load_done(self.src)
        self.assertEqual(j["status"], "done", j)
        self.key = j["key"]

    def export(self, remove, name):
        status, r = self.post_export_raw({"key": self.key, "remove": remove, "name": name})
        self.assertEqual(status, 200, r)
        j = self.wait_job(r["job"], timeout=30)
        self.assertEqual(j["status"], "done", j)
        res = j["result"]
        self.assertEqual(res["path"], os.path.join(self.export_dir, name, name + ".gguf"))
        self.assertIsNone(res["lmstudio_id"])  # custom export dir
        with open(res["path"], "rb") as f:
            data = f.read()
        self.assertEqual(res["size"], len(data))
        self.assertEqual(res["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(os.listdir(os.path.dirname(res["path"])), [name + ".gguf"])  # no .partial left
        return res, data

    def post_export_raw(self, payload):
        status, data = self.request("POST", "/api/export", body=json.dumps(payload).encode("utf-8"),
                                    headers={"Content-Type": "application/json"})
        return status, json.loads(data.decode("utf-8"))

    def test_pruned_export(self):
        remove = {"0": [1, 3], "1": [0, 1]}
        keep = {0: [0, 2], 1: [2, 3]}
        res, _ = self.export(remove, "tiny-k2")
        self.assertEqual((res["n_experts"], res["identity"]), (2, False))
        h = gguf_reader.parse_local(res["path"])
        meta = h["metadata"]
        self.assertEqual(meta["olmoe.expert_count"], 2)
        self.assertEqual(meta["moeatlas.version"], "0.2")
        self.assertEqual(meta["moeatlas.source"], "Tiny-OLMoE.gguf")
        self.assertEqual({int(k): v for k, v in json.loads(meta["moeatlas.plan"]).items()}, keep)
        out = {t["name"]: t for t in h["tensors"]}
        self.assertEqual(set(out), set(self.tensors))
        with open(res["path"], "rb") as f:
            for name, (shape, data) in self.tensors.items():
                t = out[name]
                f.seek(t["offset"])
                m = re.match(r"blk\.(\d+)\.ffn_(?:gate_inp|gate_exps|up_exps|down_exps)\.weight$", name)
                if m:
                    per = len(data) // shape[-1]
                    want = b"".join(data[e * per:(e + 1) * per] for e in keep[int(m.group(1))])
                    self.assertEqual(t["shape"], shape[:-1] + [2], name)
                else:
                    want = data
                    self.assertEqual(t["shape"], shape, name)
                self.assertEqual(f.read(len(want)), want, name)

    def test_identity_export_is_byte_identical(self):
        res, data = self.export({}, "tiny-copy")
        self.assertEqual((res["n_experts"], res["identity"]), (4, True))
        with open(self.src, "rb") as f:
            self.assertEqual(data, f.read())

    def replace_source_with_same_size(self):
        previous = os.stat(self.src)
        with open(self.src, "rb") as f:
            data = f.read()
        replacement = self.src + ".replacement"
        altered = data.replace(b"tiny", b"swap", 1)
        self.assertNotEqual(altered, data)
        with open(replacement, "wb") as f:
            f.write(altered)
        os.utime(replacement, ns=(previous.st_atime_ns, previous.st_mtime_ns))
        os.replace(replacement, self.src)
        latest = os.stat(self.src)
        self.assertEqual((latest.st_size, latest.st_mtime_ns), (previous.st_size, previous.st_mtime_ns))

    def test_same_size_replacement_is_rejected_before_export(self):
        self.replace_source_with_same_size()
        remove = {"0": [1, 3], "1": [0, 1]}
        status, response = self.post_export_raw({"key": self.key, "remove": remove, "name": "stale"})
        self.assertEqual((status, response), (409, {"error": str(gguf_reader.SourceChangedError()), "code": "source_changed"}))
        self.assertFalse(os.path.exists(self.export_dir))

    def test_same_size_replacement_after_preflight_fails_in_worker(self):
        run_export = server.run_export

        def replace_then_run(*args):
            self.replace_source_with_same_size()
            run_export(*args)

        out_dir = os.path.join(self.export_dir, "stale")
        os.makedirs(out_dir)
        partial = os.path.join(out_dir, "stale.gguf.partial")
        with open(partial, "wb") as f:
            f.write(b"earlier file")

        remove = {"0": [1, 3], "1": [0, 1]}
        with mock.patch.object(server, "run_export", side_effect=replace_then_run):
            status, response = self.post_export_raw({"key": self.key, "remove": remove, "name": "stale"})
            self.assertEqual(status, 200, response)
            job = self.wait_job(response["job"])
        self.assertEqual((job["status"], job["error"]), ("error", str(gguf_reader.SourceChangedError())))
        self.assertEqual(job.get("code"), "source_changed")
        self.assertEqual(os.listdir(out_dir), ["stale.gguf.partial"])
        with open(partial, "rb") as f:
            self.assertEqual(f.read(), b"earlier file")

    def test_low_space_preserves_existing_partial_and_output(self):
        name = "low-space"
        out_dir = os.path.join(self.export_dir, name)
        os.makedirs(out_dir)
        out = os.path.join(out_dir, name + ".gguf")
        previous_files = {out: b"previous export", out + ".partial": b"earlier partial"}
        for path, data in previous_files.items():
            with open(path, "wb") as f:
                f.write(data)

        payload = {"key": self.key, "remove": {"0": [1, 3], "1": [0, 1]}, "name": name, "overwrite": True}
        with mock.patch.object(shutil, "disk_usage", return_value=types.SimpleNamespace(free=0)):
            status, response = self.post_export_raw(payload)
            self.assertEqual(status, 200, response)
            job = self.wait_job(response["job"])
        self.assertEqual(job["status"], "error", job)
        self.assertIn("Not enough free disk space", job["error"])
        self.assertCountEqual(os.listdir(out_dir), [os.path.basename(path) for path in previous_files])
        for path, data in previous_files.items():
            with open(path, "rb") as f:
                self.assertEqual(f.read(), data)

    def test_plan_error_from_real_normalize(self):
        status, j = self.post_export_raw({"key": self.key, "remove": {"0": [1]}, "name": "uneven"})
        self.assertEqual(status, 400)
        self.assertTrue(j["error"])
        status, j = self.post_export_raw({"key": self.key, "remove": {"0": [0, 1, 2], "1": [0, 1, 2]},
                                          "name": "below-top-k"})
        self.assertEqual(status, 400)
        self.assertTrue(j["error"])
        self.assertFalse(os.path.exists(self.export_dir))



# ---------------------------------------------------------------- review fixes (milestone 2)

class ReviewFixServerTests(_ServerCase):
    def test_deeply_nested_json_is_400(self):
        for path in ("/api/load", "/api/export"):
            with self.subTest(path=path):
                status, data = self.request("POST", path, body=b"[" * 5000,
                                            headers={"Content-Type": "application/json"})
                self.assertEqual((status, json.loads(data)), (400, {"error": "Invalid JSON"}))

    def test_huge_content_length_is_rejected_cleanly(self):
        huge = "1" * 5000
        status, data = self.request("POST", "/api/load", body=b"{}",
                                    headers={"Content-Type": "application/json", "Content-Length": huge})
        self.assertEqual((status, json.loads(data)), (400, {"error": "Invalid Content-Length"}))
        # the guard-failure path reads Content-Length too
        status, data = self.request("POST", "/api/load", body=b"{}",
                                    headers={"Content-Type": "text/plain", "Content-Length": "0" * 4999 + "2"})
        self.assertEqual(status, 403)
        self.assertEqual(self.calls, [])

    def test_just_finished_job_survives_pruning(self):
        with server.LOCK:
            server.JOBS["exp"] = {"id": "exp", "kind": "export", "status": "running"}
            for i in range(server.MAX_FINISHED_JOBS + 10):
                jid = f"load{i:02d}"
                server.JOBS[jid] = {"id": jid, "kind": "load", "status": "running"}
                server._finish(server.JOBS[jid], {"status": "done"})
            server._finish(server.JOBS["exp"], {"status": "done", "result": {}})
            finished = [k for k, v in server.JOBS.items() if v["status"] != "running"]
            self.assertIn("exp", server.JOBS)
            self.assertEqual(len(finished), server.MAX_FINISHED_JOBS)
            self.assertNotIn("load00", server.JOBS)
            self.assertIn(f"load{server.MAX_FINISHED_JOBS + 9:02d}", server.JOBS)
            self.assertEqual(set(server._FINISHED), set(finished))
        status, j = self.get_json("/api/job?id=exp")
        self.assertEqual((status, j["status"]), (200, "done"))
        self.assertNotIn("_finished", j)

    def test_shutdown_exports_stops_and_joins(self):
        stopped = threading.Event()

        def worker():
            server.SHUTDOWN.wait(10)
            stopped.set()
        t = threading.Thread(target=worker, daemon=True)
        t.start()
        self.addCleanup(server.SHUTDOWN.clear)
        with server.LOCK:
            server.EXPORT_THREADS.append(t)
        self.addCleanup(server.EXPORT_THREADS.clear)
        server.shutdown_exports(timeout=5)
        self.assertTrue(stopped.is_set())
        self.assertFalse(t.is_alive())


class ReviewFixExportTests(ExportTests):
    """Runs only the extra cases below on the fake prune module."""

    def test_source_change_in_worker_has_code(self):
        key, _ = self.add_source()
        self.export_error = gguf_reader.SourceChangedError()
        _, j = self.export_done(self.payload(key, name="changed"))
        self.assertEqual((j["status"], j["error"], j.get("code")),
                         ("error", str(gguf_reader.SourceChangedError()), "source_changed"))
        self.export_error = ValueError("Other error")
        _, j = self.export_done(self.payload(key, name="other"))
        self.assertNotIn("code", j)


for _name in [n for n in vars(ExportTests) if n.startswith("test_")]:
    setattr(ReviewFixExportTests, _name, None)  # do not run the inherited tests twice
del _name


class ReviewFixEndToEndTests(ExportEndToEndTests):
    def test_cancelled_export_cleans_up(self):
        self.addCleanup(server.SHUTDOWN.clear)
        server.SHUTDOWN.set()
        status, r = self.post_export_raw({"key": self.key, "remove": {"0": [1, 3], "1": [0, 1]}, "name": "stop"})
        self.assertEqual(status, 200, r)
        j = self.wait_job(r["job"], timeout=30)
        self.assertEqual((j["status"], j["error"]), ("error", "Export cancelled."))
        self.assertFalse(os.path.exists(os.path.join(self.export_dir, "stop")))
        server.SHUTDOWN.clear()
        res, _ = self.export({"0": [1, 3], "1": [0, 1]}, "after")
        self.assertEqual(res["n_experts"], 2)

    def test_sweep_on_export_root(self):
        d = os.path.join(self.export_dir, "old")
        os.makedirs(d)
        with open(os.path.join(d, ".moeatlas-abc.partial"), "wb") as f:
            f.write(b"x")
        self.assertEqual(server._prune_module().sweep_partials(server.export_root(), min_age=0), 1)
        self.assertFalse(os.path.exists(d))


for _name in [n for n in vars(ExportEndToEndTests) if n.startswith("test_")]:
    setattr(ReviewFixEndToEndTests, _name, None)
del _name


if __name__ == "__main__":
    unittest.main()
