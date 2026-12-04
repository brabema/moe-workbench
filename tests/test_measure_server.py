"""Tests for the routing-measurement endpoints of server.py: /api/engine, /api/measure
(GET and POST) and /api/measure/cancel.

routing.find_backend and routing.measure are stubbed, so no engine or model runs; the
measurement cache lives in the temp dir that _ServerCase sets up.
"""
import json
import os
import sys
import threading
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import server  # noqa: E402
from moeatlas import gguf_reader, routing  # noqa: E402
from test_server import _ServerCase  # noqa: E402

RESULT = {"ok": True, "tokens": 120, "seconds": 3.5, "run_seconds": 2.0, "n_expert": 4, "n_used": 2,
          "texts": 2, "layers": {"1": {"count": [3, 1, 0, 2], "weight": [1.5, 0.2, 0.0, 0.9],
                                       "reap": [0.9, 0.1, 0.0, 1.0], "prob": [1.1, 0.4, 0.1, 0.8],
                                       "tokens": 3}}}


class MeasureTests(_ServerCase):
    def setUp(self):
        super().setUp()
        self.src_dir = os.path.join(self.tmp, "models")
        os.makedirs(self.src_dir)
        self.measure_calls = []
        self.measure_error = None    # raised by measure after progress
        self.backend_error = None    # raised by find_backend
        self.started = threading.Event()

        def fake_find_backend():
            if self.backend_error is not None:
                raise self.backend_error
            return os.path.join(self.tmp, "engine"), "test engine"

        def fake_measure(model_path, texts, n_expert, progress=None, cancel=None, reap=True, **kw):
            self.measure_calls.append({"path": model_path, "texts": texts, "n_expert": n_expert,
                                       "reap": reap, "cancel": cancel})
            if progress:
                progress("Measuring", 0.5)
            self.started.set()
            gate = self.gates.get("measure")
            while gate is not None and not gate.is_set():
                if cancel is not None and cancel.is_set():
                    raise routing.MeasureCancelled()
                time.sleep(0.01)
            if cancel is not None and cancel.is_set():
                raise routing.MeasureCancelled()
            if self.measure_error is not None:
                raise self.measure_error
            return json.loads(json.dumps(RESULT))

        for p in (mock.patch.object(routing, "find_backend", fake_find_backend),
                  mock.patch.object(routing, "measure", fake_measure)):
            p.start()
            self.addCleanup(p.stop)
        with server.LOCK:
            server.MEASURES.clear()
            server.CANCELS.clear()

    def tearDown(self):
        # Stop running measurements before the temp cache is unpatched, so a late worker
        # thread can never write into the real cache folder.
        with server.LOCK:
            for ev in server.CANCELS.values():
                ev.set()
            threads = list(server.MEASURE_THREADS)
        for gate in self.gates.values():
            gate.set()
        for t in threads:
            t.join(5)
        super().tearDown()
        with server.LOCK:
            server.MEASURES.clear()
            server.CANCELS.clear()
            server.MEASURE_THREADS.clear()

    # ---------- helpers ----------
    def add_model(self, filename="olmoe.gguf", n_experts=4, **over):
        path = os.path.join(self.src_dir, filename)
        with open(path, "wb") as f:
            f.write(b"GGUF" + bytes(28))
        key = "file:" + os.path.normcase(os.path.abspath(path))
        m = {"source": key, "format": "gguf", "name": "fake",
             "_source_fingerprint": gguf_reader.file_fingerprint(os.stat(path)),
             "files": [{"name": filename, "size": 32, "header_bytes": 8}],
             "config": {"n_experts": n_experts},
             "layers": [{"index": 0, "kind": "dense"},
                        {"index": 1, "kind": "moe", "experts": [{"id": i} for i in range(n_experts)]}]}
        m.update(over)
        with server.LOCK:
            server.MAPS[key] = m
        return key, path, m

    def post(self, path, payload, headers=None):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        hdrs = {"Content-Type": "application/json"}
        hdrs.update(headers or {})
        status, data = self.request("POST", path, body=body, headers=hdrs)
        return status, json.loads(data.decode("utf-8"))

    def measure(self, key, texts=("def f(x):\n    return x\n", "print('hello')"), **extra):
        return self.post("/api/measure", dict({"key": key, "texts": list(texts)}, **extra))

    def measure_done(self, key, **extra):
        status, r = self.measure(key, **extra)
        self.assertEqual(status, 200, r)
        return self.wait_job(r["job"])

    def get_measure(self, key):
        return self.get_json("/api/measure?key=" + key)


class EngineTests(MeasureTests):
    def test_engine_ok(self):
        status, j = self.get_json("/api/engine")
        self.assertEqual((status, j), (200, {"ok": True, "label": "test engine", "max_texts": routing.MAX_TEXTS, "max_chars": routing.MAX_CHARS, "running": None, "running_eval": None}))

    def test_engine_missing(self):
        self.backend_error = routing.RoutingError("The LM Studio llama.cpp CPU engine was not found")
        status, j = self.get_json("/api/engine")
        self.assertEqual((status, j), (200, {"ok": False, "error": "The LM Studio llama.cpp CPU engine was not found",
                                             "max_texts": routing.MAX_TEXTS, "max_chars": routing.MAX_CHARS, "running": None, "running_eval": None}))
        self.backend_error = routing.RoutingError("Unverified", "unverified", names="x-2.84")
        status, j = self.get_json("/api/engine")
        self.assertEqual((j["code"], j["info"]), ("unverified", {"names": "x-2.84"}))

    def test_broken_module(self):
        with mock.patch.object(server, "_routing_module", side_effect=ImportError("NumPy is unavailable")):
            status, j = self.get_json("/api/engine")
        self.assertEqual((status, j), (200, {"ok": False, "error": "The measurement module is unavailable", "running": None, "running_eval": None}))
        self.assertIn("ImportError", self.stderr.getvalue())

    def test_engine_reports_the_running_measurement(self):
        key, _, _ = self.add_model()
        self.gates["measure"] = threading.Event()
        status, r = self.measure(key)
        self.assertTrue(self.started.wait(5))
        status, j = self.get_json("/api/engine")
        self.assertEqual(j["running"], {"job": r["job"], "key": key})
        self.gates["measure"].set()
        self.wait_job(r["job"])
        self.assertIsNone(self.get_json("/api/engine")[1]["running"])


class MeasureRequestTests(MeasureTests):
    def test_unknown_model(self):
        status, j = self.measure("file:missing.gguf")
        self.assertEqual((status, j), (404, {"error": "Model is not loaded", "code": "not_loaded"}))
        status, j = self.get_measure("file:missing.gguf")
        self.assertEqual((status, j), (404, {"error": "Model is not loaded", "code": "not_loaded"}))

    def test_lone_surrogate_is_replaced(self):
        key, _, _ = self.add_model()
        body = (r'{"key": %s, "texts": ["a\ud800b", "\udfffc"]}' % json.dumps(key)).encode("ascii")
        status, r = self.post("/api/measure", body)
        self.assertEqual(status, 200, r)
        self.wait_job(r["job"])
        self.assertEqual(self.measure_calls[0]["texts"], ["a\ufffdb", "\ufffdc"])

    def test_bad_key(self):
        status, j = self.post("/api/measure", {"key": 5, "texts": ["x"]})
        self.assertEqual((status, j), (400, {"error": "Invalid request"}))

    def test_bad_json(self):
        status, j = self.post("/api/measure", b"{invalid json")
        self.assertEqual(status, 400)
        self.assertFalse(self.measure_calls)

    def test_remote_model_rejected(self):
        key, _, _ = self.add_model(source="hf:allenai/OLMoE")
        status, j = self.measure(key)
        self.assertEqual((status, j), (400, {"error": "Only local GGUF models can be measured"}))
        key, _, _ = self.add_model("st.gguf", format="safetensors")
        status, j = self.measure(key)
        self.assertEqual((status, j), (400, {"error": "Only local GGUF models can be measured"}))

    def test_split_gguf_rejected(self):
        key, _, _ = self.add_model(files=[{"name": "a"}, {"name": "b"}])
        status, j = self.measure(key)
        self.assertEqual((status, j), (400, {"error": "Measurement of split GGUF models is not supported"}))

    def test_non_moe_rejected(self):
        for over in ({"config": {"n_experts": 0}}, {"config": {}}, {"config": {"n_experts": "64"}},
                     {"layers": [{"index": 0, "kind": "dense"}]}):
            with self.subTest(over=over):
                key, _, _ = self.add_model(**over)
                status, j = self.measure(key)
                self.assertEqual((status, j), (400, {"error": "This model has no Mixture of Experts to measure"}))
        self.assertFalse(self.measure_calls)

    def test_bad_texts(self):
        key, _, _ = self.add_model()
        cases = [(None, "Provide at least one text."), ([], "Provide at least one text."),
                 (["", "  \n"], "All texts are empty."), ([5], "Texts must be strings."),
                 ("not a list", "Provide at least one text."),
                 (["x"] * (routing.MAX_TEXTS + 1), f"Provide at most {routing.MAX_TEXTS} texts.")]
        for texts, msg in cases:
            with self.subTest(texts=str(texts)[:30]):
                status, j = self.post("/api/measure", {"key": key, "texts": texts})
                self.assertEqual((status, j), (400, {"error": msg}))
        self.assertFalse(self.measure_calls)

    def test_engine_unavailable(self):
        key, _, _ = self.add_model()
        self.backend_error = routing.RoutingError("No LM Studio engine version has been verified for measurement")
        status, j = self.measure(key)
        self.assertEqual((status, j), (400, {"error": "No LM Studio engine version has been verified for measurement",
                                             "code": "engine"}))
        self.assertFalse(self.measure_calls)

    def test_engine_unexpected_error_is_hidden(self):
        key, _, _ = self.add_model()
        self.backend_error = KeyError("C:\\private\\path")
        status, j = self.measure(key)
        self.assertEqual((status, j), (500, {"error": "The measurement module is unavailable", "code": "engine"}))
        self.assertIn("KeyError", self.stderr.getvalue())

    def test_source_changed(self):
        key, path, _ = self.add_model()
        with open(path, "ab") as f:
            f.write(b"x")
        status, j = self.measure(key)
        self.assertEqual((status, j), (409, {"error": str(gguf_reader.SourceChangedError()), "code": "source_changed"}))
        self.assertFalse(self.measure_calls)

    def test_missing_source(self):
        key, path, _ = self.add_model()
        os.remove(path)
        status, j = self.measure(key)
        self.assertEqual((status, j), (400, {"error": "Source file not found"}))

    def test_large_body_accepted(self):
        key, _, _ = self.add_model()
        texts = ["x = 1  # " + "a" * 1000] * 1500     # ~1.5 MB: above the 64 KiB limit of other endpoints
        status, r = self.measure(key, texts=texts)
        self.assertEqual(status, 200, r)
        self.wait_job(r["job"])
        self.assertEqual(len(self.measure_calls[0]["texts"]), 1500)

    def test_body_over_limit_rejected(self):
        key, _, _ = self.add_model()
        with mock.patch.object(server, "MAX_MEASURE_BODY", 1000):
            status, _ = self.measure(key, texts=["a" * 2000])
        self.assertEqual(status, 413)
        self.assertFalse(self.measure_calls)


class MeasureJobTests(MeasureTests):
    def test_success_stores_record(self):
        key, path, m = self.add_model()
        j = self.measure_done(key, texts=["a\x00b", "  ", "c"])
        self.assertEqual(j["status"], "done", j)
        self.assertEqual(j["result"], {"key": key, "tokens": 120, "seconds": 3.5, "run_seconds": 2.0, "n_texts": 2})
        call = self.measure_calls[0]
        self.assertEqual((call["path"], call["texts"], call["n_expert"], call["reap"]), (os.path.normcase(path), ["ab", "c"], 4, True))
        status, rec = self.get_measure(key)
        self.assertEqual(status, 200)
        self.assertNotIn("fingerprint", rec)
        self.assertEqual((rec["key"], rec["n_texts"], rec["chars"], rec["result"]), (key, 2, 3, RESULT))
        self.assertRegex(rec["created"], r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d$")

    def test_reap_flag(self):
        key, _, _ = self.add_model()
        self.measure_done(key, reap=False)
        self.measure_done(key, reap="no")     # anything but false keeps REAP on
        self.assertEqual([c["reap"] for c in self.measure_calls], [False, True])

    def test_record_survives_restart(self):
        key, _, m = self.add_model()
        self.measure_done(key)
        with server.LOCK:
            server.MEASURES.clear()            # as after a server restart
        self.assertTrue(os.path.exists(routing.cache_file(key)))
        status, rec = self.get_measure(key)
        self.assertEqual((status, rec["result"]), (200, RESULT))
        self.assertIn(key, server.MEASURES)    # loaded back into memory

    def test_source_replacement_during_measurement_preserves_previous_record(self):
        key, path, model = self.add_model()
        self.assertEqual(self.measure_done(key)["status"], "done")
        previous = self.get_measure(key)
        expected = model["_source_fingerprint"]
        cache_before = routing.load_cached(key, expected)
        self.assertIsNotNone(cache_before)

        original_stat = os.stat(path)
        replacement = os.path.join(self.src_dir, "replacement.gguf")
        with open(replacement, "wb") as f:
            f.write(b"GGUF" + bytes(27) + b"\x01")
        os.utime(replacement, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
        replacement_fp = gguf_reader.file_fingerprint(os.stat(replacement))
        self.assertEqual(replacement_fp[2:], expected[2:])
        self.assertNotEqual(replacement_fp, expected)

        def measure_replacement(model_path, *args, **kwargs):
            os.replace(replacement, model_path)
            with open(model_path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                return dict(RESULT, tokens=RESULT["tokens"] + f.read(1)[0])

        with mock.patch.object(routing, "measure", side_effect=measure_replacement) as measure:
            job = self.measure_done(key, texts=["replacement test"])

        self.assertEqual((job["status"], job.get("code")), ("error", "source_changed"), job)
        measure.assert_called_once()
        self.assertEqual(measure.call_args.kwargs.get("expected_fingerprint"), expected)
        self.assertEqual(self.get_measure(key), previous)
        self.assertEqual(routing.load_cached(key, expected), cache_before)

    def test_record_of_other_file_version_is_ignored(self):
        key, _, m = self.add_model()
        self.measure_done(key)
        m["_source_fingerprint"] = [1, 2, 3]   # the map was reloaded from a changed file
        status, j = self.get_measure(key)
        self.assertEqual((status, j), (404, {"error": "No measurement found", "code": "none"}))

    def test_corrupt_cache_file(self):
        key, _, _ = self.add_model()
        with open(routing.cache_file(key), "w", encoding="utf-8") as f:
            f.write("{incomplete")
        status, j = self.get_measure(key)
        self.assertEqual((status, j), (404, {"error": "No measurement found", "code": "none"}))

    def test_disk_read_never_replaces_a_newer_record(self):
        key, _, m = self.add_model()
        self.measure_done(key)
        old = server.MEASURES.pop(key)
        newer = dict(old, created="2099-01-01 00:00:00")
        real_load = routing.load_cached

        def slow_load(k, fp):
            rec = real_load(k, fp)            # the old file
            server._store_measure(k, newer)   # a measurement finishes meanwhile
            return rec
        with mock.patch.object(routing, "load_cached", slow_load):
            got = server.get_measure(key, m)
        self.assertIs(got, newer)
        self.assertIs(server.MEASURES[key], newer)

    def test_cache_write_failure_keeps_memory_record(self):
        key, _, _ = self.add_model()
        with mock.patch.object(routing, "save_cached", side_effect=OSError(28, "No space")):
            j = self.measure_done(key)
        self.assertEqual(j["status"], "done")
        status, rec = self.get_measure(key)
        self.assertEqual((status, rec["result"]), (200, RESULT))

    def test_memory_is_bounded(self):
        keys = [self.add_model(f"m{i}.gguf")[0] for i in range(server.MAX_MEASURES + 1)]
        for k in keys:
            self.measure_done(k)
        self.assertEqual(list(server.MEASURES), keys[1:])
        status, rec = self.get_measure(keys[0])  # evicted from memory, still on disk
        self.assertEqual(status, 200)
        self.assertEqual(list(server.MEASURES)[-1], keys[0])

    def test_readable_error(self):
        key, _, _ = self.add_model()
        self.measure_error = routing.RoutingError("Could not load the model")
        j = self.measure_done(key)
        self.assertEqual((j["status"], j["error"]), ("error", "Could not load the model"))
        self.assertNotIn("code", j)
        status, _ = self.get_measure(key)
        self.assertEqual(status, 404)

    def test_worker_source_change_error_keeps_code(self):
        key, _, _ = self.add_model()
        error = str(gguf_reader.SourceChangedError())
        self.measure_error = routing.RoutingError(error, code="source_changed")
        job = self.measure_done(key)
        self.assertEqual((job["status"], job["error"], job.get("code")), ("error", error, "source_changed"))
        self.assertEqual(self.get_measure(key)[0], 404)

    def test_os_error_text_is_hidden(self):
        key, _, _ = self.add_model()
        self.measure_error = FileNotFoundError(2, "No such file", "C:\\private\\model.gguf")
        j = self.measure_done(key)
        self.assertEqual((j["status"], j["error"]), ("error", "File not found"))

    def test_second_measure_names_running_job_and_cancel(self):
        key, _, _ = self.add_model()
        self.gates["measure"] = threading.Event()
        status, r = self.measure(key)
        self.assertEqual(status, 200, r)
        self.assertTrue(self.started.wait(5))
        other, _, _ = self.add_model("another.gguf")
        status, j = self.measure(other)
        self.assertEqual((status, j), (409, {"error": "A measurement is already running", "code": "busy", "job": r["job"], "key": key, "kind": "measure"}))
        status, jj = self.get_json("/api/job?id=" + r["job"])
        self.assertEqual((jj["status"], jj["progress"], jj["message"]), ("running", 0.5, "Measuring"))

        status, c = self.post("/api/measure/cancel", {"job": r["job"]})
        self.assertEqual((status, c), (200, {"ok": True}))
        j = self.wait_job(r["job"])
        self.assertEqual((j["status"], j["error"], j.get("code")), ("error", "Measurement cancelled.", "cancelled"))
        self.assertNotIn("Traceback", self.stderr.getvalue())   # a cancel is not an error
        self.assertNotIn(r["job"], server.CANCELS)
        status, _ = self.get_measure(key)
        self.assertEqual(status, 404)
        # the slot is free again
        self.gates["measure"].set()
        self.assertEqual(self.measure_done(other)["status"], "done")

    def test_cancel_unknown_job(self):
        for body in ({"job": "missing"}, {"job": 5}, {}):
            with self.subTest(body=body):
                status, j = self.post("/api/measure/cancel", body)
                self.assertEqual((status, j), (404, {"error": "No running measurement found"}))
        key, _, _ = self.add_model()
        j = self.measure_done(key)
        status, _ = self.post("/api/measure/cancel", {"job": j["id"]})
        self.assertEqual(status, 404)    # finished jobs cannot be cancelled

    def test_export_and_measure_are_independent_job_kinds(self):
        key, _, _ = self.add_model()
        with server.LOCK:
            server.JOBS["exp"] = {"id": "exp", "kind": "export", "status": "running"}
        self.assertEqual(self.measure_done(key)["status"], "done")

    def test_shutdown_cancels_measure(self):
        self.addCleanup(server.SHUTDOWN.clear)
        key, _, _ = self.add_model()
        self.gates["measure"] = threading.Event()
        status, r = self.measure(key)
        self.assertEqual(status, 200, r)
        self.assertTrue(self.started.wait(5))
        server.shutdown_exports(timeout=5)
        with server.LOCK:
            job = dict(server.JOBS[r["job"]])
        self.assertEqual((job["status"], job.get("code")), ("error", "cancelled"))
        # no measurement starts once shutdown began
        status, j = self.measure(key)
        self.assertEqual((status, j), (503, {"error": "The server is shutting down", "code": "shutdown"}))
        self.assertEqual(len(self.measure_calls), 1)


if __name__ == "__main__":
    unittest.main()
