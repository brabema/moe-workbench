"""Tests for the verification endpoints of server.py: /api/eval (GET, POST), /api/eval/cancel,
/api/eval/candidates, and how verification and routing measurement exclude each other.

evaluate.run_eval and the engine lookup are stubbed; the models are small synthetic GGUFs.
"""
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import gguf_build as gb  # noqa: E402
import server  # noqa: E402
import test_measure_server as tms  # noqa: E402  (module import: its test classes are not re-run here)
from moeatlas import evaluate, gguf_reader, routing  # noqa: E402

EVAL_RESULT = {"engine": "test engine", "threads": 2,
               "models": [{"label": "orig.gguf", "reference": True, "task": {"ppl": 4.6, "tokens": 100}},
                          {"label": "k4.gguf", "reference": False, "task": {"ppl": 5.0, "tokens": 100, "kl": 0.1, "agree": 0.9}}]}


class EvalTests(tms.MeasureTests):
    def setUp(self):
        super().setUp()
        self.eval_calls = []
        self.eval_error = None
        self.eval_started = threading.Event()

        def fake_run_eval(spec, progress=None, cancel=None, on_model=None, **kw):
            self.eval_calls.append(spec)
            if progress:
                progress({"model": 0, "of": len(spec["models"]), "label": "orig.gguf", "stage": "ppl",
                          "done": 5, "total": 10, "eta": 125}, 0.3)
            if on_model:
                on_model(dict(EVAL_RESULT, models=EVAL_RESULT["models"][:1]))
            self.eval_started.set()
            gate = self.gates.get("eval")
            while gate is not None and not gate.is_set():
                if cancel is not None and cancel.is_set():
                    raise evaluate.EvalCancelled()
                time.sleep(0.01)
            if cancel is not None and cancel.is_set():
                raise evaluate.EvalCancelled()
            if self.eval_error is not None:
                raise self.eval_error
            return json.loads(json.dumps(EVAL_RESULT))

        for p in (mock.patch.object(evaluate, "run_eval", fake_run_eval),
                  mock.patch.object(evaluate, "server_exe", lambda d: os.path.join(d, "llama-server.exe"))):
            p.start()
            self.addCleanup(p.stop)
        evaluate._HEADERS.clear()
        with server.LOCK:
            server.EVALS.clear()

    def tearDown(self):
        super().tearDown()
        with server.LOCK:
            server.EVALS.clear()

    # ---------- helpers ----------
    def gguf(self, filename, n_experts=8, arch="testmoe", vocab=3, extra=()):
        path = os.path.join(self.src_dir, filename)
        toks = ("tokenizer.ggml.tokens", gb.ARRAY, (gb.STRING, [f"t{i}" for i in range(vocab)]))
        kvs, ts = gb.moe_model(arch=arch, n_experts=n_experts, extra_kvs=(toks,) + tuple(extra),
                               all_types=False, with_shexp=False)
        gb.write(path, kvs, ts)
        return path

    def add_real_model(self, filename="orig.gguf"):
        path = self.gguf(filename)
        key = "file:" + os.path.normcase(os.path.abspath(path))
        m = {"source": key, "format": "gguf", "name": "fake",
             "_source_fingerprint": gguf_reader.file_fingerprint(os.stat(path)),
             "files": [{"name": filename, "size": os.path.getsize(path), "header_bytes": 8}],
             "config": {"n_experts": 8},
             "layers": [{"index": 0, "kind": "dense"},
                        {"index": 1, "kind": "moe", "experts": [{"id": i} for i in range(8)]}]}
        with server.LOCK:
            server.MAPS[key] = m
        return key, path

    def cand(self, filename="k4.gguf", **kw):
        path = self.gguf(filename, n_experts=kw.pop("n_experts", 4), **kw)
        return "file:" + os.path.normcase(os.path.abspath(path)), path

    def start_eval(self, key, cands, **extra):
        body = dict({"key": key, "candidates": cands, "texts": ["def f():\n    return 1\n"],
                     "prompts": [{"prompt": "What is 2 + 2?", "expect": ["4"]}], "control": True, "max_tokens": 64}, **extra)
        return self.post("/api/eval", body)

    def eval_done(self, key, cands, **extra):
        status, r = self.start_eval(key, cands, **extra)
        self.assertEqual(status, 200, r)
        return self.wait_job(r["job"])


class EvalRequestTests(EvalTests):
    def test_unknown_model(self):
        status, j = self.start_eval("file:missing.gguf", ["file:x.gguf"])
        self.assertEqual((status, j), (404, {"error": "Model is not loaded", "code": "not_loaded"}))
        status, j = self.get_json("/api/eval?key=file:missing.gguf")
        self.assertEqual((status, j["code"]), (404, "not_loaded"))
        status, j = self.get_json("/api/eval/candidates?key=file:missing.gguf")
        self.assertEqual((status, j["code"]), (404, "not_loaded"))

    def test_validation(self):
        key, path = self.add_real_model()
        good, _ = self.cand()
        other_arch, _ = self.cand("other.gguf", arch="othermoe")
        other_vocab, _ = self.cand("vocab.gguf", vocab=5)
        split, _ = self.cand("split.gguf", extra=[("split.count", gb.U16, 3)])
        orig = "file:" + os.path.normcase(path)
        cases = [
            ({"candidates": []}, "Choose at least one"),
            ({"candidates": "x"}, "Choose at least one"),
            ({"candidates": [good] * 5}, "up to 4"),
            ({"candidates": [orig]}, "other than the original model"),
            ({"candidates": [other_arch]}, "different model"),
            ({"candidates": [other_vocab]}, "different model"),
            ({"candidates": [split]}, "Split GGUF"),
            ({"candidates": ["hf:zai-org/GLM-5.3"]}, "Only local GGUF"),
            ({"candidates": ["file:" + os.path.join(self.src_dir, "missing.gguf")]}, "Could not read"),
            ({"candidates": [good], "texts": []}, "at least one text"),
            ({"candidates": [good], "texts": ["x"] * (evaluate.MAX_TEXTS + 1)}, "at most"),
            ({"candidates": [good], "prompts": "x"}, "question list"),
            ({"candidates": [good], "max_tokens": 5}, "Answer length"),
        ]
        for extra, msg in cases:
            with self.subTest(extra=str(extra)[:60]):
                status, j = self.post("/api/eval", dict({"key": key, "candidates": [good], "texts": ["x"]}, **extra))
                self.assertEqual(status, 400, j)
                self.assertIn(msg, j["error"])
        self.assertEqual(self.eval_calls, [])

    def test_non_local_and_non_moe_models(self):
        key, _, _ = self.add_model("remote.gguf", source="hf:zai-org/GLM-5.3")
        status, j = self.start_eval(key, ["file:x"])
        self.assertEqual((status, j["error"]), (400, "Only local GGUF models can be evaluated"))
        key, _, _ = self.add_model("dense.gguf", n_experts=0)
        status, j = self.start_eval(key, ["file:x"])
        self.assertEqual(status, 400)
        self.assertIn("Mixture of Experts", j["error"])

    def test_engine_unavailable(self):
        key, _ = self.add_real_model()
        good, _ = self.cand()
        self.backend_error = routing.RoutingError("Engine not found", "no_engine")
        status, j = self.start_eval(key, [good])
        self.assertEqual((status, j), (400, {"error": "Engine not found", "code": "engine"}))
        self.backend_error = None
        with mock.patch.object(evaluate, "server_exe", side_effect=routing.RoutingError("llama-server not found", "no_server")):
            status, j = self.start_eval(key, [good])
        self.assertEqual((status, j), (400, {"error": "llama-server not found", "code": "engine"}))

    def test_source_changed(self):
        key, path = self.add_real_model()
        good, _ = self.cand()
        with open(path, "ab") as f:
            f.write(b"\0" * 32)
        status, j = self.start_eval(key, [good])
        self.assertEqual((status, j["code"]), (409, "source_changed"))

    def test_candidates_endpoint(self):
        key, path = self.add_real_model()
        good, gpath = self.cand(extra=[("moeatlas.source", gb.STRING, "orig.gguf")])
        self.cand("other.gguf", arch="othermoe")
        presets = [{"id": "file:" + os.path.normcase(p), "label": os.path.basename(p), "size": 1, "parts": 1}
                   for p in (path, gpath, os.path.join(self.src_dir, "other.gguf"))]
        with mock.patch.object(evaluate.sources, "local_presets", lambda: presets):
            status, j = self.get_json("/api/eval/candidates?key=" + key)
        self.assertEqual(status, 200, j)
        self.assertEqual([(c["label"], c["export"], c["experts"]) for c in j["candidates"]], [("k4.gguf", True, 4)])
        self.assertEqual(j["reference"]["experts"], 8)


class EvalJobTests(EvalTests):
    def test_success_stores_record(self):
        key, path = self.add_real_model()
        good, gpath = self.cand()
        j = self.eval_done(key, [good, good])
        self.assertEqual(j["status"], "done", j)
        spec = self.eval_calls[0]
        self.assertEqual([m["path"] for m in spec["models"]], [os.path.normcase(path), os.path.normcase(gpath)])
        self.assertEqual(spec["models"][0]["label"], "orig.gguf")
        self.assertEqual(spec["control"], evaluate.CONTROL_SETS)
        self.assertEqual(set(spec["control"]), {"en"})
        self.assertEqual(spec["prompts"], [{"prompt": "What is 2 + 2?", "expect": ["4"]}])
        self.assertEqual((spec["seen"], spec["rerun"]), ([], False))
        self.assertEqual(spec["models"][0]["fingerprint"], list(gguf_reader.file_fingerprint(os.stat(path))))
        self.assertEqual(spec["models"][1]["fingerprint"], list(gguf_reader.file_fingerprint(os.stat(gpath))))
        status, rec = self.get_json("/api/eval?key=" + key)
        self.assertEqual(status, 200, rec)
        self.assertEqual(rec["result"], EVAL_RESULT)
        self.assertEqual((rec["n_texts"], rec["control"], rec["max_tokens"], rec["changed"]), (1, True, 64, []))
        self.assertEqual((rec["rerun"], rec["overlap_known"]), (False, None))   # None: nothing measured
        self.assertNotIn("stopped", rec)
        self.assertNotIn("fingerprint", rec)
        self.assertNotIn("files", rec)
        # a compared file that changes afterwards is flagged
        with open(gpath, "ab") as f:
            f.write(b"\0" * 32)
        self.assertEqual(self.get_json("/api/eval?key=" + key)[1]["changed"], [os.path.normcase(gpath)])

    def test_no_record_yet(self):
        key, _ = self.add_real_model()
        status, j = self.get_json("/api/eval?key=" + key)
        self.assertEqual((status, j), (404, {"error": "No evaluation found", "code": "none"}))

    def test_record_survives_restart_and_dies_with_the_file_version(self):
        key, path = self.add_real_model()
        good, _ = self.cand()
        self.eval_done(key, [good])
        with server.LOCK:
            server.EVALS.clear()
        status, rec = self.get_json("/api/eval?key=" + key)
        self.assertEqual((status, rec["result"]), (200, EVAL_RESULT))
        with server.LOCK:
            server.EVALS.clear()
            server.MAPS[key]["_source_fingerprint"] = (1, 2)
        self.assertEqual(self.get_json("/api/eval?key=" + key)[0], 404)

    def test_progress_step_and_error(self):
        key, _ = self.add_real_model()
        good, _ = self.cand()
        self.gates["eval"] = threading.Event()
        status, r = self.start_eval(key, [good])
        self.assertTrue(self.eval_started.wait(5))
        _, j = self.get_json("/api/job?id=" + r["job"])
        self.assertEqual(j["step"]["stage"], "ppl")
        self.assertEqual(j["message"], "1/2 · orig.gguf · Perplexity: 5 / 10")
        self.assertEqual((j["progress"], j["eta"], j["models_done"]), (0.3, 125, 1))
        self.assertFalse([k for k in j if k.startswith("_")])     # internal fields stay on the server
        self.eval_error = routing.RoutingError("The original model failed: sample error")
        self.gates["eval"].set()
        j = self.wait_job(r["job"])
        self.assertEqual((j["status"], j["error"]), ("error", "The original model failed: sample error"))

    def test_eval_and_measure_exclude_each_other(self):
        key, _ = self.add_real_model()
        good, _ = self.cand()
        self.gates["eval"] = threading.Event()
        status, r = self.start_eval(key, [good])
        self.assertTrue(self.eval_started.wait(5))
        status, j = self.start_eval(key, [good])
        self.assertEqual((status, j), (409, {"error": "An evaluation is already running", "code": "busy", "job": r["job"],
                                             "key": key, "kind": "eval"}))
        status, j = self.measure(key)
        self.assertEqual((status, j["code"], j["kind"], j["error"]), (409, "busy", "eval", "An evaluation is already running"))
        status, eng = self.get_json("/api/engine")
        self.assertEqual((eng["running"], eng["running_eval"]), (None, {"job": r["job"], "key": key}))
        # the measurement endpoint cannot cancel a verification
        self.assertEqual(self.post("/api/measure/cancel", {"job": r["job"]})[0], 404)
        status, c = self.post("/api/eval/cancel", {"job": r["job"]})
        self.assertEqual((status, c), (200, {"ok": True}))
        j = self.wait_job(r["job"])
        self.assertEqual((j["status"], j["code"]), ("error", "cancelled"))
        self.assertEqual(self.get_json("/api/engine")[1]["running_eval"], None)

    def test_measure_blocks_eval(self):
        key, _ = self.add_real_model()
        good, _ = self.cand()
        self.gates["measure"] = threading.Event()
        status, r = self.measure(key)
        self.assertTrue(self.started.wait(5))
        status, j = self.start_eval(key, [good])
        self.assertEqual((status, j["kind"], j["error"]), (409, "measure", "A measurement is already running"))
        self.assertEqual(self.post("/api/eval/cancel", {"job": r["job"]})[0], 404)
        self.gates["measure"].set()
        self.wait_job(r["job"])

    def test_shutdown_cancels_eval(self):
        key, _ = self.add_real_model()
        good, _ = self.cand()
        self.gates["eval"] = threading.Event()
        status, r = self.start_eval(key, [good])
        self.assertTrue(self.eval_started.wait(5))
        server.shutdown_exports(timeout=5)
        try:
            j = self.wait_job(r["job"])
            self.assertEqual(j["code"], "cancelled")
            self.assertEqual(self.start_eval(key, [good])[0], 503)
        finally:
            server.SHUTDOWN.clear()

    def test_rows_show_while_running_and_stay_after_cancel(self):
        key, _ = self.add_real_model()
        good, _ = self.cand()
        self.gates["eval"] = threading.Event()
        status, r = self.start_eval(key, [good], rerun=True)
        self.assertTrue(self.eval_started.wait(5))
        status, live = self.get_json("/api/eval?key=" + key)
        self.assertEqual(status, 200, live)
        self.assertEqual((live["running"], len(live["result"]["models"]), live["rerun"]), (r["job"], 1, True))
        self.assertRegex(live["started"], r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d$")
        self.assertNotIn("files", live)
        self.assertEqual(self.post("/api/eval/cancel", {"job": r["job"]})[0], 200)
        j = self.wait_job(r["job"])
        self.assertEqual((j["code"], j["partial"]), ("cancelled", 1))
        status, rec = self.get_json("/api/eval?key=" + key)
        self.assertEqual(rec["stopped"], {"reason": "cancelled", "done": 1, "of": 2, "error": None})
        self.assertEqual(len(rec["result"]["models"]), 1)
        self.assertNotIn("running", rec)

    def test_error_after_some_models_keeps_them(self):
        key, _ = self.add_real_model()
        good, _ = self.cand()
        self.eval_error = routing.RoutingError("Something went wrong")
        j = self.eval_done(key, [good])
        self.assertEqual((j["status"], j["partial"]), ("error", 1))
        rec = self.get_json("/api/eval?key=" + key)[1]
        self.assertEqual(rec["stopped"]["reason"], "error")
        self.assertEqual(rec["stopped"]["error"], "Something went wrong")

    def test_overlap_with_the_measured_texts(self):
        key, _ = self.add_real_model()
        good, _ = self.cand()
        self.measure_done(key, texts=["def f(x):\n    return x\n", "print('hello')"])
        self.assertNotIn("text_hashes", self.get_json("/api/measure?key=" + key)[1])
        self.eval_done(key, [good], texts=["New text", "print('hello')", "def f(x):\n    return x\n\x00"])
        self.assertEqual(self.eval_calls[-1]["seen"], [1, 2])    # cleaned the same way as the measurement
        self.assertTrue(self.get_json("/api/eval?key=" + key)[1]["overlap_known"])

    def test_overlap_remembers_earlier_measurements(self):
        # an export may come from an earlier measurement: its texts stay flagged after a re-measure
        key, _ = self.add_real_model()
        good, _ = self.cand()
        self.measure_done(key, texts=["First measurement text"])
        self.measure_done(key, texts=["Second measurement text"])
        rec = self.get_json("/api/measure?key=" + key)[1]
        self.assertFalse({"text_hashes", "past_hashes"} & set(rec))
        self.eval_done(key, [good], texts=["new", "First measurement text", "Second measurement text"])
        self.assertEqual(self.eval_calls[-1]["seen"], [1, 2])

    def test_overlap_unknown_for_an_old_measurement(self):
        key, _ = self.add_real_model()
        good, _ = self.cand()
        self.measure_done(key, texts=["sample text"])
        with server.LOCK:
            server.MEASURES[key].pop("text_hashes")      # a measurement from before the hashes
            server.MEASURES[key].pop("past_hashes", None)
        self.eval_done(key, [good])
        self.assertIs(self.get_json("/api/eval?key=" + key)[1]["overlap_known"], False)

    def test_overlap_unknown_after_a_measurement_without_hashes(self):
        # a re-measure cannot learn the texts of an older measurement: the warning stays
        key, _ = self.add_real_model()
        good, _ = self.cand()
        self.measure_done(key, texts=["Old text"])
        with server.LOCK:
            server.MEASURES[key].pop("text_hashes")
            server.MEASURES[key].pop("past_hashes", None)
            old = dict(server.MEASURES[key])
        routing.save_cached(key, old)                       # the disk copy is just as old
        self.measure_done(key, texts=["New measurement text"])
        self.assertNotIn("past_unknown", self.get_json("/api/measure?key=" + key)[1])
        self.eval_done(key, [good], texts=["New measurement text", "other"])
        self.assertEqual(self.eval_calls[-1]["seen"], [0])  # the known texts are still flagged
        self.assertIs(self.get_json("/api/eval?key=" + key)[1]["overlap_known"], False)
        # and it stays unknown after any later measurement
        self.measure_done(key, texts=["Third measurement text"])
        self.eval_done(key, [good], texts=["New measurement text", "Third measurement text", "other"])
        self.assertEqual(self.eval_calls[-1]["seen"], [0, 1])
        self.assertIs(self.get_json("/api/eval?key=" + key)[1]["overlap_known"], False)

    def test_a_cut_history_makes_the_overlap_unknown(self):
        key, _ = self.add_real_model()
        good, _ = self.cand()
        with mock.patch.object(server, "MAX_PAST_HASHES", 2):
            for k in range(3):
                self.measure_done(key, texts=[f"measurement {k} a", f"measurement {k} b"])
        with server.LOCK:
            rec = dict(server.MEASURES[key])
        self.assertEqual((len(rec["past_hashes"]), rec.get("past_unknown")), (2, True))
        self.assertEqual(rec["past_hashes"], [routing.text_hash("measurement 1 a"), routing.text_hash("measurement 1 b")])
        self.eval_done(key, [good], texts=["measurement 1 a", "measurement 0 a"])
        self.assertEqual(self.eval_calls[-1]["seen"], [0])
        self.assertIs(self.get_json("/api/eval?key=" + key)[1]["overlap_known"], False)

    def test_overlap_survives_a_new_cache_format(self):
        key, _ = self.add_real_model()
        good, _ = self.cand()
        self.measure_done(key, texts=["Old format text"])
        with server.LOCK:
            old = dict(server.MEASURES[key])
            server.MEASURES.clear()
        remote_dict = dict(old, cache_version=routing.CACHE_VERSION - 1)     # written by an older version
        routing.remote.write_json_atomic(routing.cache_file(key), remote_dict)
        self.measure_done(key, texts=["New format text"])
        self.eval_done(key, [good], texts=["Old format text", "New format text"])
        self.assertEqual(self.eval_calls[-1]["seen"], [0, 1])
        self.assertTrue(self.get_json("/api/eval?key=" + key)[1]["overlap_known"])

    def test_a_corrupt_measurement_file_makes_the_overlap_unknown(self):
        key, _ = self.add_real_model()
        good, _ = self.cand()
        self.measure_done(key, texts=["Corrupt measurement text"])
        with server.LOCK:
            server.MEASURES.clear()                          # a restart
        path = routing.cache_file(key)
        with open(path, "w", encoding="utf-8") as f:
            f.write('{"key": "trunc')                        # cut off by a crash
        self.assertEqual(self.get_json("/api/measure?key=" + key)[0], 404)   # the page reads it first
        self.assertTrue(os.path.exists(routing.bad_marker(path)))
        self.eval_done(key, [good], texts=["Corrupt measurement text"])
        self.assertEqual(self.eval_calls[-1]["seen"], [])
        self.assertIs(self.get_json("/api/eval?key=" + key)[1]["overlap_known"], False)
        self.measure_done(key, texts=["New text"])
        with server.LOCK:
            self.assertTrue(server.MEASURES[key].get("past_unknown"))
        self.assertFalse(os.path.exists(routing.bad_marker(path)))   # the new record carries it on
        with server.LOCK:
            server.MEASURES.clear()
        self.eval_done(key, [good], texts=["New text", "other"])
        self.assertEqual(self.eval_calls[-1]["seen"], [0])
        self.assertIs(self.get_json("/api/eval?key=" + key)[1]["overlap_known"], False)

    def test_an_unreadable_measurement_makes_the_overlap_unknown(self):
        key, _ = self.add_real_model()
        good, _ = self.cand()
        routing.remote.write_json_atomic(routing.cache_file(key), ["not a measurement"])
        self.eval_done(key, [good])                          # no measurement of this file, one unreadable
        self.assertIs(self.get_json("/api/eval?key=" + key)[1]["overlap_known"], False)
        self.measure_done(key, texts=["New text"])
        with server.LOCK:
            self.assertTrue(server.MEASURES[key].get("past_unknown"))

    def test_overlap_remembers_a_measurement_of_an_earlier_file_version(self):
        key, _ = self.add_real_model()
        good, _ = self.cand()
        self.measure_done(key, texts=["First version text"])
        with server.LOCK:
            old = dict(server.MEASURES[key], fingerprint=[1, 2, 3])   # made on an earlier version of the file
            server.MEASURES.clear()                                    # and the server was restarted
        routing.save_cached(key, old)
        self.eval_done(key, [good], texts=["other", "First version text"])
        self.assertEqual(self.eval_calls[-1]["seen"], [1])
        self.assertTrue(self.get_json("/api/eval?key=" + key)[1]["overlap_known"])
        self.measure_done(key, texts=["Second version text"])
        self.eval_done(key, [good], texts=["First version text", "Second version text"])
        self.assertEqual(self.eval_calls[-1]["seen"], [0, 1])
        self.assertTrue(self.get_json("/api/eval?key=" + key)[1]["overlap_known"])

    def test_export_and_eval_exclude_each_other(self):
        key, _ = self.add_real_model()
        good, _ = self.cand()
        # a running export blocks a new verification
        with server.LOCK:
            server.JOBS["exp1"] = {"id": "exp1", "kind": "export", "status": "running", "progress": 0.1}
        try:
            status, j = self.start_eval(key, [good])
            self.assertEqual((status, j), (409, {"error": "An export is already running", "code": "busy", "job": "exp1",
                                                 "key": None, "kind": "export"}))
        finally:
            with server.LOCK:
                del server.JOBS["exp1"]
        # a running verification blocks a new export
        self.gates["eval"] = threading.Event()
        status, r = self.start_eval(key, [good])
        self.assertTrue(self.eval_started.wait(5))
        with server.LOCK:
            self.assertEqual(server._export_blocker(), "eval")
        self.assertIsNone(server.start_export("a", "b", {}, False, "x", None))
        self.assertEqual(server._export_busy("eval")["kind"], "eval")
        self.assertEqual(server._export_busy("export"), {"error": "An export is already running"})
        self.gates["eval"].set()
        self.wait_job(r["job"])
        with server.LOCK:
            self.assertIsNone(server._export_blocker())

    def test_unexpected_error_text_is_hidden(self):
        key, _ = self.add_real_model()
        good, _ = self.cand()
        self.eval_error = OSError(2, "No such file", r"C:\private\path\model.gguf")
        j = self.eval_done(key, [good])
        self.assertEqual(j["error"], "File not found")  # never the local path


class SweepTests(unittest.TestCase):
    def test_old_temp_folders_of_killed_runs_are_removed(self):
        base = tempfile.mkdtemp(prefix="moeatlas-sweeptest-")
        self.addCleanup(shutil.rmtree, base, True)
        old = time.time() - 7 * 3600
        names = {"moeatlas-eval-old": old, "moeatlas-measure-old": old, "moeatlas-eval-new": time.time(),
                 "other-old": old}
        for n, t in names.items():
            os.makedirs(os.path.join(base, n, "inner"))
            os.utime(os.path.join(base, n), (t, t))
        open(os.path.join(base, "moeatlas-eval-file"), "w").close()
        os.utime(os.path.join(base, "moeatlas-eval-file"), (old, old))
        with mock.patch.object(server.tempfile, "gettempdir", lambda: base):
            self.assertEqual(server.sweep_temp(), 2)
        self.assertEqual(sorted(os.listdir(base)), ["moeatlas-eval-file", "moeatlas-eval-new", "other-old"])

    @unittest.skipUnless(os.name == "nt", "Windows refuses to rename a folder with an open file inside")
    def test_a_live_job_folder_is_kept_however_old(self):
        base = tempfile.mkdtemp(prefix="moeatlas-sweeptest-")
        self.addCleanup(shutil.rmtree, base, True)
        live = os.path.join(base, "moeatlas-measure-live")
        os.makedirs(live)
        hold = open(os.path.join(live, "job.json"), "w")
        self.addCleanup(hold.close)
        old = time.time() - 7 * 3600
        os.utime(live, (old, old))
        with mock.patch.object(server.tempfile, "gettempdir", lambda: base):
            self.assertEqual(server.sweep_temp(), 0)
        self.assertTrue(os.path.isfile(os.path.join(live, "job.json")))


if __name__ == "__main__":
    unittest.main()
