"""Tests for moeatlas.routing (suggestions, text checks, engine lookup, worker process, cache)
and the pure-Python parts of moeatlas.routing_worker. No model or llama.dll is loaded, except
in RealEngineTests, which runs only when MOEATLAS_TEST_GGUF names a local MoE GGUF."""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from moeatlas import gguf_reader, remote, routing, routing_worker  # noqa: E402

try:
    import numpy as np
except ImportError:  # the worker needs numpy; its tests are skipped without it
    np = None


def _layer(count, weight=None, reap=None, prob=None):
    return {"tokens": sum(count), "count": count, "weight": weight or [float(c) for c in count],
            "reap": reap, "prob": prob}


class ScoreTests(unittest.TestCase):
    def test_freq_and_weight(self):
        L = _layer([3, 0, 5], weight=[0.5, 0.0, 2.0])
        self.assertEqual(routing.scores(L, "freq"), [3.0, 0.0, 5.0])
        self.assertEqual(routing.scores(L, "weight"), [0.5, 0.0, 2.0])

    def test_reap_is_mean_over_routed_tokens(self):
        L = _layer([2, 0, 4], reap=[3.0, 0.0, 4.0])
        self.assertEqual(routing.scores(L, "reap"), [1.5, 0.0, 1.0])

    def test_reap_missing_is_an_error(self):
        with self.assertRaises(ValueError):
            routing.scores(_layer([1, 2]), "reap")

    def test_unknown_metric(self):
        with self.assertRaises(ValueError):
            routing.scores(_layer([1, 2]), "magic")

    def test_ranking_breaks_ties_by_prob_then_id(self):
        L = _layer([5, 0, 0, 5, 0], prob=[0.1, 0.2, 0.3, 0.4, 0.3])
        # 3 and 0 tie on count -> higher prob first; 2 and 4 tie on prob -> lower id first
        self.assertEqual(routing.ranking(L, "freq"), [3, 0, 2, 4, 1])

    def test_ranking_without_prob(self):
        self.assertEqual(routing.ranking(_layer([0, 1, 0]), "freq"), [1, 0, 2])


class SuggestTests(unittest.TestCase):
    def setUp(self):
        self.result = {"layers": {
            "1": _layer([10, 0, 7, 3], reap=[10.0, 0.0, 14.0, 9.0]),
            "2": _layer([1, 2, 3, 4], reap=[4.0, 4.0, 4.0, 4.0], prob=[0.4, 0.3, 0.2, 0.1]),
        }}

    def test_keeps_the_top_experts_per_layer(self):
        self.assertEqual(routing.suggest_remove(self.result, "freq", 2), {"1": [1, 3], "2": [0, 1]})

    def test_reap_ranks_by_mean_contribution(self):
        # layer 1 means: 1.0, 0, 2.0, 3.0 ; layer 2 means: 4, 2, 1.33, 1
        self.assertEqual(routing.suggest_remove(self.result, "reap", 2), {"1": [0, 1], "2": [2, 3]})

    def test_removed_lists_are_sorted_and_sized(self):
        out = routing.suggest_remove(self.result, "weight", 1)
        for ids in out.values():
            self.assertEqual(ids, sorted(ids))
            self.assertEqual(len(ids), 3)

    def test_keep_all_removes_nothing(self):
        self.assertEqual(routing.suggest_remove(self.result, "freq", 4), {"1": [], "2": []})

    def test_unmeasured_expert_layers_keep_their_lowest_ids(self):
        result = {"layers": {"1": {"count": [5, 0, 3, 1], "weight": [1, 0, 1, 1], "prob": None}}}
        out = routing.suggest_remove(result, "freq", 2, expert_layers={1: 4, 3: 4})
        self.assertEqual(out, {"1": [1, 3], 3: [2, 3]})
        with self.assertRaises(ValueError):
            routing.suggest_remove(result, "freq", 3, expert_layers={3: 2})

    def test_bad_keep_count(self):
        for k in (0, 5):
            with self.assertRaises(ValueError):
                routing.suggest_remove(self.result, "freq", k)

    def test_bad_metric(self):
        with self.assertRaises(ValueError):
            routing.suggest_remove(self.result, "prob", 2)


class TextTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(routing.check_texts(["a", "  ", "b\x00c"]), ["a", "bc"])

    def test_rejects(self):
        for bad in (None, "text", [], ["", "  "], [1], ["ok", None]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                routing.check_texts(bad)

    def test_lone_surrogates_are_replaced(self):
        self.assertEqual(routing.check_texts(["a\ud800b", "\udc00"]), ["a\ufffdb", "\ufffd"])
        self.assertEqual(routing.check_texts(["\U0001F600"]), ["\U0001F600"])   # a real pair stays
        for t in routing.check_texts(["x\udfff"]):
            t.encode("utf-8")

    def test_limits(self):
        with self.assertRaises(ValueError):
            routing.check_texts(["x"] * (routing.MAX_TEXTS + 1))
        with self.assertRaises(ValueError):
            routing.check_texts(["x" * (routing.MAX_CHARS + 1)])
        self.assertEqual(len(routing.check_texts(["x" * routing.MAX_CHARS])), 1)


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="moeatlas-eng-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.dll = os.path.join(self.tmp, "llama.dll")
        with open(self.dll, "wb") as f:
            f.write(b"not really a dll")
        self.digest = hashlib.sha256(b"not really a dll").hexdigest()
        env = mock.patch.dict(os.environ, {"MOEATLAS_LLAMA_DIR": self.tmp})
        env.start()
        self.addCleanup(env.stop)

    @unittest.skipUnless(os.name == "nt", "the engine lookup is Windows-only")
    def test_missing_dll_is_reported_as_missing(self):
        os.remove(self.dll)
        with self.assertRaises(routing.RoutingError) as cm:
            routing.find_backend()
        self.assertIn("MOEATLAS_LLAMA_DIR", str(cm.exception))
        self.assertEqual((cm.exception.code, cm.exception.info), ("no_dll_env", {"dir": os.path.abspath(self.tmp)}))
        status = routing.engine_status()
        self.assertEqual((status["ok"], status["code"], status["max_texts"], status["max_chars"]),
                         (False, "no_dll_env", routing.MAX_TEXTS, routing.MAX_CHARS))

    @unittest.skipUnless(os.name == "nt", "the engine lookup is Windows-only")
    def test_missing_dll_in_lm_studio_folders(self):
        os.remove(self.dll)
        with mock.patch.dict(os.environ, {"MOEATLAS_LLAMA_DIR": ""}),                 mock.patch.object(routing, "backend_candidates", lambda: [self.tmp]):
            with self.assertRaises(routing.RoutingError) as cm:
                routing.find_backend()
        self.assertEqual(cm.exception.code, "no_dll")
        self.assertIn("llama.dll is missing", str(cm.exception))

    @unittest.skipUnless(os.name == "nt", "the engine lookup is Windows-only")
    def test_unknown_build_is_refused(self):
        with self.assertRaises(routing.RoutingError) as cm:
            routing.find_backend()
        self.assertEqual((cm.exception.code, cm.exception.info), ("unverified", {"names": os.path.basename(self.tmp)}))
        self.assertIn("has been verified", str(cm.exception))
        self.assertFalse(routing.engine_status()["ok"])

    @unittest.skipUnless(os.name == "nt", "the engine lookup is Windows-only")
    def test_known_build_is_found(self):
        with mock.patch.dict(routing.KNOWN_BUILDS, {self.digest: "test engine"}):
            self.assertEqual(routing.find_backend(), (os.path.abspath(self.tmp), "test engine"))
            self.assertEqual(routing.engine_status(), {"ok": True, "label": "test engine", "max_texts": routing.MAX_TEXTS, "max_chars": routing.MAX_CHARS})

    @unittest.skipUnless(os.name == "nt", "the engine lookup is Windows-only")
    def test_missing_folder(self):
        with mock.patch.dict(os.environ, {"MOEATLAS_LLAMA_DIR": os.path.join(self.tmp, "nope")}):
            with self.assertRaises(routing.RoutingError):
                routing.find_backend()

    def test_version_order(self):
        names = ["x-avx2-2.9.0", "x-avx2-2.83.0", "x-avx2-2.10.1"]
        self.assertEqual(sorted(names, key=routing._version_key, reverse=True),
                         ["x-avx2-2.83.0", "x-avx2-2.10.1", "x-avx2-2.9.0"])

    def test_known_builds_shared_with_worker(self):
        self.assertIs(routing.KNOWN_BUILDS, routing_worker.KNOWN_BUILDS)


FAKE_WORKER = textwrap.dedent('''
    import json, sys, time
    job = json.load(open(sys.argv[1], encoding="utf-8"))
    mode = job["mode"]
    print(json.dumps({"stage": "load", "progress": 1.0}), flush=True)
    print("not json", flush=True)
    print(json.dumps({"stage": "run", "progress": 0.5, "tokens_done": 5, "tokens": 10, "tok_s": 2.5}), flush=True)
    if mode == "crash":
        sys.stderr.write("boom\\n")
        sys.exit(3)
    if mode == "hang":
        time.sleep(60)
    res = {"ok": True, "texts": job["texts"]} if mode == "ok" else {"ok": False, "error": "measurement error"}
    json.dump(res, open(sys.argv[2], "w", encoding="utf-8"))
''')


class WorkerProcessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="moeatlas-wk-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.worker = os.path.join(self.tmp, "fake_worker.py")
        with open(self.worker, "w", encoding="utf-8") as f:
            f.write(FAKE_WORKER)
        self.events = []

    def progress(self, msg, frac):
        self.events.append((msg, frac))

    def test_ok_result_and_progress(self):
        r = routing.run_worker({"mode": "ok", "texts": ["café"]}, progress=self.progress, worker=self.worker)
        self.assertEqual(r, {"ok": True, "texts": ["café"]})
        self.assertEqual(self.events[0], ("Loading model", 0.15))
        msg, frac = self.events[1]
        self.assertEqual(msg, "Measuring: 5 / 10 tokens (2.5 tokens/s)")
        self.assertAlmostEqual(frac, 0.15 + 0.85 * 0.5)

    def test_worker_error_message(self):
        with self.assertRaises(routing.RoutingError) as cm:
            routing.run_worker({"mode": "fail", "texts": []}, worker=self.worker)
        self.assertEqual(str(cm.exception), "measurement error")
        self.assertIsNone(cm.exception.code)

    def test_crash_without_result(self):
        with mock.patch("sys.stderr"):
            with self.assertRaises(routing.RoutingError) as cm:
                routing.run_worker({"mode": "crash", "texts": []}, worker=self.worker)
        self.assertIn("exit code 3", str(cm.exception))

    def test_cancel_kills_the_process(self):
        cancel = threading.Event()
        threading.Timer(0.5, cancel.set).start()
        t0 = time.time()
        with self.assertRaises(routing.MeasureCancelled):
            routing.run_worker({"mode": "hang", "texts": []}, cancel=cancel, worker=self.worker)
        self.assertLess(time.time() - t0, 20)

    def test_failing_progress_callback_kills_the_process(self):
        def bad_progress(msg, frac):
            raise RuntimeError("UI error")
        t0 = time.time()
        with self.assertRaises(RuntimeError):
            routing.run_worker({"mode": "hang", "texts": []}, progress=bad_progress, worker=self.worker)
        self.assertLess(time.time() - t0, 20)   # did not wait for the 60 s sleep

    def private_tempdir(self):
        """A temp root of this test only: a real measurement may run in parallel in the shared one."""
        root = os.path.join(self.tmp, "temp")
        os.makedirs(root)
        p = mock.patch.object(tempfile, "tempdir", root)
        p.start()
        self.addCleanup(p.stop)
        return root

    def test_already_cancelled_job_does_not_start(self):
        root = self.private_tempdir()
        cancel = threading.Event()
        cancel.set()
        with mock.patch("subprocess.Popen") as popen:
            with self.assertRaises(routing.MeasureCancelled):
                routing.run_worker({"mode": "ok", "texts": ["titok"]}, cancel=cancel, worker=self.worker)
        popen.assert_not_called()
        self.assertEqual(os.listdir(root), [])

    def test_temp_files_are_removed(self):
        root = self.private_tempdir()
        routing.run_worker({"mode": "ok", "texts": []}, worker=self.worker)
        self.assertEqual(os.listdir(root), [])


class MeasurementSourceTests(unittest.TestCase):
    def test_measure_passes_expected_fingerprint_to_worker(self):
        fingerprint = (1, 2, 3, 4)
        with mock.patch.object(routing, "find_backend", return_value=("engine", "test engine")), \
             mock.patch.object(routing, "run_worker") as worker:
            routing.measure("model.gguf", ["a"], 4, expected_fingerprint=fingerprint)
        self.assertEqual(tuple(worker.call_args.args[0]["expected_fingerprint"]), fingerprint)

    def test_real_worker_reports_replaced_or_missing_source(self):
        with tempfile.TemporaryDirectory(prefix="moeatlas-source-") as tmp:
            source = Path(tmp, "model.gguf")
            replacement = Path(tmp, "replacement.gguf")
            source.write_bytes(b"old")
            replacement.write_bytes(b"new")
            st = source.stat()
            fingerprint = gguf_reader.file_fingerprint(st)
            os.utime(replacement, ns=(st.st_atime_ns, st.st_mtime_ns))
            replacement.replace(source)
            actual = gguf_reader.file_fingerprint(source.stat())
            self.assertEqual(actual[2:], fingerprint[2:])
            self.assertNotEqual(actual, fingerprint)

            job = {"dll_dir": tmp, "model": str(source), "texts": ["a"],
                   "expected_fingerprint": list(fingerprint)}
            with self.assertRaises(routing.RoutingError) as replaced:
                routing.run_worker(job)
            source.unlink()
            with self.assertRaises(routing.RoutingError) as missing:
                routing.run_worker(job)
            for exc in (replaced.exception, missing.exception):
                self.assertEqual(exc.code, "source_changed")
                self.assertEqual(str(exc), str(gguf_reader.SourceChangedError()))

    @unittest.skipUnless(os.name == "nt", "the source handle uses Windows sharing rules")
    def test_worker_holds_source_during_native_run_and_releases_it_on_error(self):
        with tempfile.TemporaryDirectory(prefix="moeatlas-source-") as tmp:
            source = Path(tmp, "model.gguf")
            replacement = Path(tmp, "replacement.gguf")
            source.write_bytes(b"old")
            replacement.write_bytes(b"new")
            job = {"model": str(source), "expected_fingerprint": gguf_reader.file_fingerprint(source.stat())}

            def fail(measurement):
                path = Path(measurement["model"])
                self.assertTrue(path.samefile(source))
                self.assertEqual(path.read_bytes(), b"old")
                with self.assertRaises(PermissionError):
                    path.write_bytes(b"bad")
                with self.assertRaises(PermissionError):
                    replacement.replace(path)
                raise routing_worker.WorkerError("test engine failure")

            with mock.patch.object(routing_worker, "_run", side_effect=fail):
                with self.assertRaisesRegex(routing_worker.WorkerError, "test engine failure"):
                    routing_worker.run(job)
            replacement.replace(source)
            self.assertEqual(source.read_bytes(), b"new")


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="moeatlas-rc-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        p = mock.patch.object(remote, "CACHE_DIR", self.tmp)
        p.start()
        self.addCleanup(p.stop)

    def test_roundtrip_with_tuple_fingerprint(self):
        fp = (1, 2, 3, 4)
        routing.save_cached("file:x", {"key": "file:x", "fingerprint": fp, "result": {"layers": {}}})
        rec = routing.load_cached("file:x", fp)
        self.assertEqual(rec["result"], {"layers": {}})
        self.assertEqual(rec["fingerprint"], [1, 2, 3, 4])

    def test_other_file_version_is_ignored(self):
        routing.save_cached("file:x", {"key": "file:x", "fingerprint": (1, 2, 3, 4)})
        self.assertIsNone(routing.load_cached("file:x", (1, 2, 3, 5)))
        self.assertIsNone(routing.load_cached("file:x", None))
        self.assertIsNone(routing.load_cached("file:y", (1, 2, 3, 4)))

    def test_old_cache_version_is_ignored(self):
        path = routing.cache_file("file:x")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"cache_version": 0, "fingerprint": [1]}, f)
        self.assertIsNone(routing.load_cached("file:x", (1,)))

    def test_split_fingerprint_matches_its_json_copy(self):
        # A split set's fingerprint is nested: ("split", fp_part1, ...). list() only flattened one
        # level, so the raw tuple never matched the stored nested lists; as_fingerprint does.
        from moeatlas import evaluate
        fp = ("split", (1, 2, 3, 4), (1, 5, 6, 7))
        as_json = json.loads(json.dumps(fp))
        routing.save_cached("file:s", {"key": "file:s", "fingerprint": fp, "result": {"layers": {}}})
        evaluate.save_cached("file:s", {"key": "file:s", "fingerprint": fp})
        for load in (routing.load_cached, evaluate.load_cached):
            with self.subTest(load=load.__module__):
                self.assertIsNotNone(load("file:s", fp))
                self.assertIsNotNone(load("file:s", as_json))
                self.assertIsNone(load("file:s", ("split", (1, 2, 3, 4), (1, 5, 6, 8))))
                self.assertIsNone(load("file:s", ["split", [1, 2, 3, 4]]))
                self.assertIsNone(load("file:s", None))
        # a stored record without a fingerprint never matches; a single-file fp still works
        evaluate.save_cached("file:n", {"key": "file:n"})
        self.assertIsNone(evaluate.load_cached("file:n", (1, 2, 3, 4)))
        evaluate.save_cached("file:x", {"key": "file:x", "fingerprint": [1, 2, 3, 4]})
        self.assertIsNotNone(evaluate.load_cached("file:x", (1, 2, 3, 4)))


@unittest.skipIf(np is None, "numpy is not installed")
class CaptureTests(unittest.TestCase):
    def cap(self, reap=True):
        return routing_worker.Capture(np, None, 4, reap)

    def test_wants(self):
        c = self.cap()
        for name in ("ffn_moe_probs-0", "ffn_moe_topk-3", "ffn_moe_weights-0", "ffn_moe_weights_softmax-0",
                     "ffn_moe_weights_norm-0", "ffn_moe_weights_scaled-0"):
            self.assertTrue(c.wants(name), name)
        for name in ("ffn_moe_weights_sum-0", "ffn_moe_topk", "ffn_moe_topk-x", "attn_norm-0", "ffn_moe_out-0"):
            self.assertFalse(c.wants(name), name)

    def test_wants_reap_tensors_in_graph_order(self):
        c = self.cap()
        # usual layer: the expert outputs come first, then gate x output (read for REAP)
        self.assertFalse(c.wants("ffn_moe_down-12"))
        self.assertFalse(c.wants("ffn_moe_post_exp_norm-12"))
        self.assertTrue(c.wants("ffn_moe_weighted-12"))
        # Llama 4: the gated input comes first (skipped), then the outputs are read
        self.assertFalse(c.wants("ffn_moe_weighted-3"))
        self.assertTrue(c.wants("ffn_moe_down-3"))
        self.assertEqual(c.gate_first, {3})
        # the order is remembered across decodes
        c.flush()
        self.assertFalse(c.wants("ffn_moe_down-12"))
        self.assertTrue(c.wants("ffn_moe_weighted-12"))
        self.assertTrue(c.wants("ffn_moe_down-3"))
        # without REAP no output tensor is read
        c = self.cap(reap=False)
        self.assertFalse(c.wants("ffn_moe_down-1"))
        self.assertFalse(c.wants("ffn_moe_weighted-1"))

    SEL = np.array([[0, 2], [2, 3]], dtype=np.int32)                 # 2 tokens, top-2
    W = np.array([0.6, 0.4, 0.7, 0.3], dtype=np.float32)
    NORM = np.array([[1.0, 2.0], [3.0, 4.0]])                         # ||expert output||
    CONTRIB = np.array([[0.6, 0.8], [2.1, 1.2]])                      # ||gate x output||

    def test_flush_accumulates(self):
        c = self.cap()
        probs = np.array([[0.5, 0.1, 0.3, 0.1], [0.1, 0.1, 0.5, 0.3]], dtype=np.float32)
        c.pending[5] = {"sel": self.SEL, "w": self.W, "contrib": self.CONTRIB, "norm": self.NORM, "probs": probs}
        c.asked_output.add(5)
        c.flush()
        self.assertEqual((c.pending, c.asked_output), ({}, set()))
        c.pending[5] = {"sel": self.SEL, "w": self.W, "contrib": self.CONTRIB}
        c.flush()
        r = c.result()["5"]
        self.assertEqual(r["tokens"], 4)
        self.assertEqual(r["count"], [2, 0, 4, 2])
        self.assertEqual(r["weight"], [1.2, 0.0, 2.2, 0.6])
        self.assertEqual(r["reap"], [1.2, 0.0, 5.8, 2.4])   # the contribution, not gate x contribution
        self.assertEqual(r["prob"], [0.6, 0.2, 0.8, 0.4])   # only the first decode had probs

    def test_gate_first_layer_uses_the_output_norm(self):
        c = self.cap()
        c.gate_first.add(5)
        c.pending[5] = {"sel": self.SEL, "w": self.W, "norm": self.NORM}
        c.flush()
        self.assertEqual(c.result()["5"]["reap"], [1.0, 0.0, 5.0, 4.0])

    def test_missing_contribution_invalidates_reap_of_the_layer(self):
        c = self.cap()
        c.pending[5] = {"sel": self.SEL, "w": self.W, "contrib": self.CONTRIB}
        c.pending[6] = {"sel": self.SEL, "w": self.W, "contrib": self.CONTRIB}
        c.flush()
        c.pending[5] = {"sel": self.SEL, "w": self.W}
        c.pending[6] = {"sel": self.SEL, "w": self.W, "contrib": np.ones((3, 2))}   # wrong shape
        c.flush()
        r = c.result()
        self.assertIsNone(r["5"]["reap"])
        self.assertIsNone(r["6"]["reap"])
        self.assertEqual(r["5"]["count"], [2, 0, 4, 2])

    def test_reap_is_dropped_if_the_graph_order_changes_mid_run(self):
        c = self.cap()
        c.pending[5] = {"sel": self.SEL, "w": self.W, "contrib": self.CONTRIB, "norm": self.NORM}
        c.flush()
        c.gate_first.add(5)          # e.g. a later decode saw the gated tensor first
        c.pending[5] = {"sel": self.SEL, "w": self.W, "contrib": self.CONTRIB, "norm": self.NORM}
        c.flush()
        self.assertIsNone(c.result()["5"]["reap"])

    def test_softmax_weight_router_probs_are_normalised(self):
        c = self.cap()
        logits = np.array([[2.0, -1.0, 0.5, 3.0], [-4.0, 1.0, 1.0, 0.0]], dtype=np.float32)
        c.pending[0] = {"sel": self.SEL, "w": self.W, "probs": logits, "probs_are_logits": True}
        c.flush()
        prob = c.result()["0"]["prob"]
        self.assertAlmostEqual(sum(prob), 2.0, places=5)          # one distribution per token
        self.assertTrue(all(p >= 0 for p in prob))
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        expect = (e / e.sum(axis=1, keepdims=True)).sum(axis=0)
        np.testing.assert_allclose(prob, expect, atol=1e-6)

    def test_reap_off(self):
        c = self.cap(reap=False)
        c.pending[0] = {"sel": self.SEL, "w": self.W}
        c.flush()
        self.assertIsNone(c.result()["0"]["reap"])

    def test_out_of_range_selection_is_dropped(self):
        c = self.cap()
        c.pending[0] = {"sel": np.array([[0, 7]], dtype=np.int32)}
        c.flush()
        self.assertEqual(c.result(), {})
        self.assertEqual(c.shape_errors, 1)

    def test_layer_without_topk_is_ignored(self):
        c = self.cap()
        c.pending[0] = {"w": np.ones(2, dtype=np.float32)}
        c.flush()
        self.assertEqual(c.result(), {})


@unittest.skipIf(np is None, "numpy is not installed")
class WorkerMainTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="moeatlas-wm-")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def run_main(self, job):
        jp, op = os.path.join(self.tmp, "job.json"), os.path.join(self.tmp, "out.json")
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(job, f)
        code = routing_worker.main(["w", jp, op])
        with open(op, encoding="utf-8") as f:
            return code, json.load(f)

    def test_missing_engine_folder(self):
        code, r = self.run_main({"dll_dir": os.path.join(self.tmp, "none"), "model": "x.gguf", "texts": ["a"]})
        self.assertEqual(code, 1)
        self.assertFalse(r["ok"])
        self.assertIn("llama.dll", r["error"])

    def test_unknown_build(self):
        with open(os.path.join(self.tmp, "llama.dll"), "wb") as f:
            f.write(b"x")
        code, r = self.run_main({"dll_dir": self.tmp, "model": "x.gguf", "texts": ["a"]})
        self.assertEqual(code, 1)
        self.assertIn("has not been verified", r["error"])

    def test_usage(self):
        with mock.patch("sys.stderr"):
            self.assertEqual(routing_worker.main(["w"]), 2)


@unittest.skipUnless(os.environ.get("MOEATLAS_TEST_GGUF"), "set MOEATLAS_TEST_GGUF to a local MoE GGUF")
class RealEngineTests(unittest.TestCase):
    """End-to-end on a real model with LM Studio's engine (slow)."""

    TEXTS = ["def add(a, b):\n    return a + b\n", "The sky is blue."]

    def check_layers(self, r):
        self.assertTrue(r["ok"])
        self.assertEqual(r["short_layers"], [])
        self.assertTrue(r["reap"])
        for il, L in r["layers"].items():
            self.assertEqual(L["tokens"], r["tokens"], il)          # every layer sees every token
            self.assertEqual(sum(L["count"]), L["tokens"] * r["n_used"])
            self.assertTrue(all(p >= 0 for p in L["prob"]))
            self.assertTrue(all(x >= 0 for x in L["reap"]))
            self.assertGreater(sum(L["reap"]), 0)

    def test_measure_routing_only(self):
        """The server's path: routing without perplexity."""
        path = os.environ["MOEATLAS_TEST_GGUF"]
        n_expert = int(os.environ.get("MOEATLAS_TEST_EXPERTS", "64"))
        self.check_layers(routing.measure(path, self.TEXTS, n_expert))

    def test_measure_and_perplexity(self):
        path = os.environ["MOEATLAS_TEST_GGUF"]
        n_expert = int(os.environ.get("MOEATLAS_TEST_EXPERTS", "64"))
        r = routing.measure(path, self.TEXTS, n_expert, ppl=True)
        self.check_layers(r)
        self.assertGreater(r["ppl"]["ppl"], 1.0)


if __name__ == "__main__":
    unittest.main()
