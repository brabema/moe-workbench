"""Tests for moeatlas/evaluate.py (verification): input checks, the KL bound, candidate listing,
the llama-server wrapper (against tests/fake_llama_server.py) and the run itself with a stubbed
worker. RealEvalTests runs the real engine when MOEATLAS_TEST_GGUF points to a small MoE GGUF.
"""
import json
import os
import shutil
import subprocess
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
from moeatlas import evaluate, procutil, routing, sources  # noqa: E402

FAKE_SERVER = [sys.executable, os.path.join(HERE, "fake_llama_server.py")]

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


class InputTests(unittest.TestCase):
    def test_prompts_are_cleaned_and_empty_ones_dropped(self):
        out = evaluate.check_prompts([{"prompt": "  What is 2+2?\x00 ", "expect": [" 4 ", ""]},
                                      {"prompt": "   "}, {"prompt": "a\ud800b"}])
        self.assertEqual(out, [{"prompt": "What is 2+2?", "expect": ["4"]}, {"prompt": "a�b", "expect": []}])
        self.assertEqual(evaluate.check_prompts(None), [])

    def test_bad_prompts_are_refused(self):
        for bad in ("x", [1], [{"prompt": 1}], [{"prompt": "a", "expect": "b"}], [{"prompt": "a", "expect": [1]}],
                    [{"prompt": "a", "expect": ["b"] * (evaluate.MAX_EXPECT + 1)}],
                    [{"prompt": "a" * (evaluate.MAX_PROMPT_CHARS + 1)}],
                    [{"prompt": "a", "expect": ["b" * 501]}],
                    [{"prompt": "a"}] * (evaluate.MAX_PROMPTS + 1)):
            with self.subTest(bad=str(bad)[:40]), self.assertRaises(ValueError):
                evaluate.check_prompts(bad)

    def test_max_tokens(self):
        self.assertEqual(evaluate.check_max_tokens(None), evaluate.DEFAULT_MAX_TOKENS)
        self.assertEqual(evaluate.check_max_tokens(64), 64)
        for bad in (True, 15, 1025, 64.0, "64"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate.check_max_tokens(bad)

    def test_eval_text_limits(self):
        self.assertEqual(evaluate.check_eval_texts(["a", " ", "b"]), ["a", "b"])
        with self.assertRaises(ValueError):
            evaluate.check_eval_texts(["a"] * (evaluate.MAX_TEXTS + 1))
        with self.assertRaises(ValueError):
            evaluate.check_eval_texts(["a" * (evaluate.MAX_CHARS + 1)])

    def test_answer_check(self):
        self.assertIsNone(evaluate.answer_ok("anything", []))
        self.assertTrue(evaluate.answer_ok("The capital is  BUDAPEST.", ["budapest"]))
        self.assertTrue(evaluate.answer_ok("red, green, and blue", ["Green", "blue"]))
        self.assertFalse(evaluate.answer_ok("red and green", ["green", "blue"]))
        self.assertTrue(evaluate.answer_ok("１７×２３＝391", ["17"]))   # NFKC: full-width digits
        self.assertTrue(evaluate.answer_ok("a\n\n b", ["a b"]))
        self.assertFalse(evaluate.answer_ok(None, ["x"]))

    def test_answer_check_needs_whole_words(self):
        self.assertFalse(evaluate.answer_ok("The result is 14.", ["4"]))
        self.assertTrue(evaluate.answer_ok("14, majd 4", ["4"]))          # a later whole occurrence counts
        self.assertFalse(evaluate.answer_ok("a notebook", ["no"]))
        self.assertTrue(evaluate.answer_ok("No, not that one.", ["no"]))
        self.assertTrue(evaluate.answer_ok("I like C++.", ["C++"]))       # non-alphanumeric edge
        self.assertTrue(evaluate.answer_ok("x=17*23;", ["17*23"]))
        self.assertTrue(evaluate.answer_ok("391", ["391"]))
        self.assertFalse(evaluate.answer_ok("3910", ["391"]))

    def test_probe_text_is_fixed_length(self):
        p = evaluate.probe_text(["abc", "de"])
        self.assertEqual(len(p), evaluate.PROBE_CHARS)
        self.assertTrue(p.startswith("abc\n\nde"))
        long = "x" * (evaluate.PROBE_CHARS * 2)
        self.assertEqual(evaluate.probe_text([long]), long[:evaluate.PROBE_CHARS])
        self.assertEqual(evaluate.probe_text([]), "")


@unittest.skipIf(np is None, "numpy missing")
class KLMathTests(unittest.TestCase):
    """KL(P_ref || Q): the top-k plus one exact bucket for the rest (a lower bound), and the
    bound plus a sampled estimate of the KL inside the rest (unbiased)."""

    def setUp(self):
        from moeatlas import routing_worker as w
        self.w = w
        rng = np.random.default_rng(1)
        self.a = (rng.normal(size=(40, 120)) * 3).astype(np.float32)
        self.b = (self.a + rng.normal(size=(40, 120)).astype(np.float32)).astype(np.float32)

    @staticmethod
    def lse(x):
        m = x.max(1, keepdims=True)
        return m[:, 0].astype(np.float64) + np.log(np.exp(x - m).sum(1, dtype=np.float64))

    def exact(self, a=None, b=None):
        a = self.a if a is None else a
        b = self.b if b is None else b
        P = a.astype(np.float64) - self.lse(a)[:, None]
        Q = b.astype(np.float64) - self.lse(b)[:, None]
        return (np.exp(P) * (P - Q)).sum(1)

    def ref(self, k, samples=8, a=None, seed=0):
        a = self.a if a is None else a
        return self.w.reference_rows(np, a, self.lse(a), k, samples, np.random.default_rng(seed))

    def test_full_top_k_is_exact(self):
        bound, est, _, cover = self.w.kl_rows(np, self.ref(120), self.b, self.lse(self.b))
        np.testing.assert_allclose(bound, self.exact(), atol=1e-4)
        np.testing.assert_allclose(est, self.exact(), atol=1e-4)
        np.testing.assert_allclose(cover, 1.0, atol=1e-6)

    def test_truncated_bound_is_below_exact_and_grows_with_k(self):
        exact, prev = self.exact(), None
        for k in (1, 4, 16, 32, 64):
            bound, _, _, cover = self.w.kl_rows(np, self.ref(k), self.b, self.lse(self.b))
            self.assertTrue((bound >= 0).all())
            self.assertTrue((bound <= exact + 1e-5).all(), k)
            self.assertTrue(((cover > 0) & (cover <= 1 + 1e-6)).all())
            if prev is not None:
                self.assertGreaterEqual(bound.mean() + 1e-9, prev)
            prev = bound.mean()

    def test_estimate_is_unbiased(self):
        # many rows, few samples each: the mean estimate matches the exact mean, the bound does not
        rng = np.random.default_rng(7)
        a = (rng.normal(size=(400, 300)) * 1.5).astype(np.float32)
        b = (a + rng.normal(size=(400, 300)).astype(np.float32) * 0.8).astype(np.float32)
        exact = self.exact(a, b).mean()
        bound, est, _, _ = self.w.kl_rows(np, self.ref(8, 8, a), b, self.lse(b))
        self.assertLess(bound.mean(), 0.8 * exact)
        self.assertAlmostEqual(est.mean() / exact, 1.0, delta=0.05)

    def test_rest_mass_is_exact_for_a_peaked_candidate(self):
        # the candidate puts almost nothing outside the reference's top-k: a 1 - sum(top-k)
        # subtraction would round to zero there and blow the bucket term up
        a = np.zeros((1, 2000), np.float32)
        a[0, :32] = 6.0
        b = np.full((1, 2000), -40.0, np.float32)
        b[0, :32] = 6.0
        bound, est, _, _ = self.w.kl_rows(np, self.ref(32, 8, a), b, self.lse(b))
        exact = self.exact(a, b)
        self.assertAlmostEqual(float(bound[0]), float(exact[0]), delta=1e-3 * max(1.0, float(exact[0])))
        self.assertAlmostEqual(float(est[0]), float(exact[0]), delta=1e-3 * max(1.0, float(exact[0])))

    def test_same_model_gives_zero_and_full_agreement(self):
        la = self.lse(self.a)
        bound, est, agree, _ = self.w.kl_rows(np, self.ref(32), self.a, la)
        self.assertLess(bound.max(), 1e-6)
        self.assertLess(np.abs(est).max(), 1e-5)
        self.assertTrue(agree.all())

    def test_top_ids_are_sorted_and_agreement_compares_argmax(self):
        ids, lp = self.w.topk_rows(np, self.a, self.lse(self.a), 5)
        self.assertTrue((np.diff(lp, axis=1) <= 0).all())
        np.testing.assert_array_equal(ids[:, 0], self.a.argmax(1))
        _, _, agree, _ = self.w.kl_rows(np, self.ref(5), self.b, self.lse(self.b))
        np.testing.assert_array_equal(agree, self.b.argmax(1) == self.a.argmax(1))

    def test_samples_come_from_outside_the_top_k(self):
        ids, lp, lpr, samp, slp = self.ref(16, 32)
        for r in range(ids.shape[0]):
            self.assertFalse(set(samp[r].tolist()) & set(ids[r].tolist()))
        np.testing.assert_allclose(slp, np.take_along_axis(self.a, samp.astype(np.int64), 1) - self.lse(self.a)[:, None],
                                   atol=1e-5)
        top = np.exp(lp.astype(np.float64)).sum(1)
        np.testing.assert_allclose(top + np.exp(lpr.astype(np.float64)), 1.0, atol=1e-5)

    def test_stream_hash_depends_on_every_token_and_setting(self):
        h = self.w.token_stream_hash
        base = h([(0, [1, 2, 3]), (1, [4, 5])], 2048, 512, 100)
        self.assertEqual(base, h([(0, [1, 2, 3]), (1, [4, 5])], 2048, 512, 100))
        for other in (h([(0, [1, 2, 3]), (1, [4, 6])], 2048, 512, 100), h([(0, [1, 2, 3]), (0, [4, 5])], 2048, 512, 100),
                      h([(0, [1, 2, 3]), (1, [4, 5])], 1024, 512, 100), h([(0, [1, 2, 3]), (1, [4, 5])], 2048, 256, 100),
                      h([(0, [1, 2, 3]), (1, [4, 5])], 2048, 512, 101), h([(0, [1, 2, 3, 4]), (1, [5])], 2048, 512, 100)):
            self.assertNotEqual(base, other)


class StatsTests(unittest.TestCase):
    def test_group(self):
        per = [{"text": 0, "nll": 10.0, "n": 10, "kl_sum": 1.0, "kl_bound_sum": 0.5, "agree": 9, "kl_n": 10,
                "cover_sum": 9.0},
               {"text": 1, "nll": 30.0, "n": 10, "kl_sum": 3.0, "kl_bound_sum": 1.5, "agree": 5, "kl_n": 10,
                "cover_sum": 8.0}]
        g = evaluate._group(per, {0, 1})
        self.assertEqual((g["tokens"], g["texts"], g["nll"]), (20, 2, 2.0))
        self.assertAlmostEqual(g["ppl"], 7.3891, places=4)
        self.assertEqual((g["kl"], g["kl_bound"], g["agree"], g["cover"]), (0.2, 0.1, 0.7, 0.85))
        self.assertIsNone(evaluate._group(per, {5}))
        self.assertIsNone(evaluate._group([{"text": 0, "nll": 1e6, "n": 1}], {0})["ppl"])   # overflow guard

    def test_paired_interval(self):
        # the candidate is worse by about 0.1 nats/token in every block: a clear change
        ob = [[0, 100.0 + i, 50, 0.0, 0] for i in range(12)]
        cb = [[0, 105.0 + i + (i % 3) * 0.5, 50, 2.0, 45] for i in range(12)]
        r = evaluate._paired(ob, cb, {0})
        self.assertEqual(r["blocks"], 12)
        self.assertTrue(r["clear"])
        self.assertLess(r["dppl_lo"], r["dppl"])
        self.assertLess(r["dppl"], r["dppl_hi"])
        self.assertAlmostEqual(r["dppl"], (pow(2.718281828459045, sum(c[1] - o[1] for o, c in zip(ob, cb)) / 600) - 1) * 100,
                               places=2)
        self.assertLessEqual(r["agree_lo"], 0.9)
        self.assertGreaterEqual(r["agree_hi"], 0.9)

    def test_evalset_key_covers_the_server_flags(self):
        k1 = evaluate.evalset_key(["a"], [], 10, "e")
        with mock.patch.object(evaluate, "SERVER_FLAGS", evaluate.SERVER_FLAGS + ["-x"]):
            self.assertNotEqual(evaluate.evalset_key(["a"], [], 10, "e"), k1)

    def test_band_uses_student_t(self):
        # 4 blocks: df 3, quantile 2.353 instead of the normal 1.645
        r, lo, hi = evaluate._ratio_ci([1, 2, 3, 4], [1, 1, 1, 1])
        se = (4 / 3 * 5) ** 0.5 / 4
        self.assertAlmostEqual(lo, 2.5 - 2.353 * se, places=9)
        self.assertAlmostEqual(hi, 2.5 + 2.353 * se, places=9)
        self.assertEqual((evaluate._t90(3), evaluate._t90(21), evaluate._t90(120), evaluate._t90(500)),
                         (2.353, 1.725, 1.658, 1.645))

    def test_paired_noise_is_not_clear(self):
        ob = [[0, 100.0, 50, 0.0, 0] for _ in range(10)]
        cb = [[0, 100.0 + (3 if i % 2 else -3), 50, 0.1, 50] for i in range(10)]
        r = evaluate._paired(ob, cb, {0})
        self.assertFalse(r["clear"])
        self.assertLess(r["dppl_lo"], 0)
        self.assertGreater(r["dppl_hi"], 0)

    def test_paired_needs_aligned_blocks_and_enough_of_them(self):
        ob = [[0, 1.0, 50, 0, 0]] * 3
        self.assertIsNone(evaluate._paired(ob, ob[:2], {0}))
        self.assertIsNone(evaluate._paired(ob, [[0, 1.0, 49, 0, 0]] * 3, {0}))
        r = evaluate._paired(ob, ob, {0})
        self.assertIsNone(r["dppl_lo"])
        self.assertIsNone(r["clear"])
        self.assertEqual(r["dppl"], 0.0)

    def test_worst_texts(self):
        o = [{"text": i, "nll": 50.0, "n": 50} for i in range(4)]
        c = [{"text": 0, "nll": 60.0, "n": 50}, {"text": 1, "nll": 50.0, "n": 50},
             {"text": 2, "nll": 80.0, "n": 50}, {"text": 3, "nll": 40.0, "n": 50}]
        texts = ["first  text\non two lines", "b", "third", "d"]
        w = evaluate._worst(o, c, {0, 1, 2, 3}, texts)
        self.assertEqual([x["text"] for x in w], [2, 0])     # only texts that got worse
        self.assertEqual(w[1]["snippet"], "first text on two lines")
        self.assertEqual(evaluate._worst(o, c, {2}, texts), [])   # a single text has no "worst"

    def test_public_record_memory_fit(self):
        row = {"label": "a", "size": 10, "memory": {"resident": 12, "private": 5}, "answers": []}
        rec = evaluate._public(row, None, {"task": {0}}, ["x"], 20, True)
        self.assertEqual((rec["need"], rec["fits"], rec["reference"], rec["cached"]), (15, True, True, None))
        self.assertTrue(rec["need_upper"])    # no breakdown: file + private, an upper bound
        # with the breakdown the repacked copy in private is not counted twice
        rec = evaluate._public(dict(row, memory={"resident": 12, "private": 5, "mapped": 3}), None, {}, [], 8, True)
        self.assertEqual((rec["need"], rec["need_upper"], rec["fits"]), (8, False, True))
        # only the upper bound is over the memory: unknown, not "does not fit"
        rec = evaluate._public(row, None, {}, [], 14, True)
        self.assertEqual((rec["need"], rec["need_upper"], rec["fits"]), (15, True, None))
        rec = evaluate._public(dict(row, created="2026-12-03 10:00:00", memory={"private": 5, "mapped": 10}),
                               None, {}, [], 14, False)
        self.assertEqual((rec["fits"], rec["cached"]), (False, "2026-12-03 10:00:00"))
        self.assertNotIn("fits", evaluate._public(row, None, {}, [], None, True))

    def test_finite(self):
        self.assertEqual(evaluate._finite({"a": float("nan"), "b": [1.0, float("inf")], "c": "x"}),
                         {"a": None, "b": [1.0, None], "c": "x"})


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="moeatlas-eval-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        p = mock.patch.object(sources, "LMSTUDIO_MODELS", self.tmp)
        p.start()
        self.addCleanup(p.stop)
        evaluate._HEADERS.clear()

    def model(self, rel, arch="testmoe", n_experts=8, vocab=3, layers=4, extra=()):
        path = os.path.join(self.tmp, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        toks = ("tokenizer.ggml.tokens", gb.ARRAY, (gb.STRING, [f"t{i}" for i in range(vocab)]))
        kvs, ts = gb.moe_model(arch=arch, n_experts=n_experts, n_layers=layers, extra_kvs=(toks,) + tuple(extra),
                               all_types=False, with_shexp=False)
        gb.write(path, kvs, ts)
        return path

    def test_lists_comparable_models_exports_first(self):
        ref = self.model("allenai/orig/Orig-Q4.gguf")
        self.model("moe-atlas/k4/k4.gguf", n_experts=4,
                   extra=[("moeatlas.source", gb.STRING, "Orig-Q4.gguf"), ("moeatlas.version", gb.STRING, "0.2")])
        self.model("moe-atlas/k6/k6.gguf", n_experts=6,
                   extra=[("moeatlas.source", gb.STRING, "Orig-Q4.gguf")])
        self.model("other/requant/Orig-Q8.gguf")                 # same model, not an export
        self.model("other/arch/x.gguf", arch="othermoe")          # another architecture
        self.model("other/vocab/y.gguf", vocab=5)                 # another tokenizer
        self.model("other/depth/z.gguf", layers=3)                # another depth
        with open(os.path.join(self.tmp, "other", "broken.gguf"), "wb") as f:
            f.write(b"GGUF\x03\x00\x00\x00junk")
        out = evaluate.list_candidates(ref)
        self.assertEqual(out["reference"]["experts"], 8)
        self.assertEqual({(c["label"], c["export"], c["experts"]) for c in out["candidates"][:2]},
                         {("k6.gguf", True, 6), ("k4.gguf", True, 4)})
        self.assertEqual(out["candidates"][2]["label"], "Orig-Q8.gguf")
        self.assertTrue(all(c["id"].startswith("file:") for c in out["candidates"]))
        self.assertEqual(out["candidates"][2]["file"], "Orig-Q8.gguf")

    def test_newest_export_comes_first(self):
        ref = self.model("allenai/orig/Orig-Q4.gguf")
        src = [("moeatlas.source", gb.STRING, "Orig-Q4.gguf")]
        old = self.model("moe-atlas/a/a.gguf", n_experts=6, extra=src)
        new = self.model("moe-atlas/b/b.gguf", n_experts=4, extra=src)
        os.utime(old, (time.time() - 3600, time.time() - 3600))
        os.utime(new, (time.time(), time.time()))
        out = evaluate.list_candidates(ref)
        self.assertEqual([c["label"] for c in out["candidates"]], ["b.gguf", "a.gguf"])
        self.assertGreater(out["candidates"][0]["mtime"], out["candidates"][1]["mtime"])

    def test_header_summary_is_cached_until_the_file_changes(self):
        path = self.model("a/a.gguf")
        h1 = evaluate.header_summary(path)
        with mock.patch.object(evaluate.gguf_reader, "parse_local", side_effect=AssertionError("re-read")):
            self.assertIs(evaluate.header_summary(path), h1)
        # a restored copy keeps size and time but is another file: its fingerprint must be fresh
        real = evaluate.gguf_reader.file_fingerprint
        with mock.patch.object(evaluate.gguf_reader, "file_fingerprint", lambda st: (7, 8) + tuple(real(st))[2:]):
            h2 = evaluate.header_summary(path)
        self.assertIsNot(h2, h1)
        self.assertEqual(h2["fingerprint"][:2], [7, 8])
        self.model("a/a.gguf", n_experts=4)
        os.utime(path, ns=(time.time_ns(), time.time_ns() + 10_000_000))
        self.assertEqual(evaluate.header_summary(path)["experts"], 4)

    def test_same_model_needs_architecture(self):
        a = {"arch": None, "vocab": 3, "blocks": 4}
        self.assertFalse(evaluate.same_model(a, dict(a)))
        b = {"arch": "x", "vocab": 3, "blocks": 4}
        self.assertTrue(evaluate.same_model(b, dict(b, experts=2)))


class ServerProcessTests(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {"FAKE_SERVER_MODE": "ok"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def server(self, mode="ok", cancel=None, model="model.gguf"):
        os.environ["FAKE_SERVER_MODE"] = mode
        srv = evaluate.LlamaServer(FAKE_SERVER[0], model, 2, cancel=cancel, cmd=FAKE_SERVER + ["-m", model])
        self.addCleanup(srv.stop)
        return srv

    def test_start_answer_probe_and_stop(self):
        srv = self.server()
        srv.start(timeout=20)
        out = evaluate.serve_model(srv, [{"prompt": "Calculate 17*23.", "expect": ["17*23"]}, {"prompt": "x", "expect": []}],
                                   32, "test", lambda *a: None)
        sp = out["speed"]
        self.assertEqual((sp["runs"], sp["prompt_tokens"], sp["prompt_tps"], sp["gen_tokens"], sp["gen_tps"]),
                         (evaluate.PROBE_RUNS, 500, 50.0, evaluate.PROBE_PREDICT, 20.0))
        self.assertEqual((sp["gen_tps_min"], sp["gen_tps_max"]), (20.0, 20.0))
        if os.name == "nt":
            self.assertTrue(0.0 <= sp["busy_other"] <= 1.0)
            mem = srv.memory()   # the debug log's breakdown: mapped weights and all buffers
            self.assertEqual((mem["mapped"], mem["buffers"]), (1010 << 20, (1594 + 3006) << 20))
        self.assertEqual([a["content"] for a in out["answers"]], ["Answer: Calculate 17*23.", "Answer: x"])
        self.assertEqual([a["ok"] for a in out["answers"]], [True, None])
        self.assertEqual([a["finish"] for a in out["answers"]], ["stop", "stop"])
        self.assertEqual(out["answers"][0]["gen_tps"], 6.0)    # 3 words in 500 ms
        self.assertFalse(out["answers"][0]["truncated"])
        proc = srv.proc
        srv.stop()
        self.assertIsNotNone(proc.poll())

    def test_truncated_answer_is_undecided_not_wrong(self):
        srv = self.server()
        srv.start(timeout=20)
        prompts = [{"prompt": "one two three four five", "expect": ["five"]},       # cut before "five"
                   {"prompt": "one two three four five", "expect": ["one"]},      # found before the cut
                   {"prompt": "short", "expect": ["missing"]}]                    # complete and wrong
        out = evaluate.serve_model(srv, prompts, 3, "", lambda *a: None)
        a, b, c = out["answers"]
        self.assertEqual((a["ok"], a.get("undecided"), a["truncated"]), (None, True, True))
        self.assertEqual((b["ok"], b["truncated"]), (True, True))
        self.assertEqual((c["ok"], c["truncated"], c.get("undecided")), (False, False, None))
        self.assertIsNone(out["speed"])

    def test_request_error_is_the_answers_error(self):
        srv = self.server()
        srv.start(timeout=20)
        out = evaluate.serve_model(srv, [{"prompt": "TOOLONG", "expect": []}, {"prompt": "x", "expect": ["x"]}],
                                   16, "", lambda *a: None)
        self.assertIn("exceeds the available context size", out["answers"][0]["error"])
        self.assertNotIn("retry", out["answers"][0])       # the server's answer: the same next time
        self.assertIsNone(out["answers"][0]["ok"])
        self.assertTrue(out["answers"][1]["ok"])

    def test_stalled_stream_is_a_request_error(self):
        srv = self.server("stall")
        srv.start(timeout=20)
        with mock.patch.object(evaluate, "IDLE_TIMEOUT", 1):
            t0 = time.time()
            out = evaluate.serve_model(srv, [{"prompt": "x", "expect": []}], 16, "", lambda *a: None)
        self.assertLess(time.time() - t0, 15)
        self.assertIn("sent no data", out["answers"][0]["error"])
        self.assertTrue(out["answers"][0]["retry"])         # a stall: worth another try

    def test_no_timings_falls_back_to_counting_chunks(self):
        srv = self.server("notimings")
        srv.start(timeout=20)
        a = srv.chat("a b c d e f", 64)
        self.assertEqual(a["tokens"], 7)
        self.assertIsNotNone(a["gen_tps"])
        out = evaluate.serve_model(srv, [], 16, "test", lambda *x: None)
        self.assertIsNone(out["speed"])
        self.assertIn("timing data", out["speed_error"])
        self.assertNotIn("speed_retry", out)

    def test_requests_need_the_api_key(self):
        srv = self.server()
        srv.start(timeout=20)
        srv.key = "invalid"
        with self.assertRaises(evaluate.RequestError) as cm:
            srv.chat("x", 16)
        self.assertIn("401", str(cm.exception))

    def test_foreign_program_or_model_on_the_port_is_refused(self):
        for mode, text in (("foreign", "Another program"), ("othermodel", "different model")):
            with self.subTest(mode=mode):
                srv = self.server(mode)
                with self.assertRaises(routing.RoutingError) as cm:
                    srv.start(timeout=20)
                self.assertIn(text, str(cm.exception))

    def test_port_taken_is_retried(self):
        tmp = tempfile.mkdtemp(prefix="moeatlas-eval-")
        self.addCleanup(shutil.rmtree, tmp, True)
        os.environ["FAKE_SERVER_COUNTER"] = os.path.join(tmp, "started")
        srv = self.server("busyonce")
        srv.start(timeout=20)
        self.assertTrue(os.path.exists(os.environ["FAKE_SERVER_COUNTER"]))
        self.assertEqual(srv.chat("x", 8)["content"], "Answer: x")

    def test_load_error_is_reported_with_the_engine_line(self):
        srv = self.server("die")
        with self.assertRaises(routing.RoutingError) as cm:
            srv.start(timeout=20)
        self.assertIn("stopped while loading", str(cm.exception))
        self.assertIn("error loading model", str(cm.exception))

    def test_start_times_out(self):
        srv = self.server("hang")
        t0 = time.time()
        with self.assertRaises(routing.RoutingError) as cm:
            srv.start(timeout=1)
        self.assertIn("in time", str(cm.exception))
        self.assertLess(time.time() - t0, 10)

    def test_cancel_kills_a_running_request(self):
        cancel = threading.Event()
        srv = self.server("slow", cancel)
        srv.start(timeout=20)
        threading.Timer(0.5, cancel.set).start()
        t0 = time.time()
        with self.assertRaises(evaluate.EvalCancelled):
            srv.chat("x", 16)
        self.assertLess(time.time() - t0, 10)
        srv.proc.wait(5)

    def test_crash_mid_run_is_the_models_error(self):
        for mode in ("crash", "midcrash"):
            with self.subTest(mode=mode):
                srv = self.server(mode)
                srv.start(timeout=20)
                with self.assertRaises(routing.RoutingError) as cm:
                    evaluate.serve_model(srv, [{"prompt": "x", "expect": []}], 16, "", lambda *a: None)
                self.assertNotIsInstance(cm.exception, evaluate.RequestError)
                self.assertIn("llama-server stopped", str(cm.exception))

    def test_llama_variables_are_not_passed_on(self):
        log = os.path.join(tempfile.mkdtemp(prefix="moeatlas-eval-"), "env.txt")
        self.addCleanup(shutil.rmtree, os.path.dirname(log), True)
        script = ("import os,sys;open(sys.argv[1],'w').write(','.join(sorted(k for k in os.environ "
                  "if k.upper().startswith('LLAMA_'))))")
        with mock.patch.dict(os.environ, {"LLAMA_ARG_CTX_SIZE": "8", "llama_arg_threads": "1", "LLAMA_API_KEY": "k"}):
            srv = evaluate.LlamaServer("x", "m", 1, cmd=[sys.executable, "-c", script, log])
            self.addCleanup(srv.stop)
            with self.assertRaises(routing.RoutingError):
                srv.start(timeout=20)  # the script exits at once
        with open(log, encoding="utf-8") as f:
            self.assertEqual(f.read(), "")

    def test_command_line_is_greedy_and_closed(self):
        flags = evaluate.SERVER_FLAGS
        for f in ("--no-warmup", "--no-webui", "--no-cache-prompt", "--no-cors-credentials"):
            self.assertIn(f, flags)
        pairs = dict(zip(flags[::1], flags[1:]))
        self.assertEqual((pairs["--cache-ram"], pairs["--samplers"], pairs["--top-k"], pairs["--repeat-penalty"],
                          pairs["--cors-origins"], pairs["--reasoning-budget"]), ("0", "top_k", "1", "1", "localhost", "0"))
        g = evaluate.GREEDY
        self.assertEqual((g["samplers"], g["top_k"], g["repeat_penalty"], g["dry_multiplier"], g["cache_prompt"]),
                         (["top_k"], 1, 1.0, 0.0, False))


@unittest.skipUnless(os.name == "nt", "job objects are Windows-only")
class KillJobTests(unittest.TestCase):
    def test_closing_the_job_kills_the_child(self):
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        job = procutil.kill_on_close(proc)
        self.assertIsNotNone(job.handle)
        self.assertIsNone(proc.poll())
        mem = procutil.memory_stats(proc)
        self.assertGreater(mem["resident"], 1 << 20)
        self.assertGreater(mem["private"], 0)
        self.assertGreater(procutil.total_ram() or 0, 1 << 30)
        job.close()
        self.assertIsNotNone(proc.wait(10))
        self.assertIsNone(procutil.memory_stats(proc))

    def test_cpu_snapshot_of_a_busy_child(self):
        proc = subprocess.Popen([sys.executable, "-c", "import time\nt=time.time()\nwhile time.time()-t<60: pass"],
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.addCleanup(proc.wait, 10)
        self.addCleanup(proc.kill)
        a = procutil.cpu_snapshot(proc)
        time.sleep(1.0)
        b = procutil.cpu_snapshot(proc)
        self.assertEqual(len(a), 4)
        self.assertGreater(b[1] - a[1], 0.5)          # all logical CPUs together
        self.assertGreater(b[2] - a[2], 0.3)          # the spinning child used about one CPU
        share = procutil.other_cpu_share(a, b)
        self.assertTrue(0.0 <= share <= 1.0)


class CpuShareTests(unittest.TestCase):
    def test_other_cpu_share(self):
        # 100 s of capacity; 50 s busy, of which the model used 35 s and this process 1 s
        self.assertAlmostEqual(procutil.other_cpu_share((10, 100, 5, 1), (60, 200, 40, 2)), 0.14)
        self.assertEqual(procutil.other_cpu_share((0, 0, 0, 0), (0, 0, 0, 0)), None)
        self.assertEqual(procutil.other_cpu_share(None, (1, 2, 3, 4)), None)
        self.assertEqual(procutil.other_cpu_share((0, 0, 0, 0), (5, 10, 9, 0)), 0.0)   # clamped


class RunEvalTests(unittest.TestCase):
    """run_eval with a stubbed worker and the fake llama-server."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="moeatlas-eval-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.runs = os.path.join(self.tmp, "runs")
        self.jobs, self.fail_on = [], {}   # model path -> exception of its worker
        self.log = os.path.join(self.tmp, "requests.jsonl")
        env = mock.patch.dict(os.environ, {"FAKE_SERVER_MODE": "ok", "FAKE_SERVER_LOG": self.log})
        env.start()
        self.addCleanup(env.stop)
        # the CPU share of other programs depends on the test machine: a busy one would mark rows
        # "disturbed" and measure their server stage again (CpuShareTests cover the real one)
        quiet = mock.patch.object(evaluate, "other_cpu_share", lambda a, b: 0.0)
        quiet.start()
        self.addCleanup(quiet.stop)
        for name in ("orig.gguf", "k4.gguf", "k2.gguf"):
            with open(os.path.join(self.tmp, name), "wb") as f:
                f.write(name.encode())

        def fake_worker(job, progress=None, cancel=None, report=None, **kw):
            self.jobs.append(job)
            if report:
                report({"stage": "load", "progress": 1.0})
                report({"stage": "run", "progress": 0.5, "tokens_done": 5, "tokens": 10})
            if cancel is not None and cancel.is_set():
                raise routing.MeasureCancelled()
            if job["model"] in self.fail_on:
                raise self.fail_on[job["model"]]
            worse = 1 + ("k4" in os.path.basename(job["model"]))   # the temp folder name is random
            n = len(job["texts"])
            per = [{"text": i, "nll": 10.0 * worse, "n": 10} for i in range(n)]
            # 5 blocks of 2 rows per text; the candidate's nll is worse in every block
            blocks = [[i, 2.0 * worse + 0.01 * b, 2, 0.0, 0] for i in range(n) for b in range(5)]
            kl = {"status": "saved", "n": 10 * n, "k": 32}
            if "kl_save" in job:
                with open(job["kl_save"], "wb") as f:
                    f.write(b"reference")
            if "kl_ref" in job:
                for p in per:
                    p.update(kl_sum=0.5 if p["text"] == 0 else 2.0, kl_bound_sum=0.4, agree=8, kl_n=10, cover_sum=9.0)
                blocks = [[b[0], b[1], 2, 0.1 if b[0] == 0 else 0.4, 2 if b[1] < 4.03 else 1] for b in blocks]
                kl = {"status": "ok", "kl": 0.1, "agree": 0.8, "n": 10 * n}
            return {"ok": True, "ppl": {"per_text": per, "blocks": blocks}, "kl": kl}

        for p in (mock.patch.object(routing, "find_backend", lambda: (self.tmp, "test engine")),
                  mock.patch.object(routing, "run_worker", fake_worker)):
            p.start()
            self.addCleanup(p.stop)

    def spec(self, **over):
        s = {"models": [{"path": os.path.join(self.tmp, "orig.gguf"), "label": "original"},
                        {"path": os.path.join(self.tmp, "k4.gguf"), "label": "k4"}],
             "texts": ["def f():\n    return 1\n"], "control": {"en": ["Plain prose."], "hu": ["More prose."]},
             "prompts": [{"prompt": "How much?", "expect": ["How much"]}, {"prompt": "Where?", "expect": ["Budapest"]}],
             "max_tokens": 32, "threads": 2}
        s.update(over)
        return s

    def run_eval(self, spec=None, **kw):
        return evaluate.run_eval(spec or self.spec(), server_cmd=FAKE_SERVER, runs_dir=kw.pop("runs_dir", self.runs), **kw)

    def requests(self):
        if not os.path.exists(self.log):
            return []
        with open(self.log, encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def test_full_run(self):
        steps, partial = [], []
        out = self.run_eval(progress=lambda st, f: steps.append((dict(st), f)), on_model=partial.append)
        self.assertEqual(out["engine"], "test engine")
        self.assertEqual(out["groups"], {"task": 1, "control_en": 1, "control_hu": 1})
        ref, cand = out["models"]
        self.assertTrue(ref["reference"])
        self.assertFalse(cand["reference"])
        self.assertIsNone(ref["cached"])
        self.assertAlmostEqual(ref["groups"]["task"]["ppl"], 2.7183, places=4)
        self.assertNotIn("kl", ref["groups"]["task"])
        self.assertNotIn("paired", ref)
        task = cand["groups"]["task"]
        self.assertAlmostEqual(task["ppl"], 7.3891, places=4)
        self.assertEqual((task["kl"], task["kl_bound"], task["agree"], task["cover"]), (0.05, 0.04, 0.8, 0.9))
        self.assertEqual(cand["groups"]["control_hu"]["kl"], 0.2)
        pt = cand["paired"]["task"]
        self.assertEqual(pt["blocks"], 5)
        self.assertTrue(pt["clear"])
        self.assertAlmostEqual(pt["dppl"], 171.828, places=2)   # e - 1
        self.assertEqual(cand["kl_status"], "ok")
        self.assertEqual((ref["passed"], ref["checked"], ref["undecided"]), (1, 2, 0))
        self.assertEqual(ref["speed"]["prompt_tps"], 50.0)
        self.assertEqual(ref["answer_tps"], None)                # answers shorter than 16 tokens
        self.assertIn("memory", ref)
        if os.name == "nt":
            self.assertGreater(ref["memory"]["private"], 0)
        # the original saves the reference data, the others read the same file
        self.assertIn("kl_save", self.jobs[0])
        self.assertEqual(self.jobs[1]["kl_ref"], self.jobs[0]["kl_save"])
        self.assertEqual(self.jobs[0]["texts"], ["def f():\n    return 1\n", "Plain prose.", "More prose."])
        fracs = [f for _, f in steps]
        self.assertEqual(fracs, sorted(fracs))
        self.assertEqual((fracs[0] >= 0, fracs[-1]), (True, 1.0))
        self.assertEqual({s["stage"] for s, _ in steps}, {"load", "ppl", "serve", "speed", "answers", "done"})
        self.assertTrue(all(isinstance(s["eta"], int) and s["eta"] >= 0 for s, _ in steps))
        self.assertEqual(steps[-1][0]["eta"], 0)
        # one partial record per finished model
        self.assertEqual([len(p["models"]) for p in partial], [1, 2])
        reqs = self.requests()
        per_model = ["/completion"] * (evaluate.PROBE_RUNS + 1) + ["/v1/chat/completions"] * 2   # + warm-up
        self.assertEqual([r["path"] for r in reqs], per_model * 2)
        chat = reqs[evaluate.PROBE_RUNS + 1]["body"]
        self.assertEqual((chat["temperature"], chat["max_tokens"], chat["cache_prompt"], chat["stream"]), (0, 32, False, True))
        self.assertEqual((chat["samplers"], chat["top_k"], chat["repeat_penalty"]), (["top_k"], 1, 1.0))
        self.assertEqual(chat["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(reqs[0]["body"]["prompt"], reqs[len(per_model)]["body"]["prompt"])  # same probe everywhere

    def test_second_run_reuses_cached_rows(self):
        first = self.run_eval()
        n_jobs, n_reqs = len(self.jobs), len(self.requests())
        second = self.run_eval()
        self.assertEqual((len(self.jobs), len(self.requests())), (n_jobs, n_reqs))   # nothing ran again
        self.assertTrue(all(m["cached"] for m in second["models"]))
        self.assertEqual(second["models"][1]["groups"], first["models"][1]["groups"])
        self.assertEqual(second["models"][1]["paired"], first["models"][1]["paired"])
        # a new candidate only runs itself
        spec = self.spec()
        spec["models"].append({"path": os.path.join(self.tmp, "k2.gguf"), "label": "k2"})
        third = self.run_eval(spec)
        self.assertEqual([j["model"] for j in self.jobs[n_jobs:]], [spec["models"][2]["path"]])
        self.assertEqual([m["cached"] is None for m in third["models"]], [False, False, True])

    def test_rerun_and_changed_files_run_again(self):
        self.run_eval()
        n = len(self.jobs)
        self.run_eval(self.spec(rerun=True))
        self.assertEqual(len(self.jobs), n + 2)
        # a changed candidate file is a new model
        path = os.path.join(self.tmp, "k4.gguf")
        with open(path, "ab") as f:
            f.write(b"more")
        self.run_eval()
        self.assertEqual([j["model"] for j in self.jobs[n + 2:]], [path])
        # other texts are another evaluation set
        self.run_eval(self.spec(texts=["different text"]))
        self.assertEqual(len(self.jobs), n + 5)

    def test_missing_reference_runs_the_original_again(self):
        self.run_eval()
        os.remove(self.jobs[0]["kl_save"])
        n = len(self.jobs)
        spec = self.spec()
        spec["models"].append({"path": os.path.join(self.tmp, "k2.gguf"), "label": "k2"})
        self.run_eval(spec)
        self.assertEqual([os.path.basename(j["model"]) for j in self.jobs[n:]], ["orig.gguf", "k2.gguf"])

    def test_seen_texts_get_their_own_groups(self):
        spec = self.spec(texts=["one", "two", "three"], seen=[1], control={})
        out = self.run_eval(spec)
        self.assertEqual(out["overlap"], {"seen": 1, "of": 3})
        g = out["models"][1]["groups"]
        self.assertEqual((g["task"]["texts"], g["task_new"]["texts"], g["task_seen"]["texts"]), (3, 2, 1))
        self.assertIn("task_new", out["models"][1]["paired"])
        # all seen: no split, the page warns instead
        out = self.run_eval(self.spec(seen=[0]))
        self.assertNotIn("task_new", out["groups"])
        self.assertEqual(out["overlap"], {"seen": 1, "of": 1})

    def test_failing_candidate_is_recorded_and_the_run_goes_on(self):
        spec = self.spec()
        spec["models"].append({"path": os.path.join(self.tmp, "k2.gguf"), "label": "k2"})
        self.fail_on[spec["models"][1]["path"]] = routing.RoutingError("Could not load the model: invalid file")
        out = self.run_eval(spec)
        self.assertEqual([m.get("error") for m in out["models"]], [None, "Could not load the model: invalid file", None])
        self.assertEqual(out["models"][1]["error_stage"], "ppl")
        self.assertIsNotNone(out["models"][2]["speed"])
        # the failed one is not cached: it runs again next time
        self.fail_on.clear()
        n = len(self.jobs)
        self.run_eval(spec)
        self.assertEqual([j["model"] for j in self.jobs[n:]], [spec["models"][1]["path"]])

    def test_a_broken_off_request_runs_the_server_stage_again(self):
        os.environ["FAKE_SERVER_MODE"] = "stall"          # every answer stalls after its first chunk
        with mock.patch.object(evaluate, "IDLE_TIMEOUT", 1):
            first = self.run_eval()
        self.assertTrue(all(a.get("retry") for m in first["models"] for a in m["answers"]))
        os.environ["FAKE_SERVER_MODE"] = "ok"
        n = len(self.jobs)
        second = self.run_eval()
        self.assertEqual(len(self.jobs), n)               # the perplexity part was kept
        for m in second["models"]:
            self.assertIsNone(m["cached"])                # the server stage ran again
            self.assertFalse(any(a.get("error") for a in m["answers"]))
            self.assertIsNotNone(m["groups"]["task"])
        self.assertIsNotNone(second["models"][1]["paired"]["task"])
        third = self.run_eval()
        self.assertEqual(len(self.jobs), n)
        self.assertTrue(all(m["cached"] for m in third["models"]))   # now all of it is reused

    def test_a_broken_off_speed_probe_runs_the_server_stage_again(self):
        os.environ["FAKE_SERVER_MODE"] = "probestall"     # the warm-up probe stalls
        with mock.patch.object(evaluate, "IDLE_TIMEOUT", 1):
            first = self.run_eval()
        self.assertTrue(all(m["speed"] is None and m["speed_error"] for m in first["models"]))
        os.environ["FAKE_SERVER_MODE"] = "ok"
        n = len(self.jobs)
        second = self.run_eval()
        self.assertEqual(len(self.jobs), n)
        self.assertTrue(all(m["speed"] and m["cached"] is None for m in second["models"]))
        third = self.run_eval()
        self.assertTrue(all(m["cached"] for m in third["models"]))

    def test_a_failed_refresh_of_the_original_keeps_its_stored_row(self):
        with mock.patch.object(evaluate, "other_cpu_share", lambda a, b: 0.5):
            self.run_eval()                                  # both rows stored as disturbed
        spec = self.spec()
        spec["models"].append({"path": os.path.join(self.tmp, "k2.gguf"), "label": "k2"})
        real = evaluate.LlamaServer.start

        def start(srv, timeout, progress=None):
            os.environ["FAKE_SERVER_MODE"] = "die" if srv.model.endswith("orig.gguf") else "ok"
            return real(srv, timeout, progress)
        n = len(self.jobs)
        with mock.patch.object(evaluate.LlamaServer, "start", start):
            out = self.run_eval(spec)
        self.assertEqual([j["model"] for j in self.jobs[n:]], [spec["models"][2]["path"]])
        ref, k4, k2 = out["models"]
        self.assertIn("llama-server", ref["refresh_error"])
        self.assertIsNotNone(ref["cached"])
        self.assertEqual(ref["speed"]["busy_other"], 0.5)    # the stored numbers are shown
        self.assertIsNone(k4["cached"])                      # k4's refresh worked
        self.assertIsNone(k2.get("error"))
        self.assertIsNotNone(k2["paired"]["task"])
        # the stored row of the original was kept: it is tried again next time
        os.environ["FAKE_SERVER_MODE"] = "ok"
        again = self.run_eval(spec)
        self.assertEqual(len(self.jobs), n + 1)
        self.assertEqual((again["models"][0]["cached"], again["models"][0].get("refresh_error")), (None, None))

    def test_a_refused_request_is_kept(self):
        # the server's own error answer comes back the same way: no reason to measure again
        spec = self.spec()
        spec["prompts"] = spec["prompts"] + [{"prompt": "TOOLONG", "expect": []}]
        first = self.run_eval(spec)
        self.assertEqual([m["failed_requests"] for m in first["models"]], [1, 1])
        n, before = len(self.jobs), len(self.requests())
        second = self.run_eval(spec)
        self.assertEqual((len(self.jobs), len(self.requests())), (n, before))
        self.assertTrue(all(m["cached"] for m in second["models"]))

    def test_a_disturbed_speed_probe_is_measured_again(self):
        with mock.patch.object(evaluate, "other_cpu_share", lambda a, b: 0.5):
            first = self.run_eval()
        self.assertEqual([m["speed"]["busy_other"] for m in first["models"]], [0.5, 0.5])
        n = len(self.jobs)
        with mock.patch.object(evaluate, "other_cpu_share", lambda a, b: 0.01):
            second = self.run_eval()
        self.assertEqual(len(self.jobs), n)               # perplexity from the stored rows
        self.assertEqual([m["speed"]["busy_other"] for m in second["models"]], [0.01, 0.01])
        self.assertTrue(all(m["cached"] is None for m in second["models"]))

    def test_server_failure_keeps_the_quality_numbers(self):
        calls = []
        real = evaluate.LlamaServer.start

        def start(srv, timeout, progress=None):
            calls.append(srv.model)
            os.environ["FAKE_SERVER_MODE"] = "die" if len(calls) == 2 else "ok"
            return real(srv, timeout, progress)
        with mock.patch.object(evaluate.LlamaServer, "start", start):
            out = self.run_eval()
        cand = out["models"][1]
        self.assertEqual(cand["error_stage"], "serve")
        self.assertIn("llama-server", cand["error"])
        self.assertIsNotNone(cand["groups"]["task"])         # measured before the server failed
        self.assertIsNotNone(cand["paired"]["task"])
        # next time only the server stage of that model runs again
        os.environ["FAKE_SERVER_MODE"] = "ok"
        n = len(self.jobs)
        again = self.run_eval()
        self.assertEqual(len(self.jobs), n)
        self.assertEqual((again["models"][0]["cached"] is not None, again["models"][1]["cached"]), (True, None))
        self.assertIsNone(again["models"][1].get("error"))
        self.assertIsNotNone(again["models"][1]["speed"])
        self.assertIsNotNone(again["models"][1]["paired"]["task"])

    def test_unexpected_candidate_error_is_contained(self):
        spec = self.spec()
        self.fail_on[spec["models"][1]["path"]] = KeyError("x")
        with mock.patch("traceback.print_exc"):
            out = self.run_eval(spec)
        self.assertEqual(out["models"][1]["error"], "Unexpected error: KeyError")

    def test_failing_original_stops_the_run(self):
        spec = self.spec()
        self.fail_on[spec["models"][0]["path"]] = routing.RoutingError("invalid")
        with self.assertRaises(routing.RoutingError) as cm:
            self.run_eval(spec)
        self.assertIn("Could not run the original model", str(cm.exception))
        self.assertEqual(len(self.jobs), 1)

    def test_changed_file_is_noticed(self):
        spec = self.spec()
        spec["models"][1]["fingerprint"] = [0, 0, 0, 0]   # not what is on disk now
        out = self.run_eval(spec)
        self.assertIn("changed", out["models"][1]["error"])

    def test_cancel(self):
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(evaluate.EvalCancelled):
            self.run_eval(cancel=cancel)

    def test_cancel_after_the_original_keeps_its_partial_row(self):
        cancel, partial = threading.Event(), []

        def on_model(rec):
            partial.append(rec)
            cancel.set()
        with self.assertRaises(evaluate.EvalCancelled):
            self.run_eval(cancel=cancel, on_model=on_model)
        self.assertEqual(len(partial), 1)
        self.assertTrue(partial[0]["models"][0]["reference"])

    def test_no_prompts_no_control(self):
        out = self.run_eval(self.spec(prompts=[], control={}))
        self.assertEqual(out["groups"], {"task": 1})
        for m in out["models"]:
            self.assertEqual(m["answers"], [])
            self.assertNotIn("passed", m)

    def test_temporary_folder_when_no_cache_folder(self):
        with mock.patch.object(evaluate, "runs_root", lambda: os.path.join(self.tmp, "nope")), \
                mock.patch("os.makedirs", side_effect=OSError("no")):
            out = evaluate.run_eval(self.spec(), server_cmd=FAKE_SERVER)
        self.assertEqual(len(out["models"]), 2)
        self.assertFalse(os.path.exists(self.jobs[0]["kl_save"]))   # temp folder removed

    def test_old_evaluation_sets_are_evicted(self):
        base = os.path.join(self.tmp, "root")
        os.makedirs(os.path.join(base, "not-ours"))             # never touched
        for k in range(evaluate.MAX_RUN_DIRS + 2):
            self.run_eval(self.spec(texts=[f"text {k}"]), runs_dir=base)
            time.sleep(0.02)
        names = sorted(os.listdir(base))
        self.assertIn("not-ours", names)
        self.assertEqual(len(names), evaluate.MAX_RUN_DIRS + 1)

    def test_server_crash_on_candidate_is_its_error(self):
        spec = self.spec()
        calls = []
        real = evaluate.LlamaServer.start

        def start(srv, timeout, progress=None):
            calls.append(srv.model)
            os.environ["FAKE_SERVER_MODE"] = "crash" if len(calls) == 2 else "ok"
            return real(srv, timeout, progress)
        with mock.patch.object(evaluate.LlamaServer, "start", start):
            out = self.run_eval(spec)
        self.assertIsNone(out["models"][0]["error"])
        self.assertIn("llama-server", out["models"][1]["error"])


@unittest.skipUnless(os.environ.get("MOEATLAS_TEST_GGUF"), "set MOEATLAS_TEST_GGUF to a small MoE GGUF")
class RealEvalTests(unittest.TestCase):
    def test_model_against_itself(self):
        try:
            routing.find_backend()
        except routing.RoutingError as e:
            self.skipTest(str(e))
        path = os.environ["MOEATLAS_TEST_GGUF"]
        spec = {"models": [{"path": path, "label": "a"}, {"path": path, "label": "b"}],
                "texts": ["def add(a, b):\n    return a + b\n\nprint(add(2, 3))\n" * 20],
                "control": {"en": evaluate.CONTROL_EN[:1]}, "rerun": True,
                "prompts": [{"prompt": "What is 2 + 3? Answer with the number only.", "expect": ["5"]}],
                "max_tokens": 16}
        out = evaluate.run_eval(spec)
        a, b = out["models"]
        self.assertEqual(b["kl_status"], "ok")
        self.assertLess(b["groups"]["task"]["kl"], 1e-4)
        self.assertEqual(b["groups"]["task"]["agree"], 1.0)
        self.assertAlmostEqual(a["groups"]["task"]["ppl"], b["groups"]["task"]["ppl"], places=3)
        self.assertFalse(b["paired"]["task"]["clear"])
        self.assertEqual(a["answers"][0]["content"], b["answers"][0]["content"])
        self.assertGreater(a["speed"]["gen_tps"], 0)
        self.assertGreater(a["memory"]["resident"], 1 << 28)


if __name__ == "__main__":
    unittest.main()
