"""Tests for moeatlas.curve: llama-perplexity log parsing (b12966 printf formats), results.json
building and validation. Fixtures are written with the same printf formats as
tools/perplexity/perplexity.cpp."""
import json
import math
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from moeatlas import curve  # noqa: E402

PM = "±"
NOISE = (
    "build: 12966 (5f0e1d2c) with cc (Ubuntu 13.3.0) 13.3.0 for x86_64-linux-gnu\n"
    "llama_model_loader: loaded meta data with 61 key-value pairs and 1809 tensors from "
    "models/UD-IQ1_S/GLM-5.3-UD-IQ1_S-00001-of-00006.gguf (version GGUF V3 (latest))\n"
    "\x1b[32mload_tensors:\x1b[0m offloaded 79/79 layers to GPU\n"
    "llama_context: n_ctx         = 2048\n"
    "system_info: n_threads = 32 (n_threads_batch = 32) / 64 | CUDA : ARCHS = 860 | USE_GRAPHS = 1 |\n"
)


def base_log(chunks=4, ctx=512, final=True, ppl="6.1234", err="0.05123", stop_after=None):
    out = NOISE + "perplexity: tokenizing the input ..\nperplexity: tokenization took 12.345 ms\n"
    out += f"perplexity: calculating perplexity over {chunks} chunks, n_ctx={ctx}, batch_size=2048, n_seq=4\n"
    out += "perplexity: 12.34 seconds per pass - ETA 0.82 minutes\n"
    n = chunks if stop_after is None else stop_after
    out += "".join("[%d]%.4lf," % (c, 6.0 + c / 100) for c in range(1, n + 1))
    if final:
        out += f"\nFinal estimate: PPL = {ppl} +/- {err}\n\nllama_perf_context_print:        load time =   81234.56 ms\n"
    return out


def chunk_row(c, kld=0.0123, top=95.123, pm=PM):
    return ("%4d" % c + "    %9.4lf %s %9.4lf" % (6.2, pm, 0.31) + "    %10.5lf %s %10.5lf" % (0.01234, pm, 0.004)
            + "    %10.5lf %s %10.5lf" % (kld, pm, 0.0011) + "    %6.3lf %s %6.3lf %%" % (3.21, pm, 0.12)
            + "    %6.3lf %s %6.3lf %%" % (top, pm, 0.45))


def kld_log(chunks=4, ctx=512, rows=None, stats=True, cut_at=None, pm=PM, kld="0.012345", top="95.1234",
            failure=None):
    out = NOISE
    if failure:
        return out + failure + "\n"
    out += f"kl_divergence: computing over {chunks} chunks, n_ctx={ctx}, batch_size=2048, n_seq=4\n"
    out += "kl_divergence: 13.10 seconds per pass - ETA 0.87 minutes\n\n"
    out += ("chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              "
            "Δp RMS            Same top p\n")
    for c in range(1, (chunks if rows is None else rows) + 1):
        out += chunk_row(c, pm=pm) + "\n"
    if not stats:
        return out
    lines = [
        "",
        "====== Perplexity statistics ======",
        "Mean PPL(Q)                   : %10.6lf %s %10.6lf" % (6.312345, pm, 0.052345),
        "Mean PPL(base)                : %10.6lf %s %10.6lf" % (6.123400, pm, 0.051230),
        "Cor(ln(PPL(Q)), ln(PPL(base))): %6.2f%%" % 99.12,
        "Mean ln(PPL(Q)/PPL(base))     : %10.6lf %s %10.6lf" % (0.030381, pm, 0.001234),
        "Mean PPL(Q)/PPL(base)         : %10.6lf %s %10.6lf" % (1.030847, pm, 0.001272),
        "Mean PPL(Q)-PPL(base)         : %10.6lf %s %10.6lf" % (0.188945, pm, 0.007812),
        "",
        "====== KL divergence statistics ======",
        "Mean    KLD: %10s %s %10.6lf" % (kld, pm, 0.000412),
        "Maximum KLD: %10.6f" % 3.123456,
        "99.9%%   KLD: %10.6f" % 1.234567,
        "99.0%%   KLD: %10.6f" % 0.212345,
        "95.0%%   KLD: %10.6f" % 0.051234,
        "90.0%%   KLD: %10.6f" % 0.025123,
        "Median  KLD: %10.6f" % 0.004123,
        "10.0%%   KLD: %10.6f" % 0.000012,
        " 5.0%%   KLD: %10.6f" % 0.000004,
        " 1.0%%   KLD: %10.6f" % 0.000000,
        " 0.1%%   KLD: %10.6f" % -0.000001,
        "Minimum KLD: %10.6f" % -0.000004,
        "",
        "====== Token probability statistics ======",
        "Mean    Δp: %6.3lf %s %5.3lf %%" % (-0.512, pm, 0.023),
        "Maximum Δp: %6.3lf%%" % 61.234,
        "99.9%%   Δp: %6.3lf%%" % 32.123,
        "Median  Δp: %6.3lf%%" % 0.001,
        "Minimum Δp: %6.3lf%%" % -71.234,
        "RMS Δp    : %6.3lf %s %5.3lf %%" % (4.321, pm, 0.098),
        "Same top p: %6s %s %5.3lf %%" % (top, pm, 0.123),
        "",
        "llama_perf_context_print:        load time =   81234.56 ms",
    ]
    text = out + "\n".join(lines) + "\n"
    if cut_at is not None:
        text = text[:text.index(cut_at)]
    return text


class ParseBaseLogTests(unittest.TestCase):

    def test_complete(self):
        r = curve.parse_base_log(base_log())
        self.assertEqual(r, {"ppl": 6.1234, "ppl_err": 0.05123, "chunks": 4, "ctx": 512, "tokens": 2048,
                             "chunks_done": 4, "error": None})

    def test_bytes_crlf_and_carriage_returns(self):
        text = base_log().replace("\n", "\r\n").replace("[2]", "\r[2]")
        r = curve.parse_base_log(text.encode("utf-8") + b"\xff\xfe")
        self.assertEqual((r["ppl"], r["chunks_done"], r["error"]), (6.1234, 4, None))

    def test_nan(self):
        r = curve.parse_base_log(base_log(ppl="nan", err="nan"))
        self.assertIsNone(r["ppl"])
        self.assertIn("not finite", r["error"])
        r = curve.parse_base_log(base_log(ppl="inf", err="-nan"))
        self.assertIsNone(r["ppl"])

    def test_half_way(self):
        r = curve.parse_base_log(base_log(chunks=40, final=False, stop_after=17))
        self.assertIsNone(r["ppl"])
        self.assertEqual((r["chunks"], r["chunks_done"]), (40, 17))
        self.assertIn("chunk 17", r["error"])

    def test_failures(self):
        text = NOISE + ("perplexity: tokenizing the input ..\n"
                        "perplexity: you need at least 1024 tokens to evaluate perplexity with a context of 512\n"
                        "perplexity: the data file you provided tokenizes to only 800 tokens\n")
        r = curve.parse_base_log(text)
        self.assertIn("at least 1024 tokens", r["error"])
        r = curve.parse_base_log(NOISE + "llama_model_load: error loading model: tensor data is not within bounds\n")
        self.assertIn("load the model", r["error"])
        r = curve.parse_base_log(NOISE + "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9000 MiB on device 0: "
                                 "cudaMalloc failed: out of memory\n")
        self.assertIn("memory", r["error"])
        self.assertIn("Final estimate", curve.parse_base_log("")["error"])

    def test_last_values_win(self):
        r = curve.parse_base_log(base_log(ppl="9.0000") + base_log(chunks=8, ppl="7.5000"))
        self.assertEqual((r["ppl"], r["chunks"]), (7.5, 8))


class ParseKldLogTests(unittest.TestCase):

    def test_complete(self):
        r = curve.parse_kld_log(kld_log())
        self.assertIsNone(r["error"])
        self.assertEqual((r["chunks"], r["ctx"], r["chunks_done"]), (4, 512, 4))
        self.assertAlmostEqual(r["kld_mean"], 0.012345)
        self.assertAlmostEqual(r["kld_err"], 0.000412)
        self.assertAlmostEqual(r["kld_median"], 0.004123)
        self.assertAlmostEqual(r["kld_p99"], 0.212345)
        self.assertAlmostEqual(r["kld_p999"], 1.234567)
        self.assertAlmostEqual(r["kld_p95"], 0.051234)
        self.assertAlmostEqual(r["kld_p90"], 0.025123)
        self.assertAlmostEqual(r["kld_max"], 3.123456)
        self.assertAlmostEqual(r["kld_min"], -0.000004)
        self.assertAlmostEqual(r["top1"], 0.951234)
        self.assertAlmostEqual(r["top1_err"], 0.00123)
        self.assertAlmostEqual(r["ppl"], 6.312345)
        self.assertAlmostEqual(r["ppl_err"], 0.052345)
        self.assertAlmostEqual(r["ppl_base"], 6.1234)
        self.assertAlmostEqual(r["ppl_ratio"], 1.030847)
        self.assertAlmostEqual(r["ppl_ratio_err"], 0.001272)
        self.assertAlmostEqual(r["ln_ratio"], 0.030381)
        self.assertAlmostEqual(r["ppl_diff"], 0.188945)
        self.assertAlmostEqual(r["dp_mean"], -0.00512)
        self.assertAlmostEqual(r["dp_rms"], 0.04321)

    def test_other_plus_minus_spellings(self):
        for pm in ("+/-", "Â±", "�", "��"):
            with self.subTest(pm=pm):
                r = curve.parse_kld_log(kld_log(pm=pm))
                self.assertIsNone(r["error"])
                self.assertAlmostEqual(r["kld_mean"], 0.012345)
                self.assertEqual(r["chunks_done"], 4)
        raw = kld_log().encode("utf-8")
        self.assertIsNone(curve.parse_kld_log(raw)["error"])
        self.assertIsNone(curve.parse_kld_log(raw.decode("utf-8").encode("cp1252", "replace"))["error"])

    def test_nan_mean(self):
        r = curve.parse_kld_log(kld_log(kld="nan"))
        self.assertIsNone(r["kld_mean"])
        self.assertIn("mean KL", r["error"])
        r = curve.parse_kld_log(kld_log(top="-nan"))     # the KLD is still usable: only top1 is null
        self.assertIsNone(r["top1"])
        self.assertIsNone(r["error"])

    def test_truncated_final_block(self):
        r = curve.parse_kld_log(kld_log(cut_at="Median  KLD"))
        self.assertAlmostEqual(r["kld_mean"], 0.012345)
        self.assertIn("incomplete", r["error"])

    def test_half_way(self):
        r = curve.parse_kld_log(kld_log(chunks=40, rows=13, stats=False))
        self.assertEqual((r["chunks"], r["chunks_done"]), (40, 13))
        self.assertIsNone(r["kld_mean"])
        self.assertIn("chunk 13", r["error"])

    def test_too_few_tokens(self):
        r = curve.parse_kld_log(kld_log(chunks=1, rows=1, stats=False, ctx=128))
        self.assertIn("at least 100", r["error"])

    def test_failures(self):
        cases = [
            ("kl_divergence: work/base.kld has been computed with 512, while the current context is 1024",
             "ctx 512, current 1024"),
            ("kl_divergence: inconsistent vocabulary", "vocabularies"),
            ("kl_divergence: work/base.kld does not look like a file containing log-probabilities", "corrupt"),
            ("kl_divergence: failed reading log-probs for chunk 12", "Could not read the reference file"),
            ("llama_init_from_model: failed to create context", "create the context"),
        ]
        for line, msg in cases:
            with self.subTest(msg=msg):
                self.assertIn(msg, curve.parse_kld_log(kld_log(failure=line))["error"])
        self.assertIn("no final result", curve.parse_kld_log(NOISE)["error"])

    def test_row_regex_ignores_noise(self):
        r = curve.parse_kld_log(NOISE + "  12    1.0 2.0 3.0\nprint_info: n_expert = 256\n")
        self.assertIsNone(r["chunks_done"])


class BuildResultsTests(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="moeatlas-curve-")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def write(self, name, text):
        with open(os.path.join(self.dir, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)

    def test_full_folder(self):
        self.write("base.log", base_log(chunks=40, ctx=512))
        self.write("time-base.txt", "812\n")
        self.write("imatrix.log", NOISE + "compute_imatrix: computing over 100 chunks, n_ctx=512, batch_size=2048, "
                   "n_seq=4\n[1]5.0,[2]5.1,\n")
        self.write("kld-task-k128.log", kld_log(chunks=40))
        self.write("time-kld-task-k128.txt", "640")
        self.write("kld-task-k64.log", kld_log(chunks=40, kld="0.051234"))
        self.write("kld-blind-k64.log", kld_log(chunks=40, rows=7, stats=False))
        self.write("kld-verify-k64.log", kld_log(chunks=40, kld="0.051234"))
        self.write("kld-BAD-k1.log", kld_log())
        self.write("kld-task-k0.log", kld_log())
        self.write("notes.txt", "x")
        meta = {"model": {"repo": "unsloth/GLM-5.3-GGUF", "files": ["a-00001-of-00002.gguf", "a-00002-of-00002.gguf"],
                          "arch": "glm-dsa", "n_experts": 256, "top_k": 8, "size": 216700000000, "label": "x" * 400,
                          "unknown": 1},
                "settings": {"virtual": True, "llama_build": "version: 12966 (5f0e1d2c)", "ngl": "auto",
                             "series": ["task", "general", "blind"], "ks": [128, 64]},
                "machine": {"gpu": "2x NVIDIA A40", "ram_gb": 1007, "cpus": 64},
                "notes": ["relative to the quantized model"],
                "expected": [["task", 128], ["task", 64], ["general", 128], ["blind", 64], ["verify", 64],
                             {"series": "general", "k": 64}, ["Bad", 3], "junk"]}
        doc = curve.build_results(self.dir, meta)
        self.assertEqual(doc, curve.validate_results(json.loads(json.dumps(doc))))
        keys = [(p["series"], p["k"]) for p in doc["points"]]
        self.assertEqual(keys, [("task", 128), ("task", 64), ("general", 128), ("general", 64), ("blind", 64),
                                ("verify", 64)])
        pts = {(p["series"], p["k"]): p for p in doc["points"]}
        t = pts[("task", 128)]
        self.assertAlmostEqual(t["kld_mean"], 0.012345)
        self.assertAlmostEqual(t["top1"], 0.951234)
        self.assertEqual((t["seconds"], t["chunks"], t["log"], t["virtual"]), (640, 40, "kld-task-k128.log", True))
        self.assertNotIn("error", t)
        self.assertIsNone(pts[("task", 64)]["seconds"])
        self.assertFalse(pts[("verify", 64)]["virtual"])
        self.assertIn("chunk 7", pts[("blind", 64)]["error"])
        self.assertEqual(pts[("blind", 64)]["chunks"], 7)
        for k in (("general", 128), ("general", 64)):
            self.assertIn("has no run log", pts[k]["error"])
            self.assertIsNone(pts[k]["kld_mean"])
        self.assertEqual(doc["base"], {"ppl": 6.1234, "ppl_err": 0.05123, "seconds": 812, "chunks": 40})
        s = doc["settings"]
        self.assertEqual((s["ctx"], s["eval_chunks"], s["eval_tokens"], s["calib_tokens"]), (512, 40, 20480, 51200))
        self.assertEqual(len(doc["model"]["label"]), curve.MAX_STR)
        self.assertNotIn("unknown", doc["model"])
        self.assertEqual(doc["machine"]["cpus"], 64)
        self.assertEqual(doc["notes"][0], "relative to the quantized model")
        self.assertTrue(any("Points pending: 2" in n for n in doc["notes"]))
        self.assertTrue(any("Incomplete points: 1" in n for n in doc["notes"]))

    def test_empty_folder(self):
        doc = curve.build_results(self.dir)
        self.assertEqual(doc["points"], [])
        self.assertIn("base.log", doc["base"]["error"])
        self.assertIsNone(doc["base"]["ppl"])
        doc = curve.build_results(os.path.join(self.dir, "missing"), {"expected": [["task", 4]]})
        self.assertEqual(len(doc["points"]), 1)

    def test_settings_from_meta_win(self):
        self.write("base.log", base_log(chunks=40, ctx=512))
        doc = curve.build_results(self.dir, {"settings": {"ctx": 1024, "eval_tokens": 99}})
        self.assertEqual((doc["settings"]["ctx"], doc["settings"]["eval_tokens"]), (1024, 99))


class ValidateResultsTests(unittest.TestCase):

    def doc(self, **over):
        d = {"format": curve.FORMAT, "created": "2026-12-04 10:00:00", "model": {"repo": "a/b"},
             "settings": {"ctx": 512, "ngl": 99}, "machine": {}, "base": {"ppl": 6.1},
             "points": [{"series": "task", "k": 128, "kld_mean": 0.01, "top1": 0.95, "virtual": True,
                         "extra": "dropped"}],
             "notes": []}
        d.update(over)
        return d

    def test_normalizes(self):
        out = curve.validate_results(self.doc(points=[{"series": "task", "k": 64.0, "kld_mean": 1, "extra": 1}]))
        self.assertEqual(out["points"], [{"series": "task", "k": 64, "kld_mean": 1}])
        self.assertEqual(out["settings"]["ngl"], "99")
        self.assertEqual(curve.validate_results({"format": curve.FORMAT})["points"], [])

    def test_errors(self):
        long = "x" * (curve.MAX_STR + 1)
        cases = [
            ("expected an object", None),
            ({"format": "other"}, "format"),
            (self.doc(points="x"), "expected a list"),
            (self.doc(points=[{"series": "task", "k": 4}, {"series": "task", "k": 4}]), "duplicate"),
            (self.doc(points=[{"series": "Task", "k": 4}]), "series name"),
            (self.doc(points=[{"series": "task", "k": 0}]), "K"),
            (self.doc(points=[{"series": "task", "k": 2.5}]), "K"),
            (self.doc(points=[{"series": "task", "k": True}]), "K"),
            (self.doc(points=[{"series": "task", "k": 4, "kld_mean": float("nan")}]), "finite"),
            (self.doc(points=[{"series": "task", "k": 4, "kld_mean": "0.1"}]), "expected a number"),
            (self.doc(points=[{"series": "task", "k": 4, "top1": 95.1}]), "top-1"),
            (self.doc(points=[{"series": "task", "k": 4, "virtual": 1}]), "boolean"),
            (self.doc(points=[{"series": "task", "k": 4, "log": long}]), "too long"),
            (self.doc(points=[{"series": "task", "k": k} for k in range(1, curve.MAX_POINTS + 2)]), "too many"),
            (self.doc(model={"repo": long}), "too long"),
            (self.doc(model="x"), "expected an object"),
            (self.doc(settings={"ks": [1, "2"]}), "expected a number"),
            (self.doc(base={"ppl": float("inf")}), "finite"),
            (self.doc(notes=[long]), "too long"),
            (self.doc(notes="x"), "invalid list"),
        ]
        for doc, msg in cases:
            with self.subTest(msg=msg):
                with self.assertRaises(ValueError) as cm:
                    curve.validate_results(doc)
                if msg:
                    self.assertIn(msg, str(cm.exception))

    def test_load_json(self):
        d = tempfile.mkdtemp(prefix="moeatlas-curve-")
        try:
            p = os.path.join(d, "r.json")
            with open(p, "wb") as f:
                f.write(b"\xef\xbb\xbf" + json.dumps(self.doc()).encode("utf-8"))
            self.assertEqual(curve.load_json(p)["format"], curve.FORMAT)
            with open(p, "wb") as f:
                f.write(b"{bad")
            with self.assertRaises(ValueError):
                curve.load_json(p)
        finally:
            shutil.rmtree(d, ignore_errors=True)


class PrintfFormatTests(unittest.TestCase):
    """The fixtures above must look like real llama-perplexity output."""

    def test_row_layout(self):
        row = chunk_row(12)
        self.assertEqual(row[:4], "  12")
        self.assertEqual(row.count(PM), 5)
        self.assertTrue(math.isclose(float(row.split()[1]), 6.2))


if __name__ == "__main__":
    unittest.main()
