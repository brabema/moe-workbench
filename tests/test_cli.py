"""Tests for the headless command line (python3 -m moeatlas) on synthetic GGUF files."""
import ast
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import gguf_build as gb  # noqa: E402
import imatrix_build as ib  # noqa: E402
import split_build as sb  # noqa: E402
import test_curve as tc  # noqa: E402
from moeatlas import cli, ranking  # noqa: E402

E, TOP_K, LAYERS = 8, 2, (1, 2, 3)
GLM_USAGE = os.environ.get("MOEATLAS_IMATRIX_USAGE", os.path.join(
    tempfile.gettempdir(), "claude", "3eba585f08250363", "d2928700-f50e-4768-90ec-619d9f3f47c8",
    "scratchpad", "m5", "glm53_imatrix_usage.json"))   # imatrix -o of the real Unsloth GLM-5.3 imatrix
# what the headless CLI imports: stdlib only and Python >= 3.10, so it runs on any machine
CLI_MODULES = ("__init__", "__main__", "cli", "curve", "ranking", "gguf_reader", "prune", "imatrix", "mask",
               "remote")


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = cli.main([str(a) for a in argv])
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), err.getvalue()


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def lowest(counts, K):
    """Expert ids removed when keeping the K highest counts (ties: lower id kept)."""
    order = sorted(range(len(counts)), key=lambda e: (-counts[e], e))
    return sorted(order[K:])


class CliTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="moeatlas-cli-")
        kvs, ts = gb.moe_model(n_layers=4, n_experts=E, top_k=TOP_K,
                                 extra_kvs=[("testmoe.expert_gating_func", gb.U32, 2)])
        cls.kvs, cls.ts = kvs, ts
        cls.model = os.path.join(cls.tmp, "Tiny.gguf")
        gb.write(cls.model, kvs, ts)
        split_dir = os.path.join(cls.tmp, "split")
        os.makedirs(split_dir)
        cls.parts, _ = sb.write_split(split_dir, "Split", kvs, ts, n_parts=3)
        cls.imx = os.path.join(cls.tmp, "task.imatrix.gguf")
        data, cls.imx_expect = ib.build(layers=LAYERS, n_experts=E)
        with open(cls.imx, "wb") as f:
            f.write(data)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def p(self, name):
        return os.path.join(self.tmp, name)

    def write_json(self, name, obj):
        with open(self.p(name), "w", encoding="utf-8") as f:
            json.dump(obj, f)
        return self.p(name)

    def read_json(self, name):
        with open(self.p(name), encoding="utf-8") as f:
            return json.load(f)

    # ------------------------------------------------------------ info

    def test_info_json(self):
        code, out, err = run_cli("info", self.model, "--json")
        self.assertEqual(code, 0, err)
        info = json.loads(out)
        self.assertEqual((info["arch"], info["n_experts"], info["top_k"]), ("testmoe", E, TOP_K))
        self.assertEqual(info["expert_layers"], {"1": 8, "2": 8, "3": 8})
        self.assertTrue(info["bias_routed"])
        self.assertEqual(info["bias_layers"], 3)
        self.assertFalse(info["masked"])
        self.assertEqual([p["name"] for p in info["parts"]], ["Tiny.gguf"])
        self.assertEqual(info["size"], os.path.getsize(self.model))
        self.assertIsNone(info["imatrix"])

    def test_info_text(self):
        code, out, _ = run_cli("info", self.model)
        self.assertEqual(code, 0)
        self.assertIn("experts: 8", out)
        self.assertIn("expert layers: 3 (1–3)", out.replace("-", "–"))
        self.assertIn("virtual pruning is supported", out)

    def test_info_split_from_any_part(self):
        for part in self.parts:
            code, out, err = run_cli("info", part, "--json")
            self.assertEqual(code, 0, err)
            info = json.loads(out)
            self.assertEqual(len(info["parts"]), 3)
            self.assertEqual(info["file"], os.path.basename(self.parts[0]))
            self.assertEqual(info["size"], sum(os.path.getsize(p) for p in self.parts))
            self.assertEqual(info["expert_layers"], {"1": 8, "2": 8, "3": 8})

    def test_info_quantize_imatrix_metadata(self):
        kvs = self.kvs + [("quantize.imatrix.file", gb.STRING, "imatrix_unsloth.gguf"),
                          ("quantize.imatrix.dataset", gb.STRING, "unsloth_calibration.txt"),
                          ("quantize.imatrix.chunks_count", gb.U32, 720)]
        path = self.p("withimx.gguf")
        gb.write(path, kvs, self.ts)
        code, out, _ = run_cli("info", path, "--json")
        self.assertEqual(json.loads(out)["imatrix"], {"file": "imatrix_unsloth.gguf",
                                                      "dataset": "unsloth_calibration.txt", "chunks": 720})

    def test_info_errors(self):
        d = tempfile.mkdtemp(dir=self.tmp)
        shutil.copyfile(self.parts[0], os.path.join(d, os.path.basename(self.parts[0])))
        code, _, err = run_cli("info", os.path.join(d, os.path.basename(self.parts[0])))
        self.assertEqual(code, 1)
        self.assertIn("Missing GGUF shard", err)
        bad = self.p("bad.gguf")
        with open(bad, "wb") as f:
            f.write(b"NOPE" + b"\0" * 64)
        code, _, err = run_cli("info", bad)
        self.assertEqual(code, 1)
        self.assertTrue(err.startswith("Error: "))
        self.assertNotIn("Traceback", err)
        code, _, err = run_cli("info", self.p("missing.gguf"))
        self.assertEqual(code, 1)
        self.assertIn("File not found", err)

    # ------------------------------------------------------------ imatrix / plan

    def test_imatrix_command(self):
        code, out, err = run_cli("imatrix", self.imx, "-o", self.p("usage.json"))
        self.assertEqual(code, 0, err)
        self.assertIn("expert layers: 3", out)
        usage = self.read_json("usage.json")
        self.assertEqual(usage["format"], "gguf-imatrix")
        self.assertEqual(usage["n_experts"], E)
        self.assertEqual(usage["layers"]["1"]["count"], self.imx_expect["count"][1])

    def test_plan_from_imatrix(self):
        code, _, err = run_cli("plan", "--model", self.model, "--from", self.imx, "--keep", 6, "-o", self.p("t6.json"))
        self.assertEqual(code, 0, err)
        plan = self.read_json("t6.json")
        self.assertEqual(plan["format"], "moeatlas-plan/1")
        self.assertEqual((plan["source"], plan["n_experts"], plan["n_keep"], plan["metric"]), ("Tiny.gguf", E, 6, "freq"))
        self.assertIn("task.imatrix.gguf", plan["from"])
        for L in LAYERS:
            self.assertEqual(plan["remove"][str(L)], lowest(self.imx_expect["count"][L], 6))
        self.assertIn("Plan: K=6 / 8", err)

    def test_plan_from_usage_json_equals_imatrix(self):
        run_cli("imatrix", self.imx, "-o", self.p("usage2.json"))
        a = run_cli("plan", "--model", self.model, "--from", self.imx, "--keep", 4, "-o", self.p("a.json"))
        b = run_cli("plan", "--model", self.model, "--from", self.p("usage2.json"), "--keep", 4, "-o", self.p("b.json"))
        self.assertEqual((a[0], b[0]), (0, 0), b[2])
        self.assertEqual(self.read_json("a.json")["remove"], self.read_json("b.json")["remove"])

    def test_plan_act_metric(self):
        code, _, err = run_cli("plan", "--model", self.model, "--from", self.imx, "--keep", 4, "--metric", "act",
                               "-o", self.p("act.json"))
        self.assertEqual(code, 0, err)
        plan = self.read_json("act.json")
        self.assertEqual(plan["metric"], "act")
        for L in LAYERS:
            c, a = self.imx_expect["count"][L], self.imx_expect["act"][L]
            self.assertEqual(plan["remove"][str(L)], lowest([x / n if n else 0.0 for x, n in zip(a, c)], 4))

    def test_plan_from_measurement_and_record(self):
        layers = {str(L): {"count": [10 + ((e * 3 + L) % E) for e in range(E)],
                           "reap": [float(e) for e in range(E)]} for L in LAYERS}
        bare = self.write_json("meas.json", {"layers": layers, "tokens": 100})
        record = self.write_json("rec.json", {"key": "x", "result": {"layers": layers}})
        for src in (bare, record):
            code, _, err = run_cli("plan", "--model", self.model, "--from", src, "--keep", 5, "-o", self.p("m.json"))
            self.assertEqual(code, 0, err)
            plan = self.read_json("m.json")
            for L in LAYERS:
                self.assertEqual(plan["remove"][str(L)], lowest(layers[str(L)]["count"], 5))
        code, _, err = run_cli("plan", "--model", self.model, "--from", bare, "--keep", 5, "--metric", "reap",
                               "-o", self.p("r.json"))
        self.assertEqual(code, 0, err)
        self.assertEqual(self.read_json("r.json")["remove"]["1"], lowest(
            [r / c for r, c in zip(layers["1"]["reap"], layers["1"]["count"])], 5))

    def nextn_model(self, name, n_layers=4, nextn=1):
        """A model whose last `nextn` blocks are NextN/MTP blocks (expert layers 1..n_layers-1)."""
        path = self.p(name)
        if not os.path.exists(path):
            kvs, ts = gb.moe_model(n_layers=n_layers, n_experts=E, top_k=TOP_K,
                                   extra_kvs=[("testmoe.nextn_predict_layers", gb.U32, nextn)])
            gb.write(path, kvs, ts)
        return path

    def imatrix_file(self, name, layers):
        path = self.p(name)
        with open(path, "wb") as f:
            f.write(ib.build(layers=layers, n_experts=E)[0])
        return path

    def test_plan_partial_measurement_is_refused_except_nextn(self):
        # A measurement without data for a trunk layer would prune that layer blind (lowest ids).
        src = self.write_json("part.json", {"layers": {"1": {"count": [float(e) for e in range(E)]}}})
        code, _, err = run_cli("plan", "--model", self.model, "--from", src, "--keep", 6, "-o", self.p("pp.json"))
        self.assertEqual(code, 1, err)
        self.assertIn("The measurement is missing 2 expert layers (2–3)", err)
        self.assertFalse(os.path.exists(self.p("pp.json")))
        # only the NextN block (the last nextn_predict_layers of block_count) may lack data
        src = self.write_json("part12.json", {"layers": {str(L): {"count": [float(e) for e in range(E)]}
                                                          for L in (1, 2)}})
        code, _, err = run_cli("plan", "--model", self.nextn_model("nextn4.gguf"), "--from", src, "--keep", 6,
                               "-o", self.p("pn.json"))
        self.assertEqual(code, 0, err)
        self.assertEqual(self.read_json("pn.json")["remove"], {"1": [0, 1], "2": [0, 1], "3": [6, 7]})

    def test_plan_imatrix_must_cover_every_trunk_layer(self):
        # The review's case: an imatrix of layers 1..3 for a model with MoE layers 1..6 and NextN 7.
        model = self.nextn_model("nextn8.gguf", n_layers=8)
        self.assertEqual(cli.nextn_layers(cli.load_model(model)), {7})
        out = self.p("cov.json")
        short = self.imatrix_file("imx123.gguf", (1, 2, 3))
        code, _, err = run_cli("plan", "--model", model, "--from", short, "--keep", 4, "-o", out)
        self.assertEqual(code, 1, err)
        self.assertIn("The imatrix is missing 3 expert layers (4–6). It was created for a different model.", err)
        self.assertNotIn("Traceback", err)
        self.assertFalse(os.path.exists(out))
        # its usage JSON (imatrix -o) gets the same check
        run_cli("imatrix", short, "-o", self.p("imx123.json"))
        code, _, err = run_cli("plan", "--model", model, "--from", self.p("imx123.json"), "--keep", 4, "-o", out)
        self.assertEqual(code, 1, err)
        self.assertIn("is missing 3 expert layers (4–6)", err)
        # trunk layers covered: the NextN block keeps its lowest ids
        full = self.imatrix_file("imx1to6.gguf", tuple(range(1, 7)))
        code, _, err = run_cli("plan", "--model", model, "--from", full, "--keep", 4, "-o", out)
        self.assertEqual(code, 0, err)
        self.assertEqual(self.read_json("cov.json")["remove"]["7"], [4, 5, 6, 7])
        # a model without NextN metadata: every expert layer needs data
        code, _, err = run_cli("plan", "--model", self.model, "--from", self.imatrix_file("imx12.gguf", (1, 2)),
                               "--keep", 4, "-o", out)
        self.assertEqual(code, 1, err)
        self.assertIn("The imatrix is missing 1 expert layer (3)", err)

    def test_coverage_rule_and_glm_nextn(self):
        glm = {"arch": "glm-dsa", "n_experts": 256, "top_k": 8,
               "meta": {"glm-dsa.block_count": 79, "glm-dsa.nextn_predict_layers": 1},
               "expert_layers": {L: 256 for L in range(3, 79)}}
        self.assertEqual(cli.nextn_layers(glm), {78})
        cli.check_coverage(range(3, 78), glm)                        # Unsloth's imatrix: missing [78]
        with self.assertRaisesRegex(cli.UserError, "is missing 17 expert layers [(]61–77[)]"):
            cli.check_coverage(range(3, 61), glm)                    # a DeepSeek-V3 imatrix (layers 3..60)
        # meta / arch are optional (a hand-made model dict): no NextN known
        bare = {"n_experts": 4, "top_k": 2, "expert_layers": {1: 4, 2: 4}}
        self.assertEqual(cli.nextn_layers(bare), set())
        with self.assertRaisesRegex(cli.UserError, "The measurement is missing 1"):
            cli.check_coverage(["1"], bare, "measurement")
        for meta in ({"x.block_count": 4, "x.nextn_predict_layers": 0}, {"x.block_count": 4, "x.nextn_predict_layers": 5},
                     {"x.block_count": "4", "x.nextn_predict_layers": 1}, {}):
            self.assertEqual(cli.nextn_layers({"arch": "x", "meta": meta}), set(), meta)

    @unittest.skipUnless(os.path.exists(GLM_USAGE), "no saved GLM-5.3 imatrix usage JSON")
    def test_real_glm_usage_passes_the_coverage_rule(self):
        glm = {"arch": "glm-dsa", "n_experts": 256, "top_k": 8, "paths": ["GLM-5.3.gguf"],
               "meta": {"glm-dsa.block_count": 79, "glm-dsa.nextn_predict_layers": 1},
               "expert_layers": {L: 256 for L in range(3, 79)}}
        result, desc = cli.load_source(GLM_USAGE, glm, "freq")
        self.assertEqual(sorted(map(int, result["layers"])), list(range(3, 78)))
        self.assertEqual(result["tokens"], 751734)
        plan = ranking.suggest_remove(result, "freq", 64, expert_layers=glm["expert_layers"])
        self.assertEqual(plan[78], list(range(64, 256)))

    def test_imatrix_expert_count_is_refused_before_counts(self):
        from moeatlas import imatrix
        imx4 = self.p("imx4b.gguf")
        with open(imx4, "wb") as f:
            f.write(ib.build(layers=LAYERS, n_experts=4)[0])
        with mock.patch.object(imatrix._Local, "read_many", side_effect=AssertionError("counts were read")):
            code, _, err = run_cli("plan", "--model", self.model, "--from", imx4, "--keep", 4, "-o", self.p("e4.json"))
        self.assertEqual(code, 1, err)
        self.assertIn("4 experts per layer, but the model has 8", err)

    def test_plan_blind(self):
        code, _, err = run_cli("plan", "--model", self.parts[1], "--from", "blind", "--keep", 3, "-o", self.p("bl.json"))
        self.assertEqual(code, 0, err)
        plan = self.read_json("bl.json")
        self.assertEqual(plan["remove"], {str(L): [3, 4, 5, 6, 7] for L in LAYERS})
        self.assertIsNone(plan["metric"])
        self.assertEqual(plan["from"], "blind")
        self.assertEqual(plan["source"], os.path.basename(self.parts[0]))

    def test_plan_errors(self):
        out = self.p("err.json")
        imx4 = self.p("imx4.gguf")
        with open(imx4, "wb") as f:
            f.write(ib.build(layers=LAYERS, n_experts=4)[0])
        imx_extra = self.p("imx_extra.gguf")
        with open(imx_extra, "wb") as f:
            f.write(ib.build(layers=LAYERS + (7,), n_experts=E)[0])
        wrong_layer = self.write_json("wl.json", {"layers": {"0": {"count": [1] * E}}})
        short = self.write_json("short.json", {"layers": {"1": {"count": [1] * 3}}})
        unknown = self.write_json("unk.json", {"hello": 1})
        cases = [
            (("--from", "blind", "--keep", 1), 1, "between"),
            (("--from", "blind", "--keep", 9), 1, "between"),
            (("--from", "blind", "--keep", 0), 2, ""),
            (("--from", "blind", "--keep", "x"), 2, ""),
            (("--from", imx4, "--keep", 4), 1, "experts per layer"),
            (("--from", imx_extra, "--keep", 4), 1, "do not match"),
            (("--from", wrong_layer, "--keep", 4), 1, "not an expert layer"),
            (("--from", short, "--keep", 4), 1, "Expected 8 entries"),
            (("--from", unknown, "--keep", 4), 1, "Unknown JSON source"),
            (("--from", self.imx, "--keep", 4, "--metric", "reap"), 1, "REAP"),
            (("--from", self.p("missing.gguf"), "--keep", 4), 1, "File not found"),
        ]
        for args, want, msg in cases:
            with self.subTest(args=args[1:]):
                code, _, err = run_cli("plan", "--model", self.model, *args, "-o", out)
                self.assertEqual(code, want, err)
                self.assertIn(msg, err)
                self.assertNotIn("Traceback", err)

    # ------------------------------------------------------------ prune / mask

    def test_prune(self):
        run_cli("plan", "--model", self.model, "--from", "blind", "--keep", 4, "-o", self.p("k4.json"))
        out = self.p("pruned.gguf")
        code, stdout, err = run_cli("prune", self.parts[2], "--plan", self.p("k4.json"), "-o", out)
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(stdout)["n_experts"], 4)
        m = cli.load_model(out)
        self.assertEqual((m["n_experts"], sorted(m["expert_layers"].values())), (4, [4, 4, 4]))
        self.assertEqual(m["meta"].get("moeatlas.version"), cli.EXPORT_VERSION)
        code, _, err = run_cli("prune", self.model, "--plan", self.p("k4.json"), "-o", out)
        self.assertEqual(code, 1)                                    # exists, no --overwrite
        code, _, err = run_cli("prune", self.model, "--plan", self.p("k4.json"), "-o", out, "--overwrite")
        self.assertEqual(code, 0, err)

    def test_prune_rejects_foreign_plan(self):
        plan = self.write_json("e16.json", {"format": "moeatlas-plan/1", "n_experts": 16,
                                            "remove": {"1": [0]}})
        code, _, err = run_cli("prune", self.model, "--plan", plan, "-o", self.p("x.gguf"))
        self.assertEqual(code, 1)
        self.assertIn("16 experts", err)
        plan = self.write_json("fmt.json", {"format": "other"})
        code, _, err = run_cli("prune", self.model, "--plan", plan, "-o", self.p("x.gguf"))
        self.assertEqual(code, 1)
        self.assertIn("moeatlas-plan/1", err)

    def test_mask_roundtrip(self):
        d = tempfile.mkdtemp(dir=self.tmp)
        paths, _ = sb.write_split(d, "M", self.kvs, self.ts, n_parts=2)
        before = [sha(p) for p in paths]
        run_cli("plan", "--model", paths[0], "--from", "blind", "--keep", 5, "-o", self.p("k5.json"))
        code, out, err = run_cli("mask", paths[1], "--plan", self.p("k5.json"))
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["n_keep"], 5)
        self.assertNotEqual([sha(p) for p in paths], before)
        code, out, _ = run_cli("mask-status", paths[0])
        self.assertTrue(json.loads(out)["masked"])
        self.assertTrue(json.loads(run_cli("info", paths[0], "--json")[1])["masked"])
        code, _, err = run_cli("mask", paths[0], "--plan", self.p("k5.json"))
        self.assertEqual(code, 1)
        self.assertIn("already masked", err)
        code, out, err = run_cli("unmask", paths[0])
        self.assertEqual(code, 0, err)
        self.assertEqual([sha(p) for p in paths], before)
        self.assertFalse(json.loads(run_cli("mask-status", paths[0])[1])["masked"])

    # ------------------------------------------------------------ curve

    def test_curve_command(self):
        logs = tempfile.mkdtemp(dir=self.tmp)
        with open(os.path.join(logs, "base.log"), "w", encoding="utf-8") as f:
            f.write(tc.base_log())
        with open(os.path.join(logs, "kld-task-k6.log"), "w", encoding="utf-8") as f:
            f.write(tc.kld_log())
        meta = self.write_json("meta.json", {"settings": {"virtual": True}, "expected": [["task", 6], ["task", 4]]})
        code, _, err = run_cli("curve", "--logs", logs, "-o", self.p("results.json"), "--meta", meta)
        self.assertEqual(code, 0, err)
        doc = self.read_json("results.json")
        self.assertEqual([(p["series"], p["k"]) for p in doc["points"]], [("task", 6), ("task", 4)])
        self.assertIn("Curve: 1/2 points complete", err)
        code, _, err = run_cli("curve", "--logs", self.p("missing"), "-o", self.p("r2.json"))
        self.assertEqual(code, 1)

    # ------------------------------------------------------------ exit codes / packaging

    def test_usage_and_help(self):
        self.assertEqual(run_cli()[0], 2)
        self.assertEqual(run_cli("unknown-command")[0], 2)
        self.assertEqual(run_cli("plan", "--model", self.model)[0], 2)
        code, out, _ = run_cli("--help")
        self.assertEqual(code, 0)
        self.assertIn("mask-status", out)

    def test_unexpected_error_and_interrupt(self):
        with mock.patch.object(cli, "load_model", side_effect=RuntimeError("boom")):
            code, _, err = run_cli("info", self.model)
        self.assertEqual(code, 3)
        self.assertIn("Traceback", err)
        with mock.patch.object(cli, "load_model", side_effect=KeyboardInterrupt):
            code, _, err = run_cli("info", self.model)
        self.assertEqual(code, 130)
        self.assertIn("Interrupted", err)

    def test_module_entry_point(self):
        r = subprocess.run([sys.executable, "-m", "moeatlas", "--version"], cwd=REPO, capture_output=True,
                           text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(r.stdout.startswith("moeatlas "))
        code = ("import sys; from moeatlas import cli; rc = cli.main(sys.argv[1:]); "
                "print('DIRTY' if {'moeatlas.routing', 'moeatlas.server'} & set(sys.modules) else 'CLEAN', rc)")
        r = subprocess.run([sys.executable, "-c", code, "plan", "--model", self.model, "--from", self.imx,
                            "--keep", "4", "-o", self.p("sub.json")], cwd=REPO, capture_output=True, text=True,
                           timeout=120, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        self.assertEqual(r.stdout.split(), ["CLEAN", "0"], r.stderr)


class PackagingTests(unittest.TestCase):

    def test_cli_modules_py310_stdlib(self):
        std = getattr(sys, "stdlib_module_names", None)
        for name in CLI_MODULES:
            with open(os.path.join(REPO, "moeatlas", name + ".py"), "rb") as f:
                src = f.read()
            tree = ast.parse(src, filename=name, feature_version=(3, 10))
            if std is None:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertIn(a.name.split(".")[0], std, name)
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    self.assertIn(node.module.split(".")[0], std, name)

    def test_routing_reexports_ranking(self):
        from moeatlas import routing
        for name in ("METRICS", "scores", "ranking", "suggest_remove"):
            self.assertIs(getattr(routing, name), getattr(ranking, name))

    def test_line_endings(self):
        for rel in ("moeatlas/cli.py", "moeatlas/__main__.py", "moeatlas/ranking.py", "moeatlas/curve.py"):
            with open(os.path.join(REPO, *rel.split("/")), "rb") as f:
                self.assertNotIn(b"\r\n", f.read(), rel)


if __name__ == "__main__":
    unittest.main()
