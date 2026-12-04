"""Tests for the milestone 5 parts of server.py: imatrix import (/api/imatrix, /api/imatrix/auto,
/api/imatrix/cancel), split-GGUF export and the pruning curve (/api/curve).

Offline: Hugging Face tree listings are faked (remote.fetch_json), imatrix files are small
synthetic GGUFs (tests/imatrix_build.py), split sets come from tests/split_build.py.
moeatlas.curve is the real module.
"""
import contextlib
import copy
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import gguf_build as gb  # noqa: E402
import imatrix_build as ib  # noqa: E402
import moeatlas  # noqa: E402
import server  # noqa: E402
import split_build as sb  # noqa: E402
import test_curve as tcv  # noqa: E402  (log fixtures; its test classes are not re-run here)
import test_eval_server as tes  # noqa: E402  (module import: its test classes are not re-run here)
import test_measure_server as tms  # noqa: E402
from moeatlas import cli, gguf_reader, imatrix, remote, routing  # noqa: E402
from test_server import _REAL_LOAD, _REAL_NORMALIZE, _ServerCase  # noqa: E402

_MISSING = object()
HF_KEY = "hf-gguf:unsloth/GLM-5.3-GGUF/UD-IQ1_S"
TREE = "https://huggingface.co/api/models/unsloth/GLM-5.3-GGUF/tree/main"


def _swap_module(test, name, module):
    """moeatlas.<name> is `module` for one test (None: the import fails); restored afterwards."""
    full = "moeatlas." + name
    old_mod = sys.modules.get(full, _MISSING)
    old_attr = getattr(moeatlas, name, _MISSING)
    sys.modules[full] = module
    if module is None:
        if old_attr is not _MISSING:
            delattr(moeatlas, name)
    else:
        setattr(moeatlas, name, module)

    def restore():
        if old_mod is _MISSING:
            sys.modules.pop(full, None)
        else:
            sys.modules[full] = old_mod
        if old_attr is _MISSING:
            if hasattr(moeatlas, name):
                delattr(moeatlas, name)
        else:
            setattr(moeatlas, name, old_attr)
    test.addCleanup(restore)


def _hf_map(key=HF_KEY, n_experts=16, top_k=2, moe=(1, 2, 3), mtp=(4,), imx=None,
            parts=("GLM-5.3-UD-IQ1_S-00001-of-00002.gguf", "GLM-5.3-UD-IQ1_S-00002-of-00002.gguf")):
    """Map of a remote GGUF (only the fields the server reads)."""
    cfg = {"arch": "glm-dsa", "name": "GLM-5.3", "n_experts": n_experts, "top_k": top_k}
    if imx is not None:
        cfg["imatrix"] = imx
    layers = [{"index": 0, "kind": "dense", "n_experts": 0}]
    layers += [{"index": i, "kind": "moe", "n_experts": n_experts} for i in moe]
    layers += [{"index": i, "kind": "mtp", "n_experts": n_experts} for i in mtp]
    return {"source": key, "format": "gguf", "name": "fake", "config": cfg,
            "files": [{"name": n, "size": 1000 + i} for i, n in enumerate(parts)], "layers": layers}


GLM_IMX = {"file": "GLM-5.3-GGUF/imatrix_unsloth.gguf", "dataset": "unsloth_calibration_GLM-5.3.txt",
           "chunks": 209, "entries": 1065}


class _ImatrixCase(tms.MeasureTests):
    """MeasureTests harness (fake engine, temp cache) plus imatrix helpers."""

    def setUp(self):
        super().setUp()
        self.imx_dir = os.path.join(self.tmp, "imx")
        os.makedirs(self.imx_dir)

    def imx_file(self, name="imatrix.gguf", **kw):
        data, expect = ib.build(**kw)
        path = os.path.join(self.imx_dir, name)
        with open(path, "wb") as f:
            f.write(data)
        return path, expect

    def post_imatrix(self, key, source, **extra):
        return self.post("/api/imatrix", dict({"key": key, "source": source}, **extra))

    def imatrix_done(self, key, source, **extra):
        status, r = self.post_imatrix(key, source, **extra)
        self.assertEqual(status, 200, r)
        return self.wait_job(r["job"])

    def gate_read(self):
        """imatrix.read waits for self.gates["imatrix"] (or a cancel) before reading."""
        real = imatrix.read
        self.read_started = threading.Event()

        def slow(source, **kw):
            self.read_started.set()
            cancel = kw.get("cancel")
            gate = self.gates.setdefault("imatrix", threading.Event())
            while not gate.is_set():
                if cancel is not None and cancel.is_set():
                    raise imatrix.ImatrixCancelled("Imatrix import cancelled.")
                time.sleep(0.01)
            return real(source, **kw)
        p = mock.patch.object(imatrix, "read", slow)
        p.start()
        self.addCleanup(p.stop)


# ---------------------------------------------------------------- pure helpers

class HelperTests(unittest.TestCase):
    def test_imatrix_names(self):
        self.assertEqual(server._imatrix_names("GLM-5.3-GGUF/imatrix_unsloth.gguf"),
                         ("GLM-5.3-GGUF/imatrix_unsloth.gguf", "imatrix_unsloth.gguf", "imatrix_unsloth.gguf"))
        self.assertEqual(server._imatrix_names("C:\\work\\imx.gguf"), ("work/imx.gguf", "imx.gguf", "imx.gguf"))
        self.assertEqual(server._imatrix_names("imx.dat"), ("imx.dat", None, "imx.dat"))
        for bad in ("", "/", "..", "C:"):
            self.assertIsNone(server._imatrix_names(bad), bad)

    def test_match_prefers_exact_then_shortest(self):
        meta = "GLM-5.3-GGUF/imatrix_unsloth.gguf"
        m = server.imatrix_match
        # Unsloth: the repo has the file at the root, with a "_file" tail
        self.assertEqual(m(meta, ["README.md", "UD-IQ1_S/a.gguf", "imatrix_unsloth.gguf_file",
                                  "old/imatrix_unsloth.gguf_file"]), "imatrix_unsloth.gguf_file")
        # an exact name beats a tailed one, wherever it is
        self.assertEqual(m(meta, ["imatrix_unsloth.gguf_file", "x/imatrix_unsloth.gguf"]), "x/imatrix_unsloth.gguf")
        # the path without its first folder
        self.assertEqual(m("Repo/imx/x.gguf", ["deep/down/imx/x.gguf", "imx/x.gguf"]), "imx/x.gguf")
        self.assertEqual(m(meta, ["GLM-5.3-GGUF/imatrix_unsloth.gguf"]), "GLM-5.3-GGUF/imatrix_unsloth.gguf")
        # no match: other names, long or odd tails, case differences (unless folded)
        self.assertIsNone(m(meta, ["imatrix_unsloth.gguf.part-of-something-long", "imatrix.gguf",
                                   "imatrix_unsloth.ggufx", "IMATRIX_UNSLOTH.GGUF"]))
        self.assertEqual(m(meta, ["IMATRIX_UNSLOTH.GGUF"], fold=True), "IMATRIX_UNSLOTH.GGUF")
        self.assertIsNone(m("", ["a"]))

    def test_imatrix_source(self):
        url, name = server.imatrix_source(ib.HF_URL)
        self.assertEqual((url, name), (ib.HF_URL, "imatrix_unsloth.gguf_file"))
        # a page link becomes the download link; query and fragment are dropped
        url, _ = server.imatrix_source("https://huggingface.co/o/r/blob/main/sub/i.gguf?download=true#x")
        self.assertEqual(url, "https://huggingface.co/o/r/resolve/main/sub/i.gguf")
        for bad in ("http://huggingface.co/o/r/resolve/main/i.gguf", "https://example.com/o/r/resolve/main/i.gguf",
                    "https://huggingface.co.evil.example/o/r/resolve/main/i.gguf",
                    "https://user@huggingface.co/o/r/resolve/main/i.gguf",
                    "https://huggingface.co:8443/o/r/resolve/main/i.gguf",
                    "https://huggingface.co/o/r/tree/main", "https://huggingface.co/o/r/resolve/main/../x",
                    "ftp://huggingface.co/x", "relative\\imatrix.gguf", "imatrix.gguf", "\\\\host\\share\\i.gguf",
                    "//host/share/i.gguf", "", "   ", 5, None, "a\x00b"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                server.imatrix_source(bad)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "imatrix_unsloth.gguf_file")
            with open(p, "wb") as f:
                f.write(b"x")
            self.assertEqual(server.imatrix_source(f'  "{p}"  '), (os.path.abspath(p), "imatrix_unsloth.gguf_file"))
            with self.assertRaises(ValueError):
                server.imatrix_source(d)  # a folder
            with self.assertRaises(ValueError):
                server.imatrix_source(os.path.join(d, "missing.gguf"))

    def test_fingerprint_forms_compare(self):
        fp = ("split", (1, 2, 3, 4), (1, 5, 6, 7))
        self.assertTrue(server._measure_matches({"fingerprint": json.loads(json.dumps(fp))}, fp))
        self.assertFalse(server._measure_matches({"fingerprint": [1, 2, 3, 4]}, fp))
        self.assertTrue(server._measure_matches({"fingerprint": [1, 2, 3, 4]}, (1, 2, 3, 4)))
        m = _hf_map()
        self.assertEqual(server._record_fingerprint(HF_KEY, m), ["remote", HF_KEY, 2001, 2])
        self.assertIsNone(server._record_fingerprint("x", {"layers": []}))


# ---------------------------------------------------------------- imatrix import

class ImatrixImportTests(_ImatrixCase):
    def test_local_file_becomes_the_measurement(self):
        key, _, _ = self.add_model(n_experts=4)
        path, expect = self.imx_file(layers=(1,), n_experts=4, datasets=("calib.txt",), chunk_count=12)
        j = self.imatrix_done(key, path)
        self.assertEqual(j["status"], "done", j)
        self.assertEqual((j["kind"], j["result"]["layers"], j["result"]["act"]), ("imatrix", 1, False))
        status, rec = self.get_measure(key)
        self.assertEqual(status, 200, rec)
        self.assertEqual((rec["source"], rec["n_texts"], rec["chars"]), ("imatrix", None, None))
        self.assertFalse({"fingerprint", "text_hashes", "past_hashes", "past_unknown"} & set(rec))
        self.assertEqual(rec["imatrix"]["file"], "imatrix.gguf")
        self.assertEqual(rec["imatrix"]["datasets"], ["calib.txt"])
        self.assertEqual((rec["imatrix"]["chunk_count"], rec["imatrix"]["act"]), (12, False))
        self.assertGreater(rec["imatrix"]["bytes_read"], 0)
        L = rec["result"]["layers"]["1"]
        self.assertEqual(L["count"], expect["count"][1])
        self.assertNotIn("act", L)
        self.assertEqual(rec["result"]["source"], "imatrix")
        # stored on disk with the file fingerprint, without text hashes, with an unknown history
        with open(routing.cache_file(key), encoding="utf-8") as f:
            disk = json.load(f)
        self.assertNotIn("text_hashes", disk)
        self.assertIs(disk["past_unknown"], True)
        self.assertEqual(disk["fingerprint"], list(gguf_reader.file_fingerprint(os.stat(key[len("file:"):]))))

    def test_activity_on_request(self):
        key, _, _ = self.add_model(n_experts=4)
        path, expect = self.imx_file(layers=(1,), n_experts=4)
        j = self.imatrix_done(key, path, act=True)
        self.assertEqual((j["status"], j["result"]["act"]), ("done", True), j)
        L = self.get_measure(key)[1]["result"]["layers"]["1"]
        self.assertEqual(L["act"], expect["act"][1])
        self.assertIs(self.get_measure(key)[1]["imatrix"]["act"], True)
        # "act" must be exactly true; anything else reads counts only
        self.imatrix_done(key, path, act="yes")
        self.assertNotIn("act", self.get_measure(key)[1]["result"]["layers"]["1"])

    def test_other_models_are_refused_readably(self):
        key, _, _ = self.add_model(n_experts=4)
        cases = [(dict(layers=(1,), n_experts=8), "experts"),          # other expert count
                 (dict(layers=(1, 2), n_experts=4), "another model"),   # a layer the model lacks
                 ]
        for kw, needle in cases:
            with self.subTest(kw=kw):
                path, _ = self.imx_file(**kw)
                j = self.imatrix_done(key, path)
                self.assertEqual(j["status"], "error", j)
                self.assertIn(needle, j["error"])
        self.assertEqual(self.get_measure(key)[0], 404)
        # not an imatrix at all
        bad = os.path.join(self.imx_dir, "model.gguf")
        gb.write(bad, *gb.moe_model(n_experts=4, all_types=False, with_shexp=False))
        j = self.imatrix_done(key, bad)
        self.assertEqual(j["status"], "error", j)
        self.assertTrue(j["error"] and "Traceback" not in j["error"])

    def test_missing_layers_only_in_mtp(self):
        key, _, m = self.add_model(n_experts=4)
        m["layers"] += [{"index": 2, "kind": "mtp", "experts": [{"id": i} for i in range(4)]}]
        path, _ = self.imx_file(layers=(1,), n_experts=4)
        j = self.imatrix_done(key, path)
        self.assertEqual(j["status"], "done", j)
        self.assertEqual(j["result"]["missing"], [2])
        m["layers"][-1]["kind"] = "moe"       # a normal layer without data: another model
        j = self.imatrix_done(key, path)
        self.assertEqual(j["status"], "error", j)
        self.assertIn("missing expert data for 1 layer", j["error"])

    def test_read_gets_the_model_expert_count_and_hf_hosts(self):
        # A wrong E is refused right after the header (no counts read), and remote reads may only
        # touch Hugging Face hosts (the URL and every redirect target).
        key, _, _ = self.add_model(n_experts=4)
        seen, real = [], imatrix.read

        def spy(source, **kw):
            seen.append(kw)
            return real(source, **kw)
        p = mock.patch.object(imatrix, "read", spy)
        p.start()
        self.addCleanup(p.stop)
        path, _ = self.imx_file(layers=(1,), n_experts=8)
        with mock.patch.object(imatrix._Local, "read_many", side_effect=AssertionError("counts were read")):
            j = self.imatrix_done(key, path)
        self.assertEqual(j["status"], "error", j)
        self.assertIn("8 experts per layer, but the model has 4", j["error"])
        self.assertEqual((seen[-1]["expect_experts"], seen[-1]["hosts"]), (4, imatrix.HF_HOSTS))
        self.assertNotIn("max_bytes", seen[-1])      # the default budget is imatrix.HARD_MAX
        path, _ = self.imx_file("ok.gguf", layers=(1,), n_experts=4)
        self.assertEqual(self.imatrix_done(key, path)["status"], "done")

    def test_request_validation(self):
        key, _, m = self.add_model(n_experts=4)
        self.assertEqual(self.post_imatrix("file:nope", "x")[0], 404)
        self.assertEqual(self.post_imatrix(5, "x"), (400, {"error": "Invalid request"}))
        for source in ("https://example.com/o/r/resolve/main/i.gguf", "http://huggingface.co/o/r/resolve/main/i.gguf",
                       "imatrix.gguf", os.path.join(self.imx_dir, "missing.gguf"), "\\\\srv\\share\\i.gguf", 7):
            with self.subTest(source=source):
                status, r = self.post_imatrix(key, source)
                self.assertEqual(status, 400, r)
        status, r = self.post_imatrix(key, "auto")   # the map has no quantize.imatrix metadata
        self.assertEqual((status, r["code"]), (400, "no_auto"))
        dense, _, _ = self.add_model("dense.gguf", n_experts=0)
        self.assertEqual(self.post_imatrix(dense, "auto"), (400, {"error": "This model has no Mixture of Experts to measure"}))
        self.assertEqual(server.JOBS, {})
        # a changed model file is refused like a measurement
        with open(key[len("file:"):], "ab") as f:
            f.write(b"x")
        path, _ = self.imx_file(layers=(1,), n_experts=4)
        self.assertEqual(self.post_imatrix(key, path)[1].get("code"), "source_changed")

    def test_auto_source_next_to_a_local_model(self):
        key, model_path, m = self.add_model(n_experts=4)
        m["config"]["imatrix"] = {"file": "Some-Repo/imatrix_x.gguf", "dataset": "c.txt", "chunks": 3, "entries": 9}
        data, expect = ib.build(layers=(1,), n_experts=4)
        with open(os.path.join(os.path.dirname(model_path), "imatrix_x.gguf_file"), "wb") as f:
            f.write(data)
        status, auto = self.get_json("/api/imatrix/auto?key=" + key)
        self.assertEqual(status, 200)
        self.assertEqual((auto["available"], auto["file"], auto["size"], auto["dataset"], auto["chunks"], auto["entries"]),
                         (True, "imatrix_x.gguf_file", len(data), "c.txt", 3, 9))
        self.assertTrue(os.path.samefile(auto["source"], os.path.join(os.path.dirname(model_path), "imatrix_x.gguf_file")))
        j = self.imatrix_done(key, "auto")
        self.assertEqual(j["status"], "done", j)
        self.assertEqual(self.get_measure(key)[1]["result"]["layers"]["1"]["count"], expect["count"][1])

    def test_one_import_per_model_and_not_beside_its_measurement(self):
        key, _, _ = self.add_model(n_experts=4)
        other, _, _ = self.add_model("other.gguf", n_experts=4)
        path, _ = self.imx_file(layers=(1,), n_experts=4)
        self.gate_read()
        status, r = self.post_imatrix(key, path)
        self.assertEqual(status, 200, r)
        self.assertTrue(self.read_started.wait(5))
        status, busy = self.post_imatrix(key, path)
        self.assertEqual((status, busy["code"], busy["kind"], busy["job"]), (409, "busy", "imatrix", r["job"]))
        # a measurement of the same model waits; another model's import may run
        status, mb = self.measure(key)
        self.assertEqual((status, mb["kind"], mb["job"]), (409, "imatrix", r["job"]))
        status, r2 = self.post_imatrix(other, path)
        self.assertEqual(status, 200, r2)
        status, eng = self.get_json("/api/engine")
        self.assertCountEqual([x["job"] for x in eng["running_imatrix"]], [r["job"], r2["job"]])
        self.gates["imatrix"].set()
        self.assertEqual(self.wait_job(r["job"])["status"], "done")
        self.assertEqual(self.wait_job(r2["job"])["status"], "done")
        self.assertNotIn("running_imatrix", self.get_json("/api/engine")[1])

    def test_not_beside_a_measurement_of_the_same_model(self):
        key, _, _ = self.add_model(n_experts=4)
        path, _ = self.imx_file(layers=(1,), n_experts=4)
        self.gates["measure"] = threading.Event()
        status, r = self.measure(key)
        self.assertEqual(status, 200, r)
        self.assertTrue(self.started.wait(5))
        status, busy = self.post_imatrix(key, path)
        self.assertEqual((status, busy["kind"], busy["job"]), (409, "measure", r["job"]))
        self.gates["measure"].set()
        self.assertEqual(self.wait_job(r["job"])["status"], "done")
        # afterwards the imatrix replaces the measurement as the model's record
        j = self.imatrix_done(key, path)
        self.assertEqual(j["status"], "done", j)
        self.assertEqual(self.get_measure(key)[1]["source"], "imatrix")

    def test_cancel(self):
        key, _, _ = self.add_model(n_experts=4)
        path, _ = self.imx_file(layers=(1,), n_experts=4)
        self.gate_read()
        status, r = self.post_imatrix(key, path)
        self.assertEqual(status, 200, r)
        self.assertTrue(self.read_started.wait(5))
        self.assertEqual(self.post("/api/measure/cancel", {"job": r["job"]})[0], 404)   # wrong kind
        self.assertEqual(self.post("/api/imatrix/cancel", {"job": "nope"}),
                         (404, {"error": "No running imatrix import found"}))
        self.assertEqual(self.post("/api/imatrix/cancel", {"job": r["job"]}), (200, {"ok": True}))
        j = self.wait_job(r["job"])
        self.assertEqual((j["status"], j.get("code")), ("error", "cancelled"), j)
        self.assertEqual(self.get_measure(key)[0], 404)

    def test_shutdown_cancels_an_import(self):
        key, _, _ = self.add_model(n_experts=4)
        path, _ = self.imx_file(layers=(1,), n_experts=4)
        self.gate_read()
        status, r = self.post_imatrix(key, path)
        self.assertTrue(self.read_started.wait(5))
        try:
            server.shutdown_exports(timeout=5)
            self.assertEqual(self.wait_job(r["job"])["code"], "cancelled")
            self.assertEqual(self.post_imatrix(key, path), (503, {"error": "The server is shutting down", "code": "shutdown"}))
        finally:
            server.SHUTDOWN.clear()

    def test_remote_record_survives_reload_and_restart(self):
        path, expect = self.imx_file(layers=(1, 2, 3), n_experts=16)
        local = imatrix.read(path)
        seen = []

        def fake_read(source, **kw):
            seen.append((source, kw.get("act")))
            return copy.deepcopy(local)
        p = mock.patch.object(imatrix, "read", fake_read)
        p.start()
        self.addCleanup(p.stop)
        with server.LOCK:
            server.MAPS[HF_KEY] = _hf_map()
        url = "https://huggingface.co/unsloth/GLM-5.3-GGUF/resolve/main/imatrix_unsloth.gguf_file"
        j = self.imatrix_done(HF_KEY, url)
        self.assertEqual(j["status"], "done", j)
        self.assertEqual(seen, [(url, False)])
        self.assertEqual(j["result"]["missing"], [4])     # the MTP layer has no data
        rec = self.get_measure(HF_KEY)[1]
        self.assertEqual(rec["result"]["tokens"], round(expect["rows"] / 2))
        self.assertEqual(rec["imatrix"]["file"], "imatrix_unsloth.gguf_file")
        # restart: memory gone, the map loaded again -> the record comes from disk
        with server.LOCK:
            server.MEASURES.clear()
            server.MAPS[HF_KEY] = _hf_map()
        status, again = self.get_measure(HF_KEY)
        self.assertEqual(status, 200)
        again.pop("cache_version", None)       # the disk copy carries the cache format version
        self.assertEqual(again, rec)
        # another version of the remote files (other sizes): the record does not belong to it
        with server.LOCK:
            server.MEASURES.clear()
            m = _hf_map()
            m["files"][0]["size"] += 1
            server.MAPS[HF_KEY] = m
        self.assertEqual(self.get_measure(HF_KEY)[0], 404)


class ImatrixAutoTests(_ServerCase):
    def setUp(self):
        super().setUp()
        self.fetched = []
        self.trees = {
            TREE: [{"type": "file", "path": "README.md", "size": 10},
                   {"type": "file", "path": "imatrix_unsloth.gguf_file", "size": 134,
                    "lfs": {"size": 1132688832, "oid": "x"}},
                   {"type": "directory", "path": "UD-IQ1_S"}],
            TREE + "/UD-IQ1_S": [{"type": "file", "path": "UD-IQ1_S/GLM-5.3-UD-IQ1_S-00001-of-00002.gguf", "size": 9}],
        }
        self.net_error = None

        def fake_fetch_json(url, use_cache=True):
            self.fetched.append(url)
            if self.net_error is not None:
                raise self.net_error
            if url not in self.trees:
                raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
            return copy.deepcopy(self.trees[url])
        p = mock.patch.object(remote, "fetch_json", fake_fetch_json)
        p.start()
        self.addCleanup(p.stop)

    def auto(self, key):
        return self.get_json("/api/imatrix/auto?key=" + key)

    def test_unsloth_layout(self):
        with server.LOCK:
            server.MAPS[HF_KEY] = _hf_map(imx=GLM_IMX)
        status, r = self.auto(HF_KEY)
        self.assertEqual(status, 200)
        self.assertEqual(r, {"available": True, "source": ib.HF_URL, "file": "imatrix_unsloth.gguf_file",
                             "size": 1132688832, "dataset": "unsloth_calibration_GLM-5.3.txt", "chunks": 209,
                             "entries": 1065})
        # root, the model folder and the metadata's folder; never more than 4 listings
        self.assertEqual(self.fetched, [TREE, TREE + "/UD-IQ1_S", TREE + "/GLM-5.3-GGUF"])

    def test_first_component_path_and_revision(self):
        key = "hf-gguf:o/r-GGUF@v1.0/Q4/model-Q4.gguf"
        tree = "https://huggingface.co/api/models/o/r-GGUF/tree/v1.0"
        self.trees = {tree: [{"type": "directory", "path": "imx"}],
                      tree + "/imx": [{"type": "file", "path": "imx/calib.gguf", "size": 5},
                                      {"type": "file", "path": "imx/calib.gguf_file", "size": 6}],
                      tree + "/Q4": []}
        with server.LOCK:
            server.MAPS[key] = _hf_map(key, imx={"file": "r-GGUF/imx/calib.gguf"}, parts=("model-Q4.gguf",))
        status, r = self.auto(key)
        self.assertEqual((r["available"], r["file"], r["size"]), (True, "imx/calib.gguf", 5), r)
        self.assertEqual(r["source"], "https://huggingface.co/o/r-GGUF/resolve/v1.0/imx/calib.gguf")
        self.assertIsNone(r["dataset"])

    def test_not_available(self):
        with server.LOCK:
            server.MAPS[HF_KEY] = _hf_map()
            server.MAPS["k2"] = _hf_map("hf-gguf:o/r-GGUF", imx={"file": "r-GGUF/none.gguf"})
            server.MAPS["hf:o/r"] = dict(_hf_map("hf:o/r"), format="safetensors")
        r = self.auto(HF_KEY)[1]
        self.assertEqual((r["available"], r["source"]), (False, None))
        self.assertIn("metadata", r["reason"])
        self.assertEqual(self.fetched, [])     # nothing to look for: no network
        r = self.auto("k2")[1]
        self.assertFalse(r["available"])
        self.assertIn("none.gguf", r["reason"])
        self.assertFalse(self.auto("hf:o/r")[1]["available"])
        self.net_error = urllib.error.URLError("offline")
        with server.LOCK:
            server.MAPS[HF_KEY] = _hf_map(imx=GLM_IMX)
        r = self.auto(HF_KEY)[1]
        self.assertEqual((r["available"], r["chunks"]), (False, 209))
        self.assertIn("unavailable", r["reason"])
        self.assertEqual(self.auto("file:nope")[0], 404)


class ImatrixOverlapTests(tes.EvalTests):
    def test_a_later_verification_reports_the_overlap_unknown(self):
        key, _ = self.add_real_model()
        good, _ = self.cand()
        data, _ = ib.build(layers=(1,), n_experts=8)
        path = os.path.join(self.tmp, "imx.gguf")
        with open(path, "wb") as f:
            f.write(data)
        status, r = self.post("/api/imatrix", {"key": key, "source": path})
        self.assertEqual(status, 200, r)
        self.assertEqual(self.wait_job(r["job"])["status"], "done")
        self.eval_done(key, [good], texts=["New text"])
        self.assertEqual(self.eval_calls[-1]["seen"], [])
        self.assertIs(self.get_json("/api/eval?key=" + key)[1]["overlap_known"], False)
        # a measurement after the imatrix carries the unknown history on
        self.measure_done(key, texts=["Measuring"])
        with server.LOCK:
            self.assertIs(server.MEASURES[key].get("past_unknown"), True)


class MapMetadataTests(_ServerCase):
    """modelmap exposes the quantizer's imatrix metadata."""

    def setUp(self):
        super().setUp()
        for p in (mock.patch.object(server.sources, "load", _REAL_LOAD),
                  mock.patch.object(server.sources, "normalize", _REAL_NORMALIZE)):
            p.start()
            self.addCleanup(p.stop)

    def load(self, name, **kw):
        path = os.path.join(self.tmp, name)
        gb.write(path, *gb.moe_model(all_types=False, **kw))
        j = self.load_done(path)
        self.assertEqual(j["status"], "done", j)
        return server.MAPS[j["key"]]["config"]

    def test_imatrix_metadata(self):
        cfg = self.load("q.gguf", extra_kvs=[
            ("quantize.imatrix.file", gb.STRING, "GLM-5.3-GGUF/imatrix_unsloth.gguf"),
            ("quantize.imatrix.dataset", gb.STRING, "unsloth_calibration_GLM-5.3.txt"),
            ("quantize.imatrix.entries_count", gb.U32, 1065), ("quantize.imatrix.chunks_count", gb.U32, 209)])
        self.assertEqual(cfg["imatrix"], {"file": "GLM-5.3-GGUF/imatrix_unsloth.gguf",
                                          "dataset": "unsloth_calibration_GLM-5.3.txt", "chunks": 209, "entries": 1065})
        cfg = self.load("plain.gguf")
        self.assertNotIn("imatrix", cfg)


# ---------------------------------------------------------------- split export

class SplitExportTests(_ServerCase):
    """Real loader and real moeatlas.prune on a synthetic 3-part set; output in a temp dir."""

    def setUp(self):
        super().setUp()
        self.export_dir = os.path.join(self.tmp, "exports")
        self.models = os.path.join(self.tmp, "models")
        os.makedirs(self.models)
        self.kvs, self.ts = gb.moe_model(n_layers=4, n_experts=8, all_types=False)
        self.paths, _ = sb.write_split(self.models, "Tiny-MoE", self.kvs, self.ts, n_parts=3)
        for p in (mock.patch.object(server.sources, "load", _REAL_LOAD),
                  mock.patch.object(server.sources, "normalize", _REAL_NORMALIZE),
                  mock.patch.dict(os.environ, {"MOEATLAS_EXPORT_DIR": self.export_dir})):
            p.start()
            self.addCleanup(p.stop)
        j = self.load_done(self.paths[1])        # any part opens the set
        self.assertEqual(j["status"], "done", j)
        self.key = j["key"]
        self.assertTrue(self.key.endswith(os.path.normcase("tiny-moe-00001-of-00003.gguf")))

    def export(self, remove, name):
        body = json.dumps({"key": self.key, "remove": remove, "name": name}).encode("utf-8")
        status, data = self.request("POST", "/api/export", body=body, headers={"Content-Type": "application/json"})
        return status, json.loads(data.decode("utf-8"))

    def test_pruned_split_set_becomes_one_file(self):
        remove = {str(i): [0, 2, 4, 6] for i in (1, 2, 3)}
        status, r = self.export(remove, "tiny-k4")
        self.assertEqual(status, 200, r)
        j = self.wait_job(r["job"], timeout=30)
        self.assertEqual(j["status"], "done", j)
        out = j["result"]["path"]
        self.assertEqual(os.listdir(os.path.dirname(out)), ["tiny-k4.gguf"])
        meta = gguf_reader.parse_local(out)["metadata"]
        self.assertEqual(meta["testmoe.expert_count"], 4)
        self.assertEqual(meta["moeatlas.source"], "Tiny-MoE.gguf")   # the set's name, not part 1's
        for k in gguf_reader.SPLIT_KEYS:
            self.assertNotIn(k, meta)

    def test_identity_export_merges_the_parts(self):
        status, r = self.export({}, "tiny-merged")
        self.assertEqual(status, 200, r)
        j = self.wait_job(r["job"], timeout=30)
        self.assertEqual((j["status"], j["result"]["identity"]), ("done", True), j)
        with open(j["result"]["path"], "rb") as f:
            self.assertEqual(f.read(), gb.build(self.kvs, self.ts))

    def test_a_changed_or_missing_part_is_refused(self):
        with open(self.paths[2], "ab") as f:
            f.write(b"x")
        status, r = self.export({}, "stale")
        self.assertEqual((status, r), (409, {"error": str(gguf_reader.SourceChangedError()), "code": "source_changed"}))
        os.remove(self.paths[2])
        self.assertEqual(self.export({}, "stale"), (400, {"error": "Source file not found"}))
        self.assertFalse(os.path.exists(self.export_dir))

    def test_measurement_and_verification_stay_refused(self):
        body = json.dumps({"key": self.key, "texts": ["x"]}).encode("utf-8")
        status, data = self.request("POST", "/api/measure", body=body, headers={"Content-Type": "application/json"})
        self.assertEqual(status, 400)
        self.assertIn("split GGUF", json.loads(data.decode("utf-8"))["error"])


# ---------------------------------------------------------------- pruning curve

DOC = {"format": "moeatlas-curve/1", "created": "2026-12-04 10:00:00",
       "model": {"repo": "unsloth/GLM-5.3-GGUF", "files": ["a.gguf"], "arch": "glm-dsa", "n_experts": 16, "top_k": 2,
                 "size": 2001},
       "settings": {"ctx": 512, "eval_tokens": 20480, "eval_chunks": 40, "calib_tokens": 100000, "virtual": True,
                    "llama_build": "b12966", "ngl": "auto"},
       "machine": {"gpu": "2x NVIDIA A40", "ram_gb": 1007, "cpus": 64},
       "base": {"ppl": 6.123, "ppl_err": 0.05, "seconds": 812},
       "points": [{"series": "task", "k": 8, "virtual": True, "kld_mean": 0.0123, "kld_err": 0.0004, "kld_median": 0.004,
                   "kld_p99": 0.21, "kld_max": 3.1, "top1": 0.9512, "top1_err": 0.0012, "ppl": 6.31, "ppl_err": 0.05,
                   "ppl_ratio": 1.031, "ppl_ratio_err": 0.002, "seconds": 640, "log": "kld-task-k8.log"}],
       "notes": ["test"], "extra": "dropped"}


class CurveTests(_ServerCase):
    def setUp(self):
        super().setUp()
        with server.LOCK:
            server.CURVES.clear()
            server.MAPS[HF_KEY] = _hf_map()
        self.addCleanup(server.CURVES.clear)

    def post(self, payload):
        status, data = self.request("POST", "/api/curve", body=json.dumps(payload).encode("utf-8"),
                                    headers={"Content-Type": "application/json"})
        return status, json.loads(data.decode("utf-8"))

    def test_store_load_and_remove(self):
        self.assertEqual(self.get_json("/api/curve?key=" + HF_KEY), (200, {"doc": None}))
        status, r = self.post({"key": HF_KEY, "doc": DOC})
        self.assertEqual(status, 200, r)
        self.assertIs(r["ok"], True)
        self.assertNotIn("extra", r["doc"])
        self.assertEqual(r["doc"]["points"][0]["k"], 8)
        self.assertEqual(self.get_json("/api/curve?key=" + HF_KEY)[1]["doc"], r["doc"])
        with server.LOCK:     # restart
            server.CURVES.clear()
        self.assertEqual(self.get_json("/api/curve?key=" + HF_KEY)[1]["doc"], r["doc"])
        self.assertEqual(self.post({"key": HF_KEY, "action": "clear"}), (200, {"ok": True, "doc": None}))
        with server.LOCK:
            server.CURVES.clear()
        self.assertEqual(self.get_json("/api/curve?key=" + HF_KEY), (200, {"doc": None}))

    def test_invalid_imports_preserve_saved_curve(self):
        status, saved = self.post({"key": HF_KEY, "doc": DOC})
        self.assertEqual(status, 200, saved)
        expected = (200, {"doc": saved["doc"]})
        url = "/api/curve?key=" + HF_KEY

        for invalid in ({"doc": None}, {"action": "clear", "doc": None}, {"action": "unknown", "doc": DOC}):
            with self.subTest(payload=invalid):
                status, response = self.post({"key": HF_KEY, **invalid})
                self.assertEqual(status, 400, response)
                self.assertTrue(response["error"])
                self.assertEqual(self.get_json(url), expected)
                with server.LOCK:
                    server.CURVES.clear()
                self.assertEqual(self.get_json(url), expected)

    def test_validation(self):
        for payload, status in (({"key": "nope", "doc": DOC}, 404), ({"key": HF_KEY}, 400),
                                ({"key": HF_KEY, "doc": {"format": "x"}}, 400), ({"key": HF_KEY, "doc": [1]}, 400),
                                ({"key": HF_KEY, "doc": dict(DOC, points=[{"series": "task", "k": "8"}])}, 400),
                                ({"key": 3, "doc": DOC}, 400)):
            with self.subTest(payload=str(payload)[:60]):
                got, r = self.post(payload)
                self.assertEqual(got, status, r)
                self.assertTrue(r["error"])
        doc = copy.deepcopy(DOC)
        doc["model"]["n_experts"] = 256      # made for another model
        status, r = self.post({"key": HF_KEY, "doc": doc})
        self.assertEqual(status, 400)
        self.assertIn("256", r["error"])
        self.assertEqual(self.get_json("/api/curve?key=nope")[0], 404)
        self.assertEqual(self.get_json("/api/curve?key=" + HF_KEY), (200, {"doc": None}))

    def test_results_from_logs_load(self):
        """llama-perplexity logs from any machine -> `python -m moeatlas curve` -> /api/curve."""
        logs = os.path.join(self.tmp, "logs")
        os.makedirs(logs)
        for name, text in (("base.log", tcv.base_log()), ("kld-task-k8.log", tcv.kld_log()),
                           ("kld-blind-k4.log", tcv.kld_log(kld="0.250000"))):
            with open(os.path.join(logs, name), "w", encoding="utf-8") as f:
                f.write(text)
        meta, out = os.path.join(self.tmp, "meta.json"), os.path.join(self.tmp, "results.json")
        with open(meta, "w", encoding="utf-8") as f:
            json.dump({"model": {"n_experts": 16}}, f)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["curve", "--logs", logs, "-o", out, "--meta", meta]), 0)
        with open(out, encoding="utf-8") as f:
            doc = json.load(f)
        status, r = self.post({"key": HF_KEY, "doc": doc})
        self.assertEqual(status, 200, r)
        self.assertEqual([(p["series"], p["k"], p["kld_mean"]) for p in r["doc"]["points"]],
                         [("task", 8, 0.012345), ("blind", 4, 0.25)])
        self.assertEqual(r["doc"]["base"]["ppl"], 6.1234)
        self.assertEqual(self.get_json("/api/curve?key=" + HF_KEY), (200, {"doc": r["doc"]}))

    def test_missing_module_is_500(self):
        _swap_module(self, "curve", None)
        status, r = self.post({"key": HF_KEY, "doc": DOC})
        self.assertEqual((status, r["code"]), (500, "module"))


if __name__ == "__main__":
    unittest.main()
