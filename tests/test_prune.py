"""Tests for moeatlas.prune and gguf_reader.parse(spans=True).

Synthetic GGUF files come from tests/gguf_build.py and live in temp dirs. No network,
nothing is written outside the temp dirs.
"""
import collections
import hashlib
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import gguf_build as gb  # noqa: E402
import split_build as sb  # noqa: E402
from moeatlas import gguf_reader, mask, modelmap, prune, sources  # noqa: E402

PROV = {"version": "0.2", "source": "m.gguf"}
REMOVE = {1: [0, 7], "2": [3, 4], 3: [1, 6, 6]}   # K = 6, different kept ids per layer
KEEP = {1: [1, 2, 3, 4, 5, 6], 2: [0, 1, 2, 5, 6, 7], 3: [0, 2, 3, 4, 5, 7]}
TENSOR_KEYS = ["name", "shape", "type", "rel_offset", "offset", "dtype", "nbytes", "numel"]
_DiskUsage = collections.namedtuple("usage", "total used free")
_HASH_ROUTE_TABLE = {
    "name": "blk.1.ffn_gate_tid2eid.weight",
    "shape": [2, 2],
    "type": 26,  # GGML_TYPE_I32
    "data": struct.pack("<4i", 6, 7, 0, 1),
}


def _sliced_name(name):
    """Independent of prune.is_expert_tensor: what the synthetic MoE layers must slice."""
    return name.startswith(("blk.1.", "blk.2.", "blk.3.")) and name.endswith(
        ("ffn_gate_inp.weight", "exp_probs_b.bias", "_exps.weight"))


def _read(path):
    with open(path, "rb") as f:
        return f.read()


def _parse(data, spans=True):
    return gguf_reader.parse(io.BytesIO(data), len(data), spans=spans)


def _tensor_bytes(data, t):
    return data[t["offset"]:t["offset"] + t["nbytes"]]


class _TmpMixin:
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="moeatlas-prune-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def path(self, *parts):
        return os.path.join(self.tmp, *parts)

    def model(self, name="m.gguf", build_kw=None, **kw):
        kvs, ts = gb.moe_model(**kw)
        p = self.path(name)
        data = gb.write(p, kvs, ts, **(build_kw or {}))
        return p, data

    def map_of(self, p):
        h = gguf_reader.parse_local(p)
        files = [{"name": os.path.basename(p), "size": h["file_size"], "header_bytes": h["header_bytes"]}]
        return modelmap.build("gguf", h["tensors"], meta=h["metadata"], files=files, source="file:" + p)

    def assertNoLeftovers(self, out, *, existing_partial=None):
        self.assertEqual(list(Path(out).parent.glob(".moeatlas-*.partial")), [], "export temporary file remains")
        if existing_partial is None:
            self.assertFalse(os.path.lexists(out + ".partial"), "legacy temporary file remains")
        else:
            self.assertEqual(_read(out + ".partial"), existing_partial)


# ---------------------------------------------------------------- reader spans

class SpansTests(_TmpMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.kvs, self.ts = gb.moe_model()
        self.data = gb.build(self.kvs, self.ts)

    def test_kv_spans_cover_metadata_in_file_order(self):
        data = self.data
        h = _parse(data)
        spans = h["kv_spans"]
        self.assertEqual([s["key"] for s in spans], [k for k, _, _ in self.kvs])
        self.assertEqual([s["type"] for s in spans], [t for _, t, _ in self.kvs])
        self.assertEqual(spans[0]["start"], 24)
        for a, b in zip(spans, spans[1:]):
            self.assertEqual(a["end"], b["start"])
        self.assertEqual(spans[-1]["end"], h["tensor_info_start"])
        for (key, vtype, value), s in zip(self.kvs, spans):
            self.assertEqual(data[s["start"]:s["end"]], gb.encode_kv(key, vtype, value), key)
            if vtype in (gb.U32, gb.I64, gb.F64, gb.U8, gb.BOOL):
                self.assertEqual(h["metadata"][key], value)

    def test_tensor_info_spans(self):
        data = self.data
        h = _parse(data)
        ts = h["tensors"]
        self.assertEqual(ts[0]["info_start"], h["tensor_info_start"])
        for a, b in zip(ts, ts[1:]):
            self.assertEqual(a["info_end"], b["info_start"])
        self.assertEqual(ts[-1]["info_end"], h["header_bytes"])
        for t in ts:
            raw = data[t["info_start"]:t["info_end"]]
            expect = (gb.gstr(t["name"]) + struct.pack("<I", len(t["shape"]))
                      + b"".join(struct.pack("<Q", d) for d in t["shape"]) + struct.pack("<IQ", t["type"], t["rel_offset"]))
            self.assertEqual(raw, expect, t["name"])

    def test_default_output_unchanged(self):
        plain = _parse(self.data, spans=False)
        self.assertNotIn("kv_spans", plain)
        self.assertNotIn("tensor_info_start", plain)
        self.assertEqual(list(plain), ["version", "metadata", "tensors", "data_start", "alignment", "header_bytes"])
        for t in plain["tensors"]:
            self.assertEqual(list(t), TENSOR_KEYS)
        rich = _parse(self.data, spans=True)
        rich.pop("kv_spans")
        rich.pop("tensor_info_start")
        for t in rich["tensors"]:
            t.pop("info_start")
            t.pop("info_end")
        self.assertEqual(rich, plain)

    def test_spans_without_file_size_and_empty_file(self):
        a = gguf_reader.parse(io.BytesIO(self.data), spans=True)
        self.assertEqual(a, _parse(self.data))
        empty = gb.build([], [])
        h = _parse(empty)
        self.assertEqual((h["kv_spans"], h["tensor_info_start"], h["header_bytes"]), ([], 24, 24))


class BuilderTests(_TmpMixin, unittest.TestCase):
    def test_standard_layout_and_patterns(self):
        for align in (32, 64):
            with self.subTest(align=align):
                kvs, ts = gb.moe_model(alignment=align)
                data = gb.build(kvs, ts, alignment=align)
                h = _parse(data)
                self.assertEqual(h["alignment"], align)
                self.assertEqual(h["data_start"] % align, 0)
                off = 0
                for t in h["tensors"]:  # offsets follow info order, each tensor padded
                    self.assertEqual(t["rel_offset"], off)
                    off += t["nbytes"] + (-t["nbytes"]) % align
                self.assertEqual(len(data), h["data_start"] + off)
                up = next(t for t in h["tensors"] if t["name"] == "blk.2.ffn_up_exps.weight")
                per = up["nbytes"] // 8
                for e in range(8):
                    self.assertTrue(data[up["offset"] + e * per:].startswith(f"<blk.2.ffn_up_exps.weight#e{e}>".encode()))


# ---------------------------------------------------------------- normalize_plan / estimate

class NormalizePlanTests(_TmpMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.src, _ = self.model()
        self.m = self.map_of(self.src)

    def test_keep_for_every_expert_layer(self):
        p = prune.normalize_plan(self.m, REMOVE)
        self.assertEqual(p, {"keep": KEEP, "n_keep": 6, "n_experts": 8, "removed": 6, "identity": False})
        empty = prune.normalize_plan(self.m, {})
        self.assertEqual(empty["keep"], {i: list(range(8)) for i in (1, 2, 3)})
        self.assertEqual((empty["n_keep"], empty["removed"], empty["identity"]), (8, 0, True))
        self.assertTrue(prune.normalize_plan(self.m, None)["identity"])

    def test_string_and_int_keys_merge(self):
        p = prune.normalize_plan(self.m, {1: [0], "1": [7], 2: [0, 7], 3: [7, 0]})
        self.assertEqual(p["keep"][1], list(range(1, 7)))
        self.assertEqual(p["removed"], 6)

    def test_summary_map_works_too(self):
        self.assertEqual(prune.normalize_plan(modelmap.summary(self.m), REMOVE)["keep"], KEEP)

    def test_non_uniform(self):
        with self.assertRaisesRegex(prune.PlanError, r"^Remove the same number of experts from every layer") as cm:
            prune.normalize_plan(self.m, {1: [0, 1], 2: [0], 3: [0, 1]})
        self.assertIn("1, 3: 2", str(cm.exception))
        self.assertIn("2: 1", str(cm.exception))
        with self.assertRaises(prune.PlanError):
            prune.normalize_plan(self.m, {1: [0]})

    def test_k_below_top_k_and_remove_all(self):
        rm = {i: list(range(7)) for i in (1, 2, 3)}  # K = 1 < top_k = 2
        with self.assertRaisesRegex(prune.PlanError, r"Keep at least 2 experts"):
            prune.normalize_plan(self.m, rm)
        ok = prune.normalize_plan(self.m, {i: list(range(6)) for i in (1, 2, 3)})
        self.assertEqual(ok["n_keep"], 2)
        no_k = json.loads(json.dumps(self.m))
        no_k["config"]["top_k"] = None
        with self.assertRaisesRegex(prune.PlanError, r"every expert"):
            prune.normalize_plan(no_k, {str(i): list(range(8)) for i in (1, 2, 3)})

    def test_bad_ids(self):
        for ids in ([8], [-1], ["3"], [1.0], [True], [None], "0,1", 5, None):
            with self.subTest(ids=ids):
                with self.assertRaises(prune.PlanError):
                    prune.normalize_plan(self.m, {1: ids, 2: [0], 3: [0]})

    def test_bad_layers(self):
        for key, msg in ((99, "Layer not found: 99"), ("0", "has no experts"), (-1, "Invalid layer index"),
                         ("x", "Invalid layer index"), ("1.0", "Invalid layer index"), (" 1", "Invalid")):
            with self.subTest(key=key):
                with self.assertRaisesRegex(prune.PlanError, msg):
                    prune.normalize_plan(self.m, {key: [0]})
        for bad in ([1, 2], "x", 3):
            with self.assertRaises(prune.PlanError):
                prune.normalize_plan(self.m, bad)
        with self.assertRaises(prune.PlanError):
            prune.normalize_plan({"layers": None}, {})

    def test_error_messages_are_short(self):
        with self.assertRaises(prune.PlanError) as cm:
            prune.normalize_plan(self.m, {1: ["x" * 500], 2: [0], 3: [0]})
        self.assertLess(len(str(cm.exception)), 120)
        self.assertTrue(issubclass(prune.PlanError, ValueError))

    def test_dense_model_is_identity(self):
        dense = {"config": {"top_k": None}, "layers": [{"index": 0, "kind": "dense", "n_experts": 0}]}
        self.assertEqual(prune.normalize_plan(dense, {}),
                         {"keep": {}, "n_keep": 0, "n_experts": 0, "removed": 0, "identity": True})
        with self.assertRaisesRegex(prune.PlanError, "has no experts"):
            prune.normalize_plan(dense, {0: [0]})

    def test_estimate_matches_export(self):
        out = self.path("est", "o.gguf")
        prune.export_gguf(self.src, out, KEEP)
        h = gguf_reader.parse_local(out)
        real = {"bytes": self.m["header_bytes"] + sum(t["nbytes"] for t in h["tensors"]),
                "params": sum(t["numel"] for t in h["tensors"])}
        self.assertEqual(prune.estimate(self.m, KEEP), real)
        self.assertEqual(prune.estimate(modelmap.summary(self.m), KEEP), real)
        self.assertEqual(prune.estimate(self.m, {str(k): v for k, v in KEEP.items()}), real)
        full = prune.estimate(self.m, {})
        self.assertEqual(full, {"bytes": self.m["header_bytes"] + self.m["total_bytes"],
                                "params": self.m["total_params"]})


# ---------------------------------------------------------------- identity export

class IdentityExportTests(_TmpMixin, unittest.TestCase):
    def check_identity(self, src, data, keep, **kw):
        out = self.path("out", "copy.gguf")
        r = prune.export_gguf(src, out, keep, overwrite=True, **kw)
        got = _read(out)
        self.assertEqual(got, data, "identity export must be byte-identical")
        self.assertEqual(r["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual((r["size"], r["identity"], r["path"]), (len(data), True, os.path.abspath(out)))
        self.assertNoLeftovers(out)
        return r

    def test_identity_byte_identical(self):
        src, data = self.model()
        r = self.check_identity(src, data, {})
        self.assertEqual((r["n_experts"], r["n_tensors"]), (8, len(_parse(data)["tensors"])))
        full = prune.normalize_plan(self.map_of(src), {})["keep"]
        self.check_identity(src, data, full, provenance=PROV)  # no provenance on identity
        self.check_identity(src, data, None)

    def test_identity_other_layouts(self):
        cases = {
            "align64": ({"alignment": 64}, {"alignment": 64}),
            "unpadded_tail": ({}, {"pad_tail": False}),
            "unpadded_tail64": ({"alignment": 64}, {"alignment": 64, "pad_tail": False}),
            "v2": ({}, {"version": 2}),
            "no_extras": ({"with_probs_b": False, "with_shexp": False, "all_types": False}, {}),
        }
        for name, (model_kw, build_kw) in cases.items():
            with self.subTest(case=name):
                src, data = self.model(name + ".gguf", build_kw=build_kw, **model_kw)
                self.check_identity(src, data, {})

    def test_identity_unpadded_tail(self):
        kvs, ts = gb.moe_model(all_types=False)
        ts.append(gb.tensor("tail.weight", [3], gb.GT_F32))  # 12 bytes: the tail needs padding
        for pad_tail in (True, False):
            with self.subTest(pad_tail=pad_tail):
                src = self.path(f"tail{pad_tail}.gguf")
                data = gb.write(src, kvs, ts, pad_tail=pad_tail)
                self.assertEqual(len(data) % 32 == 0, pad_tail)
                self.check_identity(src, data, {})
                # a pruned copy keeps the source's choice too
                r = prune.export_gguf(src, self.path(f"tailp{pad_tail}.gguf"), KEEP)
                self.assertEqual(r["size"] % 32 == 0, pad_tail)

    def test_identity_raw_name_and_key_bytes(self):
        kvs = [("general.architecture", gb.STRING, "x"), ("key.café", gb.STRING, "café")]
        ts = [gb.tensor(b"bad\xffname", [64], gb.GT_F32), gb.tensor("ok", [32, 2], gb.GT_Q8_0)]
        src = self.path("raw.gguf")
        data = gb.write(src, kvs, ts)
        self.check_identity(src, data, {})

    def test_identity_dense_model_without_expert_count(self):
        kvs = [("general.architecture", gb.STRING, "llama"), ("llama.block_count", gb.U32, 1)] + gb.all_types_kvs()
        ts = [gb.tensor("token_embd.weight", [256, 4], gb.GT_Q4_K), gb.tensor("blk.0.ffn_up.weight", [32, 8], gb.GT_F16)]
        src = self.path("dense.gguf")
        data = gb.write(src, kvs, ts)
        r = self.check_identity(src, data, {})
        self.assertIsNone(r["n_experts"])
        with self.assertRaisesRegex(prune.PlanError, "Not a MoE model"):
            prune.export_gguf(src, self.path("out", "d2.gguf"), {0: [0]})

    def test_small_chunks(self):
        src, data = self.model()
        normal = prune.export_gguf(src, self.path("a", "p.gguf"), KEEP, provenance=PROV)
        with mock.patch.object(prune, "CHUNK", 1000):
            self.check_identity(src, data, {})
            small = prune.export_gguf(src, self.path("b", "p.gguf"), KEEP, provenance=PROV)
        self.assertEqual(small["sha256"], normal["sha256"])
        self.assertEqual(_read(self.path("a", "p.gguf")), _read(self.path("b", "p.gguf")))


# ---------------------------------------------------------------- pruning export

class PruneExportTests(_TmpMixin, unittest.TestCase):
    def prune_and_check(self, keep=KEEP, K=6, align=32, ec_type=gb.U32, exp_types=None):
        model_kw = {"alignment": align, "expert_count_type": ec_type}
        if exp_types:
            model_kw["exp_types"] = exp_types
        src, data = self.model(f"m{align}_{ec_type}.gguf", build_kw={"alignment": align}, **model_kw)
        out = self.path("out", f"p{align}_{ec_type}.gguf")
        calls = []
        r = prune.export_gguf(src, out, keep, progress=lambda m, f: calls.append((m, f)), provenance=PROV)
        got = _read(out)
        sh, oh = _parse(data), _parse(got)

        self.assertEqual(r, {"path": os.path.abspath(out), "size": len(got), "n_experts": K,
                             "n_tensors": len(sh["tensors"]), "identity": False,
                             "sha256": hashlib.sha256(got).hexdigest()})
        self.assertNoLeftovers(out)

        # tensors: same order, sliced ones byte-exact per kept expert, the rest unchanged
        self.assertEqual([t["name"] for t in oh["tensors"]], [t["name"] for t in sh["tensors"]])
        n_sliced = 0
        for st, ot in zip(sh["tensors"], oh["tensors"]):
            src_bytes, out_bytes = _tensor_bytes(data, st), _tensor_bytes(got, ot)
            self.assertEqual(ot["type"], st["type"])
            m = st["name"].split(".")
            if _sliced_name(st["name"]):
                n_sliced += 1
                layer = int(m[1])
                self.assertEqual(ot["shape"], st["shape"][:-1] + [K], st["name"])
                per = st["nbytes"] // 8
                self.assertEqual(ot["nbytes"], per * K)
                expect = b"".join(src_bytes[e * per:(e + 1) * per] for e in keep[layer])
                self.assertEqual(out_bytes, expect, st["name"])
                if "_exps" in st["name"]:
                    for j, e in enumerate(keep[layer]):
                        tag = f"<{st['name']}#e{e}>".encode()
                        self.assertTrue(out_bytes[j * per:].startswith(tag), (st["name"], j, e))
            else:
                self.assertEqual(ot["shape"], st["shape"], st["name"])
                self.assertEqual(out_bytes, src_bytes, st["name"])
        self.assertEqual(n_sliced, 3 * 5)

        # router rows and selection bias, numerically
        for layer in (1, 2, 3):
            t = next(t for t in oh["tensors"] if t["name"] == f"blk.{layer}.ffn_gate_inp.weight")
            vals = struct.unpack(f"<{256 * K}f", _tensor_bytes(got, t))
            for j, e in enumerate(keep[layer]):
                self.assertEqual(vals[j * 256], layer * 100 + e)
                self.assertEqual(vals[j * 256 + 255], layer * 100 + e + 255 / 1024)
            b = next(t for t in oh["tensors"] if t["name"] == f"blk.{layer}.exp_probs_b.bias")
            self.assertEqual(list(struct.unpack(f"<{K}f", _tensor_bytes(got, b))),
                             [layer * 10 + e / 2 for e in keep[layer]])

        # metadata: raw records unchanged except expert_count; provenance appended at the end
        ss, os_ = sh["kv_spans"], oh["kv_spans"]
        self.assertEqual(len(os_), len(ss) + 3)
        for a, b in zip(ss, os_):
            self.assertEqual((a["key"], a["type"]), (b["key"], b["type"]))
            if a["key"] == "testmoe.expert_count":
                self.assertEqual(oh["metadata"][a["key"]], K)
                self.assertEqual(b["type"], ec_type)
                self.assertEqual(b["end"] - b["start"], a["end"] - a["start"])
            else:
                self.assertEqual(got[b["start"]:b["end"]], data[a["start"]:a["end"]], a["key"])
        self.assertEqual([s["key"] for s in os_[-3:]], list(prune.PROVENANCE_KEYS))
        self.assertTrue(all(s["type"] == gb.STRING for s in os_[-3:]))
        md = oh["metadata"]
        self.assertEqual((md["moeatlas.version"], md["moeatlas.source"]), ("0.2", "m.gguf"))
        self.assertEqual(json.loads(md["moeatlas.plan"]), {str(k): v for k, v in keep.items()})
        self.assertNotIn(" ", md["moeatlas.plan"])

        # alignment and standard layout
        self.assertEqual(oh["alignment"], align)
        self.assertEqual(oh["data_start"] % align, 0)
        for t in oh["tensors"]:
            self.assertEqual(t["offset"] % align, 0, t["name"])
        self.assertEqual(len(got) % align, 0)
        again = prune.export_gguf(out, self.path("again", f"x{align}_{ec_type}.gguf"), {})
        self.assertEqual(_read(again["path"]), got, "output must itself be in standard layout")

        # progress: English messages, fractions in [0, 1] and non-decreasing
        fr = [f for _, f in calls]
        self.assertEqual(fr, sorted(fr))
        self.assertTrue(all(0 <= f <= 1 for f in fr))
        self.assertTrue(any(m.startswith("Copying tensors") for m, _ in calls))
        return got

    def test_prune_byte_exact(self):
        self.prune_and_check()

    def test_prune_alignment_and_types(self):
        self.prune_and_check(align=64, ec_type=gb.I32, exp_types=(gb.GT_Q4_K, gb.GT_F16, gb.GT_Q8_0))
        self.prune_and_check(align=128, ec_type=gb.U64, exp_types=(gb.GT_F32, gb.GT_Q8_0, gb.GT_Q4_K))
        self.prune_and_check(align=32, ec_type=gb.U16)

    def test_prune_to_top_k(self):
        keep = {1: [0, 7], 2: [3, 4], 3: [5, 6]}
        self.prune_and_check(keep=keep, K=2)

    def test_reprune_replaces_provenance(self):
        src, _ = self.model()
        first = prune.export_gguf(src, self.path("o", "a.gguf"), KEEP, provenance=PROV)
        keep2 = {1: [0, 1, 2, 3, 4], 2: [1, 2, 3, 4, 5], 3: [0, 2, 3, 4, 5]}
        second = prune.export_gguf(first["path"], self.path("o", "b.gguf"), keep2,
                                   provenance={"version": "0.2", "source": "a.gguf"})
        h = _parse(_read(second["path"]))
        keys = [s["key"] for s in h["kv_spans"]]
        self.assertEqual(len(keys), len(set(keys)), "duplicate keys break llama.cpp")
        self.assertEqual(keys[-3:], list(prune.PROVENANCE_KEYS))
        self.assertEqual(h["metadata"]["moeatlas.source"], "a.gguf")
        self.assertEqual(h["metadata"]["testmoe.expert_count"], 5)
        self.assertEqual(second["n_experts"], 5)

    def test_prune_without_provenance(self):
        src, data = self.model()
        r = prune.export_gguf(src, self.path("o", "np.gguf"), KEEP)
        h, sh = _parse(_read(r["path"])), _parse(data)
        self.assertEqual(len(h["kv_spans"]), len(sh["kv_spans"]))
        self.assertFalse(any(k.startswith("moeatlas.") for k in h["metadata"]))
        self.assertEqual(h["metadata"]["testmoe.expert_count"], 6)

    def test_group_count_one_is_fine(self):
        src, _ = self.model(extra_kvs=[("testmoe.expert_group_count", gb.U32, 1)])
        self.assertEqual(prune.export_gguf(src, self.path("o", "g1.gguf"), KEEP)["n_experts"], 6)


# ---------------------------------------------------------------- errors

class ExportErrorTests(_TmpMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.src, self.data = self.model()
        self.out = self.path("exports", "x", "x.gguf")

    def assertPlanError(self, keep, regex, src=None, **kw):
        with self.assertRaisesRegex(prune.PlanError, regex):
            prune.export_gguf(src or self.src, self.out, keep, **kw)
        self.assertFalse(os.path.exists(self.out))
        self.assertNoLeftovers(self.out)
        self.assertEqual(_read(self.src if src is None else src)[:4], b"GGUF")

    def test_plan_errors(self):
        self.assertPlanError({1: [0, 1, 2, 3, 4, 5], 2: [0, 1, 2, 3, 4], 3: [0, 1, 2, 3, 4, 5]},
                             r"^Remove the same number of experts")
        self.assertPlanError({1: [0], 2: [1], 3: [2]}, r"Keep at least 2 experts")
        self.assertPlanError({1: [], 2: [], 3: []}, r"every expert")
        self.assertPlanError({1: [0, 1, 8, 3, 4, 5], 2: KEEP[2], 3: KEEP[3]}, r"has no expert 8")
        self.assertPlanError({1: [0, 1, "2", 3, 4, 5], 2: KEEP[2], 3: KEEP[3]}, r"Invalid expert ID")
        self.assertPlanError(dict(KEEP, **{"0": list(range(6))}), r"Layer 0 has no expert tensors")
        self.assertPlanError(dict(KEEP, **{"99": list(range(6))}), r"Layer 99 has no expert tensors")
        self.assertPlanError({1: KEEP[1], 2: KEEP[2]}, r"missing expert layers: 3")
        self.assertPlanError({"x": [0]}, r"Invalid layer index")
        self.assertPlanError([1, 2], r"Invalid pruning plan")

    def test_group_routing_rejected(self):
        src, _ = self.model("g.gguf", extra_kvs=[("testmoe.expert_group_count", gb.U32, 4)])
        self.assertPlanError(KEEP, r"Pruning models with grouped routing is not supported yet", src=src)

    def test_split_and_missing_arch_rejected(self):
        src, _ = self.model("s.gguf", extra_kvs=[("split.count", gb.U16, 2)])
        self.assertPlanError({}, r"filename does not match the split GGUF", src=src)
        p = self.path("noarch.gguf")
        gb.write(p, [("x", gb.U32, 1)], [gb.tensor("t", [4], gb.GT_F32)])
        self.assertPlanError({}, r"general\.architecture", src=p)

    def test_float_expert_count_rejected(self):
        src, _ = self.model("f.gguf", expert_count_type=gb.F32)
        with self.assertRaisesRegex(prune.PlanError, "expert_count"):
            prune.export_gguf(src, self.out, KEEP)

    def test_overwrite(self):
        os.makedirs(os.path.dirname(self.out))
        with open(self.out, "wb") as f:
            f.write(b"old")
        with self.assertRaisesRegex(prune.PlanError, r"^Already exists: x\.gguf$"):
            prune.export_gguf(self.src, self.out, KEEP)
        self.assertEqual(_read(self.out), b"old")
        r = prune.export_gguf(self.src, self.out, KEEP, overwrite=True)
        self.assertEqual(r["n_experts"], 6)
        self.assertEqual(_read(self.out)[:4], b"GGUF")
        self.assertNoLeftovers(self.out)

    def test_no_overwrite_when_destination_appears_during_final_check(self):
        out = Path(self.out)
        out.parent.mkdir(parents=True)
        previous_partial = b"previous partial content"
        Path(self.out + ".partial").write_bytes(previous_partial)
        concurrent_output = b"created during export"
        fingerprint = prune._fingerprint
        checks = 0

        def finish_fingerprint(parts):
            nonlocal checks
            result = fingerprint(parts)
            checks += 1
            if checks == 2:  # final source check, after verifying the temporary GGUF
                with out.open("xb") as f:
                    f.write(concurrent_output)
            return result

        with mock.patch.object(prune, "_fingerprint", side_effect=finish_fingerprint):
            with self.assertRaisesRegex(prune.PlanError, r"^Already exists: x\.gguf$"):
                prune.export_gguf(self.src, self.out, KEEP, overwrite=False)
        self.assertEqual(out.read_bytes(), concurrent_output)
        self.assertNoLeftovers(self.out, existing_partial=previous_partial)

    def test_output_cannot_be_source(self):
        with self.assertRaisesRegex(prune.PlanError, "source file"):
            prune.export_gguf(self.src, self.src, KEEP, overwrite=True)
        self.assertEqual(_read(self.src), self.data)
        os.makedirs(self.out)
        with self.assertRaisesRegex(prune.PlanError, "The output path is a directory"):
            prune.export_gguf(self.src, self.out, KEEP, overwrite=True)

    def test_not_enough_space(self):
        with mock.patch.object(prune.shutil, "disk_usage", return_value=_DiskUsage(1 << 40, 1 << 40, 4096)):
            with self.assertRaisesRegex(prune.PlanError, r"^Not enough free disk space"):
                prune.export_gguf(self.src, self.out, KEEP)
        self.assertNoLeftovers(self.out)
        self.assertFalse(os.path.exists(self.path("exports")), "folders created by the export are removed")

    def test_space_failure_preserves_existing_partial(self):
        os.makedirs(os.path.dirname(self.out))
        previous = b"previous partial content"
        Path(self.out + ".partial").write_bytes(previous)
        usage = _DiskUsage(1 << 40, 1 << 40, 0)
        with mock.patch.object(prune.shutil, "disk_usage", return_value=usage):
            with self.assertRaisesRegex(prune.PlanError, r"^Not enough free disk space"):
                prune.export_gguf(self.src, self.out, KEEP)
        self.assertFalse(os.path.exists(self.out))
        self.assertNoLeftovers(self.out, existing_partial=previous)

    def test_success_preserves_existing_partial(self):
        os.makedirs(os.path.dirname(self.out))
        previous = b"previous partial content"
        Path(self.out + ".partial").write_bytes(previous)

        result = prune.export_gguf(self.src, self.out, KEEP)
        self.assertEqual(result["n_experts"], 6)
        self.assertEqual(_read(self.out)[:4], b"GGUF")
        self.assertNoLeftovers(self.out, existing_partial=previous)

    def test_space_check_includes_margin(self):
        need = len(self.data) + prune.SPACE_MARGIN  # identity copy: same size as the source
        seen = []
        for free, ok in ((need - 1, False), (need, True)):
            usage = _DiskUsage(1 << 40, 0, free)
            with self.subTest(free=free), mock.patch.object(prune.shutil, "disk_usage",
                                                            side_effect=lambda p: seen.append(p) or usage):
                if ok:
                    self.assertEqual(prune.export_gguf(self.src, self.out, {})["size"], len(self.data))
                else:
                    with self.assertRaisesRegex(prune.PlanError, "Not enough free disk space"):
                        prune.export_gguf(self.src, self.out, {})
        self.assertEqual(seen, [os.path.dirname(self.out)] * 2)

    def test_partial_removed_when_progress_fails(self):
        for stage in ("Writing header", "Copying tensors", "Verifying output"):
            def progress(msg, frac, stage=stage):
                if msg.startswith(stage):
                    raise RuntimeError("interrupted")
            with self.subTest(stage=stage):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    prune.export_gguf(self.src, self.out, KEEP, progress=progress, provenance=PROV)
                self.assertNoLeftovers(self.out)
                self.assertFalse(os.path.exists(self.out))
                self.assertFalse(os.path.exists(self.path("exports")))

    def test_failure_keeps_existing_output(self):
        os.makedirs(os.path.dirname(self.out))
        with open(self.out, "wb") as f:
            f.write(b"previous export")
        previous_partial = b"previous partial content"
        Path(self.out + ".partial").write_bytes(previous_partial)

        for stage in ("Copying tensors", "Verifying output"):
            def progress(msg, frac, stage=stage):
                if msg.startswith(stage):
                    raise KeyboardInterrupt

            with self.subTest(stage=stage):
                with self.assertRaises(KeyboardInterrupt):
                    prune.export_gguf(self.src, self.out, KEEP, progress=progress, overwrite=True)
                self.assertEqual(_read(self.out), b"previous export")
                self.assertNoLeftovers(self.out, existing_partial=previous_partial)

    def test_same_size_replacement_is_rejected_before_parse(self):
        with open(self.src, "rb") as f:
            original = os.fstat(f.fileno())
        expected = gguf_reader.file_fingerprint(original)
        replacement, _ = self.model("replacement.gguf")
        os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
        os.replace(replacement, self.src)
        self.assertEqual(os.path.getsize(self.src), original.st_size)

        with mock.patch.object(gguf_reader, "parse", wraps=gguf_reader.parse) as parse:
            with self.assertRaises(gguf_reader.SourceChangedError):
                prune.export_gguf(self.src, self.out, KEEP, expected_fingerprint=expected)
            parse.assert_not_called()
        self.assertFalse(os.path.exists(self.out))
        self.assertNoLeftovers(self.out)

    def test_in_place_source_change_during_copy_keeps_previous_output(self):
        with open(self.src, "rb") as f:
            original = os.fstat(f.fileno())
        expected = gguf_reader.file_fingerprint(original)
        data_start = _parse(self.data)["data_start"]
        os.makedirs(os.path.dirname(self.out))
        with open(self.out, "wb") as f:
            f.write(b"previous export")

        changed = False

        def progress(msg, frac):
            nonlocal changed
            if not changed and msg.startswith("Copying tensors"):
                with open(self.src, "r+b") as f:
                    f.seek(data_start)
                    f.write(struct.pack("<f", 0.125))
                os.utime(self.src, ns=(original.st_atime_ns, original.st_mtime_ns + 2_000_000_000))
                changed = True

        with self.assertRaises(gguf_reader.SourceChangedError):
            prune.export_gguf(self.src, self.out, KEEP, progress=progress, overwrite=True,
                              expected_fingerprint=expected)
        self.assertTrue(changed)
        self.assertEqual(os.path.getsize(self.src), original.st_size)
        self.assertEqual(_read(self.out), b"previous export")
        self.assertNoLeftovers(self.out)

    def test_verification_failure_removes_partial(self):
        real = prune._plan_export

        def tampered(*a, **kw):
            plan = real(*a, **kw)
            plan["expect"][3] = (plan["expect"][3][0], [1, 2, 3], *plan["expect"][3][2:])
            return plan
        with mock.patch.object(prune, "_plan_export", side_effect=tampered):
            with self.assertRaisesRegex(prune.ExportError, "Verification failed"):
                prune.export_gguf(self.src, self.out, KEEP)
        self.assertNoLeftovers(self.out)
        self.assertFalse(os.path.exists(self.out))

    def test_shrinking_source_is_detected(self):
        real = prune._plan_export

        def past_end(*a, **kw):
            plan = real(*a, **kw)
            i, ranges, pad = plan["chunks"][-1]
            start, length = ranges[-1]
            plan["chunks"][-1] = (i, ranges[:-1] + [(start + len(self.data), length)], pad)
            return plan
        with mock.patch.object(prune, "_plan_export", side_effect=past_end):
            with self.assertRaisesRegex(OSError, "shorter"):
                prune.export_gguf(self.src, self.out, KEEP)
        self.assertNoLeftovers(self.out)



# ---------------------------------------------------------------- review fixes (milestone 2)

class ReviewFixTests(_TmpMixin, unittest.TestCase):
    """Cases found by the milestone-2 review: chunk experts, Arctic norm, legacy copy,
    read-only target, cancellation and the leftover sweep."""

    def write_model(self, name, extra_tensors=(), **kw):
        kvs, ts = gb.moe_model(**kw)
        ts = list(ts)
        out_idx = next(i for i, t in enumerate(ts) if t["name"] == "output_norm.weight")
        ts[out_idx:out_idx] = list(extra_tensors)
        p = self.path(name)
        return p, gb.write(p, kvs, ts)

    def assertIdentity(self, src, data):
        out = self.path("copy", os.path.basename(src))
        r = prune.export_gguf(src, out, {})
        self.assertTrue(r["identity"])
        self.assertEqual(_read(out), data)

    def test_experts_per_group_rejected(self):
        src, data = self.write_model("grove.gguf", extra_kvs=[("testmoe.experts_per_group", gb.U32, 2)])
        out = self.path("o", "g.gguf")
        with self.assertRaisesRegex(prune.PlanError, "grouped experts"):
            prune.export_gguf(src, out, KEEP)
        self.assertNoLeftovers(out)
        m = self.map_of(src)
        self.assertEqual(m["config"]["experts_per_group"], 2)
        with self.assertRaisesRegex(prune.PlanError, "grouped experts"):
            prune.normalize_plan(m, REMOVE)
        self.assertTrue(prune.normalize_plan(m, {})["identity"])
        self.assertIdentity(src, data)

    def test_experts_per_group_one_is_fine(self):
        src, _ = self.write_model("g1.gguf", extra_kvs=[("testmoe.experts_per_group", gb.U32, 1)])
        self.assertEqual(prune.normalize_plan(self.map_of(src), REMOVE)["n_keep"], 6)
        self.assertEqual(prune.export_gguf(src, self.path("o", "g1.gguf"), KEEP)["n_experts"], 6)

    def test_chunk_expert_tensors_rejected(self):
        chunk = [gb.tensor(f"blk.{i}.ffn_{k}_chexps.weight", [256, 256, 4], gb.GT_Q8_0, experts=True)
                 for i in (1, 2, 3) for k in ("gate", "up")]
        src, data = self.write_model("chexps.gguf", extra_tensors=chunk)
        with self.assertRaisesRegex(prune.PlanError, "grouped experts"):
            prune.export_gguf(src, self.path("o", "c.gguf"), KEEP)
        with self.assertRaisesRegex(prune.PlanError, "grouped experts"):
            prune.normalize_plan(self.map_of(src), REMOVE)
        self.assertIdentity(src, data)

    def test_hash_routing_rejects_pruning_but_allows_full_copy(self):
        cases = {
            "metadata": {"extra_kvs": [("testmoe.hash_layer_count", gb.U32, 1)]},
            "tensor": {"extra_tensors": [_HASH_ROUTE_TABLE]},
        }
        for case, options in cases.items():
            with self.subTest(case=case):
                src, data = self.write_model(f"hash-{case}.gguf", **options)
                out = self.path("pruned", f"hash-{case}.gguf")
                with self.assertRaisesRegex(prune.PlanError, "Pruning models with hash-based routing"):
                    prune.export_gguf(src, out, KEEP)
                self.assertFalse(os.path.exists(out))
                self.assertNoLeftovers(out)
                self.assertFalse(os.path.exists(os.path.dirname(out)))
                self.assertIdentity(src, data)

    def test_arctic_norm_exps_copied_unchanged(self):
        norms = [gb.tensor(f"blk.{i}.ffn_norm_exps.weight", [256], gb.GT_F32) for i in (1, 2, 3)]
        src, data = self.write_model("arctic.gguf", extra_tensors=norms)
        self.assertFalse(prune.is_expert_tensor("blk.1.ffn_norm_exps.weight", 1))
        self.assertTrue(prune.is_expert_tensor("blk.1.ffn_gate_exps.weight", 1))
        self.assertEqual(modelmap.classify_gguf("blk.1.ffn_norm_exps.weight")[1], "norm")
        m = self.map_of(src)
        plan = prune.normalize_plan(m, REMOVE)
        self.assertEqual(plan["keep"], {1: KEEP[1], 2: KEEP[2], 3: KEEP[3]})
        out = self.path("o", "a.gguf")
        prune.export_gguf(src, out, plan["keep"])
        res = _read(out)
        src_t = {t["name"]: t for t in _parse(data)["tensors"]}
        out_t = {t["name"]: t for t in _parse(res)["tensors"]}
        for i in (1, 2, 3):
            n = f"blk.{i}.ffn_norm_exps.weight"
            self.assertEqual(out_t[n]["shape"], [256])
            self.assertEqual(_tensor_bytes(res, out_t[n]), _tensor_bytes(data, src_t[n]))
            self.assertEqual(out_t[f"blk.{i}.ffn_gate_exps.weight"]["shape"][-1], 6)

    def legacy_model(self):
        E = 4
        kvs = [("general.architecture", gb.STRING, "llama"), ("llama.block_count", gb.U32, 2),
               ("llama.embedding_length", gb.U32, 64), ("llama.expert_count", gb.U32, E),
               ("llama.expert_used_count", gb.U32, 2)]
        ts = [gb.tensor("token_embd.weight", [64, 32], gb.GT_F16)]
        for i in range(2):
            ts.append(gb.tensor(f"blk.{i}.ffn_gate_inp.weight", [64, E], gb.GT_F32))
            ts += [gb.tensor(f"blk.{i}.ffn_{k}.{e}.weight", [64, 64], gb.GT_F16)
                   for e in range(E) for k in ("gate", "up", "down")]
        p = self.path("legacy.gguf")
        return p, gb.write(p, kvs, ts)

    def test_legacy_full_copy_works_and_prune_is_rejected(self):
        src, data = self.legacy_model()
        m = self.map_of(src)
        self.assertTrue(m["config"].get("legacy_experts"))
        plan = prune.normalize_plan(m, {})
        self.assertTrue(plan["identity"])
        out = self.path("o", "legacy-copy.gguf")
        r = prune.export_gguf(src, out, plan["keep"])
        self.assertTrue(r["identity"])
        self.assertEqual(_read(out), data)
        with self.assertRaisesRegex(prune.PlanError, "legacy GGUF models with separate tensors"):
            prune.normalize_plan(m, {0: [0, 1], 1: [2, 3]})

    def test_readonly_target_is_named_before_writing(self):
        import stat
        src, _ = self.model()
        out = self.path("o", "ro.gguf")
        os.makedirs(os.path.dirname(out))
        Path(out).write_bytes(b"old")
        os.chmod(out, stat.S_IREAD)
        try:
            with mock.patch.object(prune, "_write", side_effect=AssertionError("must not write")):
                with self.assertRaisesRegex(prune.PlanError, r"^The destination file is read-only: ro\.gguf"):
                    prune.export_gguf(src, out, KEEP, overwrite=True)
        finally:
            os.chmod(out, stat.S_IREAD | stat.S_IWRITE)
        self.assertEqual(_read(out), b"old")
        self.assertNoLeftovers(out)

    def test_target_in_use_message_kept(self):
        src, _ = self.model()
        out = self.path("o", "busy.gguf")
        with mock.patch.object(prune.os, "replace", side_effect=PermissionError(13, "in use")):
            with self.assertRaisesRegex(prune.PlanError, "Another program.*is using the destination file"):
                prune.export_gguf(src, out, KEEP, overwrite=True)
        self.assertNoLeftovers(out)

    def test_cancel_before_and_during_copy(self):
        import threading
        src, _ = self.model()
        out = self.path("exports", "x", "x.gguf")
        ev = threading.Event()
        ev.set()
        with self.assertRaises(prune.ExportCancelled):
            prune.export_gguf(src, out, KEEP, cancel=ev)
        self.assertNoLeftovers(out)
        self.assertFalse(os.path.exists(self.path("exports")), "folders created by the export are removed")
        ev.clear()
        seen = []

        def progress(msg, frac):
            seen.append(msg)
            if msg.startswith("Copying tensors"):
                ev.set()
        with self.assertRaisesRegex(prune.ExportCancelled, "Export cancelled"):
            prune.export_gguf(src, out, KEEP, progress=progress, cancel=ev)
        self.assertTrue(any(m.startswith("Copying tensors") for m in seen))
        self.assertFalse(os.path.exists(self.path("exports")))
        ev.clear()
        self.assertEqual(prune.export_gguf(src, out, KEEP, cancel=ev)["n_experts"], 6)

    def test_sweep_partials(self):
        root = self.path("root")
        a, b = os.path.join(root, "a"), os.path.join(root, "b")
        os.makedirs(a)
        os.makedirs(b)
        for p in (os.path.join(a, ".moeatlas-1.partial"), os.path.join(root, ".moeatlas-2.partial"),
                  os.path.join(b, ".moeatlas-3.partial")):
            Path(p).write_bytes(b"x" * 10)
        Path(b, "keep.gguf").write_bytes(b"GGUF")
        Path(b, "other.partial").write_bytes(b"not ours")
        os.makedirs(os.path.join(root, "c", ".moeatlas-dir.partial"))
        self.assertEqual(prune.sweep_partials(root, min_age=0), 3)
        self.assertFalse(os.path.exists(a), "emptied export folder removed")
        self.assertEqual(sorted(os.listdir(b)), ["keep.gguf", "other.partial"])
        self.assertTrue(os.path.isdir(os.path.join(root, "c", ".moeatlas-dir.partial")))
        self.assertTrue(os.path.isdir(root))
        self.assertEqual(prune.sweep_partials(self.path("missing")), 0)

    @unittest.skipUnless(os.name == "nt", "Windows refuses to delete a file that is open")
    def test_sweep_keeps_file_another_export_writes(self):
        root = self.path("root2")
        os.makedirs(os.path.join(root, "x"))
        p = os.path.join(root, "x", ".moeatlas-live.partial")
        with open(p, "wb") as f:
            f.write(b"live")
            self.assertEqual(prune.sweep_partials(root), 0)
        self.assertTrue(os.path.exists(p))
        self.assertEqual(prune.sweep_partials(root), 1)

    def test_sweep_skips_links_and_junctions(self):
        import subprocess
        root = self.path("root4")
        target = self.path("elsewhere", "bigmodel")
        os.makedirs(root)
        os.makedirs(target)
        Path(target, "bigmodel.gguf").write_bytes(b"GGUF")
        Path(target, ".moeatlas-abc.partial").write_bytes(b"x")
        link = os.path.join(root, "bigmodel")
        made = False
        if os.name == "nt":
            r = subprocess.run(["cmd", "/c", "mklink", "/J", link, target], capture_output=True)
            made = r.returncode == 0
        if not made:
            try:
                os.symlink(target, link, target_is_directory=True)
                made = True
            except (OSError, NotImplementedError):
                pass
        if not made:
            self.skipTest("cannot create a junction or directory symlink here")
        self.assertEqual(prune.sweep_partials(root, min_age=0), 0)
        self.assertTrue(os.path.lexists(link), "the user's link is kept")
        self.assertEqual(sorted(os.listdir(target)), [".moeatlas-abc.partial", "bigmodel.gguf"])
        os.rmdir(link) if os.name == "nt" and not os.path.islink(link) else os.unlink(link)

    @unittest.skipIf(os.name == "nt", "min_age only applies off Windows")
    def test_sweep_respects_min_age(self):
        root = self.path("root3")
        os.makedirs(root)
        Path(root, ".moeatlas-new.partial").write_bytes(b"x")
        self.assertEqual(prune.sweep_partials(root, min_age=3600), 0)


# ---------------------------------------------------------------- split sources (milestone 5)

class SplitExportTests(_TmpMixin, unittest.TestCase):
    """A split set (llama-gguf-split layout, any part given) is exported as ONE file."""

    def split(self, prefix="M", n_parts=3, model_kw=None, **kw):
        kvs, ts = gb.moe_model(**(model_kw or {}))
        paths, datas = sb.write_split(self.tmp, prefix, kvs, ts, n_parts, **kw)
        return kvs, ts, paths, datas

    def source_tensors(self, datas):
        """name -> bytes of every tensor of the set, parsed part by part."""
        out = {}
        for data in datas:
            h = _parse(data)
            for t in h["tensors"]:
                out[t["name"]] = _tensor_bytes(data, t)
        return out

    def assertSplitError(self, src, regex):
        out = self.path("exports", "s", "s.gguf")
        with self.assertRaisesRegex(prune.PlanError, regex):
            prune.export_gguf(src, out, KEEP)
        self.assertFalse(os.path.exists(out))
        self.assertNoLeftovers(out)
        self.assertFalse(os.path.exists(self.path("exports")))

    def test_hash_routing_table_in_later_part_rejects_pruning(self):
        kvs, tensors = gb.moe_model()
        paths, data = sb.write_split(self.tmp, "hash", kvs, tensors + [_HASH_ROUTE_TABLE],
                                     groups=[tensors, [_HASH_ROUTE_TABLE]])
        self.assertSplitError(paths[0], "Pruning models with hash-based routing")

        out = self.path("copy.gguf")
        result = prune.export_gguf(paths[0], out, {})
        self.assertTrue(result["identity"])
        self.assertEqual(self.source_tensors([_read(out)]), self.source_tensors(data))
        self.assertNoLeftovers(out)

    def test_identity_export_is_one_valid_file(self):
        for n_parts, first_empty in ((2, False), (3, True), (5, False)):
            with self.subTest(n_parts=n_parts, first_empty=first_empty):
                kvs, ts, paths, datas = self.split(f"I{n_parts}{first_empty}", n_parts, first_empty=first_empty)
                self.assertEqual(_parse(datas[0])["tensors"] == [], first_empty)
                out = self.path("out", f"id{n_parts}{first_empty}.gguf")
                calls = []
                r = prune.export_gguf(paths[-1], out, {}, progress=lambda m, f: calls.append((m, f)))
                got = _read(out)
                h = _parse(got)
                self.assertTrue(r["identity"])
                self.assertEqual((r["n_tensors"], r["n_experts"], r["size"]), (len(ts), 8, len(got)))
                self.assertEqual(r["sha256"], hashlib.sha256(got).hexdigest())
                for key in gguf_reader.SPLIT_KEYS:
                    self.assertNotIn(key, h["metadata"])
                self.assertEqual([s["key"] for s in h["kv_spans"]], [k for k, _, _ in kvs])
                self.assertEqual([t["name"] for t in h["tensors"]], [t["name"] for t in ts])
                src = self.source_tensors(datas)
                for t in h["tensors"]:
                    self.assertEqual(_tensor_bytes(got, t), src[t["name"]], t["name"])
                    self.assertEqual(t["offset"] % 32, 0)
                self.assertEqual(got, gb.build(kvs, ts), "merged layout equals the standard single file")
                fr = [f for _, f in calls]
                self.assertEqual(fr, sorted(fr))
                self.assertTrue(any(m.startswith("Copying tensors") for m, _ in calls))
                self.assertNoLeftovers(out)

    def test_single_and_split_sources_give_identical_files(self):
        # Same KV set (minus split keys) and tensor order: the outputs are byte-identical.
        cases = {
            "align32": ({}, {}, {}),
            "align64": ({"alignment": 64}, {"alignment": 64}, {}),
            "split_keys_in_middle": ({}, {}, {"split_at": 3}),
            "later_parts_align64": ({}, {}, {"part_alignment": 64}),
            "unpadded_tail": ({}, {"pad_tail": False}, {}),
            "first_part_empty": ({}, {}, {"first_empty": True}),
        }
        for name, (model_kw, build_kw, split_kw) in cases.items():
            kvs, ts = gb.moe_model(**model_kw)
            single = self.path(f"{name}.gguf")
            gb.write(single, kvs, ts, **build_kw)
            paths, _ = sb.write_split(self.tmp, f"S-{name}", kvs, ts, 3, **dict(build_kw, **split_kw))
            for keep in ({}, KEEP):
                with self.subTest(case=name, pruned=bool(keep)):
                    a = prune.export_gguf(single, self.path("a", f"{name}{len(keep)}.gguf"), keep, provenance=PROV)
                    b = prune.export_gguf(paths[1], self.path("b", f"{name}{len(keep)}.gguf"), keep, provenance=PROV)
                    self.assertEqual(_read(a["path"]), _read(b["path"]))
                    a.pop("path")
                    b.pop("path")
                    self.assertEqual(a, b)

    def test_validation_errors(self):
        kvs, ts = gb.moe_model()
        total = len(ts)

        def make(prefix, set_kvs=kvs, **kw):
            return sb.write_split(self.tmp, prefix, set_kvs, ts, 3, **kw)[0]

        p = make("miss")
        os.remove(p[1])
        for given in (p[0], p[2]):
            self.assertSplitError(given, r"^Missing GGUF shard: miss-00002-of-00003\.gguf$")
        self.assertSplitError(make("no", part_kvs={1: sb.split_kvs(2, 3, total)})[0],
                              r"does not match the expected shard \(2/3\): no-00002-of-00003\.gguf")
        self.assertSplitError(make("cnt", part_kvs={2: sb.split_kvs(2, 4, total)})[0],
                              r"does not match the expected shard \(3/3\)")
        self.assertSplitError(make("tot", total=total + 1)[1], rf"{total} tensors, expected {total + 1}")
        self.assertSplitError(make("tot2", part_kvs={1: sb.split_kvs(1, 3, total + 1)})[0],
                              r"Conflicting total tensor count")
        groups = sb.partition(ts, 3)
        groups[2] = groups[2] + [groups[1][0]]
        self.assertSplitError(make("dup", groups=groups)[2], r"^Duplicate tensor name")
        noarch = [kv for kv in kvs if kv[0] != "general.architecture"]
        self.assertSplitError(make("arch", set_kvs=noarch)[0], r"general\.architecture")
        p = make("ren")
        renamed = self.path("renamed.gguf")
        os.replace(p[0], renamed)
        self.assertSplitError(renamed, r"^The filename does not match the split GGUF \(3 shards\): renamed\.gguf$")
        wrong = self.path("ren-00001-of-00002.gguf")
        os.replace(renamed, wrong)
        self.assertSplitError(wrong, r"filename does not match the split GGUF")

    def test_output_cannot_be_a_part(self):
        _, _, paths, datas = self.split("P")
        with self.assertRaisesRegex(prune.PlanError, "source file"):
            prune.export_gguf(paths[0], paths[2], KEEP, overwrite=True)
        self.assertEqual([_read(p) for p in paths], datas)

    def test_source_fingerprint(self):
        _, _, paths, datas = self.split("F")
        fp = ("split",) + tuple(gguf_reader.file_fingerprint(os.stat(p)) for p in paths)
        for given in paths:
            self.assertEqual(gguf_reader.source_fingerprint(given), fp)
        self.assertEqual(gguf_reader.source_fingerprint(paths[1], count=3), fp)
        self.assertEqual(sources.load(paths[2])[1]["_source_fingerprint"], fp)
        self.assertEqual(gguf_reader.as_fingerprint(json.loads(json.dumps(fp))), fp)
        single, _ = self.model("single.gguf")
        self.assertEqual(gguf_reader.source_fingerprint(single), gguf_reader.file_fingerprint(os.stat(single)))
        # a merged file named like a part: its header decides
        merged, _ = self.model("x-00001-of-00002.gguf")
        self.assertEqual(gguf_reader.source_fingerprint(merged), gguf_reader.file_fingerprint(os.stat(merged)))
        os.remove(paths[2])
        with self.assertRaises(FileNotFoundError):
            gguf_reader.source_fingerprint(paths[0])

    def test_expected_fingerprint(self):
        _, _, paths, _ = self.split("E")
        fp = gguf_reader.source_fingerprint(paths[0])
        a = prune.export_gguf(paths[0], self.path("o", "a.gguf"), KEEP, expected_fingerprint=fp)
        b = prune.export_gguf(paths[2], self.path("o", "b.gguf"), KEEP,
                              expected_fingerprint=json.loads(json.dumps(fp)))  # JSON lists work too
        self.assertEqual(a["sha256"], b["sha256"])
        out = self.path("o", "x.gguf")
        # the single-file fingerprint of part 1 does not identify the set
        with self.assertRaises(gguf_reader.SourceChangedError):
            prune.export_gguf(paths[0], out, KEEP, expected_fingerprint=fp[1])
        # a part that is not in the set at all is rejected before parsing
        with mock.patch.object(gguf_reader, "parse", wraps=gguf_reader.parse) as parse:
            with self.assertRaises(gguf_reader.SourceChangedError):
                prune.export_gguf(paths[0], out, KEEP, expected_fingerprint=("split", (1, 2, 3, 4)))
            parse.assert_not_called()
        # another part changed since the plan was made
        st = os.stat(paths[2])
        os.utime(paths[2], ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
        with self.assertRaises(gguf_reader.SourceChangedError):
            prune.export_gguf(paths[0], out, KEEP, expected_fingerprint=fp)
        self.assertFalse(os.path.exists(out))
        self.assertNoLeftovers(out)

    def test_part_changed_during_copy_keeps_previous_output(self):
        _, _, paths, datas = self.split("C")
        fp = gguf_reader.source_fingerprint(paths[1])
        last = _parse(datas[2])
        out = self.path("o", "c.gguf")
        os.makedirs(os.path.dirname(out))
        Path(out).write_bytes(b"previous export")
        st = os.stat(paths[2])
        changed = False

        def progress(msg, frac):
            nonlocal changed
            if not changed and msg.startswith("Copying tensors"):
                with open(paths[2], "r+b") as f:
                    f.seek(last["data_start"])
                    f.write(b"\x01\x02\x03\x04")
                os.utime(paths[2], ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
                changed = True

        with self.assertRaises(gguf_reader.SourceChangedError):
            prune.export_gguf(paths[1], out, KEEP, progress=progress, overwrite=True, expected_fingerprint=fp)
        self.assertTrue(changed)
        self.assertEqual(_read(out), b"previous export")
        self.assertNoLeftovers(out)

    def test_cancel_cleans_up(self):
        import threading
        _, _, paths, _ = self.split("X")
        out = self.path("exports", "x", "x.gguf")
        ev = threading.Event()

        def progress(msg, frac):
            if msg.startswith("Copying tensors"):
                ev.set()
        with self.assertRaises(prune.ExportCancelled):
            prune.export_gguf(paths[0], out, KEEP, progress=progress, cancel=ev)
        self.assertNoLeftovers(out)
        self.assertFalse(os.path.exists(self.path("exports")), "folders created by the export are removed")
        ev.clear()
        self.assertEqual(prune.export_gguf(paths[0], out, KEEP, cancel=ev)["n_experts"], 6)

    def test_space_check_and_failure_cleanup(self):
        _, _, paths, _ = self.split("Q")
        out = self.path("exports", "q", "q.gguf")
        with mock.patch.object(prune.shutil, "disk_usage", return_value=_DiskUsage(1 << 40, 1 << 40, 4096)):
            with self.assertRaisesRegex(prune.PlanError, r"^Not enough free disk space"):
                prune.export_gguf(paths[0], out, KEEP)
        self.assertFalse(os.path.exists(self.path("exports")))

    def test_map_plan_and_estimate(self):
        _, _, paths, _ = self.split("M", first_empty=True)
        _, m, _ = sources.load(paths[0])
        plan = prune.normalize_plan(m, REMOVE)
        self.assertEqual(plan["keep"], KEEP)
        out = self.path("o", "m.gguf")
        prune.export_gguf(paths[0], out, plan["keep"])
        h = gguf_reader.parse_local(out)
        real = {"bytes": m["header_bytes"] + sum(t["nbytes"] for t in h["tensors"]),
                "params": sum(t["numel"] for t in h["tensors"])}
        self.assertEqual(prune.estimate(m, KEEP), real)
        self.assertEqual(prune.estimate(modelmap.summary(m), KEEP), real)


# ---------------------------------------------------------------- masked sources (milestone 5 review)

GATED = [("testmoe.expert_gating_func", gb.U32, 2)]   # sigmoid: mask.apply accepts the fixture


class MaskedSourceTests(_TmpMixin, unittest.TestCase):
    """export_gguf never copies an active expert mask (mask.py) into its output."""

    def split(self, prefix, n_parts=3):
        kvs, ts = gb.moe_model(extra_kvs=GATED)
        return sb.write_split(self.tmp, prefix, kvs, ts, n_parts)

    def assertRefused(self, src, keep, regex):
        out = self.path("exports", "m", "m.gguf")
        with self.assertRaisesRegex(prune.PlanError, regex):
            prune.export_gguf(src, out, keep)
        self.assertFalse(os.path.exists(out))
        self.assertNoLeftovers(out)
        self.assertFalse(os.path.exists(self.path("exports")))

    def age(self, paths, seconds=1000):
        """Move the mtimes into the past, so that any in-place write changes the fingerprint
        (NTFS timestamps can be as coarse as the clock tick)."""
        for p in paths:
            st = os.stat(p)
            os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns - seconds * 1_000_000_000))

    def test_masked_split_set_and_file_are_refused(self):
        paths, datas = self.split("MS")
        mask.apply(paths[1], KEEP)
        for src in paths:
            for keep in ({}, KEEP):  # identity (a merge) and a real prune
                with self.subTest(src=os.path.basename(src), identity=not keep):
                    self.assertRefused(src, keep, r"^The model is masked \(virtual pruning is active\)\. "
                                                  r"Run unmask first\.$")
        single, data = self.model("single.gguf", extra_kvs=GATED)
        mask.apply(single, KEEP)
        self.assertRefused(single, {}, r"^The model is masked")
        self.assertRefused(single, KEEP, r"^The model is masked")
        mask.restore(paths[0])
        mask.restore(single)
        self.assertEqual([_read(p) for p in paths], datas)
        r = prune.export_gguf(paths[2], self.path("o", "ok.gguf"), KEEP)
        self.assertEqual(r["n_experts"], 6)
        r = prune.export_gguf(single, self.path("o", "ok1.gguf"), {})
        self.assertEqual(_read(r["path"]), data)

    def test_mask_bytes_without_state_file_are_refused(self):
        paths, _ = self.split("ML")
        mask.apply(paths[0], KEEP)
        os.remove(paths[0] + mask.STATE_SUFFIX)  # the state file was lost, the bytes are still masked
        for keep in ({}, KEEP):
            with self.subTest(identity=not keep):
                self.assertRefused(paths[2], keep, r"^Found a masked value \(-1e9\) in tensor blk\.1\.exp_probs_b\.bias, "
                                                   r"but the mask state file is missing")
        single, _ = self.model("single.gguf", extra_kvs=GATED)
        mask.apply(single, KEEP)
        os.remove(single + mask.STATE_SUFFIX)
        self.assertRefused(single, KEEP, r"^Found a masked value \(-1e9\) in tensor blk\.1\.exp_probs_b\.bias")

    def test_mask_word_elsewhere_is_not_a_mask(self):
        # only blk.N.exp_probs_b.bias (F32, 1-D) is checked: -1e9 in another tensor is ordinary data
        kvs, ts = gb.moe_model()
        word = gguf_reader.MASK_WORD * 256  # F32 [n_embd=256]
        ts = [gb.tensor(t["name"], t["shape"], t["type"], data=word) if t["name"] == "blk.1.attn_norm.weight" else t
              for t in ts]
        p = self.path("word.gguf")
        data = gb.write(p, kvs, ts)
        r = prune.export_gguf(p, self.path("o", "w.gguf"), {})
        self.assertEqual(_read(r["path"]), data)

    def test_mask_applied_during_the_copy_is_detected(self):
        """The CLI passes no expected_fingerprint: the fingerprint taken at open still guards the copy."""
        for case in ("apply", "apply_then_restore", "with_expected"):
            with self.subTest(case=case):
                paths, datas = self.split(f"D{case}")
                self.age(paths)
                out = self.path("o", case, "d.gguf")
                calls = []

                def progress(msg, frac):
                    if msg.startswith("Copying tensors") and not calls:
                        calls.append(mask.apply(paths[0], KEEP))
                    elif msg == "Verifying output" and case == "apply_then_restore":
                        calls.append(mask.restore(paths[0]))  # bytes back, but part of the copy was masked
                expected = gguf_reader.source_fingerprint(paths[0]) if case == "with_expected" else None
                with self.assertRaises(gguf_reader.SourceChangedError):
                    prune.export_gguf(paths[1], out, KEEP, progress=progress, expected_fingerprint=expected)
                self.assertEqual(len(calls), 2 if case == "apply_then_restore" else 1)
                self.assertFalse(os.path.exists(out))
                self.assertNoLeftovers(out)
                if case != "apply_then_restore":
                    mask.restore(paths[0])
                self.assertEqual([_read(p) for p in paths], datas)


if __name__ == "__main__":
    unittest.main()
