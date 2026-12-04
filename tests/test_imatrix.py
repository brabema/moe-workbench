"""Tests for moeatlas.imatrix and the imatrix-related parts of moeatlas.routing.

Synthetic imatrix files come from tests/imatrix_build.py and live in temp dirs. No internet:
remote.fetch_range is replaced by imatrix_build.FakeRange, or talks to a local http.server on
127.0.0.1. RealHeaderTests use the saved first 1 MiB of the Unsloth GLM-5.3 imatrix when the
copy exists (skipped otherwise).
"""
import io
import math
import os
import shutil
import struct
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import gguf_build as gb  # noqa: E402
import imatrix_build as ib  # noqa: E402
from moeatlas import gguf_reader, imatrix, remote, routing  # noqa: E402

URL = "https://example.invalid/imatrix.gguf"
REAL_DIR = os.environ.get("MOEATLAS_IMATRIX_HEAD_DIR", os.path.join(
    tempfile.gettempdir(), "claude", "3eba585f08250363", "d2928700-f50e-4768-90ec-619d9f3f47c8",
    "scratchpad", "m5", "research", "dl_imatrix_header"))
REAL_SIZE = 1132688832   # imatrix_unsloth.gguf_file on Hugging Face


def _counts_tensor(name, values, shape=None, ggml_type=gb.GT_F32):
    data = ib.f32_bytes(values) if ggml_type == gb.GT_F32 else bytes(gb.nbytes(ggml_type, shape))
    return gb.tensor(name, shape or [1, len(values)], ggml_type, data=data)


class _TmpMixin:
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="moeatlas-imatrix-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, data, name="imatrix.gguf"):
        p = os.path.join(self.tmp, name)
        with open(p, "wb") as f:
            f.write(data)
        return p

    def build(self, name="imatrix.gguf", **kw):
        data, expect = ib.build(**kw)
        return self.write(data, name), data, expect


# ---------------------------------------------------------------- local files

class ReadLocalTests(_TmpMixin, unittest.TestCase):
    def test_counts_and_metadata(self):
        p, data, expect = self.build()
        r = imatrix.read(p)
        self.assertEqual(r["format"], "gguf-imatrix")
        self.assertEqual(r["datasets"], ["calib.txt"])
        self.assertEqual((r["chunk_count"], r["chunk_size"]), (12, 512))
        self.assertEqual(r["n_experts"], 4)
        self.assertEqual(list(r["layers"]), ["1", "2", "3"])
        for il in (1, 2, 3):
            self.assertEqual(r["layers"][str(il)], {"count": expect["count"][il]})
        self.assertEqual(r["rows"], expect["rows"])
        self.assertEqual(r["file_size"], len(data))
        self.assertEqual(r["source"], p)
        h = gguf_reader.parse(io.BytesIO(data), len(data))
        self.assertEqual(r["bytes_read"], h["header_bytes"] + 3 * 4 * 4)

    def test_act_sums_down_in_sum2(self):
        p, _, expect = self.build()
        r = imatrix.read(p, act=True)
        for il in (1, 2, 3):
            L = r["layers"][str(il)]
            self.assertEqual(L["count"], expect["count"][il])
            self.assertEqual(L["act"], expect["act"][il])

    def test_act_layers_limit_and_imply_act(self):
        p, _, expect = self.build()
        r = imatrix.read(p, act_layers=["2"])
        self.assertNotIn("act", r["layers"]["1"])
        self.assertEqual(r["layers"]["2"]["act"], expect["act"][2])
        self.assertNotIn("act", r["layers"]["3"])
        with self.assertRaises(imatrix.ImatrixError):
            imatrix.read(p, act_layers=["x"])

    def test_act_read_in_expert_aligned_parts(self):
        p, _, expect = self.build(n_experts=8, n_ff=16)
        for part in (16 * 4 * 3, 1):   # three experts per part; one expert per part
            with mock.patch.object(imatrix, "PART_BYTES", part):
                r = imatrix.read(p, act=True)
            for il in (1, 2, 3):
                self.assertEqual(r["layers"][str(il)]["act"], expect["act"][il])

    def test_prefers_down_then_gate(self):
        other = [9.0, 9.0, 9.0, 1.0]
        gate = {"blk.2.ffn_gate_exps.weight.counts": _counts_tensor("blk.2.ffn_gate_exps.weight.counts", other)}
        p, _, expect = self.build(override=gate)
        self.assertEqual(imatrix.read(p)["layers"]["2"]["count"], expect["count"][2])
        drop = ("blk.2.ffn_down_exps.weight.counts", "blk.2.ffn_down_exps.weight.in_sum2")
        p, _, _ = self.build(name="b.gguf", override=gate, drop=drop)
        r = imatrix.read(p, act=True)
        self.assertEqual(r["layers"]["2"], {"count": other})          # gate counts, no act
        self.assertIn("act", r["layers"]["1"])

    def test_fused_gate_up_and_unknown_kinds(self):
        p, _, expect = self.build(kinds=("ffn_gate_up_exps",))
        r = imatrix.read(p, act=True)
        self.assertEqual(r["layers"]["1"], {"count": expect["count"][1]})
        p, _, expect = self.build(name="b.gguf", kinds=("ffn_foo_exps",))
        self.assertEqual(imatrix.read(p)["layers"]["3"]["count"], expect["count"][3])

    def test_newer_format_extras_are_ignored(self):
        p, _, expect = self.build(new_format=True)
        r = imatrix.read(p, act=True)
        self.assertEqual(r["layers"]["3"]["count"], expect["count"][3])
        self.assertEqual(r["layers"]["3"]["act"], expect["act"][3])

    def test_without_general_type_pairs_are_accepted(self):
        for new in (False, True):
            p, _, expect = self.build(name=f"t{new}.gguf", general_type=None, datasets=None,
                                      chunk_count=None, chunk_size=None, new_format=new)
            r = imatrix.read(p)
            self.assertEqual(r["layers"]["1"]["count"], expect["count"][1])
            self.assertEqual((r["datasets"], r["chunk_count"], r["chunk_size"]), ([], None, None))

    def test_without_general_type_unpaired_is_rejected(self):
        p, _, _ = self.build(general_type=None, drop=("blk.1.attn_q.weight.counts",))
        with self.assertRaisesRegex(imatrix.ImatrixError, "imatrix file"):
            imatrix.read(p)

    def test_model_gguf_is_rejected(self):
        kvs, ts = gb.moe_model(all_types=False)
        p = self.write(gb.build(kvs, ts), "model.gguf")
        with self.assertRaisesRegex(imatrix.ImatrixError, "imatrix file"):
            imatrix.read(p)
        p, _, _ = self.build(name="typed.gguf", general_type="model")
        with self.assertRaisesRegex(imatrix.ImatrixError, "general.type"):
            imatrix.read(p)

    def test_dense_only_imatrix_has_no_expert_data(self):
        p, _, _ = self.build(layers=())
        with self.assertRaisesRegex(imatrix.ImatrixError, "expert"):
            imatrix.read(p)

    def test_missing_file_and_pathlike(self):
        with self.assertRaises(imatrix.ImatrixError):
            imatrix.read(os.path.join(self.tmp, "nope.gguf"))
        p, _, expect = self.build()
        r = imatrix.read(Path(p))
        self.assertEqual(r["layers"]["2"]["count"], expect["count"][2])
        self.assertEqual(r["source"], p)

    def test_progress_is_monotonic_and_ends_at_one(self):
        p, _, _ = self.build()
        seen = []
        imatrix.read(p, act=True, progress=lambda m, f: seen.append((m, f)))
        fracs = [f for _, f in seen]
        self.assertEqual(fracs, sorted(fracs))
        self.assertAlmostEqual(fracs[-1], 1.0)
        self.assertTrue(all(isinstance(m, str) and m for m, _ in seen))

    def test_cancel_before_and_during(self):
        p, _, _ = self.build()
        ev = threading.Event()
        ev.set()
        with self.assertRaises(imatrix.ImatrixCancelled):
            imatrix.read(p, cancel=ev)
        ev = threading.Event()

        def prog(msg, frac):
            if "/" in msg:
                ev.set()
        with self.assertRaises(imatrix.ImatrixCancelled):
            imatrix.read(p, cancel=ev, progress=prog)
        self.assertTrue(issubclass(imatrix.ImatrixCancelled, imatrix.ImatrixError))

    def test_max_bytes_is_checked_before_data(self):
        p, data, _ = self.build()
        need = imatrix.read(p)["bytes_read"]
        self.assertEqual(imatrix.read(p, max_bytes=need)["bytes_read"], need)
        with self.assertRaisesRegex(imatrix.ImatrixError, "the limit is"):
            imatrix.read(p, max_bytes=need - 1)

    def test_act_cap_refuses_upfront(self):
        p, _, _ = self.build()
        with mock.patch.object(imatrix, "ACT_MAX_BYTES", 3 * 128 - 1):
            with self.assertRaisesRegex(imatrix.ImatrixError, "act"):
                imatrix.read(p, act=True)
            self.assertIn("1", imatrix.read(p)["layers"])
        with mock.patch.object(imatrix, "ACT_MAX_BYTES", 3 * 128):
            self.assertIn("act", imatrix.read(p, act=True)["layers"]["1"])

    def test_file_changed_while_reading(self):
        p, _, _ = self.build()
        real = imatrix._Local.read_many

        def grow(self_, tasks, cancel, handle):
            real(self_, tasks, cancel, handle)
            with open(p, "ab") as f:
                f.write(b"\0" * 64)
        with mock.patch.object(imatrix._Local, "read_many", grow):
            with self.assertRaisesRegex(imatrix.ImatrixError, "changed"):
                imatrix.read(p)


# ---------------------------------------------------------------- validation

class ValidationTests(_TmpMixin, unittest.TestCase):
    def assertBad(self, pattern=None, act=False, **kw):
        p, _, _ = self.build(**kw)
        with self.assertRaises(imatrix.ImatrixError) as cm:
            imatrix.read(p, act=act)
        if pattern:
            self.assertRegex(str(cm.exception), pattern)
        return str(cm.exception)

    def test_counts_must_be_finite_and_non_negative(self):
        for bad in (math.nan, math.inf, -1.0):
            self.assertBad("invalid", counts={2: [1.0, bad, 2.0, 3.0]})

    def test_counts_dtype(self):
        name = "blk.1.ffn_down_exps.weight.counts"
        self.assertBad("F32", override={name: _counts_tensor(name, None, [1, 4], gb.GT_F16)})

    def test_counts_shape(self):
        name = "blk.1.ffn_down_exps.weight.counts"
        self.assertBad("has shape", override={name: _counts_tensor(name, [1.0] * 4, [2, 2])})
        self.assertBad("has shape", override={name: _counts_tensor(name, [1.0] * 4, [4, 1])})
        # 1-D [E] is accepted
        p, _, expect = self.build(override={name: _counts_tensor(name, [1.0, 2.0, 3.0, 4.0], [4])})
        self.assertEqual(imatrix.read(p)["layers"]["1"]["count"], [1.0, 2.0, 3.0, 4.0])

    def test_single_count_means_no_per_expert_data(self):
        # what llama-imatrix writes when it converts a legacy .dat file: counts [1], in_sum2 [n_in * E]
        override = {}
        for kind, n_in in (("ffn_down_exps", 8), ("ffn_gate_exps", 16), ("ffn_up_exps", 16)):
            base = f"blk.1.{kind}.weight"
            override[base + ".counts"] = _counts_tensor(base + ".counts", [42.0], [1])
            override[base + ".in_sum2"] = gb.tensor(base + ".in_sum2", [n_in * 4], gb.GT_F32,
                                                    data=ib.f32_bytes([1.0] * (n_in * 4)))
        msg = self.assertBad(override=override)
        self.assertEqual(msg, imatrix.NO_PER_EXPERT_MSG)

    def test_expert_count_differs_between_layers(self):
        override = {}
        for kind in ib.KINDS:
            name = f"blk.3.{kind}.weight.counts"
            override[name] = _counts_tensor(name, [1.0] * 5)
        self.assertBad("expert counts differ", override=override)

    def test_in_sum2_expert_dim_must_match(self):
        name = "blk.2.ffn_down_exps.weight.in_sum2"
        bad = gb.tensor(name, [8, 3], gb.GT_F32, data=ib.f32_bytes([1.0] * 24))
        self.assertBad("expert count of", override={name: bad})       # checked even without act
        bad = gb.tensor(name, [32], gb.GT_F32, data=ib.f32_bytes([1.0] * 32))
        self.assertBad("has shape", override={name: bad})
        bad = gb.tensor(name, [8, 4], gb.GT_F16, data=bytes(64))
        self.assertBad("F32", override={name: bad})

    def test_act_values_must_be_valid(self):
        name = "blk.2.ffn_down_exps.weight.in_sum2"
        vals = [1.0] * 32
        vals[9] = math.nan
        bad = {name: gb.tensor(name, [8, 4], gb.GT_F32, data=ib.f32_bytes(vals))}
        self.assertBad("invalid", act=True, override=bad)
        p, _, expect = self.build(override=bad)   # not read without act
        self.assertEqual(imatrix.read(p)["layers"]["2"]["count"], expect["count"][2])
        vals[9] = -50.0
        self.assertBad("invalid", act=True, override={name: gb.tensor(name, [8, 4], gb.GT_F32,
                                                                          data=ib.f32_bytes(vals))})

    def test_truncated_file(self):
        _, data, _ = self.build()
        p = self.write(data[:-200], "cut.gguf")
        with self.assertRaisesRegex(imatrix.ImatrixError, "extends past"):
            imatrix.read(p)

    def test_range_check(self):
        t = {"name": "x.counts", "offset": 100, "nbytes": 16, "numel": 4}
        imatrix._check_range(t, 116)
        with self.assertRaisesRegex(imatrix.ImatrixError, "extends past"):
            imatrix._check_range(t, 115)
        with self.assertRaises(imatrix.ImatrixError):
            imatrix._check_range(dict(t, nbytes=12), 1000)

    def test_not_gguf(self):
        for junk in (b"", b"hello world, this is not an imatrix", bytes(64)):
            p = self.write(junk, "junk.bin")
            with self.assertRaisesRegex(imatrix.ImatrixError, "imatrix file"):
                imatrix.read(p)

    def test_legacy_dat_is_rejected_with_reason(self):
        dat = ib.legacy_dat([("blk.1.ffn_down_exps.weight", 3, [1.0] * 32),
                             ("blk.1.ffn_up_exps.weight", 3, [1.0] * 64)])
        p = self.write(dat, "imatrix.dat")
        with self.assertRaises(imatrix.ImatrixError) as cm:
            imatrix.read(p)
        self.assertEqual(str(cm.exception), imatrix.LEGACY_MSG)
        self.assertIn("GGUF", imatrix.LEGACY_MSG)

    def test_looks_legacy(self):
        self.assertTrue(imatrix.looks_legacy(ib.legacy_dat([("output.weight", 1, [1.0])])))
        for head in (b"", b"GGUF\x03\0\0\0", struct.pack("<ii", 0, 5) + b"a.bcd",
                     struct.pack("<ii", 1, 99999) + b"x", struct.pack("<ii", 1, 4) + b"\xff\xfe.a",
                     struct.pack("<ii", 1, 5) + b"ab cd", struct.pack("<ii", 1, 5) + b"abcde"):
            self.assertFalse(imatrix.looks_legacy(head), head)


# ---------------------------------------------------------------- remote

class RemoteTests(_TmpMixin, unittest.TestCase):
    signed_url = "https://cdn.example.invalid/signed?x=1"
    renewed_url = "https://cdn.example.invalid/signed?x=2"

    def setUp(self):
        super().setUp()
        patches = [mock.patch.object(imatrix, "HEADER_CHUNK", 1024), mock.patch.object(imatrix, "RETRY_DELAY", 0.0),
                   mock.patch.object(imatrix, "_final_url", lambda url: (url, 0))]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def run_remote(self, data, fake=None, **kw):
        fake = fake or ib.FakeRange({URL: data})
        with mock.patch.object(remote, "fetch_range", fake):
            return imatrix.read(URL, **kw), fake

    @staticmethod
    def tensor_ranges(data):
        h = gguf_reader.parse(io.BytesIO(data), len(data))
        return {(t["offset"], t["offset"] + t["nbytes"] - 1): t for t in h["tensors"]}

    def data_calls(self, data, calls):
        """Calls that read a whole tensor (header chunks never line up with one here)."""
        ranges = self.tensor_ranges(data)
        out = [c for c in calls if (c[1], c[2]) in ranges]
        for c in calls:
            if c not in out:
                self.assertEqual(c[1] % 1024, 0, c)
        return out

    def test_matches_local_and_reads_only_counts(self):
        p, data, expect = self.build()
        local = imatrix.read(p)
        r, fake = self.run_remote(data)
        self.assertEqual(r["layers"], local["layers"])
        self.assertEqual(r["source"], URL)
        self.assertEqual(r["file_size"], len(data))
        ranges = self.tensor_ranges(data)
        data_calls = self.data_calls(data, fake.calls)
        self.assertEqual(sorted(ranges[c[1:]]["name"] for c in data_calls),
                         [f"blk.{i}.ffn_down_exps.weight.counts" for i in (1, 2, 3)])
        n_header = len(fake.calls) - len(data_calls)
        self.assertEqual(r["bytes_read"], n_header * 1024 + 3 * 16)
        self.assertLess(r["bytes_read"], len(data))

    def test_act_matches_local(self):
        p, data, expect = self.build()
        r, _ = self.run_remote(data, act=True)
        self.assertEqual(r["layers"], imatrix.read(p, act=True)["layers"])
        self.assertEqual(r["layers"]["2"]["act"], expect["act"][2])

    def test_budget_refused_before_any_data(self):
        _, data, _ = self.build()
        need = self.run_remote(data, act=True)[0]["bytes_read"]
        self.assertEqual(self.run_remote(data, act=True, max_bytes=need)[0]["bytes_read"], need)
        fake = ib.FakeRange({URL: data})
        with self.assertRaisesRegex(imatrix.ImatrixError, "the limit is"):
            self.run_remote(data, fake=fake, act=True, max_bytes=need - 1)
        self.assertEqual(self.data_calls(data, fake.calls), [], "only header chunks were fetched")

    def test_header_budget(self):
        _, data, _ = self.build()
        with mock.patch.object(imatrix, "HEADER_MAX_BYTES", 2048):
            with self.assertRaisesRegex(imatrix.ImatrixError, "header"):
                self.run_remote(data)
        with self.assertRaisesRegex(imatrix.ImatrixError, "header"):
            self.run_remote(data, max_bytes=1000)

    def test_act_cap_refused_upfront(self):
        _, data, _ = self.build()
        fake = ib.FakeRange({URL: data})
        with mock.patch.object(imatrix, "ACT_MAX_BYTES", 100):
            with self.assertRaisesRegex(imatrix.ImatrixError, "limit"):
                self.run_remote(data, fake=fake, act=True)
        self.assertEqual(self.data_calls(data, fake.calls), [])

    def _counts_offsets(self, data):
        h = gguf_reader.parse(io.BytesIO(data), len(data))
        return sorted(t["offset"] for t in h["tensors"] if t["name"].endswith("ffn_down_exps.weight.counts"))

    def test_transient_error_is_retried_once(self):
        _, data, expect = self.build()
        off = self._counts_offsets(data)[1]
        fake = ib.FakeRange({URL: data}, fail_at={off: [TimeoutError("t")]})
        r, _ = self.run_remote(data, fake=fake)
        self.assertEqual(r["layers"]["2"]["count"], expect["count"][2])
        self.assertEqual(len([c for c in fake.calls if c[1] == off]), 2)
        fake = ib.FakeRange({URL: data}, fail_at={off: [urllib.error.HTTPError(URL, 503, "x", {}, None),
                                                        ConnectionResetError("r")]})
        with self.assertRaisesRegex(imatrix.ImatrixError, "network error"):
            self.run_remote(data, fake=fake)
        self.assertEqual(len([c for c in fake.calls if c[1] == off]), 2)

    def test_header_transient_error_is_retried(self):
        _, data, expect = self.build()
        fake = ib.FakeRange({URL: data}, fail_at={0: [ConnectionResetError("r")]})
        r, _ = self.run_remote(data, fake=fake)
        self.assertEqual(r["layers"]["1"]["count"], expect["count"][1])

    def test_permanent_errors(self):
        _, data, _ = self.build()
        fake = ib.FakeRange({URL: data}, fail={URL: [urllib.error.HTTPError(URL, 404, "nf", {}, None)]})
        with self.assertRaisesRegex(imatrix.ImatrixError, "HTTP 404"):
            self.run_remote(data, fake=fake)
        self.assertEqual(len(fake.calls), 1)
        fake = ib.FakeRange({URL: data}, fail={URL: [remote.RangeNotSupported("The server does not support ranges")]})
        with self.assertRaisesRegex(imatrix.ImatrixError, "does not support"):
            self.run_remote(data, fake=fake)
        with self.assertRaisesRegex(imatrix.ImatrixError, "size"):
            self.run_remote(data, fake=ib.FakeRange({URL: data}, total=False))

    def test_legacy_and_junk_remote(self):
        dat = ib.legacy_dat([("blk.1.ffn_down_exps.weight", 3, [1.0] * 32)])
        with self.assertRaises(imatrix.ImatrixError) as cm:
            self.run_remote(dat)
        self.assertEqual(str(cm.exception), imatrix.LEGACY_MSG)
        with self.assertRaisesRegex(imatrix.ImatrixError, "imatrix file"):
            self.run_remote(b"<html>not found</html>")

    def test_file_changed_on_server(self):
        _, data, _ = self.build()
        fake, ranges = ib.FakeRange({URL: data}), self.tensor_ranges(data)

        def changing(url, start, end):
            chunk, total = fake(url, start, end)
            return chunk, total + (32 if (start, end) in ranges else 0)
        with self.assertRaisesRegex(imatrix.ImatrixError, "changed"):
            self.run_remote(data, fake=changing)

    def test_short_response(self):
        _, data, _ = self.build()
        fake, ranges = ib.FakeRange({URL: data}), self.tensor_ranges(data)

        def short(url, start, end):
            chunk, total = fake(url, start, end)
            return (chunk[:-4] if (start, end) in ranges else chunk), total
        with self.assertRaisesRegex(imatrix.ImatrixError, "bytes"):
            self.run_remote(data, fake=short)

    def test_resolved_redirect_target_is_used_for_all_ranges(self):
        _, data, expect = self.build()
        fake = ib.FakeRange({self.signed_url: data})
        with mock.patch.object(imatrix, "_final_url", return_value=(self.signed_url, 1)) as resolve:
            r, _ = self.run_remote(data, fake=fake)
        resolve.assert_called_once_with(URL)
        self.assertEqual(r["layers"]["3"]["count"], expect["count"][3])
        self.assertEqual(r["source"], URL)
        self.assertEqual({c[0] for c in fake.calls}, {self.signed_url})
        n_header = len(fake.calls) - 3
        self.assertEqual(r["bytes_read"], 1 + n_header * 1024 + 3 * 16)

    def test_expired_link_restarts_from_new_header_with_shared_budget(self):
        _, old, _ = self.build("old.gguf", layers=(1, 2), datasets=("old.txt",),
                               counts={1: [1, 2, 3, 4], 2: [5, 6, 7, 8]})
        new_path, new, _ = self.build("new.gguf", layers=(1, 2), datasets=("new.txt",),
                                      counts={1: [11, 12, 13, 14], 2: [15, 16, 17, 18]})
        self.assertEqual(len(old), len(new))
        expected = imatrix.read(new_path)
        first, second = self._counts_offsets(old)
        self.assertEqual([first, second], self._counts_offsets(new))
        expired = urllib.error.HTTPError(self.signed_url, 403, "expired", {}, None)
        files = {URL: new, self.signed_url: old, self.renewed_url: new}
        resolutions = [(self.signed_url, 1), (self.renewed_url, 1)]
        failed_range = (self.signed_url, second, second + 15)

        def bytes_received(calls):
            return 2 + sum(end - start + 1 for url, start, end in calls if (url, start, end) != failed_range)

        fake = ib.FakeRange(files, fail_at={second: [expired]})
        with mock.patch.object(imatrix, "WORKERS", 1), \
             mock.patch.object(imatrix, "_final_url", side_effect=resolutions) as resolve:
            result, _ = self.run_remote(old, fake=fake)
        self.assertEqual(result["datasets"], ["new.txt"])
        self.assertEqual(result["layers"], expected["layers"])
        self.assertEqual(resolve.call_args_list, [mock.call(URL), mock.call(URL)])
        self.assertEqual(self.data_calls(new, fake.calls), [
            (self.signed_url, first, first + 15), (self.signed_url, second, second + 15),
            (self.renewed_url, first, first + 15), (self.renewed_url, second, second + 15),
        ])
        self.assertEqual([url for url, start, _ in fake.calls if start == 0],
                         [self.signed_url, self.renewed_url])
        # Both one-byte probes and all successful range reads count, including the abandoned attempt.
        used = bytes_received(fake.calls)
        self.assertEqual(result["bytes_read"], used)

        fake = ib.FakeRange(files, fail_at={second: [expired]})
        with mock.patch.object(imatrix, "WORKERS", 1), \
             mock.patch.object(imatrix, "_final_url", side_effect=resolutions) as resolve:
            with self.assertRaisesRegex(imatrix.ImatrixError, "download limit|the limit is"):
                self.run_remote(old, fake=fake, max_bytes=used - 1)
        self.assertEqual(resolve.call_args_list, [mock.call(URL), mock.call(URL)])
        self.assertLessEqual(bytes_received(fake.calls), used - 1)

    def test_header_link_expiration_restarts_only_once(self):
        _, data, _ = self.build()
        fake = ib.FakeRange({self.signed_url: data, self.renewed_url: data}, fail_at={0: [
            urllib.error.HTTPError(self.signed_url, 403, "expired", {}, None),
            urllib.error.HTTPError(self.renewed_url, 410, "expired", {}, None),
        ]})
        with mock.patch.object(imatrix, "_final_url", side_effect=[(self.signed_url, 1),
                                                                  (self.renewed_url, 1)]) as resolve:
            with self.assertRaisesRegex(imatrix.ImatrixError, "(?i)download link expired"):
                self.run_remote(data, fake=fake)
        self.assertEqual(resolve.call_args_list, [mock.call(URL), mock.call(URL)])
        self.assertEqual(fake.calls, [(self.signed_url, 0, 1023), (self.renewed_url, 0, 1023)])

    def test_parallel_reads_are_bounded_and_cancellable(self):
        _, data, expect = self.build(layers=tuple(range(1, 21)))
        lock, state = threading.Lock(), {"now": 0, "max": 0}
        fake = ib.FakeRange({URL: data})

        def slow(url, start, end):
            with lock:
                state["now"] += 1
                state["max"] = max(state["max"], state["now"])
            time.sleep(0.01)
            try:
                return fake(url, start, end)
            finally:
                with lock:
                    state["now"] -= 1
        r, _ = self.run_remote(data, fake=slow)
        self.assertEqual(len(r["layers"]), 20)
        self.assertEqual(r["layers"]["17"]["count"], expect["count"][17])
        self.assertLessEqual(state["max"], imatrix.WORKERS)
        self.assertGreater(state["max"], 1)

        ev = threading.Event()
        fake.calls.clear()

        def prog(msg, frac):
            if "/" in msg:
                ev.set()
        with self.assertRaises(imatrix.ImatrixCancelled):
            self.run_remote(data, fake=slow, cancel=ev, progress=prog)
        time.sleep(0.05)
        self.assertLess(len(self.data_calls(data, fake.calls)), 20)

    # -------- review fixes: hard budget, expected E, link refresh, daemon workers, cancel

    def test_default_budget_is_finite_and_max_bytes_cannot_lift_it(self):
        _, data, _ = self.build()
        need = self.run_remote(data)[0]["bytes_read"]
        self.assertEqual(imatrix.HARD_MAX,
                         imatrix.HEADER_MAX_BYTES + imatrix.COUNT_MAX_BYTES + imatrix.ACT_MAX_BYTES)
        fake = ib.FakeRange({URL: data})
        with mock.patch.object(imatrix, "HARD_MAX", need - 1):
            with self.assertRaisesRegex(imatrix.ImatrixError, "the limit is"):
                self.run_remote(data, fake=fake)
            with self.assertRaisesRegex(imatrix.ImatrixError, "the limit is"):
                self.run_remote(data, fake=fake, max_bytes=10 * need)
        self.assertEqual(self.data_calls(data, fake.calls), [], "refused before any counts")
        with mock.patch.object(imatrix, "HARD_MAX", need):
            self.assertEqual(self.run_remote(data)[0]["bytes_read"], need)

    def test_huge_declared_counts_are_refused_before_any_data(self):
        # The review's proof: a header declaring counts [1, 2**30] made read() ask for one 4 GiB range.
        kvs, ts, _ = ib.imatrix(layers=(3,), kinds=("ffn_up_exps",), dense_layers=())
        self.assertEqual(ts[-1]["name"], "blk.3.ffn_up_exps.weight.counts")   # last: moves no offset
        ts[-1] = dict(ts[-1], shape=[1, 1 << 30])
        data = gb.build(kvs, ts)
        fake = ib.FakeRange({URL: data}, size=8 << 30)
        with self.assertRaisesRegex(imatrix.ImatrixError, "at most 1024 experts"):
            self.run_remote(data, fake=fake)
        self.assertTrue(fake.calls)
        self.assertTrue(all(end - start < 2048 for _, start, end in fake.calls), fake.calls)

    def test_expected_expert_count_is_checked_before_counts(self):
        _, data, expect = self.build()
        fake = ib.FakeRange({URL: data})
        with self.assertRaisesRegex(imatrix.ImatrixError, "4 experts per layer, but the model has 8"):
            self.run_remote(data, fake=fake, expect_experts=8)
        self.assertEqual(self.data_calls(data, fake.calls), [])
        r, _ = self.run_remote(data, expect_experts=4)
        self.assertEqual(r["layers"]["1"]["count"], expect["count"][1])
        with self.assertRaisesRegex(imatrix.ImatrixError, "expert count"):
            self.run_remote(data, expect_experts="many")

    def test_expired_link_restart_has_its_own_transient_retry(self):
        _, data, expect = self.build()
        off = self._counts_offsets(data)[1]
        failures = [TimeoutError("t"), urllib.error.HTTPError(self.signed_url, 403, "expired", {}, None),
                    ConnectionResetError("r")]
        fake = ib.FakeRange({self.signed_url: data, self.renewed_url: data}, fail_at={off: failures})
        with mock.patch.object(imatrix, "WORKERS", 1), \
             mock.patch.object(imatrix, "_final_url", side_effect=[(self.signed_url, 1), (self.renewed_url, 1)]):
            r, _ = self.run_remote(data, fake=fake)
        self.assertEqual(r["layers"]["2"]["count"], expect["count"][2])
        self.assertEqual([url for url, start, _ in fake.calls if start == off],
                         [self.signed_url, self.signed_url, self.renewed_url, self.renewed_url])

    def test_cancel_and_errors_do_not_wait_for_running_requests(self):
        _, data, _ = self.build(layers=tuple(range(1, 9)))
        ranges = self.tensor_ranges(data)
        first = min(self._counts_offsets(data))
        fake, release = ib.FakeRange({URL: data}), threading.Event()
        self.addCleanup(release.set)

        def stuck(url, start, end):
            if (start, end) in ranges:
                release.wait(10)
            return fake(url, start, end)
        ev = threading.Event()
        timer = threading.Timer(0.2, ev.set)
        timer.start()
        self.addCleanup(timer.cancel)
        t0 = time.monotonic()
        with self.assertRaises(imatrix.ImatrixCancelled):
            self.run_remote(data, fake=stuck, cancel=ev)
        self.assertLess(time.monotonic() - t0, 5.0)   # stuck requests wait 10 s
        workers = [t for t in threading.enumerate() if t.name == "imatrix-range"]
        self.assertTrue(workers)
        self.assertTrue(all(t.daemon for t in workers), "workers never block interpreter exit")

        def broken(url, start, end):
            if (start, end) in ranges:
                if start == first:
                    raise urllib.error.HTTPError(url, 404, "nf", {}, None)
                release.wait(10)
            return fake(url, start, end)
        t0 = time.monotonic()
        with self.assertRaisesRegex(imatrix.ImatrixError, "HTTP 404"):
            self.run_remote(data, fake=broken)
        self.assertLess(time.monotonic() - t0, 5.0)   # stuck requests wait 10 s
        release.set()
        for t in threading.enumerate():
            if t.name == "imatrix-range":
                t.join(5)
        self.assertFalse([t for t in threading.enumerate() if t.name == "imatrix-range"])

    def test_cancel_is_checked_between_header_chunks(self):
        _, data, _ = self.build()
        self.assertGreater(gguf_reader.parse(io.BytesIO(data), len(data))["header_bytes"], 2048)
        fake, ev = ib.FakeRange({URL: data}), threading.Event()

        def first_sets_cancel(url, start, end):
            ev.set()
            return fake(url, start, end)
        with self.assertRaises(imatrix.ImatrixCancelled):
            self.run_remote(data, fake=first_sets_cancel, cancel=ev)
        self.assertEqual(len(fake.calls), 1, "the second header chunk was not fetched")

    def test_hosts_limit_the_url_and_its_redirect_target(self):
        _, data, expect = self.build()
        hf = "https://huggingface.co/o/r/resolve/main/imatrix.gguf"
        cdn = "https://cas-bridge.xethub.hf.co/xet-bridge-us/abc?sig=1"
        fake = ib.FakeRange({hf: data, cdn: data})
        with mock.patch.object(remote, "fetch_range", fake):
            with mock.patch.object(imatrix, "_final_url", lambda url: (cdn, 1)):
                r = imatrix.read(hf, hosts=imatrix.HF_HOSTS)
            self.assertEqual(r["layers"]["1"]["count"], expect["count"][1])
            self.assertTrue(fake.calls and all(c[0] == cdn for c in fake.calls))
            self.assertEqual(fake.hosts_seen, {imatrix.HF_HOSTS}, "every Range request carries the hosts")
            # a redirect target off the list is refused before any Range request
            fake.calls.clear()
            with mock.patch.object(imatrix, "_final_url", lambda url: ("https://evil.example/x", 1)):
                with self.assertRaisesRegex(imatrix.ImatrixError, "evil.example"):
                    imatrix.read(hf, hosts=imatrix.HF_HOSTS)
            self.assertEqual(fake.calls, [])
            # so is a URL off the list; without hosts (the CLI) any target is accepted
            other = "https://example.com/i.gguf"
            fake.files[other] = data
            with self.assertRaisesRegex(imatrix.ImatrixError, "huggingface.co"):
                imatrix.read(other, hosts=imatrix.HF_HOSTS)
            self.assertEqual(fake.calls, [])
            self.assertIn("3", imatrix.read(other)["layers"])


class _RangeHandler(BaseHTTPRequestHandler):
    data = b""
    paths = None
    ranges = True

    def do_GET(self):
        self.paths.append(self.path)
        if self.path.startswith("/redir"):
            self.send_response(302)
            self.send_header("Location", "/imatrix.gguf")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        rng = self.headers.get("Range", "")
        if not rng.startswith("bytes=") or not self.ranges:
            self.send_response(200)
            self.send_header("Content-Length", str(len(self.data)))
            self.end_headers()
            self.wfile.write(self.data)
            return
        a, b = rng[6:].split("-")
        a, b = int(a), min(int(b), len(self.data) - 1)
        body = self.data[a:b + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {a}-{b}/{len(self.data)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


class LocalHttpTests(_TmpMixin, unittest.TestCase):
    """Real urllib requests (remote.fetch_range, imatrix._final_url) against 127.0.0.1."""

    def serve(self, data, ranges=True):
        handler = type("H", (_RangeHandler,), {"data": data, "paths": [], "ranges": ranges})
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        patch = mock.patch.object(urllib.request, "_opener", no_proxy)
        patch.start()
        self.addCleanup(patch.stop)
        return f"http://127.0.0.1:{srv.server_address[1]}", handler.paths

    def test_real_fetch_range_against_local_server(self):
        p, data, expect = self.build()
        base, paths = self.serve(data)
        with mock.patch.object(imatrix, "HEADER_CHUNK", 2048):
            r = imatrix.read(base + "/imatrix.gguf", act=True)
        self.assertEqual(r["layers"], imatrix.read(p, act=True)["layers"])
        self.assertEqual(r["layers"]["3"]["act"], expect["act"][3])

    def test_redirect_is_resolved_once(self):
        p, data, expect = self.build()
        base, paths = self.serve(data)
        with mock.patch.object(imatrix, "HEADER_CHUNK", 2048):
            r = imatrix.read(base + "/redir/imatrix.gguf")
        self.assertEqual(r["layers"], imatrix.read(p)["layers"])
        self.assertEqual(r["source"], base + "/redir/imatrix.gguf")
        self.assertEqual(paths[0], "/redir/imatrix.gguf")
        self.assertEqual(paths[1:], ["/imatrix.gguf"] * (len(paths) - 1))

    def test_final_url_fallbacks(self):
        base, paths = self.serve(b"x" * 100, ranges=False)
        self.assertEqual(imatrix._final_url(base + "/redir/a"), (base + "/redir/a", 0))   # 200: no Range
        self.assertEqual(imatrix._final_url("http://127.0.0.1:1/a"), ("http://127.0.0.1:1/a", 0))


# ---------------------------------------------------------------- review fixes: header limits

class PlanLimitTests(_TmpMixin, unittest.TestCase):
    def read_bad(self, data, pattern, **kw):
        p = self.write(data, "bad.gguf")
        with self.assertRaisesRegex(imatrix.ImatrixError, pattern):
            imatrix.read(p, **kw)

    def test_expert_count_cap(self):
        ok, _ = ib.build(layers=(1,), n_experts=imatrix.MAX_EXPERTS, n_embd=1, n_ff=1)
        self.assertEqual(imatrix.read(self.write(ok, "ok.gguf"))["n_experts"], 1024)
        bad, _ = ib.build(layers=(1,), n_experts=imatrix.MAX_EXPERTS + 1, n_embd=1, n_ff=1)
        self.read_bad(bad, "at most 1024 experts")

    def test_layer_index_cap(self):
        ok, _ = ib.build(layers=(imatrix.MAX_LAYERS - 1,), dense_layers=())
        self.assertEqual(list(imatrix.read(self.write(ok, "ok.gguf"))["layers"]), ["511"])
        for layers in ((1, imatrix.MAX_LAYERS), (10 ** 15,)):
            bad, _ = ib.build(layers=layers, dense_layers=())
            self.read_bad(bad, "at most 512 layers")

    def test_count_bytes_cap(self):
        p, _, _ = self.build()      # 3 layers x 4 experts x 4 bytes
        with mock.patch.object(imatrix, "COUNT_MAX_BYTES", 3 * 16 - 1):
            with self.assertRaisesRegex(imatrix.ImatrixError, "token counts"):
                imatrix.read(p)
        with mock.patch.object(imatrix, "COUNT_MAX_BYTES", 3 * 16):
            self.assertEqual(len(imatrix.read(p)["layers"]), 3)
        # the cap never refuses a valid llama.cpp file
        self.assertLessEqual(imatrix.MAX_EXPERTS * imatrix.MAX_LAYERS * 4, imatrix.COUNT_MAX_BYTES)

    def test_duplicate_tensor_names(self):
        kvs, ts, _ = ib.imatrix()
        dup = next(t for t in ts if t["name"] == "blk.2.ffn_down_exps.weight.counts")
        self.read_bad(gb.build(kvs, ts + [dup]), "duplicate")

    def test_aliased_and_misaligned_tensor_data(self):
        p, data, expect = self.build()
        h = gguf_reader.parse(io.BytesIO(data), len(data))
        rel = {t["name"]: t["rel_offset"] for t in h["tensors"]}
        c1, c2 = "blk.1.ffn_down_exps.weight.counts", "blk.2.ffn_down_exps.weight.counts"
        # layer 2's counts point at layer 1's bytes (the amplification trick of the review)
        self.read_bad(ib.retarget(data, {c2: rel[c1]}), "misaligned tensor data")
        self.read_bad(ib.retarget(data, {c2: rel[c2] + 4}), "misaligned")
        self.read_bad(ib.retarget(data, {c2: rel[c2] + 32}), "overlapping")
        self.assertEqual(imatrix.read(p)["layers"]["2"]["count"], expect["count"][2])

    def test_expected_expert_count_local(self):
        p, _, expect = self.build()
        self.assertEqual(imatrix.read(p, expect_experts=4)["layers"]["3"]["count"], expect["count"][3])
        with mock.patch.object(imatrix._Local, "read_many", side_effect=AssertionError("counts were read")):
            with self.assertRaisesRegex(imatrix.ImatrixError, "4 experts per layer, but the model has 6"):
                imatrix.read(p, expect_experts=6)

    def test_hard_budget_applies_to_local_files(self):
        p, _, _ = self.build()
        need = imatrix.read(p)["bytes_read"]
        with mock.patch.object(imatrix, "HARD_MAX", need - 1):
            with self.assertRaisesRegex(imatrix.ImatrixError, "the limit is"):
                imatrix.read(p, max_bytes=need)


class RedirectPolicyTests(unittest.TestCase):
    class _Resp:
        def __init__(self, final, status=206):
            self.status, self.final = status, final

        def geturl(self):
            return self.final

        def read(self, n=-1):
            return b"G"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def test_final_url_keeps_only_https_targets_of_https_urls(self):
        cases = [("https://huggingface.co/a", "https://us.aws.cdn.hf.co/a?sig", "https://us.aws.cdn.hf.co/a?sig"),
                 ("https://huggingface.co/a", "http://cdn.example/a", "https://huggingface.co/a"),
                 ("https://huggingface.co/a", "ftp://cdn.example/a", "https://huggingface.co/a"),
                 ("http://127.0.0.1:9/a", "http://127.0.0.1:9/b", "http://127.0.0.1:9/b")]
        for url, final, want in cases:
            with self.subTest(final=final):
                resp = self._Resp(final)
                with mock.patch.object(urllib.request, "urlopen", lambda req, timeout=None: resp):
                    self.assertEqual(imatrix._final_url(url), (want, 1))


# ---------------------------------------------------------------- helpers

class HelperTests(_TmpMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        p, _, self.expect = self.build()
        self.imx = imatrix.read(p, act_layers=[1, 3])

    def test_to_measure_result(self):
        m = imatrix.to_measure_result(self.imx, top_k=2)
        self.assertEqual(m["source"], "imatrix")
        self.assertEqual(m["tokens"], round(self.expect["rows"] / 2))
        self.assertEqual((m["n_expert"], m["n_used"]), (4, 2))
        self.assertEqual(m["imatrix"], {"datasets": ["calib.txt"], "chunk_count": 12, "chunk_size": 512,
                                        "source": self.imx["source"]})
        self.assertEqual(set(m["layers"]["1"]), {"count", "act"})
        self.assertEqual(set(m["layers"]["2"]), {"count"})
        for L in m["layers"].values():
            for key in ("weight", "prob", "reap"):
                self.assertNotIn(key, L)
        m["layers"]["1"]["count"][0] = -1        # a copy, not the reader's list
        self.assertNotEqual(self.imx["layers"]["1"]["count"][0], -1)
        self.assertIsNone(imatrix.to_measure_result(self.imx)["tokens"])
        self.assertIsNone(imatrix.to_measure_result(self.imx, top_k=0)["tokens"])
        for bad in (-1, 2.5, "8", True):
            with self.assertRaises(imatrix.ImatrixError):
                imatrix.to_measure_result(self.imx, top_k=bad)

    def test_check_model(self):
        self.assertEqual(imatrix.check_model(self.imx, 4, [1, 2, 3, 4]), {"missing": [4], "extra": []})
        self.assertEqual(imatrix.check_model(self.imx, 4, {"2": 4, "3": 4, "4": 4, "0": 0}),
                         {"missing": [4], "extra": [1]})
        with self.assertRaisesRegex(imatrix.ImatrixError, "expert"):
            imatrix.check_model(self.imx, 8, [1, 2, 3])
        with self.assertRaises(imatrix.ImatrixError):
            imatrix.check_model(self.imx, None, [1, 2, 3])
        with self.assertRaises(imatrix.ImatrixError):
            imatrix.check_model(self.imx, 4, {1: 4, 2: 8})


class RoutingImatrixTests(unittest.TestCase):
    def setUp(self):
        self.imx = {"n_experts": 4, "rows": 40, "datasets": [], "chunk_count": None, "chunk_size": None,
                    "source": "x", "layers": {
                        "3": {"count": [10.0, 0.0, 20.0, 10.0], "act": [50.0, 0.0, 60.0, 10.0]},
                        "4": {"count": [5.0, 5.0, 0.0, 30.0]}}}
        self.m = imatrix.to_measure_result(self.imx, top_k=1)

    def test_act_metric(self):
        self.assertIn("act", routing.METRICS)
        self.assertEqual(routing.scores(self.m["layers"]["3"], "act"), [5.0, 0.0, 3.0, 1.0])
        with self.assertRaisesRegex(ValueError, "act"):
            routing.scores(self.m["layers"]["4"], "act")

    def test_weight_and_reap_missing_are_readable_errors(self):
        for metric in ("weight", "reap"):
            with self.assertRaises(ValueError) as cm:
                routing.scores(self.m["layers"]["3"], metric)
            self.assertNotIsInstance(cm.exception, KeyError)
            self.assertRegex(str(cm.exception), "contains no")

    def test_ranking_without_prob(self):
        self.assertEqual(routing.ranking(self.m["layers"]["4"], "freq"), [3, 0, 1, 2])
        self.assertEqual(routing.ranking(self.m["layers"]["3"], "act"), [0, 2, 3, 1])
        self.assertEqual(routing.ranking({"count": [1, 1], "prob": [0.5]}, "freq"), [0, 1])

    def test_suggest_remove(self):
        out = routing.suggest_remove(self.m, "freq", 2, expert_layers={3: 4, 4: 4, 5: 4})
        self.assertEqual(out, {"3": [1, 3], "4": [1, 2], 5: [2, 3]})
        only3 = {"layers": {"3": self.m["layers"]["3"]}}
        self.assertEqual(routing.suggest_remove(only3, "act", 1), {"3": [1, 2, 3]})
        with self.assertRaises(ValueError):
            routing.suggest_remove(self.m, "act", 2)       # layer 4 has no act
        with self.assertRaises(ValueError):
            routing.suggest_remove(self.m, "weight", 2)

    def test_normal_measurements_unchanged(self):
        L = {"count": [3, 0, 5], "weight": [0.5, 0.0, 2.0], "prob": [0.1, 0.2, 0.3], "reap": [3.0, 0.0, 5.0]}
        self.assertEqual(routing.scores(L, "weight"), [0.5, 0.0, 2.0])
        self.assertEqual(routing.ranking(L, "weight"), [2, 0, 1])
        self.assertEqual(routing.ranking({"count": [5, 0, 0, 5, 0], "prob": [0.1, 0.2, 0.3, 0.4, 0.3]}, "freq"),
                         [3, 0, 2, 4, 1])


# ---------------------------------------------------------------- real GLM-5.3 header

def _real(name):
    return os.path.join(REAL_DIR, name)


@unittest.skipUnless(os.path.exists(_real("imatrix_head.bin")), "no saved GLM-5.3 imatrix header")
class RealHeaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(_real("imatrix_head.bin"), "rb") as f:
            cls.head = f.read()
        cls.h = gguf_reader.parse(io.BytesIO(cls.head), REAL_SIZE)

    def test_header(self):
        h = self.h
        self.assertEqual(len(h["tensors"]), 2130)
        self.assertEqual(h["data_start"], 141504)
        self.assertEqual(h["metadata"]["general.type"], "imatrix")
        self.assertEqual(h["metadata"]["imatrix.datasets"], ["unsloth_calibration_GLM-5.3.txt"])
        self.assertEqual((h["metadata"]["imatrix.chunk_count"], h["metadata"]["imatrix.chunk_size"]), (209, 3584))

    def test_plan(self):
        plan = imatrix._plan(self.h, REAL_SIZE, act=True)
        self.assertEqual(plan["n_experts"], 256)
        self.assertEqual(sorted(plan["layers"]), list(range(3, 78)))
        self.assertEqual({L["kind"] for L in plan["layers"].values()}, {"ffn_down_exps"})
        self.assertEqual(plan["count_bytes"], 75 * 1024)
        self.assertEqual(plan["act_bytes"], 75 * 2048 * 256 * 4)
        self.assertLessEqual(plan["act_bytes"], imatrix.ACT_MAX_BYTES)
        L3 = plan["layers"][3]
        self.assertEqual(L3["counts"]["offset"], 305576160)
        self.assertEqual(L3["down"]["shape"], [2048, 256])
        fake = {"n_experts": 256, "layers": {str(i): {} for i in plan["layers"]}}
        self.assertEqual(imatrix.check_model(fake, 256, {i: 256 for i in range(3, 79)}),
                         {"missing": [78], "extra": []})
        self.assertEqual(imatrix._plan(self.h, REAL_SIZE)["act_bytes"], 0)

    @unittest.skipUnless(os.path.exists(_real("blk3_down_exps_counts.bin")), "no saved counts samples")
    def test_real_counts_samples(self):
        def load(name):
            with open(_real(name), "rb") as f:
                return imatrix._decode_counts(name, f.read())
        c3 = load("blk3_down_exps_counts.bin")
        self.assertEqual(len(c3), 256)
        self.assertEqual((math.fsum(c3), min(c3), max(c3)), (6013872.0, 8174.0, 71796.0))
        self.assertEqual(load("blk3_gate_exps_counts.bin"), c3)
        self.assertEqual(load("blk3_up_exps_counts.bin"), c3)
        c77 = load("blk77_down_exps_counts.bin")
        self.assertEqual((min(c77), max(c77)), (283.0, 236417.0))
        self.assertEqual(load("blk77_up_exps_counts.bin"), c77)

    @unittest.skipUnless(os.path.exists(_real("blk3_down_exps_counts.bin")), "no saved counts samples")
    def test_read_with_real_header_geometry(self):
        # Header bytes are real; every counts range returns the real layer-3 sample.
        with open(_real("blk3_down_exps_counts.bin"), "rb") as f:
            sample = f.read()
        plan = imatrix._plan(self.h, REAL_SIZE)
        offsets = {L["counts"]["offset"] for L in plan["layers"].values()}
        calls = []

        def fetch(url, start, end):
            calls.append((start, end))
            if end < len(self.head):
                return self.head[start:end + 1], REAL_SIZE
            if start in offsets and end - start + 1 == 1024:
                return sample, REAL_SIZE
            raise AssertionError(f"unexpected range {start}-{end}")
        with mock.patch.object(remote, "fetch_range", fetch), \
                mock.patch.object(imatrix, "_final_url", lambda url: (url, 0)):
            r = imatrix.read(ib.HF_URL)
        self.assertEqual(r["n_experts"], 256)
        self.assertEqual(sorted(map(int, r["layers"])), list(range(3, 78)))
        self.assertEqual(r["rows"], 6013872)
        self.assertEqual(r["bytes_read"], imatrix.HEADER_CHUNK + 75 * 1024)
        self.assertEqual(r["file_size"], REAL_SIZE)
        self.assertEqual(imatrix.to_measure_result(r, top_k=8)["tokens"], 751734)


if __name__ == "__main__":
    unittest.main()
