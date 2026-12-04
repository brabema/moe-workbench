"""Tests for moeatlas.mask (virtual pruning through exp_probs_b).

Synthetic GGUF files (tests/gguf_build.py, tests/split_build.py) in temp dirs only.
The synthetic arch "testmoe" has no llama.cpp default gating, so the fixtures carry
testmoe.expert_gating_func = 2 (sigmoid) unless a test says otherwise.
"""
import base64
import errno
import hashlib
import json
import math
import os
import shutil
import stat
import struct
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import gguf_build as gb  # noqa: E402
import split_build as sb  # noqa: E402
from moeatlas import gguf_reader, mask  # noqa: E402

KEEP = {1: [1, 2, 3, 4, 5, 6], 2: [0, 1, 2, 5, 6, 7], 3: [0, 2, 3, 4, 5, 7]}
REMOVED = {1: [0, 7], 2: [3, 4], 3: [1, 6]}
MASK = struct.pack("<f", -1e9)
SIGMOID = 2
CHECK0 = {"masked": 0, "original": 0, "partial": 0, "changed": 0}


def _read(path):
    with open(path, "rb") as f:
        return f.read()


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _check(**counts):
    return dict(CHECK0, **counts)


def _bias_tensors(paths):
    """{layer: (part index, tensor)} of every blk.N.exp_probs_b.bias tensor of a file or split set."""
    out = {}
    for k, p in enumerate(paths):
        for t in gguf_reader.parse_local(p)["tensors"]:
            if t["name"].endswith(".exp_probs_b.bias"):
                out[int(t["name"].split(".")[1])] = (k, t)
    return out


def _bias_bytes(paths, layer):
    k, t = _bias_tensors(paths)[layer]
    return _read(paths[k])[t["offset"]:t["offset"] + t["nbytes"]]


def _patch_slot(path, layer, expert, data, paths=None):
    """Overwrite 4 bytes (or fewer) of one expert's bias slot in place."""
    k, t = _bias_tensors(paths or [path])[layer]
    with open((paths or [path])[k], "r+b") as f:
        f.seek(t["offset"] + 4 * expert)
        f.write(data)


def _f16_bias(ts):
    """Replace the F32 [E] selection bias by an F16 one."""
    return [gb.tensor(t["name"], t["shape"], gb.GT_F16) if "exp_probs_b" in t["name"] else t for t in ts]


def _bias_value(layer, expert, value):
    """ts_hook: set one F32 value of blk.<layer>.exp_probs_b.bias."""
    def hook(ts):
        out = []
        for t in ts:
            if t["name"] == f"blk.{layer}.exp_probs_b.bias":
                data = bytearray(t["data"])
                data[4 * expert:4 * expert + 4] = struct.pack("<f", value)
                t = gb.tensor(t["name"], t["shape"], gb.GT_F32, data=bytes(data))
            out.append(t)
        return out
    return hook


def _rename_bias(layers, new_suffix):
    """ts_hook: blk.L.exp_probs_b.bias -> blk.L.<new_suffix> for the given layers."""
    def hook(ts):
        return [gb.tensor(t["name"].replace("exp_probs_b.bias", new_suffix), t["shape"], t["type"], data=t["data"])
                if t["name"].endswith("exp_probs_b.bias") and int(t["name"].split(".")[1]) in layers else t
                for t in ts]
    return hook


def _add_tensors(*extra):
    """ts_hook: append tensors (built lazily: (name, shape, ggml type))."""
    def hook(ts):
        return list(ts) + [gb.tensor(name, shape, gtype) for name, shape, gtype in extra]
    return hook


def _vision_bias_everywhere(ts):
    """ts_hook: a blk.L.exp_probs_b_vl.bias next to every selection bias (vision models)."""
    out = []
    for t in ts:
        out.append(t)
        if t["name"].endswith("exp_probs_b.bias"):
            out.append(gb.tensor(t["name"].replace("exp_probs_b", "exp_probs_b_vl"), t["shape"], gb.GT_F32,
                                 data=t["data"]))
    return out


class MaskTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="moeatlas-mask-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def path(self, *parts):
        return os.path.join(self.tmp, *parts)

    def model(self, name="m.gguf", ts_hook=None, kvs_hook=None, gating=SIGMOID, arch="testmoe", **kw):
        extra = list(kw.pop("extra_kvs", ()))
        if gating is not None:
            extra.insert(0, (f"{arch}.expert_gating_func", gb.U32, gating))
        kvs, ts = gb.moe_model(arch=arch, extra_kvs=extra, **kw)
        if ts_hook is not None:
            ts = ts_hook(ts)
        if kvs_hook is not None:
            kvs = kvs_hook(kvs)
        p = self.path(name)
        return p, gb.write(p, kvs, ts)

    def split(self, prefix="S", n_parts=4, **kw):
        kvs, ts = gb.moe_model(extra_kvs=[("testmoe.expert_gating_func", gb.U32, SIGMOID)])
        return sb.write_split(self.tmp, prefix, kvs, ts, n_parts, **kw)

    def assertNoTempFiles(self):
        self.assertEqual([n for n in os.listdir(self.tmp) if n.startswith(".moeatlas-mask-")], [])

    # ------------------------------------------------------------ round trips

    def test_round_trip_single_file(self):
        p, data = self.model()
        r = mask.apply(p, KEEP)
        sp = p + mask.STATE_SUFFIX
        self.assertEqual(r, {"state": sp, "parts": 1, "layers": 3, "n_experts": 8, "n_keep": 6, "masked": 6})
        now = _read(p)
        self.assertEqual(len(now), len(data))
        biases = _bias_tensors([p])
        allowed = set()
        for layer, (_, t) in biases.items():
            vals = struct.unpack("<8f", now[t["offset"]:t["offset"] + 32])
            for e in range(8):
                if e in REMOVED[layer]:
                    self.assertEqual(now[t["offset"] + 4 * e:t["offset"] + 4 * e + 4], MASK)
                    self.assertEqual(vals[e], -1e9)
                    allowed.update(range(t["offset"] + 4 * e, t["offset"] + 4 * e + 4))
                else:
                    self.assertEqual(vals[e], layer * 10 + e / 2)
        changed = {i for i in range(len(data)) if data[i] != now[i]}
        self.assertTrue(changed)
        self.assertLessEqual(changed, allowed, "only the removed experts' bias bytes change")

        state = mask.status(p)
        self.assertEqual(state, json.loads(_read(sp).decode("utf-8")))
        self.assertEqual((state["format"], state["value"], state["n_experts"], state["n_keep"]),
                         ("moeatlas-mask/1", -1e9, 8, 6))
        self.assertEqual(state["keep"], {str(k): v for k, v in KEEP.items()})
        self.assertEqual(state["parts"], [{"name": "m.gguf", "size": len(data)}])
        self.assertIsInstance(state["created"], str)
        self.assertEqual(len(state["regions"]), 3)
        for reg in state["regions"]:
            for key in ("part", "offset", "length", "original_b64", "original_sha256", "masked_sha256"):
                self.assertIn(key, reg)
            original = base64.b64decode(reg["original_b64"])
            self.assertEqual(original, data[reg["offset"]:reg["offset"] + reg["length"]])
            self.assertEqual(reg["original_sha256"], _sha(original))
            self.assertEqual(reg["masked_sha256"], _sha(now[reg["offset"]:reg["offset"] + reg["length"]]))
        self.assertEqual(mask.status(p, verify=True)["check"], _check(masked=3))

        r2 = mask.restore(p)
        self.assertEqual(r2, {"state": sp, "parts": 1, "regions": 3, "restored": 3, "already": 0})
        self.assertEqual(_sha(_read(p)), _sha(data))
        self.assertFalse(os.path.exists(sp))
        self.assertIsNone(mask.status(p))
        self.assertNoTempFiles()
        self.assertTrue(os.path.exists(p + mask.LOCK_SUFFIX), "the lock file stays (removing it would race)")

    def test_split_set_across_parts(self):
        paths, datas = self.split("S", 4, first_empty=True)
        parts_with_bias = {k for k, _ in _bias_tensors(paths).values()}
        self.assertGreater(len(parts_with_bias), 1, "the fixture spreads the biases over several parts")
        r = mask.apply(paths[2], KEEP)
        self.assertEqual((r["parts"], r["layers"], r["masked"]), (4, 3, 6))
        self.assertEqual(r["state"], paths[0] + mask.STATE_SUFFIX)
        self.assertEqual(mask.state_path(paths[3]), paths[0] + mask.STATE_SUFFIX)
        state = mask.status(paths[1])
        self.assertEqual(sorted({reg["part"] for reg in state["regions"]}), sorted(parts_with_bias))
        self.assertEqual([p["name"] for p in state["parts"]], [os.path.basename(p) for p in paths])
        for layer, removed in REMOVED.items():
            b = _bias_bytes(paths, layer)
            for e in range(8):
                self.assertEqual(b[4 * e:4 * e + 4] == MASK, e in removed, (layer, e))
        for k, (p, data) in enumerate(zip(paths, datas)):
            self.assertEqual(_read(p) != data, k in parts_with_bias, p)
        mask.restore(paths[0])
        self.assertEqual([_sha(_read(p)) for p in paths], [_sha(d) for d in datas])
        self.assertIsNone(mask.status(paths[3]))

    def test_double_apply_refused(self):
        p, _ = self.model()
        mask.apply(p, KEEP)
        masked, state = _read(p), _read(p + mask.STATE_SUFFIX)
        other = {1: [0, 1, 2, 3, 4, 5], 2: [0, 1, 2, 3, 4, 5], 3: [0, 1, 2, 3, 4, 5]}
        with self.assertRaisesRegex(mask.MaskError, r"already masked"):
            mask.apply(p, other)
        self.assertEqual((_read(p), _read(p + mask.STATE_SUFFIX)), (masked, state))

    def test_restore_after_partial_apply(self):
        real = mask._write_region
        for done in (0, 1, 2):
            with self.subTest(patched_before_crash=done):
                p, data = self.model(f"crash{done}.gguf")
                calls = []

                def crashing(f, offset, payload):
                    if len(calls) == done:
                        raise OSError("simulated crash")
                    calls.append(offset)
                    real(f, offset, payload)
                with mock.patch.object(mask, "_write_region", side_effect=crashing):
                    with self.assertRaisesRegex(mask.MaskError, r"^File error \(OSError\); .*unmask"):
                        mask.apply(p, KEEP)
                self.assertTrue(os.path.exists(p + mask.STATE_SUFFIX), "state is written before patching")
                self.assertEqual(mask.status(p, verify=True)["check"], _check(masked=done, original=3 - done))
                r = mask.restore(p)
                self.assertEqual((r["restored"], r["already"]), (done, 3 - done))
                self.assertEqual(_sha(_read(p)), _sha(data))
                self.assertFalse(os.path.exists(p + mask.STATE_SUFFIX))

    def test_restore_refuses_changed_file(self):
        p, data = self.model()
        mask.apply(p, KEEP)
        _, t = _bias_tensors([p])[2]
        with open(p, "r+b") as f:  # a kept expert's bias changed behind our back
            f.seek(t["offset"])
            f.write(struct.pack("<f", 123.0))
        before = _read(p)
        with self.assertRaisesRegex(mask.MaskError, r"^The file changed: m\.gguf$"):
            mask.restore(p)
        self.assertEqual(_read(p), before, "nothing is written when any region does not match")
        self.assertTrue(os.path.exists(p + mask.STATE_SUFFIX))
        self.assertEqual(mask.status(p, verify=True)["check"], _check(masked=2, changed=1))
        with open(p, "ab") as f:
            f.write(b"\0")
        with self.assertRaisesRegex(mask.MaskError, "changed"):
            mask.restore(p)

    def test_restore_without_state_and_corrupt_state(self):
        p, _ = self.model()
        with self.assertRaisesRegex(mask.MaskError, r"^Nothing to restore"):
            mask.restore(p)
        sp = p + mask.STATE_SUFFIX
        for content, regex in ((b"{not json", "Corrupt"), (b'{"format": "other"}', "Unknown state file format"),
                               (json.dumps({"format": mask.FORMAT, "parts": [], "regions": []}).encode(), "Corrupt")):
            with self.subTest(content=content):
                with open(sp, "wb") as f:
                    f.write(content)
                with self.assertRaisesRegex(mask.MaskError, regex):
                    mask.restore(p)
                if b"parts" not in content:
                    with self.assertRaisesRegex(mask.MaskError, regex):
                        mask.status(p)
        # a state file for other parts is not applied to this model
        os.remove(sp)
        mask.apply(p, KEEP)
        state = json.loads(_read(sp).decode("utf-8"))
        state["parts"][0]["name"] = "other.gguf"
        with open(sp, "wb") as f:
            f.write(json.dumps(state).encode("utf-8"))
        with self.assertRaisesRegex(mask.MaskError, "belongs to different files"):
            mask.restore(p)

    def test_state_keep_list_must_match_the_masked_bytes(self):
        p, _ = self.model()
        mask.apply(p, KEEP)
        masked = _read(p)
        sp = p + mask.STATE_SUFFIX
        good = json.loads(_read(sp).decode("utf-8"))
        bad_states = {
            "swapped_id": dict(good, keep=dict(good["keep"], **{"2": [0, 1, 2, 3, 6, 7]})),
            "missing_layer": dict(good, keep={k: v for k, v in good["keep"].items() if k != "3"}),
            "id_out_of_range": dict(good, keep=dict(good["keep"], **{"1": [1, 2, 3, 4, 5, 8]})),
            "no_n_experts": {k: v for k, v in good.items() if k != "n_experts"},
            "wrong_length": dict(good, n_experts=16),
        }
        for name, state in bad_states.items():
            with self.subTest(case=name):
                with open(sp, "wb") as f:
                    f.write(json.dumps(state).encode("utf-8"))
                with self.assertRaisesRegex(mask.MaskError, r"^Corrupt state file"):
                    mask.restore(p)
                with self.assertRaisesRegex(mask.MaskError, r"^Corrupt state file"):
                    mask.status(p, verify=True)
                self.assertEqual(_read(p), masked)
        with open(sp, "wb") as f:
            f.write(json.dumps(good).encode("utf-8"))
        self.assertEqual(mask.restore(p)["restored"], 3)

    def test_masked_values_without_state_are_refused(self):
        p, _ = self.model()
        mask.apply(p, KEEP)
        os.remove(p + mask.STATE_SUFFIX)  # lost state: the current bytes are not the originals
        with self.assertRaisesRegex(mask.MaskError, r"already contains a masked value"):
            mask.apply(p, KEEP)
        self.assertFalse(os.path.exists(p + mask.STATE_SUFFIX))
        # another plan keeps a masked slot (layer 1, expert 0): refused with its own message
        other = {1: [0, 3, 4, 5, 6, 7], 2: KEEP[2], 3: KEEP[3]}
        with self.assertRaisesRegex(mask.MaskError, r"blk\.1\.exp_probs_b\.bias, kept expert 0 has the mask bias"):
            mask.apply(p, other)
        self.assertFalse(os.path.exists(p + mask.STATE_SUFFIX))

    # ------------------------------------------------------------ torn regions (crash inside one region)

    def _torn_writer(self, crash_at):
        """A _write_region replacement that writes only the first half of call crash_at (1-based)."""
        real = mask._write_region
        calls = []

        def torn(f, offset, payload):
            calls.append(offset)
            if len(calls) == crash_at:
                real(f, offset, payload[:len(payload) // 2])
                raise OSError(errno.EIO, "simulated crash")
            real(f, offset, payload)
        return torn

    def test_restore_after_torn_region_in_apply(self):
        p, data = self.model()
        with mock.patch.object(mask, "_write_region", side_effect=self._torn_writer(2)):
            with self.assertRaisesRegex(mask.MaskError, r"unmask"):
                mask.apply(p, KEEP)
        # layer 2 removes experts 3 and 4: half of its 32 bytes masks 3 but not 4
        b = _bias_bytes([p], 2)
        self.assertEqual((b[12:16] == MASK, b[16:20] == MASK), (True, False))
        self.assertEqual(mask.status(p, verify=True)["check"], _check(masked=1, partial=1, original=1))
        r = mask.restore(p)
        self.assertEqual((r["restored"], r["already"]), (2, 1))
        self.assertEqual(_read(p), data)
        self.assertFalse(os.path.exists(p + mask.STATE_SUFFIX))

    def test_restore_after_torn_region_in_restore(self):
        paths, datas = self.split("T", 3)
        mask.apply(paths[0], KEEP)
        with mock.patch.object(mask, "_write_region", side_effect=self._torn_writer(2)):
            with self.assertRaisesRegex(mask.MaskError, r"retry the restore"):
                mask.restore(paths[1])
        self.assertTrue(os.path.exists(paths[0] + mask.STATE_SUFFIX))
        self.assertEqual(mask.status(paths[0], verify=True)["check"], _check(original=1, partial=1, masked=1))
        r = mask.restore(paths[2])
        self.assertEqual((r["restored"], r["already"]), (2, 1))
        self.assertEqual([_read(p) for p in paths], datas)
        self.assertFalse(os.path.exists(paths[0] + mask.STATE_SUFFIX))

    def test_torn_slot_bytes_are_accepted(self):
        # a removed slot whose 4 bytes mix original and mask bytes (a write torn inside the slot)
        p, data = self.model()
        mask.apply(p, KEEP)
        _patch_slot(p, 3, 6, data[_bias_tensors([p])[3][1]["offset"] + 24:][:2])  # original first half
        self.assertEqual(mask.status(p, verify=True)["check"], _check(masked=2, partial=1))
        self.assertEqual(mask.restore(p)["restored"], 3)
        self.assertEqual(_read(p), data)

    def test_torn_region_refusals(self):
        cases = {
            # layer 2 torn (removed expert 4 back to its original 22.0) and a kept expert of layer 3 changed
            "kept_slot": ([(2, 4, struct.pack("<f", 22.0)), (3, 0, struct.pack("<f", 99.0))],
                          _check(masked=1, partial=1, changed=1)),
            # a removed expert holds neither its original nor the mask bytes
            "third_value": ([(2, 4, struct.pack("<f", 123.0))], _check(masked=2, changed=1)),
        }
        for name, (writes, expected) in cases.items():
            with self.subTest(case=name):
                p, data = self.model(f"{name}.gguf")
                mask.apply(p, KEEP)
                for layer, expert, value in writes:
                    _patch_slot(p, layer, expert, value)
                before = _read(p)
                with self.assertRaisesRegex(mask.MaskError, r"^The file changed"):
                    mask.restore(p)
                self.assertEqual(_read(p), before, "refused before anything is written")
                self.assertTrue(os.path.exists(p + mask.STATE_SUFFIX))
                self.assertEqual(mask.status(p, verify=True)["check"], expected)

    # ------------------------------------------------------------ refusals

    def assertRefused(self, p, keep, regex):
        before = _read(p)
        with self.assertRaisesRegex(mask.MaskError, regex):
            mask.apply(p, keep)
        self.assertEqual(_read(p), before)
        self.assertFalse(os.path.exists(p + mask.STATE_SUFFIX))
        self.assertNoTempFiles()

    def test_plan_refusals(self):
        p, _ = self.model()
        self.assertRefused(p, {1: [0], 2: [1], 3: [2]}, r"Keep at least 2 experts per layer \(top-k\)\. This plan keeps 1")
        self.assertRefused(p, {1: [0, 1, 2], 2: [0, 1], 3: [0, 1, 2]}, r"^Remove the same number of experts")
        self.assertRefused(p, {1: KEEP[1], 2: KEEP[2]}, r"missing expert layers: 3")
        self.assertRefused(p, {**KEEP, 0: list(range(6))}, r"Layer 0 has no expert tensors")
        self.assertRefused(p, {1: [0, 1, 2, 3, 4, 8], 2: KEEP[2], 3: KEEP[3]}, r"has no expert 8")
        self.assertRefused(p, {i: list(range(8)) for i in (1, 2, 3)}, r"leaves every expert active")
        self.assertRefused(p, {1: [], 2: [], 3: []}, r"every expert")
        self.assertRefused(p, [1, 2], r"Invalid pruning plan")

    def test_no_bias_model_refused(self):
        p, _ = self.model("nobias.gguf", with_probs_b=False)
        self.assertRefused(p, KEEP, r"Layer 1 is missing exp_probs_b.*Use a physical export")

    def test_f16_bias_refused(self):
        p, _ = self.model("f16.gguf", ts_hook=_f16_bias)
        self.assertRefused(p, KEEP, r"Tensor blk\.1\.exp_probs_b\.bias has an unexpected type or shape \(expected F32 \[8\]\)")

    def test_routing_refusals(self):
        cases = {
            "groups": ([("testmoe.expert_group_count", gb.U32, 4)], r"inexact with grouped routing"),
            "chunk_groups": ([("testmoe.experts_per_group", gb.U32, 2)], r"grouped experts"),
        }
        for name, (extra, regex) in cases.items():
            with self.subTest(case=name):
                p, _ = self.model(f"{name}.gguf", extra_kvs=extra)
                self.assertRefused(p, KEEP, regex)

    def test_gating_whitelist(self):
        """llama.cpp LLAMA_EXPERT_GATING_FUNC values: 2/3/4 are exact, softmax and unknown ones are not;
        a missing (or 0) key is resolved like llama.cpp's loader for the known archs only."""
        def blocks(n, nextn=None, vocab=None):
            def hook(kvs):
                out = [(k, t, n) if k == "deepseek2.block_count" else (k, t, v) for k, t, v in kvs]
                if nextn is not None:
                    out.append(("deepseek2.nextn_predict_layers", gb.U32, nextn))
                if vocab is not None:
                    out.append(("deepseek2.vocab_size", gb.U32, vocab))
                return out
            return hook

        refused = {
            "missing_unknown_arch": (dict(gating=None), r"^testmoe\.expert_gating_func is missing or 0, and the default "
                                                        r"routing function for testmoe is unknown\. "
                                                        r"Use a physical export\.$"),
            "zero_unknown_arch": (dict(gating=0), r"default routing function for testmoe is unknown"),
            "softmax": (dict(gating=1), r"^Virtual pruning is inexact with softmax routing"),
            "softmax_normalized": (dict(gating=1, extra_kvs=[("testmoe.expert_weights_norm", gb.BOOL, True)]),
                                   r"^Virtual pruning is inexact with softmax routing"),
            "unknown_value": (dict(gating=5), r"Unknown routing function \(testmoe\.expert_gating_func = 5\)"),
            "float_value": (dict(gating=None, extra_kvs=[("testmoe.expert_gating_func", gb.F32, 2.0)]),
                            r"Unknown routing function .*= 2\.0\)"),
            "deepseek2_default_softmax": (dict(gating=None, arch="deepseek2"), r"with softmax routing"),
            "deepseek2_wrong_vocab": (dict(gating=None, arch="deepseek2", kvs_hook=blocks(48, vocab=151552)),
                                      r"with softmax routing"),
            "deepseek2_wrong_layers": (dict(gating=None, arch="deepseek2", kvs_hook=blocks(50, vocab=154880)),
                                       r"with softmax routing"),
            "deepseek2_nextn_not_counted": (dict(gating=None, arch="deepseek2",
                                                 kvs_hook=blocks(47, nextn=1, vocab=154880)), r"with softmax routing"),
        }
        for name, (kw, regex) in refused.items():
            with self.subTest(refused=name):
                p, _ = self.model(f"r_{name}.gguf", **kw)
                self.assertRefused(p, KEEP, regex)

        accepted = {
            "sigmoid": dict(gating=2),
            "softmax_weight": dict(gating=3),
            "sqrt_softplus": dict(gating=4),
            "sigmoid_unnormalized": dict(gating=2, extra_kvs=[("testmoe.expert_weights_norm", gb.BOOL, False)]),
            "glm4moe_default": dict(gating=None, arch="glm4moe"),
            "glm-dsa_zero_is_default": dict(gating=0, arch="glm-dsa"),
            "mimo2_graph_ignores_key": dict(gating=1, arch="mimo2"),
            "deepseek2_glm47_lite": dict(gating=None, arch="deepseek2", kvs_hook=blocks(48, nextn=1, vocab=154880)),
            "deepseek2_explicit_sigmoid": dict(gating=2, arch="deepseek2"),
        }
        for name, kw in accepted.items():
            with self.subTest(accepted=name):
                p, data = self.model(f"a_{name}.gguf", **kw)
                self.assertEqual(mask.apply(p, KEEP)["masked"], 6)
                mask.restore(p)
                self.assertEqual(_read(p), data)

    def test_deepseek2_vocab_from_token_list(self):
        tokens = ("tokenizer.ggml.tokens", gb.ARRAY, (gb.STRING, ["t"] * 154880))
        kvs_hook = lambda kvs: [(k, t, 48 if k == "deepseek2.block_count" else v) for k, t, v in kvs] + [tokens]  # noqa: E731
        p, data = self.model(gating=None, arch="deepseek2", all_types=False, kvs_hook=kvs_hook)
        self.assertEqual(mask.apply(p, KEEP)["masked"], 6)
        mask.restore(p)
        self.assertEqual(_read(p), data)

    def test_softmax_selection_is_not_exact(self):
        """Why softmax is refused: the biased selection over probs normalized across all E
        experts can differ from the pruned model's (normalized across the kept ones)."""
        kept, bias = [0, 1, 2, 3], [0.0, 0.15, 0.0, 0.0, -1e9, -1e9, -1e9, -1e9]
        logits = [1.2, 0.7, -2.0, -2.0, 1.0, 1.0, 1.0, 1.0]

        def softmax(xs):
            m = max(xs)
            ex = [math.exp(x - m) for x in xs]
            return [v / sum(ex) for v in ex]
        full = softmax(logits)
        pruned = dict(zip(kept, softmax([logits[e] for e in kept])))
        top_full = max(range(8), key=lambda e: full[e] + bias[e])
        top_pruned = max(kept, key=lambda e: pruned[e] + bias[e])
        self.assertNotEqual(top_full, top_pruned)

    def test_hash_routing_refused(self):
        # deepseek4 layout: hash layers route text tokens by token id (tid2eid) and ignore the
        # bias; there only the vision bias exists, the normal layers have no _vl bias.
        hash_layout = lambda ts: _add_tensors(("blk.1.ffn_gate_tid2eid.weight", [2, 32], gb.GT_F32))(  # noqa: E731
            _rename_bias({1}, "exp_probs_b_vl.bias")(ts))
        cases = {
            "hash_layer_count": dict(extra_kvs=[("testmoe.hash_layer_count", gb.U32, 2)]),
            "tid2eid_tensor": dict(ts_hook=_add_tensors(("blk.1.ffn_gate_tid2eid.weight", [2, 32], gb.GT_F32))),
            "deepseek4_hash_layers": dict(gating=4, extra_kvs=[("testmoe.hash_layer_count", gb.U32, 2)],
                                          ts_hook=hash_layout),
            "deepseek4_tensors_only": dict(gating=4, ts_hook=hash_layout),
            "hash_and_grouped": dict(extra_kvs=[("testmoe.hash_layer_count", gb.U32, 2),
                                               ("testmoe.expert_group_count", gb.U32, 4)]),
        }
        for name, kw in cases.items():
            with self.subTest(case=name):
                p, _ = self.model(f"{name}.gguf", **kw)
                self.assertRefused(p, KEEP, r"^Hash-based routing.*Virtual pruning is unavailable\.$")
        p, _ = self.model("zero_hash.gguf", extra_kvs=[("testmoe.hash_layer_count", gb.U32, 0)])
        self.assertEqual(mask.apply(p, KEEP)["masked"], 6)

    def test_vision_and_unknown_bias_tensors_refused(self):
        p, _ = self.model("vision.gguf", ts_hook=_vision_bias_everywhere)
        self.assertRefused(p, KEEP, r"^Layer 1 contains a vision \(vl\) routing bias.*Use a physical export")
        p, _ = self.model("vision_only.gguf", ts_hook=_rename_bias({2}, "exp_probs_b_vl.bias"))
        self.assertRefused(p, KEEP, r"^Layer 2 contains a vision \(vl\) routing bias")
        p, _ = self.model("other.gguf", ts_hook=_add_tensors(("blk.3.exp_probs_b.weight", [8], gb.GT_F32)))
        self.assertRefused(p, KEEP, r"^Unknown routing bias tensor: blk\.3\.exp_probs_b\.weight")

    def test_kept_bias_values(self):
        refused = {
            "nan": (float("nan"), r"kept expert 0 has bias nan\. NaN, infinity, and values at or below -5e8"),
            "minus_inf": (float("-inf"), r"kept expert 0 has bias -inf"),
            "plus_inf": (float("inf"), r"kept expert 0 has bias inf"),
            "near_mask": (-6e8, r"kept expert 0 has bias -6e\+08"),
            "below_mask": (-2e9, r"kept expert 0 has bias -2e\+09"),
            "mask_value": (-1e9, r"kept expert 0 has the mask bias"),
        }
        for name, (value, regex) in refused.items():
            with self.subTest(refused=name):
                p, _ = self.model(f"k_{name}.gguf", ts_hook=_bias_value(2, 0, value))  # expert 0 is kept in layer 2
                self.assertRefused(p, KEEP, r"^In tensor blk\.2\.exp_probs_b\.bias, " + regex)
        # large but finite kept biases are fine; a removed slot may hold anything (it is restored as it was)
        for name, hook in {"kept_-4e8": _bias_value(2, 0, -4e8), "removed_nan": _bias_value(2, 3, float("nan"))}.items():
            with self.subTest(accepted=name):
                p, data = self.model(f"ok_{name}.gguf", ts_hook=hook)
                mask.apply(p, KEEP)
                mask.restore(p)
                self.assertEqual(_read(p), data)

    def test_dense_and_split_problems(self):
        dense = self.path("dense.gguf")
        gb.write(dense, [("general.architecture", gb.STRING, "llama")], [gb.tensor("blk.0.ffn_up.weight", [32, 8], gb.GT_F16)])
        self.assertRefused(dense, {}, r"Not a MoE model")
        paths, _ = self.split("M", 3)
        os.remove(paths[1])
        with self.assertRaisesRegex(mask.MaskError, r"^Missing GGUF shard: M-00002-of-00003\.gguf$"):
            mask.apply(paths[0], KEEP)
        self.assertFalse(os.path.exists(paths[0] + mask.STATE_SUFFIX))

    # ------------------------------------------------------------ errors are MaskError

    def test_os_and_reader_errors_become_mask_errors(self):
        missing = self.path("missing.gguf")
        for call in (lambda: mask.apply(missing, KEEP), lambda: mask.restore(missing),
                     lambda: mask.status(missing), lambda: mask.state_path(missing)):
            with self.assertRaisesRegex(mask.MaskError, r"^Missing file: missing\.gguf$"):
                call()
        junk = self.path("junk.gguf")
        with open(junk, "wb") as f:
            f.write(b"this is not a gguf file at all")
        with self.assertRaisesRegex(mask.MaskError, r"^Not a GGUF file"):
            mask.apply(junk, KEEP)

        p, data = self.model()
        with mock.patch.object(mask.gguf_reader, "parse_local", side_effect=gguf_reader.SourceChangedError()):
            with self.assertRaisesRegex(mask.MaskError, r"^The source file changed"):
                mask.apply(p, KEEP)
        with mock.patch.object(mask.tempfile, "mkstemp", side_effect=OSError(errno.ENOSPC, "No space left on device")):
            with self.assertRaises(mask.MaskError) as cm:
                mask.apply(p, KEEP)
        self.assertEqual(str(cm.exception), "Not enough disk space")
        self.assertEqual(_read(p), data)
        self.assertFalse(os.path.exists(p + mask.STATE_SUFFIX))

    @unittest.skipIf(os.name != "nt" and hasattr(os, "geteuid") and os.geteuid() == 0, "root writes read-only files")
    def test_read_only_model_reports_permission_error(self):
        p, data = self.model()
        os.chmod(p, stat.S_IREAD)
        try:
            with self.assertRaisesRegex(mask.MaskError, r"^The file cannot be written \(insufficient permissions "
                                                        r"or another program is using it\): m\.gguf$"):
                mask.apply(p, KEEP)
        finally:
            os.chmod(p, stat.S_IREAD | stat.S_IWRITE)
        self.assertFalse(os.path.exists(p + mask.STATE_SUFFIX), "refused before the state file is written")
        self.assertEqual(_read(p), data)

    # ------------------------------------------------------------ lock

    def test_lock_makes_concurrent_calls_fail_fast(self):
        p, data = self.model()
        with mask._locked(p):
            with self.assertRaisesRegex(mask.MaskError, r"^Another mask or restore operation is running"):
                mask.apply(p, KEEP)
        self.assertEqual(_read(p), data)
        self.assertFalse(os.path.exists(p + mask.STATE_SUFFIX))
        mask.apply(p, KEEP)
        with mask._locked(p):
            with self.assertRaisesRegex(mask.MaskError, r"^Another mask or restore operation is running"):
                mask.restore(p)
            with self.assertRaisesRegex(mask.MaskError, r"^Another mask or restore operation is running"):
                mask.status(p, verify=True)
            self.assertEqual(mask.status(p)["n_keep"], 6, "reading the state alone needs no lock")
        self.assertEqual(mask.status(p, verify=True)["check"], _check(masked=3))
        mask.restore(p)
        self.assertEqual(_read(p), data)

    def test_restore_while_apply_patches_is_refused(self):
        p, data = self.model()
        real = mask._write_region
        seen = []

        def racing(f, offset, payload):
            if not seen:
                try:
                    mask.restore(p)
                except mask.MaskError as e:
                    seen.append(str(e))
                else:
                    seen.append("restore ran")
            real(f, offset, payload)
        with mock.patch.object(mask, "_write_region", side_effect=racing):
            mask.apply(p, KEEP)
        self.assertEqual(len(seen), 1)
        self.assertRegex(seen[0], r"^Another mask or restore operation is running")
        self.assertEqual(mask.status(p, verify=True)["check"], _check(masked=3), "apply finished undisturbed")
        mask.restore(p)
        self.assertEqual(_read(p), data)

    def test_lock_is_released_after_errors(self):
        p, data = self.model()
        with self.assertRaises(mask.MaskError):
            mask.apply(p, {1: [0], 2: [1], 3: [2]})
        mask.apply(p, KEEP)
        with self.assertRaises(mask.MaskError):
            mask.apply(p, KEEP)  # already masked
        self.assertEqual(mask.restore(p)["restored"], 3)
        self.assertEqual(_read(p), data)

    def test_status_of_unmasked_model(self):
        p, _ = self.model()
        self.assertIsNone(mask.status(p))
        self.assertIsNone(mask.status(p, verify=True))
        self.assertEqual(mask.state_path(p), p + mask.STATE_SUFFIX)
        self.assertTrue(issubclass(mask.MaskError, ValueError))
        self.assertFalse(os.path.exists(p + mask.LOCK_SUFFIX), "a read-only check leaves no lock file behind")

    # ------------------------------------------------------------ forget a stale state file

    def test_forget_stale_state(self):
        p, data = self.model()
        mask.apply(p, KEEP)
        sp = p + mask.STATE_SUFFIX
        with open(p, "wb") as f:  # the model was replaced by another (unmasked) file of the same name
            f.write(data + b"\0" * 32)
        with self.assertRaisesRegex(mask.MaskError, r"^The file changed: m\.gguf$"):
            mask.restore(p)
        r = mask.restore(p, forget=True)
        self.assertEqual(r, {"state": sp, "parts": 1, "regions": 0, "restored": 0, "already": 0, "forgotten": True})
        self.assertFalse(os.path.exists(sp))
        self.assertEqual(_read(p), data + b"\0" * 32, "forget never writes the model")
        with self.assertRaisesRegex(mask.MaskError, r"^Nothing to restore"):
            mask.restore(p, forget=True)
        # a corrupt state file over clean bytes can be dropped too
        with open(sp, "wb") as f:
            f.write(b"{trunc")
        with self.assertRaisesRegex(mask.MaskError, r"^Corrupt state file"):
            mask.restore(p)
        self.assertTrue(mask.restore(p, forget=True)["forgotten"])
        self.assertFalse(os.path.exists(sp))

    def test_forget_refuses_while_masked_bytes_remain(self):
        paths, datas = self.split("F", 3)
        mask.apply(paths[0], KEEP)
        masked = [_read(p) for p in paths]
        with self.assertRaisesRegex(mask.MaskError, r"^Tensor blk\.1\.exp_probs_b\.bias contains a masked value\. "
                                                    r"Keep the state file"):
            mask.restore(paths[2], forget=True)
        self.assertTrue(os.path.exists(paths[0] + mask.STATE_SUFFIX))
        self.assertEqual([_read(p) for p in paths], masked)
        mask.restore(paths[1])
        self.assertEqual([_read(p) for p in paths], datas)

    # ------------------------------------------------------------ semantics and state file

    def test_selection_matches_real_pruning(self):
        """Top-k over sigmoid(logit) + masked bias picks the same experts, with the same
        normalized weights, as top-k over the kept experts only (what a pruned file does)."""
        p, _ = self.model()
        original = {L: struct.unpack("<8f", _bias_bytes([p], L)) for L in KEEP}
        mask.apply(p, KEEP)
        masked = {L: struct.unpack("<8f", _bias_bytes([p], L)) for L in KEEP}
        top_k = 2
        for L, kept in KEEP.items():
            for token in range(200):
                logits = [math.sin(token * 0.37 + e * 1.91) * 4 for e in range(8)]
                probs = [1 / (1 + math.exp(-x)) for x in logits]
                full = sorted(range(8), key=lambda e: -(probs[e] + masked[L][e]))[:top_k]
                pruned = sorted(kept, key=lambda e: -(probs[e] + original[L][e]))[:top_k]
                self.assertEqual(full, pruned, (L, token))
                self.assertFalse(set(full) & set(REMOVED[L]))
                w = [probs[e] / sum(probs[x] for x in full) for e in full]
                w2 = [probs[e] / sum(probs[x] for x in pruned) for e in pruned]
                self.assertEqual(w, w2)
        mask.restore(p)

    def test_mask_value_is_exact_f32(self):
        self.assertEqual(struct.unpack("<f", MASK)[0], mask.MASK_VALUE)
        self.assertEqual(mask.MASK_VALUE, -1e9)
        self.assertEqual(gguf_reader.MASK_WORD, MASK)
        self.assertEqual(mask.STATE_SUFFIX, gguf_reader.MASK_STATE_SUFFIX)
        self.assertEqual(mask.STATE_SUFFIX, ".moeatlas-mask.json")

    def test_state_write_is_exclusive_and_atomic(self):
        target = self.path("x.json")
        mask._write_state(target, {"a": 1})
        self.assertEqual(json.loads(_read(target)), {"a": 1})
        with self.assertRaisesRegex(mask.MaskError, "already masked"):
            mask._write_state(target, {"a": 2})
        self.assertEqual(json.loads(_read(target)), {"a": 1})
        # file systems without hard links: Windows renames (os.rename refuses an existing target
        # there, not on POSIX) ...
        if os.name == "nt":
            with mock.patch.object(mask.os, "link", side_effect=OSError(1, "no links")), \
                    mock.patch.object(mask, "_RENAME_NOREPLACE", True):
                with self.assertRaisesRegex(mask.MaskError, "already masked"):
                    mask._write_state(target, {"a": 3})
                other = self.path("y.json")
                mask._write_state(other, {"b": 1})
                self.assertEqual(json.loads(_read(other)), {"b": 1})
        # ... POSIX creates the target with O_EXCL instead of os.replace (works on Windows too)
        with mock.patch.object(mask.os, "link", side_effect=OSError(1, "no links")), \
                mock.patch.object(mask, "_RENAME_NOREPLACE", False), \
                mock.patch.object(mask.os, "replace", side_effect=AssertionError("os.replace must not be used")):
            with self.assertRaisesRegex(mask.MaskError, "already masked"):
                mask._write_state(target, {"a": 4})
            third = self.path("z.json")
            mask._write_state(third, {"c": 1})
            self.assertEqual(json.loads(_read(third)), {"c": 1})
        self.assertEqual(json.loads(_read(target)), {"a": 1})
        self.assertNoTempFiles()
        # a failed exclusive write leaves no half-written state file
        half = self.path("w.json")
        with mock.patch.object(mask.os, "fsync", side_effect=OSError(errno.EIO, "io error")):
            with self.assertRaises(OSError):
                mask._write_exclusive(half, b"{}")
        self.assertFalse(os.path.exists(half))


if __name__ == "__main__":
    unittest.main()
