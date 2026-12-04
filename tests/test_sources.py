"""Tests for moeatlas.sources (normalize, local_presets, load).

No network: remote._open / remote.fetch_range are replaced by in-memory fakes
and remote.CACHE_DIR points at a temp dir. Real header caches in cache/ are
only ever copied, never written.
"""
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from moeatlas import gguf_reader, modelmap, remote, sources  # noqa: E402

REAL_CACHE = os.path.join(REPO_ROOT, "cache")
BS = "\\"
NT = os.name == "nt"


# ---------------------------------------------------------------- GGUF builder

def _s(text):
    b = text.encode()
    return struct.pack("<Q", len(b)) + b


_KV = {"u16": (2, "<H"), "u32": (4, "<I"), "i32": (5, "<i")}


def gguf_bytes(kvs, tensors, align=32):
    """kvs: [(key, kind, value)], kind in str/u16/u32/i32; tensors: [(name, shape)] as F32."""
    out = bytearray(b"GGUF") + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for key, kind, value in kvs:
        out += _s(key)
        if kind == "str":
            out += struct.pack("<I", 8) + _s(value)
        else:
            t, fmt = _KV[kind]
            out += struct.pack("<I", t) + struct.pack(fmt, value)
    off = 0
    for name, shape in tensors:
        out += _s(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in shape)
        out += struct.pack("<IQ", 0, off)
        n = 4
        for d in shape:
            n *= d
        off += (n + align - 1) // align * align
    out += b"\0" * ((-len(out)) % align)
    return bytes(out) + b"\0" * off


ARCH = [("general.architecture", "str", "qwen3moe"), ("qwen3moe.block_count", "u32", 1),
        ("qwen3moe.expert_count", "u32", 2), ("qwen3moe.expert_used_count", "u32", 1)]
T_EMBD = ("token_embd.weight", [8, 4])
T_ATTN = ("blk.0.attn_q.weight", [8, 8])
T_EXPS = ("blk.0.ffn_gate_exps.weight", [8, 4, 2])


def split_part(index, count, total, tensors):
    split = [("split.no", "u16", index), ("split.count", "u16", count),
             ("split.tensors.count", "i32", total)]
    return gguf_bytes(ARCH + split if index == 0 else split, tensors)


def split_parts(n_parts=2):
    """A split GGUF: part 1 holds the metadata + embeddings, later parts the layer tensors."""
    tensors = [[T_EMBD], [T_ATTN, T_EXPS]] if n_parts == 2 else [[T_EMBD], [T_ATTN], [T_EXPS]]
    total = sum(len(t) for t in tensors)
    return [split_part(i, n_parts, total, ts) for i, ts in enumerate(tensors)]


def single_file():
    return gguf_bytes(ARCH, [T_EMBD, T_ATTN, T_EXPS])


# ---------------------------------------------------------------- network fakes

class _Resp:
    def __init__(self, body):
        self.body, self.status, self.headers = body, 200, {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self.body


class FakeNet:
    """Serves JSON via remote._open and file bytes via remote.fetch_range."""

    def __init__(self, json_routes=None, files=None):
        self.json_routes = json_routes or {}
        self.files = files or {}
        self.calls = []

    def open(self, url, headers=None, timeout=60):
        self.calls.append(url)
        if url not in self.json_routes:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return _Resp(self.json_routes[url])

    def fetch_range(self, url, start, end):
        self.calls.append(url)
        if url not in self.files:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        data = self.files[url]
        return data[start:end + 1], len(data)

    def patch(self):
        return mock.patch.multiple(remote, _open=self.open, fetch_range=self.fetch_range)


def no_network():
    boom = AssertionError("network used")
    return mock.patch.multiple(remote, _open=mock.Mock(side_effect=boom), fetch_range=mock.Mock(side_effect=boom))


class _TempCacheMixin:
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="moeatlas-src-")
        self._old_cache = remote.CACHE_DIR
        remote.CACHE_DIR = os.path.join(self.tmp, "cache")

    def tearDown(self):
        remote.CACHE_DIR = self._old_cache
        shutil.rmtree(self.tmp, ignore_errors=True)


def _no_fs():
    err = AssertionError("filesystem touched")
    return mock.patch.multiple(os.path, isfile=mock.Mock(side_effect=err), exists=mock.Mock(side_effect=err),
                               getsize=mock.Mock(side_effect=err))


# ---------------------------------------------------------------- normalize: local paths

class NormalizeLocalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="moeatlas-src-")
        self.model = os.path.join(self.tmp, "Model-Q4.gguf")
        with open(self.model, "wb") as f:
            f.write(single_file())
        self.txt = os.path.join(self.tmp, "notes.txt")
        with open(self.txt, "w") as f:
            f.write("x")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_unc_and_device_paths_rejected_before_any_fs_access(self):
        bad = [
            BS * 2 + "attacker" + BS + "s" + BS + "x.gguf",
            "//attacker/s/x.gguf",
            "/" + BS + "attacker/s/x.gguf",
            "file:" + BS * 2 + "attacker@80" + BS + "s" + BS + "a.gguf",
            "file://attacker.example/s/x.gguf",
            "file:////attacker/share/x.gguf",
            BS * 2 + "?" + BS + "C:" + BS + "x.gguf",
            "file:" + BS * 2 + "?" + BS + "UNC" + BS + "host" + BS + "x.gguf",
            BS * 2 + "." + BS + "pipe" + BS + "svc",
            BS * 2 + "." + BS + "C:" + BS + "x.gguf",
        ]
        with _no_fs(), mock.patch("os.stat", side_effect=AssertionError("filesystem touched")):
            for src in bad:
                with self.subTest(src=src), self.assertRaises(ValueError):
                    sources.normalize(src)

    @unittest.skipUnless(NT, "Windows reserved names")
    def test_reserved_device_names_and_streams_rejected(self):
        bad = ["file:CONIN$", "CON", "file:C:" + BS + "tmp" + BS + "nul.gguf", "C:" + BS + "x" + BS + "COM1.gguf",
               "C:" + BS + "x" + BS + "lpt1 .gguf", self.model + ":stream", "file:" + self.model + ":stream"]
        with _no_fs(), mock.patch("os.stat", side_effect=AssertionError("filesystem touched")):
            for src in bad:
                with self.subTest(src=src), self.assertRaises(ValueError):
                    sources.normalize(src)

    def test_existing_gguf_gets_one_canonical_key(self):
        key = "file:" + os.path.normcase(os.path.abspath(self.model))
        variants = [self.model, "file:" + self.model, '"' + self.model + '"', "  " + self.model + "  ",
                    os.path.join(self.tmp, "sub", "..", "Model-Q4.gguf")]
        if NT:
            variants += [self.model.replace(BS, "/"), self.model.upper(), "file:" + self.model.lower(),
                         "file:///" + self.model.replace(BS, "/")]
        for v in variants:
            with self.subTest(v=v):
                self.assertEqual(sources.normalize(v), key)
        self.assertEqual(sources.normalize(key), key)  # idempotent

    @unittest.skipUnless(NT, "file URI with drive letter")
    def test_file_uri_is_unquoted(self):
        spaced = os.path.join(self.tmp, "with space.gguf")
        shutil.copy(self.model, spaced)
        uri = "file:///" + spaced.replace(BS, "/").replace(" ", "%20")
        self.assertEqual(sources.normalize(uri), "file:" + os.path.normcase(spaced))

    def test_non_gguf_and_missing_files_rejected(self):
        for src in [self.txt, "file:" + self.txt, os.path.join(self.tmp, "missing.gguf"),
                    "file:" + os.path.join(self.tmp, "missing.gguf"), self.tmp, "file:"]:
            with self.subTest(src=src), self.assertRaises(ValueError):
                sources.normalize(src)

    def test_relative_gguf_path_prefers_existing_local_file(self):
        os.makedirs(os.path.join(self.tmp, "owner", "repo"))
        rel = "owner/repo/f.gguf"
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            self.assertEqual(sources.normalize(rel), "hf-gguf:owner/repo/f.gguf")
            shutil.copy(self.model, os.path.join(self.tmp, "owner", "repo", "f.gguf"))
            self.assertEqual(sources.normalize(rel),
                             "file:" + os.path.normcase(os.path.join(self.tmp, "owner", "repo", "f.gguf")))
        finally:
            os.chdir(old)

    def test_non_string_and_empty_rejected(self):
        for src in [None, 5, "", "   ", '""', "x" * 5000]:
            with self.subTest(src=src), self.assertRaises(ValueError):
                sources.normalize(src)


# ---------------------------------------------------------------- normalize: Hugging Face

class NormalizeHFTests(unittest.TestCase):
    def test_presets_are_canonical(self):
        for p in sources.PRESETS:
            self.assertEqual(sources.normalize(p["id"]), p["id"])
            for k in ("label", "note"):
                self.assertIn(k, p)

    def test_url_and_bare_forms(self):
        cases = {
            "https://huggingface.co/zai-org/GLM-5.3": "hf:zai-org/GLM-5.3",
            "https://huggingface.co/zai-org/GLM-5.3/": "hf:zai-org/GLM-5.3",
            "https://huggingface.co/zai-org/GLM-5.3/tree/main": "hf:zai-org/GLM-5.3",
            "https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json": "hf:zai-org/GLM-5.3",
            "https://huggingface.co/zai-org/GLM-5.3?library=transformers#files": "hf:zai-org/GLM-5.3",
            "huggingface.co/zai-org/GLM-5.3": "hf:zai-org/GLM-5.3",
            "https://hf.co/zai-org/GLM-5.3": "hf:zai-org/GLM-5.3",
            "https://huggingface.co/unsloth/GLM-5.3-GGUF": "hf-gguf:unsloth/GLM-5.3-GGUF",
            "https://huggingface.co/unsloth/GLM-5.3-GGUF/tree/main/UD-IQ1_S": "hf-gguf:unsloth/GLM-5.3-GGUF/UD-IQ1_S",
            "https://huggingface.co/unsloth/GLM-5.3-GGUF/tree/main/UD-IQ1_S/": "hf-gguf:unsloth/GLM-5.3-GGUF/UD-IQ1_S",
            "https://huggingface.co/x/y/resolve/main/f.gguf?download=true": "hf-gguf:x/y/f.gguf",
            "https://huggingface.co/x/y/blob/main/a%20b/f.gguf": "hf-gguf:x/y/a b/f.gguf",
            "zai-org/GLM-5.3": "hf:zai-org/GLM-5.3",
            "zai-org/GLM-5.3/": "hf:zai-org/GLM-5.3",
            "hf:zai-org/GLM-5.3/": "hf:zai-org/GLM-5.3",
            "unsloth/GLM-5.3-GGUF/UD-IQ1_S/": "hf-gguf:unsloth/GLM-5.3-GGUF/UD-IQ1_S",
            "hf-gguf:unsloth/GLM-5.3-GGUF/UD-IQ1_S/": "hf-gguf:unsloth/GLM-5.3-GGUF/UD-IQ1_S",
            "unsloth/Qwen3-30B-A3B-GGUF": "hf-gguf:unsloth/Qwen3-30B-A3B-GGUF",
        }
        for src, want in cases.items():
            with self.subTest(src=src):
                self.assertEqual(sources.normalize(src), want)
                self.assertEqual(sources.normalize(want), want)

    def test_revisions_round_trip(self):
        commit = "0123456789abcdef0123456789abcdef01234567"
        cases = {
            "https://huggingface.co/x/y/tree/v2": "hf:x/y@v2",
            "https://huggingface.co/x/y/blob/v2/config.json": "hf:x/y@v2",
            "https://huggingface.co/x/y/tree/refs%2fpr%2f1": "hf:x/y@refs%2Fpr%2F1",
            "https://huggingface.co/x/y-GGUF/tree/v2": "hf-gguf:x/y-GGUF@v2",
            "https://huggingface.co/x/y-GGUF/tree/v2/Q4/": "hf-gguf:x/y-GGUF@v2/Q4",
            f"https://huggingface.co/x/y/resolve/{commit}/a%20b/f.gguf?download=true":
                f"hf-gguf:x/y@{commit}/a b/f.gguf",
            "hf-gguf:x/y-GGUF@refs%2fpr%2f1/Q4/": "hf-gguf:x/y-GGUF@refs%2Fpr%2F1/Q4",
            "hf:x/y@main": "hf:x/y",
            "hf-gguf:x/y@main/Q4/f.gguf": "hf-gguf:x/y/Q4/f.gguf",
        }
        for src, want in cases.items():
            with self.subTest(src=src):
                self.assertEqual(sources.normalize(src), want)
                self.assertEqual(sources.normalize(want), want)

    def test_invalid_revisions_rejected(self):
        cases = [
            "hf:x/y@",
            "hf-gguf:x/y@/f.gguf",
            "hf:x/y@%ZZ",
            "https://huggingface.co/x/y/tree/%2e%2e",
            "https://huggingface.co/x/y/tree/refs%2F..%2Fmain",
            "https://huggingface.co/x/y/resolve/v%00/f.gguf",
        ]
        for src in cases:
            with self.subTest(src=src), self.assertRaises(ValueError):
                sources.normalize(src)

    def test_invalid_repo_and_paths_rejected(self):
        for src in ["hf:a/../b", "hf:../b", "hf:a b/c", "hf:a", "hf:a/b/c", "hf-gguf:a", "hf-gguf:a/b/../c",
                    "hf-gguf:a/b//c", "hf-gguf:a/b/c?x", "hf-gguf:a/b/" + BS + "c", "hf:.a/b",
                    "https://evil.example/a/b", "ftp://huggingface.co/a/b", "https://huggingface.co/a",
                    "https://huggingface.co/a/b/discussions", "https://huggingface.co/datasets/foo",
                    "https://huggingface.co/a/b/tree", "not a source"]:
            with self.subTest(src=src), self.assertRaises(ValueError):
                sources.normalize(src)


# ---------------------------------------------------------------- local_presets

class LocalPresetsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="moeatlas-lm-")
        self._old = sources.LMSTUDIO_MODELS
        sources.LMSTUDIO_MODELS = self.tmp

    def tearDown(self):
        sources.LMSTUDIO_MODELS = self._old
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _file(self, rel, size):
        path = os.path.join(self.tmp, *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"\0" * size)
        return path

    def test_listing(self):
        single = self._file("pub/a/A-Q4.gguf", 100)
        self._file("pub/a/mmproj-A.gguf", 7)
        self._file("pub/a/readme.txt", 7)
        big1 = self._file("pub/big/Big-00001-of-00003.gguf", 10)
        self._file("pub/big/Big-00002-of-00003.gguf", 20)
        self._file("pub/big/Big-00003-of-00003.gguf", 30)
        self._file("pub/orphan/O-00002-of-00002.gguf", 5)  # no part 1: cannot be opened
        inc1 = self._file("pub/inc/I-00001-of-00003.gguf", 1)
        self._file("pub/inc/I-00002-of-00003.gguf", 2)
        self._file("a/b/c/d/e/f/g/h/Deep.gguf", 3)  # beyond the depth cap

        got = {p["label"]: p for p in sources.local_presets()}
        self.assertEqual(set(got), {"A-Q4.gguf", "Big", "I"})
        self.assertEqual(got["A-Q4.gguf"]["size"], 100)
        self.assertEqual(got["A-Q4.gguf"]["parts"], 1)
        self.assertEqual(got["Big"]["size"], 60)
        self.assertEqual(got["Big"]["parts"], 3)
        self.assertEqual(got["I"]["parts"], 2)
        self.assertIn("note", got["I"])
        self.assertNotIn("note", got["Big"])
        self.assertEqual(got["A-Q4.gguf"]["id"], "file:" + os.path.normcase(single))
        self.assertEqual(got["Big"]["id"], "file:" + os.path.normcase(big1))
        self.assertEqual(got["I"]["id"], "file:" + os.path.normcase(inc1))
        for p in got.values():
            self.assertIsInstance(p["size"], int)
            self.assertEqual(sources.normalize(p["id"]), p["id"])  # preset id == load key

    def test_unreadable_entry_is_skipped(self):
        good = self._file("pub/a/Good.gguf", 4)
        bad = self._file("pub/a/Broken.gguf", 4)
        part = self._file("pub/s/S-00002-of-00002.gguf", 4)
        self._file("pub/s/S-00001-of-00002.gguf", 4)
        real = os.path.getsize

        def getsize(p):
            if os.path.normcase(p) in (os.path.normcase(bad), os.path.normcase(part)):
                raise FileNotFoundError(2, "broken link", p)
            return real(p)

        with mock.patch("os.path.getsize", side_effect=getsize):
            got = sources.local_presets()
        ids = {p["id"]: p for p in got}
        self.assertIn("file:" + os.path.normcase(good), ids)
        self.assertNotIn("file:" + os.path.normcase(bad), ids)
        split = [p for p in got if p["label"] == "S"]
        self.assertEqual(len(split), 1)
        self.assertEqual(split[0]["parts"], 1)
        self.assertEqual(split[0]["size"], 4)

    def test_missing_models_folder(self):
        sources.LMSTUDIO_MODELS = os.path.join(self.tmp, "does-not-exist")
        self.assertEqual(sources.local_presets(), [])


# ---------------------------------------------------------------- load: local GGUF

class LocalLoadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="moeatlas-src-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_split(self, n=2, stem="Big-Q2"):
        paths = []
        for i, data in enumerate(split_parts(n)):
            p = os.path.join(self.tmp, f"{stem}-{i + 1:05d}-of-{n:05d}.gguf")
            with open(p, "wb") as f:
                f.write(data)
            paths.append(p)
        return paths

    def test_split_set_loads_all_parts_from_any_part(self):
        paths = self._write_split(3)
        key_want = "file:" + os.path.normcase(paths[0])
        for opened in (paths[0], paths[2]):
            with self.subTest(opened=opened), no_network():
                key, m, fetched = sources.load(opened)
            self.assertEqual(key, key_want)
            self.assertEqual(fetched, 0)
            self.assertEqual(m["n_tensors"], 3)
            self.assertEqual([f["name"] for f in m["files"]], [os.path.basename(p) for p in paths])
            self.assertEqual(m["config"].get("n_layers"), 1)
            self.assertEqual(m["source"], key_want)
            # split sets: ("split", fp_part1, fp_part2, ...), same as gguf_reader.source_fingerprint
            want_fp = ("split",) + tuple(gguf_reader.file_fingerprint(os.stat(p)) for p in paths)
            self.assertEqual(m["_source_fingerprint"], want_fp)
            self.assertEqual(gguf_reader.source_fingerprint(opened), want_fp)
            self.assertNotIn("_source_fingerprint", modelmap.summary(m))

    def test_single_file(self):
        p = os.path.join(self.tmp, "One.gguf")
        with open(p, "wb") as f:
            f.write(single_file())
        with no_network():
            key, m, fetched = sources.load(p, use_cache=False)
        self.assertEqual(key, "file:" + os.path.normcase(p))
        self.assertEqual((fetched, m["n_tensors"]), (0, 3))
        st = os.stat(p)
        fingerprint = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
        self.assertEqual(m["_source_fingerprint"], fingerprint)
        self.assertNotIn("_source_fingerprint", modelmap.summary(m))
        self.assertNotIn("fingerprint", gguf_reader.parse_local(p))

    def test_same_size_change_during_header_read_is_rejected(self):
        path = os.path.join(self.tmp, "Changed.gguf")
        with open(path, "wb") as f:
            f.write(single_file())
        original_parse = gguf_reader.parse
        st = os.stat(path)

        def parse_and_touch(file, size):
            model = original_parse(file, size)
            os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
            return model

        with mock.patch.object(gguf_reader, "parse", side_effect=parse_and_touch), no_network():
            with self.assertRaises(gguf_reader.SourceChangedError):
                sources.load(path)
        self.assertEqual(os.path.getsize(path), st.st_size)

    def test_missing_part_is_reported(self):
        paths = self._write_split(3)
        os.remove(paths[1])
        with self.assertRaises(ValueError) as cm:
            sources.load(paths[0])
        self.assertIn(os.path.basename(paths[1]), str(cm.exception))


# ---------------------------------------------------------------- load: safetensors on Hugging Face

class HFSafetensorsSourceTests(_TempCacheMixin, unittest.TestCase):
    def test_repo_link_revision_reaches_config_index_and_shard(self):
        base = "https://huggingface.co/own/Model/resolve/refs%2Fpr%2F3"
        config_url = f"{base}/config.json"
        index_url = f"{base}/model.safetensors.index.json"
        shard = "model-00001-of-00001.safetensors"
        shard_url = f"{base}/{shard}"
        name = "model.embed_tokens.weight"
        header = json.dumps({name: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
        net = FakeNet(
            json_routes={config_url: b'{"model_type":"synthetic"}',
                         index_url: json.dumps({"weight_map": {name: shard}}).encode()},
            files={shard_url: struct.pack("<Q", len(header)) + header + bytes(4)},
        )

        with net.patch():
            key, model, _ = sources.load("https://huggingface.co/own/Model/tree/refs%2Fpr%2F3")
        self.assertEqual(key, "hf:own/Model@refs%2Fpr%2F3")
        self.assertEqual(model["source"], key)
        self.assertEqual((model["config"]["model_type"], model["n_tensors"]), ("synthetic", 1))
        self.assertEqual(set(net.calls), {config_url, index_url, shard_url})


# ---------------------------------------------------------------- load: GGUF on Hugging Face

REPO = "own/Model-GGUF"


class HFGGUFLoadTests(_TempCacheMixin, unittest.TestCase):
    def _net(self, entries, files):
        """entries: tree listing for folder 'Q4' (or root ''), files: repo path -> bytes."""
        json_routes = {}
        for folder, listing in entries.items():
            json_routes[remote.hf_tree_url(REPO, folder)] = json.dumps(listing).encode()
        blobs = {remote.hf_resolve(REPO, path): data for path, data in files.items()}
        return FakeNet(json_routes, blobs)

    def _split_net(self, parts=None):
        p1, p2 = split_parts() if parts is None else parts
        files = {"Q4/M-Q4-00001-of-00002.gguf": p1, "Q4/M-Q4-00002-of-00002.gguf": p2}
        listing = [{"type": "file", "path": k, "size": len(v)} for k, v in files.items()]
        listing.append({"type": "file", "path": "Q4/mmproj-M.gguf", "size": 3})
        return self._net({"Q4": listing}, files), files, listing

    def _cache_file(self, src):
        return remote.cache_path("gguf-headers", src)

    def test_fresh_load_counts_network_bytes_then_cache_hit_is_zero(self):
        net, files, listing = self._split_net()
        src = "hf-gguf:" + REPO + "/Q4"
        with net.patch():
            key, m, fetched = sources.load(src)
        self.assertEqual(key, src)
        self.assertEqual(m["n_tensors"], 3)
        want = sum(len(v) for v in files.values())
        if hasattr(remote, "fetch_json_counted"):
            want += len(json.dumps(listing).encode())
        self.assertEqual(fetched, want)
        with open(self._cache_file(src), encoding="utf-8") as f:
            cached = json.load(f)
        self.assertEqual(set(cached), {"tensors", "meta", "files", "fetched"})
        self.assertFalse(os.path.exists(self._cache_file(src) + ".tmp"))

        with no_network():
            key2, m2, fetched2 = sources.load(src + "/")
        self.assertEqual((key2, fetched2, m2["n_tensors"]), (src, 0, 3))

    def test_corrupt_cache_is_refetched(self):
        net, _, _ = self._split_net()
        src = "hf-gguf:" + REPO + "/Q4"
        path = self._cache_file(src)
        with open(path, "w", encoding="utf-8") as f:
            f.write('{"tensors": [{"name": "x", "sha')
        with net.patch():
            _, m, fetched = sources.load(src)
        self.assertGreater(fetched, 0)
        self.assertEqual(m["n_tensors"], 3)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(len(json.load(f)["tensors"]), 3)

    def test_wrong_shaped_cache_is_refetched(self):
        net, _, _ = self._split_net()
        src = "hf-gguf:" + REPO + "/Q4"
        remote.write_json_atomic(self._cache_file(src), {"tensors": "nope"})
        with net.patch():
            _, m, fetched = sources.load(src)
        self.assertGreater(fetched, 0)
        self.assertEqual(m["n_tensors"], 3)

    def test_out_of_file_cached_tensor_is_refetched(self):
        net, _, _ = self._split_net()
        src = "hf-gguf:" + REPO + "/Q4"
        with net.patch():
            _, expected, _ = sources.load(src)

        path = self._cache_file(src)
        cached = remote.read_json_cache(path)
        tensor = cached["tensors"][0]
        first, second = cached["files"]
        self.assertEqual(tensor["file"], first["name"])
        self.assertLess(first["size"], second["size"])
        tensor["offset"] = first["size"] - tensor["nbytes"] + 1
        remote.write_json_atomic(path, cached)

        with net.patch():
            _, model, fetched = sources.load(src)
        self.assertGreater(fetched, 0)
        self.assertEqual(model, expected)

        with no_network():
            _, model, fetched = sources.load(src)
        self.assertEqual(fetched, 0)
        self.assertEqual(model, expected)

    def test_use_cache_false_rereads(self):
        net, _, _ = self._split_net()
        src = "hf-gguf:" + REPO + "/Q4"
        with net.patch():
            sources.load(src)
            n_calls = len(net.calls)
            _, m, fetched = sources.load(src, use_cache=False)
        self.assertGreater(len(net.calls), n_calls)
        self.assertGreater(fetched, 0)
        self.assertEqual(m["n_tensors"], 3)

    def test_old_cache_without_fetched_field_or_file_sizes_loads(self):
        src = "hf-gguf:" + REPO + "/Q4"
        net, _, _ = self._split_net()
        with net.patch():
            sources.load(src)
        with open(self._cache_file(src), encoding="utf-8") as f:
            d = json.load(f)
        d.pop("fetched")
        d["files"][0].pop("size")
        d["files"][1]["size"] = None
        remote.write_json_atomic(self._cache_file(src), d)
        with no_network():
            _, m, fetched = sources.load(src)
        self.assertEqual((fetched, m["n_tensors"]), (0, 3))

    def test_explicit_part_loads_whole_set(self):
        net, _, _ = self._split_net()
        with net.patch():
            key, m, _ = sources.load("https://huggingface.co/own/Model-GGUF/blob/main/Q4/M-Q4-00002-of-00002.gguf")
        self.assertEqual(key, "hf-gguf:own/Model-GGUF/Q4/M-Q4-00002-of-00002.gguf")
        self.assertEqual(m["n_tensors"], 3)
        self.assertEqual(len(m["files"]), 2)

    def test_inconsistent_split_headers_are_rejected_without_caching(self):
        first, _ = split_parts()
        cases = {
            "same first header twice": (first, first),
            "wrong shard ordinal": (first, split_part(0, 2, 3, [T_ATTN, T_EXPS])),
            "wrong shard count": (first, split_part(1, 3, 3, [T_ATTN, T_EXPS])),
            "conflicting total in second shard": (first, split_part(1, 2, 4, [T_ATTN, T_EXPS])),
            "wrong aggregate tensor count": (split_part(0, 2, 4, [T_EMBD]),
                                             split_part(1, 2, 4, [T_ATTN, T_EXPS])),
            "duplicate tensor across shards": (first, split_part(1, 2, 3, [T_EMBD, T_EXPS])),
        }
        src = f"hf-gguf:{REPO}/Q4"
        for case, parts in cases.items():
            net, _, _ = self._split_net(parts)
            with self.subTest(case=case):
                with net.patch(), self.assertRaises(ValueError):
                    sources.load(src, use_cache=False)
                self.assertFalse(os.path.exists(self._cache_file(src)))

    def test_single_named_file_cannot_hide_a_split_header(self):
        first, _ = split_parts()
        path = "Q4/renamed.gguf"
        net = self._net({}, {path: first})
        with net.patch(), self.assertRaises(ValueError):
            sources.load(f"hf-gguf:{REPO}/{path}")

    def test_missing_expected_shard_is_named(self):
        net, files, _ = self._split_net()
        first, missing = files
        net.files.pop(remote.hf_resolve(REPO, missing))
        with net.patch(), self.assertRaises(ValueError) as cm:
            sources.load(f"hf-gguf:{REPO}/{first}")
        self.assertIn(os.path.basename(missing), str(cm.exception))

    def test_metadata_only_first_shard_still_supplies_model_config(self):
        later_meta = [("split.no", "u16", 1), ("split.count", "u16", 2)]
        parts = (split_part(0, 2, 3, []), gguf_bytes(later_meta, [T_EMBD, T_ATTN, T_EXPS]))
        net, _, _ = self._split_net(parts)
        with net.patch():
            _, model, _ = sources.load(f"hf-gguf:{REPO}/Q4")
        self.assertEqual(model["config"]["arch"], "qwen3moe")
        self.assertEqual((model["n_tensors"], len(model["files"])), (3, 2))

    def test_merged_file_with_zero_split_count_loads(self):
        path = "Q4/merged.gguf"
        net = self._net({}, {path: split_part(0, 0, 3, [T_EMBD, T_ATTN, T_EXPS])})
        with net.patch():
            _, model, _ = sources.load(f"hf-gguf:{REPO}/{path}")
        self.assertEqual((model["n_tensors"], len(model["files"])), (3, 1))

    def test_inconsistent_legacy_cache_for_explicit_split_is_refetched(self):
        net, files, _ = self._split_net()
        first, second = files
        src = f"hf-gguf:{REPO}/{second}"
        cache = self._cache_file(src)
        with net.patch():
            sources.load(src)
        with open(cache, encoding="utf-8") as f:
            data = json.load(f)
        legacy = {key: data[key] for key in ("tensors", "meta", "files", "fetched")}
        legacy["files"] = [{key: entry[key] for key in ("name", "size", "header_bytes")}
                           for entry in legacy["files"]]
        # Old caches held only the first shard's metadata and could accept duplicate names.
        legacy["tensors"][-1]["name"] = legacy["tensors"][0]["name"]
        remote.write_json_atomic(cache, legacy)
        net.calls.clear()

        with net.patch():
            key, model, fetched = sources.load(src)
        self.assertEqual((key, model["n_tensors"]), (src, 3))
        self.assertGreater(fetched, 0)
        self.assertEqual(net.calls, [remote.hf_resolve(REPO, part) for part in (first, second)])
        with no_network():
            _, _, fetched = sources.load(src)
        self.assertEqual(fetched, 0)

    def test_revisions_of_the_same_file_have_separate_caches(self):
        path = "Q4/M-Q4.gguf"
        main_url = f"https://huggingface.co/{REPO}/resolve/main/{path}"
        v1_url = f"https://huggingface.co/{REPO}/resolve/v1/{path}"
        main_key = f"hf-gguf:{REPO}/{path}"
        v1_key = f"hf-gguf:{REPO}@v1/{path}"
        net = FakeNet(files={main_url: single_file(), v1_url: gguf_bytes(ARCH, [T_ATTN])})

        with net.patch():
            main_id, main, main_fetched = sources.load(main_key)
            v1_id, v1, v1_fetched = sources.load(f"https://huggingface.co/{REPO}/blob/v1/{path}")
        self.assertEqual((main_id, main["n_tensors"]), (main_key, 3))
        self.assertEqual((v1_id, v1["n_tensors"]), (v1_key, 1))
        self.assertGreater(main_fetched, 0)
        self.assertGreater(v1_fetched, 0)
        self.assertEqual(net.calls, [main_url, v1_url])

        with no_network():
            for url, key, tensors in [(main_url, main_key, 3), (v1_url, v1_key, 1)]:
                with self.subTest(key=key):
                    loaded_id, model, fetched = sources.load(url)
                    self.assertEqual((loaded_id, model["n_tensors"], fetched), (key, tensors, 0))

    def test_tree_and_split_ranges_keep_escaped_revision(self):
        revision = "refs%2Fpr%2F3"
        folder = "Q4"
        files = {f"{folder}/M-Q4-{i:05d}-of-00002.gguf": data for i, data in enumerate(split_parts(), 1)}
        listing = [{"type": "file", "path": path, "size": len(data)} for path, data in files.items()]
        tree_url = f"https://huggingface.co/api/models/{REPO}/tree/{revision}/{folder}"
        blobs = {f"https://huggingface.co/{REPO}/resolve/{revision}/{path}": data for path, data in files.items()}
        net = FakeNet({tree_url: json.dumps(listing).encode()}, blobs)

        with net.patch():
            key, model, _ = sources.load(f"https://huggingface.co/{REPO}/tree/{revision}/{folder}")
        self.assertEqual(key, f"hf-gguf:{REPO}@{revision}/{folder}")
        self.assertEqual(model["n_tensors"], 3)
        self.assertEqual(net.calls, [tree_url, *blobs])

    def test_folder_with_several_quants_lists_them(self):
        p1, p2 = split_parts(2)
        files = {"Q4/M-Q4-00001-of-00002.gguf": p1, "Q4/M-Q4-00002-of-00002.gguf": p2,
                 "Q4/M-IQ1.gguf": single_file()}
        listing = [{"type": "file", "path": k, "size": len(v)} for k, v in files.items()]
        net = self._net({"Q4": listing}, files)
        with net.patch(), self.assertRaises(ValueError) as cm:
            sources.load("hf-gguf:" + REPO + "/Q4")
        msg = str(cm.exception)
        self.assertIn("Q4/M-IQ1.gguf", msg)
        self.assertIn("Q4/M-Q4-00001-of-00002.gguf", msg)
        self.assertFalse(any("/resolve/" in u for u in net.calls))  # nothing guessed or read

    def test_repo_root_with_only_folders_lists_them(self):
        listing = [{"type": "directory", "path": "UD-IQ1_S"}, {"type": "directory", "path": "Q8_0"},
                   {"type": "file", "path": "README.md", "size": 10}]
        net = self._net({"": listing}, {})
        with net.patch(), self.assertRaises(ValueError) as cm:
            sources.load("https://huggingface.co/own/Model-GGUF")
        self.assertIn("UD-IQ1_S", str(cm.exception))
        self.assertIn("Q8_0", str(cm.exception))


# ---------------------------------------------------------------- real caches stay loadable

def _copy_real(names, dst):
    for n in names:
        src = os.path.join(REAL_CACHE, n)
        if not os.path.isfile(src):
            return False
    os.makedirs(dst, exist_ok=True)
    for n in names:
        shutil.copy(os.path.join(REAL_CACHE, n), os.path.join(dst, n))
    return True


class RealCacheCompatTests(_TempCacheMixin, unittest.TestCase):
    """The header caches in cache/ took long to fetch: they must keep loading offline."""

    def test_unsloth_gguf_cache(self):
        src = "hf-gguf:unsloth/GLM-5.3-GGUF/UD-IQ1_S"
        name = os.path.basename(remote.cache_path("gguf-headers", src))
        if not _copy_real([name], remote.CACHE_DIR):
            self.skipTest("no real UD-IQ1_S cache")
        with no_network():
            key, m, fetched = sources.load("https://huggingface.co/unsloth/GLM-5.3-GGUF/tree/main/UD-IQ1_S")
        self.assertEqual((key, fetched), (src, 0))
        self.assertGreater(m["n_tensors"], 1000)
        self.assertEqual(len(m["files"]), 6)

    def test_glm_safetensors_cache(self):
        repo = "zai-org/GLM-5.3"
        cfg = os.path.basename(remote.cache_path("json", remote.hf_resolve(repo, "config.json")))
        idx = os.path.basename(remote.cache_path("json", remote.hf_resolve(repo, "model.safetensors.index.json")))
        if not _copy_real([cfg, idx], remote.CACHE_DIR):
            self.skipTest("no real GLM-5.3 config/index cache")
        with open(os.path.join(remote.CACHE_DIR, idx), encoding="utf-8") as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
        hdr = os.path.basename(remote.cache_path("st-headers", repo, ",".join(shards)))
        if not _copy_real([hdr], remote.CACHE_DIR):
            self.skipTest("no real GLM-5.3 header cache")
        with no_network():
            key, m, fetched = sources.load("hf:zai-org/GLM-5.3/")
        self.assertEqual((key, fetched), ("hf:" + repo, 0))
        self.assertEqual(len(m["files"]), len(shards))
        self.assertGreater(m["total_params"], 1e11)


if __name__ == "__main__":
    unittest.main()
