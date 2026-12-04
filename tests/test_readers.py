"""Tests for moeatlas.remote, moeatlas.gguf_reader and moeatlas.safetensors_reader.

No network: remote._open / remote.fetch_range are mocked and remote.CACHE_DIR
points at a temp dir.
"""
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from moeatlas import gguf_reader, remote, safetensors_reader  # noqa: E402

HF = remote.HF


class _CacheDirMixin:
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="moeatlas-test-")
        self._old_cache = remote.CACHE_DIR
        remote.CACHE_DIR = os.path.join(self.tmp, "cache")

    def tearDown(self):
        remote.CACHE_DIR = self._old_cache
        shutil.rmtree(self.tmp, ignore_errors=True)


class _Resp:
    def __init__(self, body):
        self.body = body
        self.status = 200
        self.headers = {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self.body


class FakeHTTP:
    """Replacement for remote._open: url -> bytes, or an exception to raise."""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def __call__(self, url, headers=None, timeout=60):
        self.calls.append(url)
        r = self.routes.get(url)
        if r is None:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        if isinstance(r, BaseException):
            raise r
        return _Resp(r)


class FakeRange:
    """Replacement for remote.fetch_range over in-memory files (url -> bytes)."""

    def __init__(self, files, fail=None, delay=0.0):
        self.files = files
        self.fail = fail or {}  # url -> list of exceptions to raise before succeeding
        self.delay = delay
        self.calls = []
        self.lock = threading.Lock()

    def __call__(self, url, start, end):
        with self.lock:
            self.calls.append((url, start, end))
            errs = self.fail.get(url)
            err = errs.pop(0) if errs else None
        if self.delay:
            time.sleep(self.delay)
        if err is not None:
            raise err
        data = self.files[url]
        return data[start:end + 1], len(data)

    def urls(self):
        return {c[0] for c in self.calls}


# ---------------------------------------------------------------- GGUF builders

def _s(text):
    b = text.encode() if isinstance(text, str) else text
    return struct.pack("<Q", len(b)) + b


def kv_u32(v):
    return 4, struct.pack("<I", v)


def kv_i32(v):
    return 5, struct.pack("<i", v)


def kv_bool(v):
    return 7, struct.pack("<?", v)


def kv_str(v):
    return 8, _s(v)


def kv_arr(et, items, n=None):
    """items: already-encoded element bytes (joined); n defaults to len(list)."""
    if isinstance(items, list):
        n = len(items) if n is None else n
        items = b"".join(items)
    return 9, struct.pack("<IQ", et, n) + items


def gguf(kvs, tensors=(), version=3, data=b""):
    """kvs: [(key, (type, payload))]; tensors: [(name, shape, type, rel_offset)]."""
    out = bytearray(b"GGUF") + struct.pack("<IQQ", version, len(tensors), len(kvs))
    for key, (t, payload) in kvs:
        out += _s(key) + struct.pack("<I", t) + payload
    for name, shape, ttype, off in tensors:
        out += _s(name) + struct.pack("<I", len(shape))
        out += b"".join(struct.pack("<Q", d) for d in shape)
        out += struct.pack("<IQ", ttype, off)
    return bytes(out) + data


def raw_tensor_info(name, nd, dims, ttype=0, off=0):
    return _s(name) + struct.pack("<I", nd) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", ttype, off)


def gguf_raw(kvs, tensor_bytes, n_tensors, data=b""):
    out = bytearray(b"GGUF") + struct.pack("<IQQ", 3, n_tensors, len(kvs))
    for key, (t, payload) in kvs:
        out += _s(key) + struct.pack("<I", t) + payload
    return bytes(out) + tensor_bytes + data


def range_reader(data, chunk=1 << 20, **kw):
    fake = FakeRange({"u": data})
    patcher = mock.patch.object(remote, "fetch_range", fake)
    patcher.start()
    return remote.HttpRangeReader("u", chunk=chunk, **kw), fake, patcher


# ---------------------------------------------------------------- remote

class RemoteCacheTests(_CacheDirMixin, unittest.TestCase):
    def test_cache_keys_backward_compatible(self):
        # Keys of the caches already on disk must not change.
        cfg = remote.cache_path("json", HF + "/zai-org/GLM-5.3/resolve/main/config.json")
        self.assertEqual(os.path.basename(cfg), "2bae4be5f2558ac88f05.json")
        idx = remote.cache_path("json", remote.hf_resolve("zai-org/GLM-5.3", "model.safetensors.index.json"))
        self.assertEqual(os.path.basename(idx), "97f9195ad8660f3043e6.json")
        tree = remote.cache_path("json", remote.hf_tree_url("unsloth/GLM-5.3-GGUF", "UD-IQ1_S"))
        self.assertEqual(os.path.basename(tree), "984be234782ccbd5b6ce.json")
        gg = remote.cache_path("gguf-headers", "hf-gguf:unsloth/GLM-5.3-GGUF/UD-IQ1_S")
        self.assertEqual(os.path.basename(gg), "9c404205cc3e8acf6fff.json")

    def test_read_json_cache_missing_valid_corrupt(self):
        path = remote.cache_path("x")
        self.assertIsNone(remote.read_json_cache(path))
        with open(path, "w", encoding="utf-8") as f:
            f.write('{"a": [1, 2')  # truncated write
        self.assertIsNone(remote.read_json_cache(path))
        self.assertFalse(os.path.exists(path), "corrupt cache must be deleted")
        remote.write_json_atomic(path, {"a": [1, 2]})
        self.assertEqual(remote.read_json_cache(path), {"a": [1, 2]})

    def test_read_json_cache_bad_utf8_is_corrupt(self):
        path = remote.cache_path("y")
        with open(path, "wb") as f:
            f.write(b'{"a": "\xff\xfe"}')
        self.assertIsNone(remote.read_json_cache(path))
        self.assertFalse(os.path.exists(path))

    def test_write_json_atomic_replaces_and_leaves_no_tmp(self):
        path = remote.cache_path("z")
        remote.write_json_atomic(path, {"v": 1})
        remote.write_json_atomic(path, {"v": 2})
        self.assertEqual(remote.read_json_cache(path), {"v": 2})
        self.assertFalse(os.path.exists(path + ".tmp"))

    def test_write_json_atomic_failure_keeps_old_file(self):
        path = remote.cache_path("w")
        remote.write_json_atomic(path, {"v": 1})
        with self.assertRaises(TypeError):
            remote.write_json_atomic(path, {"v": object()})
        self.assertEqual(remote.read_json_cache(path), {"v": 1})
        self.assertFalse(os.path.exists(path + ".tmp"))

    def test_write_json_atomic_concurrent_writers(self):
        path = remote.cache_path("c")
        big = {"t": [{"name": f"tensor.{i}", "shape": [i, 4096]} for i in range(3000)]}
        errors = []

        def worker(k):
            try:
                for _ in range(3):
                    remote.write_json_atomic(path, dict(big, k=k))
            except Exception as e:  # pragma: no cover - reported below
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(k,)) for k in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        data = remote.read_json_cache(path)
        self.assertIsNotNone(data)
        self.assertEqual(len(data["t"]), 3000)
        self.assertFalse(os.path.exists(path + ".tmp"))

    def test_fetch_json_cache_reload_and_corrupt_recovery(self):
        url = HF + "/r/m/resolve/main/config.json"
        http = FakeHTTP({url: b'{"v": 1}'})
        with mock.patch.object(remote, "_open", http):
            self.assertEqual(remote.fetch_json(url), {"v": 1})
            self.assertEqual(remote.fetch_json(url), {"v": 1})
            self.assertEqual(len(http.calls), 1, "second call must come from cache")
            # Reload bypasses the cache and refreshes it.
            http.routes[url] = b'{"v": 2}'
            self.assertEqual(remote.fetch_json(url, use_cache=False), {"v": 2})
            self.assertEqual(len(http.calls), 2)
            self.assertEqual(remote.fetch_json(url), {"v": 2})
            self.assertEqual(len(http.calls), 2)
            # A truncated cache file is a miss, not a permanent failure.
            with open(remote.cache_path("json", url), "w", encoding="utf-8") as f:
                f.write('{"v"')
            self.assertEqual(remote.fetch_json(url), {"v": 2})
            self.assertEqual(len(http.calls), 3)
            data, n = remote.fetch_json_counted(url)
            self.assertEqual((data, n), ({"v": 2}, 0))

    def test_fetch_json_invalid_body_not_cached(self):
        url = HF + "/r/m/resolve/main/x.json"
        with mock.patch.object(remote, "_open", FakeHTTP({url: b"<html>oops"})):
            with self.assertRaises(ValueError):
                remote.fetch_json(url)
        self.assertFalse(os.path.exists(remote.cache_path("json", url)))

    def test_fetch_json_cache_write_failure_is_not_fatal(self):
        url = HF + "/r/m/resolve/main/y.json"
        with mock.patch.object(remote, "_open", FakeHTTP({url: b"[1]"})), \
                mock.patch.object(remote, "write_json_atomic", side_effect=OSError("disk full")), \
                mock.patch.object(sys, "stderr", io.StringIO()):
            self.assertEqual(remote.fetch_json(url), [1])

    def test_hf_tree_use_cache_positional_and_keyword(self):
        url = remote.hf_tree_url("o/r", "sub dir")
        self.assertEqual(url, HF + "/api/models/o/r/tree/main/sub%20dir")
        http = FakeHTTP({url: b'[{"path": "a.gguf"}]'})
        with mock.patch.object(remote, "_open", http):
            self.assertEqual(remote.hf_tree("o/r", "sub dir"), [{"path": "a.gguf"}])
            remote.hf_tree("o/r", "sub dir", True)
            self.assertEqual(len(http.calls), 1)
            remote.hf_tree("o/r", "sub dir", False)
            remote.hf_tree("o/r", "sub dir", use_cache=False)
            self.assertEqual(len(http.calls), 3)

    def test_hf_urls_quote_revision_as_one_segment(self):
        revision = "refs/pr/42"
        self.assertEqual(
            remote.hf_resolve("o/r", "sub dir/weights%.gguf", revision),
            f"{HF}/o/r/resolve/refs%2Fpr%2F42/sub%20dir/weights%25.gguf",
        )
        self.assertEqual(
            remote.hf_tree_url("o/r", "sub dir/nested", revision),
            f"{HF}/api/models/o/r/tree/refs%2Fpr%2F42/sub%20dir/nested",
        )


class HttpRangeReaderTests(unittest.TestCase):
    def setUp(self):
        self.data = bytes(range(256)) * (64 << 10)  # 16 MiB

    def test_reads_across_chunks(self):
        rd, fake, p = range_reader(self.data, chunk=1 << 20)
        try:
            rd.seek((1 << 20) - 3)
            self.assertEqual(rd.read(10), self.data[(1 << 20) - 3:(1 << 20) + 7])
            self.assertEqual(rd.size, len(self.data))
            self.assertEqual(rd.bytes_fetched, 2 << 20)
            self.assertEqual(rd.tell(), (1 << 20) + 7)
            rd.seek(5, 1)
            self.assertEqual(rd.tell(), (1 << 20) + 12)
            rd.seek(-4, 2)
            self.assertEqual(rd.read(100), self.data[-4:])
            self.assertEqual(rd.read(100), b"")
        finally:
            p.stop()

    def test_budget_exceeded(self):
        rd, fake, p = range_reader(self.data, chunk=1 << 20, max_bytes=4 << 20)
        try:
            with self.assertRaises(remote.BudgetExceeded):
                rd.read(10 << 20)
            self.assertLessEqual(rd.bytes_fetched, 4 << 20)
            self.assertLessEqual(len(fake.calls), 4)
        finally:
            p.stop()

    def test_default_budget_is_256_mib(self):
        self.assertEqual(remote.HttpRangeReader("u").max_bytes, 256 << 20)
        self.assertTrue(issubclass(remote.BudgetExceeded, Exception))

    def test_read_past_eof_fetches_nothing_more(self):
        rd, fake, p = range_reader(self.data[:3000], chunk=1024)
        try:
            self.assertEqual(len(rd.read(10 ** 12)), 3000)
            self.assertEqual(rd.bytes_fetched, 3000)
            self.assertEqual(len(fake.calls), 3)
        finally:
            p.stop()


# ---------------------------------------------------------------- GGUF

class GGUFParseTests(unittest.TestCase):
    def _valid(self, align=None):
        kvs = [("general.architecture", kv_str("qwen3moe")),
               ("qwen3moe.expert_count", kv_u32(8)),
               ("small", kv_arr(4, [struct.pack("<I", i) for i in range(3)])),
               ("tokens", kv_arr(8, [_s(f"tok{i}") for i in range(100)])),
               ("types", kv_arr(5, [struct.pack("<i", 1)] * 1000))]
        if align is not None:
            kvs.append(("general.alignment", kv_u32(align)))
        tensors = [("a.weight", [64, 2], 0, 0),        # F32: 512 bytes
                   ("b.weight", [256, 4], 12, 512),    # Q4_K: 4 blocks * 144
                   ("c.weight", [10], 77, 1088)]       # unknown type, last
        head = gguf(kvs, tensors)
        a = align or 32
        pad = (-len(head)) % a
        return head + bytes(pad) + bytes(1088 + 40), len(head), len(head) + pad

    def test_valid_header(self):
        data, hdr_len, data_start = self._valid()
        r = gguf_reader.parse(io.BytesIO(data), len(data))
        self.assertEqual(r["header_bytes"], hdr_len)
        self.assertEqual(r["data_start"], data_start)
        self.assertEqual(r["alignment"], 32)
        md = r["metadata"]
        self.assertEqual(md["general.architecture"], "qwen3moe")
        self.assertEqual(md["small"], [0, 1, 2])
        self.assertEqual(md["tokens"], {"_array_of": 8, "len": 100})
        self.assertEqual(md["types"], {"_array_of": 5, "len": 1000})
        t = {x["name"]: x for x in r["tensors"]}
        self.assertEqual(t["a.weight"]["nbytes"], 512)
        self.assertEqual(t["b.weight"]["nbytes"], 4 * 144)
        self.assertEqual(t["b.weight"]["dtype"], "Q4_K")
        self.assertEqual(t["c.weight"]["dtype"], "type77")
        self.assertEqual(t["c.weight"]["nbytes"], 40)  # file_size - offset
        self.assertEqual(t["c.weight"]["offset"], data_start + 1088)
        self.assertEqual(t["b.weight"]["numel"], 1024)
        self.assertEqual(list(t["a.weight"]), ["name", "shape", "type", "rel_offset", "offset",
                                               "dtype", "nbytes", "numel"])

    def test_size_probed_without_file_size(self):
        data, _, _ = self._valid()
        r = gguf_reader.parse(io.BytesIO(data))
        self.assertEqual({x["name"]: x["nbytes"] for x in r["tensors"]}["c.weight"], 40)

    def test_parse_local_and_range_reader_agree(self):
        data, _, _ = self._valid(align=64)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.gguf")
            with open(p, "wb") as f:
                f.write(data)
            local = gguf_reader.parse_local(p)
        self.assertEqual(local["file_size"], len(data))
        rd, fake, patcher = range_reader(data, chunk=256)
        try:
            rem = gguf_reader.parse(rd)  # no file_size: uses rd.size (R9)
        finally:
            patcher.stop()
        local.pop("file_size")
        self.assertEqual(rem, local)
        self.assertEqual(rem["alignment"], 64)

    def test_last_unknown_tensor_gets_size_on_range_path(self):
        data, _, data_start = self._valid()
        rd, fake, patcher = range_reader(data, chunk=128)
        try:
            r = gguf_reader.parse(rd)
        finally:
            patcher.stop()
        c = [x for x in r["tensors"] if x["name"] == "c.weight"][0]
        self.assertEqual(c["nbytes"], 40)

    def test_known_tensor_end_checked_for_local_and_range_readers(self):
        header = gguf([], [("last.weight", [8], 0, 0)])
        data_start = len(header) + (-len(header)) % 32
        data = header + bytes(data_start - len(header) + 32)
        r = gguf_reader.parse(io.BytesIO(data))
        tensor, = r["tensors"]
        self.assertEqual(tensor["offset"] + tensor["nbytes"], len(data))

        cut = data[:-1]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "short.gguf")
            with open(path, "wb") as f:
                f.write(cut)
            with self.assertRaisesRegex(gguf_reader.GGUFError, r"last\.weight"):
                gguf_reader.parse_local(path)

        rd, _, patcher = range_reader(cut, chunk=data_start)
        try:
            with self.assertRaisesRegex(gguf_reader.GGUFError, r"last\.weight"):
                gguf_reader.parse(rd)
            self.assertEqual(rd.bytes_fetched, data_start)
        finally:
            patcher.stop()

    def test_metadata_only_split_can_end_before_aligned_data_start(self):
        header = gguf([
            ("general.alignment", kv_u32(256)),
            ("split.no", (2, struct.pack("<H", 0))),
            ("split.count", (2, struct.pack("<H", 2))),
            ("split.tensors.count", kv_i32(1)),
        ])
        r = gguf_reader.parse(io.BytesIO(header))
        self.assertEqual(r["header_bytes"], len(header))
        self.assertGreater(r["data_start"], len(header))
        self.assertEqual(r["tensors"], [])

    def test_unknown_tensor_infers_size_from_next_offset(self):
        header = gguf([], [("known.weight", [1], 0, 32), ("unknown.weight", [1], 77, 0)])
        padded = header + bytes((-len(header)) % 32)
        r = gguf_reader.parse(io.BytesIO(padded + bytes(36)))
        known, unknown = r["tensors"]
        self.assertEqual(unknown["nbytes"], 32)
        self.assertEqual(unknown["offset"] + unknown["nbytes"], known["offset"])

        with self.assertRaisesRegex(gguf_reader.GGUFError, r"(?:unknown|known)\.weight"):
            gguf_reader.parse(io.BytesIO(padded + bytes(31)))

    def test_unknown_tensor_start_past_file_is_rejected(self):
        header = gguf([], [("past-eof.weight", [1], 77, 32)])
        data = header + bytes((-len(header)) % 32 + 4)
        with self.assertRaisesRegex(gguf_reader.GGUFError, r"past-eof\.weight"):
            gguf_reader.parse(io.BytesIO(data))

    def test_deprecated_types(self):
        names = {31: "Q4_0_4_4", 32: "Q4_0_4_8", 33: "Q4_0_8_8",
                 36: "IQ4_NL_4_4", 37: "IQ4_NL_4_8", 38: "IQ4_NL_8_8"}
        for tid, name in names.items():
            self.assertEqual(gguf_reader.GGML_TYPES[tid], (name, 32, 18))
            self.assertEqual(gguf_reader.tensor_nbytes(tid, [64, 4]), 8 * 18)
        data = gguf([], [("x", [64], 31, 0)])
        data += bytes((-len(data)) % 32) + bytes(36)
        r = gguf_reader.parse(io.BytesIO(data), len(data))
        self.assertEqual((r["tensors"][0]["dtype"], r["tensors"][0]["nbytes"]), ("Q4_0_4_4", 36))

    def test_alignment_validation(self):
        for bad in (kv_u32(0), kv_i32(-64), kv_u32(48), kv_bool(True), kv_str("32")):
            data = gguf([("general.alignment", bad)], [("x", [4], 0, 0)]) + bytes(64)
            with self.subTest(bad=bad):
                with self.assertRaises(gguf_reader.GGUFError):
                    gguf_reader.parse(io.BytesIO(data), len(data))
        data = gguf([("general.alignment", kv_u32(64))], [("x", [4], 0, 0)]) + bytes(128)
        r = gguf_reader.parse(io.BytesIO(data), len(data))
        self.assertEqual(r["data_start"] % 64, 0)
        self.assertGreaterEqual(r["data_start"], r["header_bytes"])

    def test_too_many_dims(self):
        for nd, dims in ((5, [1, 1, 1, 1, 1]), (0xFFFFFFFF, [])):
            data = gguf_raw([], raw_tensor_info("x", nd, dims), 1) + bytes(4096)
            with self.subTest(nd=nd):
                with self.assertRaises(gguf_reader.GGUFError):
                    gguf_reader.parse(io.BytesIO(data), len(data))

    def test_four_dims_ok_and_bad_shape(self):
        data = gguf([], [("x", [2, 2, 2, 2], 0, 0)]) + bytes(128)
        self.assertEqual(gguf_reader.parse(io.BytesIO(data), len(data))["tensors"][0]["numel"], 16)
        data = gguf([], [("x", [1 << 40, 1 << 40], 0, 0)]) + bytes(128)
        with self.assertRaises(gguf_reader.GGUFError):
            gguf_reader.parse(io.BytesIO(data), len(data))

    def test_string_length_beyond_file(self):
        # 10 MiB < 16 MiB cap, but the file is tiny: must fail before reading.
        payload = struct.pack("<Q", 10 << 20) + b"abc"
        data = gguf_raw([("k", (8, payload))], b"", 0)
        with self.assertRaises(gguf_reader.GGUFError):
            gguf_reader.parse(io.BytesIO(data), len(data))

    def test_huge_declared_lengths_local_file_no_memoryerror(self):
        cases = {
            "str": gguf_raw([("k", (8, struct.pack("<Q", 1 << 45)))], b"", 0),
            "u8 array": gguf_raw([("k", kv_arr(0, b"", n=10 ** 12))], b"", 0),
            "str array elem": gguf_raw([("k", kv_arr(8, struct.pack("<Q", 1 << 40), n=65))], b"", 0),
            "str array elem < cap": gguf_raw([("k", kv_arr(8, struct.pack("<Q", 1 << 20), n=65))], b"", 0),
            "n_tensors": b"GGUF" + struct.pack("<IQQ", 3, 1 << 40, 0),
            "n_kv": b"GGUF" + struct.pack("<IQQ", 3, 0, 1 << 40),
            "n_tensors vs size": b"GGUF" + struct.pack("<IQQ", 3, 1000, 0) + bytes(100),
            "nested arrays": gguf_raw([("k", (9, struct.pack("<IQ", 9, 1) * 20))], b"", 0),
        }
        with tempfile.TemporaryDirectory() as d:
            for name, data in cases.items():
                p = os.path.join(d, "x.gguf")
                with open(p, "wb") as f:
                    f.write(data)
                with self.subTest(case=name):
                    with self.assertRaises(gguf_reader.GGUFError):
                        gguf_reader.parse_local(p)

    def test_hostile_remote_header_does_not_download_file(self):
        body = bytes(32 << 20)  # pretend tensor data
        cases = {
            "str array elem 2^40": gguf_raw([("k", kv_arr(8, struct.pack("<Q", 1 << 40), n=65))], b"", 0, body),
            "u8 array 10^12": gguf_raw([("k", kv_arr(0, b"", n=10 ** 12))], b"", 0, body),
            "n_dims 2^32-1": gguf_raw([], raw_tensor_info("x", 0xFFFFFFFF, []), 1, body),
        }
        for name, data in cases.items():
            rd, fake, patcher = range_reader(data, chunk=1 << 20)
            try:
                with self.subTest(case=name):
                    with self.assertRaises((gguf_reader.GGUFError, remote.BudgetExceeded)):
                        gguf_reader.parse(rd)
                    self.assertLess(rd.bytes_fetched, 4 << 20)
            finally:
                patcher.stop()

    def test_big_strings_in_arrays_are_seeked(self):
        # 70 strings of 128 KiB: only the chunks holding the length fields are fetched.
        elem = struct.pack("<Q", 128 << 10) + bytes(128 << 10)
        data = gguf([("k", kv_arr(8, elem * 70, n=70))], [("x", [4], 0, 0)])
        data += bytes((-len(data)) % 32) + bytes(16)
        rd, fake, patcher = range_reader(data, chunk=16 << 10)
        try:
            r = gguf_reader.parse(rd)
        finally:
            patcher.stop()
        self.assertEqual(r["metadata"]["k"], {"_array_of": 8, "len": 70})
        self.assertLess(rd.bytes_fetched, len(data) // 4)

    def test_budget_stops_remote_parse(self):
        elem = struct.pack("<Q", 128 << 10) + bytes(128 << 10)
        data = gguf_raw([("k", kv_arr(8, elem * 70, n=70))], b"", 0)
        rd, fake, patcher = range_reader(data, chunk=64 << 10, max_bytes=1 << 20)
        try:
            with self.assertRaises(remote.BudgetExceeded):
                gguf_reader.parse(rd)
            self.assertLessEqual(rd.bytes_fetched, 1 << 20)
        finally:
            patcher.stop()

    def test_big_scalar_array_is_seeked_not_fetched(self):
        big = 8 << 20
        data = gguf([("types", kv_arr(0, bytes(big), n=big)), ("after", kv_u32(7))],
                    [("x", [4], 0, 0)])
        data += bytes((-len(data)) % 32) + bytes(16)
        rd, fake, patcher = range_reader(data, chunk=1 << 20)
        try:
            r = gguf_reader.parse(rd)
        finally:
            patcher.stop()
        self.assertEqual(r["metadata"]["types"], {"_array_of": 0, "len": big})
        self.assertEqual(r["metadata"]["after"], 7)
        self.assertLessEqual(rd.bytes_fetched, 3 << 20)

    def test_bad_magic_version_and_value_type(self):
        with self.assertRaises(gguf_reader.GGUFError):
            gguf_reader.parse(io.BytesIO(b"GGUX" + bytes(40)), 44)
        data = gguf([], version=1)
        with self.assertRaises(gguf_reader.GGUFError):
            gguf_reader.parse(io.BytesIO(data), len(data))
        data = gguf_raw([("k", (99, b"\0" * 8))], b"", 0)
        with self.assertRaises(gguf_reader.GGUFError):
            gguf_reader.parse(io.BytesIO(data), len(data))
        data = gguf_raw([("k", kv_arr(99, b"\0" * 8, n=1))], b"", 0)
        with self.assertRaises(gguf_reader.GGUFError):
            gguf_reader.parse(io.BytesIO(data), len(data))
        self.assertTrue(issubclass(gguf_reader.GGUFError, ValueError))

    def test_truncated_header(self):
        data, hdr_len, _ = self._valid()
        cut = data[:hdr_len - 5]
        with self.assertRaises(gguf_reader.GGUFError):
            gguf_reader.parse(io.BytesIO(cut), len(cut))


# ---------------------------------------------------------------- safetensors

def st_file(tensors, meta=True):
    """tensors: [(name, dtype, shape, nbytes)] -> safetensors bytes."""
    hdr, off = {}, 0
    for name, dt, shape, nb in tensors:
        hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + nb]}
        off += nb
    if meta:
        hdr["__metadata__"] = {"format": "pt"}
    raw = json.dumps(hdr).encode()
    return struct.pack("<Q", len(raw)) + raw + bytes(off)


def st_raw(header_obj, body=b"", n=None):
    raw = json.dumps(header_obj).encode()
    return struct.pack("<Q", len(raw) if n is None else n) + raw + body


class SafetensorsHeaderTests(unittest.TestCase):
    def _read(self, data):
        fake = FakeRange({"u": data})
        with mock.patch.object(remote, "fetch_range", fake):
            return safetensors_reader.read_header("u"), fake

    def test_valid(self):
        data = st_file([("w", "BF16", [4, 4], 32)])
        (hdr, start, total), fake = self._read(data)
        self.assertIn("w", hdr)
        self.assertEqual(total, len(data))
        self.assertEqual(start, len(data) - 32)

    def test_invalid_lengths(self):
        cases = {
            "n=0": struct.pack("<Q", 0) + bytes(100),
            "n=1": struct.pack("<Q", 1) + b"{" + bytes(100),
            "n>16MiB": struct.pack("<Q", (16 << 20) + 1) + bytes(100),
            "n>file": struct.pack("<Q", 1000) + b"{}",
            "short file": b"\x01\x02",
            "not json": struct.pack("<Q", 4) + b"abcd",
            "not object": st_raw([1, 2]),
        }
        for name, data in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    self._read(data)

    def test_short_body_not_matching_declared_length(self):
        fake = FakeRange({"u": st_file([("w", "F32", [1], 4)])})

        def short(url, start, end):
            data, total = fake(url, start, end)
            return (data[:-1] if start == 8 else data), None

        with mock.patch.object(remote, "fetch_range", short):
            with self.assertRaises(ValueError):
                safetensors_reader.read_header("u")

    def test_data_offsets_validated(self):
        good = {"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}
        self.assertEqual(safetensors_reader._tensors("f", good, 100, 108)[0]["nbytes"], 8)
        self.assertEqual(safetensors_reader._tensors("f", good, 100, None)[0]["offset"], 100)
        bad = [
            {"dtype": "F32", "shape": [2], "data_offsets": [100, 0]},
            {"dtype": "F32", "shape": [2], "data_offsets": [-8, 0]},
            {"dtype": "F32", "shape": [2], "data_offsets": [0, 9]},  # past file end (108)
            {"dtype": "F32", "shape": [-2], "data_offsets": [0, 8]},
            {"dtype": "F32", "shape": [2], "data_offsets": [0]},
            {"dtype": "F32", "shape": "2", "data_offsets": [0, 8]},
            {"dtype": 5, "shape": [2], "data_offsets": [0, 8]},
            {"shape": [2], "data_offsets": [0, 8]},
            "garbage",
        ]
        for info in bad:
            with self.subTest(info=info):
                with self.assertRaises(ValueError):
                    safetensors_reader._tensors("f", {"w": info}, 100, 108)


class LoadRepoTests(_CacheDirMixin, unittest.TestCase):
    REPO = "org/Model"

    def setUp(self):
        super().setUp()
        p = mock.patch.object(safetensors_reader, "RETRY_DELAY", 0)
        p.start()
        self.addCleanup(p.stop)

    def _url(self, name):
        return remote.hf_resolve(self.REPO, name)

    def _repo(self, n_shards=2):
        shards = [f"model-{i:05d}-of-{n_shards:05d}.safetensors" for i in range(1, n_shards + 1)]
        files = {}
        weight_map = {}
        for i, s in enumerate(shards):
            names = [f"model.layers.{i}.mlp.experts.{e}.down_proj.weight" for e in range(3)]
            files[self._url(s)] = st_file([(nm, "BF16", [8, 4], 64) for nm in names])
            for nm in names:
                weight_map[nm] = s
        cfg = {"model_type": "x", "num_experts_per_tok": 2}
        routes = {self._url("config.json"): json.dumps(cfg).encode(),
                  self._url("model.safetensors.index.json"): json.dumps({"weight_map": weight_map}).encode()}
        return shards, files, routes, cfg

    def test_load_then_full_cache_hit(self):
        shards, files, routes, cfg = self._repo(3)
        http, rng = FakeHTTP(routes), FakeRange(files)
        with mock.patch.object(remote, "_open", http), mock.patch.object(remote, "fetch_range", rng):
            d = safetensors_reader.load_repo(self.REPO)
            self.assertEqual(d["config"], cfg)
            self.assertEqual([f["name"] for f in d["files"]], shards)
            self.assertEqual(len(d["tensors"]), 9)
            for f in d["files"]:
                self.assertEqual(f["size"], len(files[self._url(f["name"])]))
                self.assertEqual(f["header_bytes"], f["size"] - 3 * 64)
            hdr_total = sum(f["header_bytes"] for f in d["files"])
            self.assertEqual(d["fetched"], hdr_total + sum(len(v) for v in routes.values()))
            t = d["tensors"][0]
            self.assertEqual(set(t), {"name", "dtype", "shape", "file", "offset", "nbytes", "numel"})
            # Cache file keyed exactly like before and stored in the old format.
            cache = remote.cache_path("st-headers", self.REPO, ",".join(shards))
            stored = remote.read_json_cache(cache)
            self.assertEqual(set(stored), {"files", "tensors"})
            n_http, n_rng = len(http.calls), len(rng.calls)
            d2 = safetensors_reader.load_repo(self.REPO)
            self.assertEqual(d2["fetched"], 0)
            self.assertEqual((len(http.calls), len(rng.calls)), (n_http, n_rng))
            self.assertEqual(d2["tensors"], d["tensors"])
            self.assertEqual(d2["files"], d["files"])

    def test_same_shard_names_are_cached_separately_by_revision(self):
        revisions = [("main", "main", 1), ("refs/pr/42", "refs%2Fpr%2F42", 2),
                     ("dev", "dev", 3)]
        shard = "sub dir/model.safetensors"
        routes, files = {}, {}
        for _, encoded, width in revisions:
            base = f"{HF}/{self.REPO}/resolve/{encoded}"
            routes[f"{base}/config.json"] = json.dumps({"hidden_size": width}).encode()
            routes[f"{base}/model.safetensors.index.json"] = json.dumps(
                {"weight_map": {"w": shard}}).encode()
            files[f"{base}/sub%20dir/model.safetensors"] = st_file([("w", "F32", [width], 4 * width)])

        http, rng = FakeHTTP(routes), FakeRange(files)
        with mock.patch.object(remote, "_open", http), mock.patch.object(remote, "fetch_range", rng):
            for warm in (False, True):
                for revision, _, width in revisions:
                    with self.subTest(revision=revision, warm=warm):
                        result = safetensors_reader.load_repo(self.REPO, revision=revision)
                        self.assertEqual(result["config"], {"hidden_size": width})
                        self.assertEqual(result["tensors"][0]["shape"], [width])
                        self.assertEqual(result["fetched"] == 0, warm)

        self.assertCountEqual(http.calls, routes.keys())
        self.assertCountEqual([url for url, _, _ in rng.calls], list(files) * 2)

    def test_use_cache_false_refetches_everything(self):
        shards, files, routes, cfg = self._repo(2)
        http, rng = FakeHTTP(routes), FakeRange(files)
        with mock.patch.object(remote, "_open", http), mock.patch.object(remote, "fetch_range", rng):
            safetensors_reader.load_repo(self.REPO)
            n_http, n_rng = len(http.calls), len(rng.calls)
            routes[self._url("config.json")] = b'{"model_type": "y"}'
            d = safetensors_reader.load_repo(self.REPO, use_cache=False)
            self.assertEqual(d["config"], {"model_type": "y"})
            self.assertEqual(len(http.calls), 2 * n_http)
            self.assertEqual(len(rng.calls), 2 * n_rng)
            self.assertGreater(d["fetched"], 0)
            # ... and refreshed the caches for the next normal load.
            d2 = safetensors_reader.load_repo(self.REPO)
            self.assertEqual(d2["config"], {"model_type": "y"})
            self.assertEqual(d2["fetched"], 0)

    def test_legacy_cache_without_header_bytes(self):
        shards, files, routes, cfg = self._repo(2)
        legacy = {"files": [{"name": s, "size": 1000} for s in shards],
                  "tensors": [{"name": "a", "dtype": "BF16", "shape": [1], "file": shards[0], "offset": 300,
                               "nbytes": 2, "numel": 1},
                              {"name": "b", "dtype": "BF16", "shape": [1], "file": shards[0], "offset": 200,
                               "nbytes": 2, "numel": 1},
                              {"name": "c", "dtype": "BF16", "shape": [1], "file": shards[1], "offset": 150,
                               "nbytes": 2, "numel": 1}]}
        with open(remote.cache_path("st-headers", self.REPO, ",".join(shards)), "w", encoding="utf-8") as f:
            json.dump(legacy, f)
        http, rng = FakeHTTP(routes), FakeRange(files)
        with mock.patch.object(remote, "_open", http), mock.patch.object(remote, "fetch_range", rng):
            d = safetensors_reader.load_repo(self.REPO)
        self.assertEqual(rng.calls, [])
        self.assertEqual([f["header_bytes"] for f in d["files"]], [200, 150])
        self.assertEqual(len(d["tensors"]), 3)

    def test_index_404_falls_back_to_single_file(self):
        url = self._url("model.safetensors")
        files = {url: st_file([("w", "F32", [2, 2], 16)])}
        routes = {self._url("config.json"): b"{}"}
        with mock.patch.object(remote, "_open", FakeHTTP(routes)), \
                mock.patch.object(remote, "fetch_range", FakeRange(files)):
            d = safetensors_reader.load_repo(self.REPO)
        self.assertEqual([f["name"] for f in d["files"]], ["model.safetensors"])
        self.assertEqual(d["tensors"][0]["nbytes"], 16)

    def test_index_other_http_error_is_raised(self):
        shards, files, routes, cfg = self._repo(2)
        idx = self._url("model.safetensors.index.json")
        for code in (429, 500, 401):
            routes[idx] = urllib.error.HTTPError(idx, code, "err", {}, None)
            rng = FakeRange(files)
            with mock.patch.object(remote, "_open", FakeHTTP(routes)), mock.patch.object(remote, "fetch_range", rng):
                with self.subTest(code=code):
                    with self.assertRaises(urllib.error.HTTPError) as cm:
                        safetensors_reader.load_repo(self.REPO)
                    self.assertEqual(cm.exception.code, code)
                    self.assertNotIn(self._url("model.safetensors"), rng.urls())

    def test_corrupt_index_cache_is_refetched(self):
        shards, files, routes, cfg = self._repo(2)
        idx = self._url("model.safetensors.index.json")
        os.makedirs(remote.CACHE_DIR, exist_ok=True)
        with open(remote.cache_path("json", idx), "w", encoding="utf-8") as f:
            f.write('{"weight_map": {"a": "model-0')
        http, rng = FakeHTTP(routes), FakeRange(files)
        with mock.patch.object(remote, "_open", http), mock.patch.object(remote, "fetch_range", rng):
            d = safetensors_reader.load_repo(self.REPO)
        self.assertIn(idx, http.calls)
        self.assertEqual([f["name"] for f in d["files"]], shards)

    def test_bad_index_content(self):
        shards, files, routes, cfg = self._repo(2)
        routes[self._url("model.safetensors.index.json")] = b'{"nope": 1}'
        with mock.patch.object(remote, "_open", FakeHTTP(routes)), \
                mock.patch.object(remote, "fetch_range", FakeRange(files)):
            with self.assertRaises(ValueError):
                safetensors_reader.load_repo(self.REPO)

    def test_one_failing_shard_cancels_the_rest(self):
        shards, files, routes, cfg = self._repo(40)
        bad = self._url(shards[0])
        rng = FakeRange(files, fail={bad: [ValueError("boom")]}, delay=0.02)
        with mock.patch.object(remote, "_open", FakeHTTP(routes)), mock.patch.object(remote, "fetch_range", rng):
            with self.assertRaises(ValueError):
                safetensors_reader.load_repo(self.REPO, workers=2)
        time.sleep(0.2)  # let in-flight workers finish
        self.assertLess(len(rng.urls()), 10, "remaining shards must be cancelled")
        self.assertEqual(len([c for c in rng.calls if c[0] == bad]), 1, "non-transient errors are not retried")
        self.assertFalse(os.path.exists(remote.cache_path("st-headers", self.REPO, ",".join(shards))))

    def test_transient_error_is_retried(self):
        shards, files, routes, cfg = self._repo(3)
        flaky = self._url(shards[1])
        rng = FakeRange(files, fail={flaky: [TimeoutError("t"), urllib.error.HTTPError(flaky, 503, "x", {}, None)]})
        with mock.patch.object(remote, "_open", FakeHTTP(routes)), mock.patch.object(remote, "fetch_range", rng):
            d = safetensors_reader.load_repo(self.REPO)
        self.assertEqual(len(d["files"]), 3)
        self.assertEqual(len([c for c in rng.calls if c[0] == flaky]), 4)  # 2 failures + 8 B + header

    def test_transient_error_gives_up_after_two_retries(self):
        shards, files, routes, cfg = self._repo(3)
        flaky = self._url(shards[1])
        rng = FakeRange(files, fail={flaky: [ConnectionResetError("r")] * 5})
        with mock.patch.object(remote, "_open", FakeHTTP(routes)), mock.patch.object(remote, "fetch_range", rng):
            with self.assertRaises(ConnectionResetError):
                safetensors_reader.load_repo(self.REPO)
        self.assertEqual(len([c for c in rng.calls if c[0] == flaky]), 3)

    def test_bad_data_offsets_in_shard_raise(self):
        shards, files, routes, cfg = self._repo(2)
        files[self._url(shards[1])] = st_raw({"w": {"dtype": "F32", "shape": [2], "data_offsets": [100, 0]}},
                                             bytes(200))
        with mock.patch.object(remote, "_open", FakeHTTP(routes)), \
                mock.patch.object(remote, "fetch_range", FakeRange(files)):
            with self.assertRaises(ValueError):
                safetensors_reader.load_repo(self.REPO)


if __name__ == "__main__":
    unittest.main()
