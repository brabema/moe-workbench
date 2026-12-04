"""Write small synthetic llama.cpp imatrix files for tests.

GGUF layout as in tools/imatrix/imatrix.cpp (save_imatrix): general.type = "imatrix",
imatrix.datasets / chunk_count / chunk_size, entries sorted by weight name, each as
"W.in_sum2" then "W.counts" (F32). Expert weights: in_sum2 [n_in, E], counts [1, E]; dense
weights: in_sum2 [n_in], counts [1]. new_format=True adds "W.in_sum" and "W.stats" like newer
builds. legacy_dat() writes the old binary format (save_imatrix_legacy). retarget() rewrites
tensor data offsets in built bytes (for layout tests).

Built on the tests/gguf_build.py primitives; values are exact in float32, so tests can compare
sums exactly.
"""
import io
import math
import struct
import threading

import gguf_build as gb

KINDS = ("ffn_down_exps", "ffn_gate_exps", "ffn_up_exps")
HF_URL = "https://huggingface.co/unsloth/GLM-5.3-GGUF/resolve/main/imatrix_unsloth.gguf_file"


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bytes(values):
    return struct.pack(f"<{len(values)}f", *values)


def default_counts(layer, n_experts, top_k=2):
    """Integer-valued routed-row counts; expert 1 is never routed in every layer."""
    raw = [((layer * 7 + e * 3) % 11) + 1 for e in range(n_experts)]
    raw[1 % n_experts] = 0
    return [float(c) for c in raw]


def in_sum2_values(layer, kind, expert, n_in):
    """Deterministic non-negative values, exact in float32."""
    k = KINDS.index(kind) if kind in KINDS else 3
    return [f32(0.25 * (layer + 1) + 0.5 * expert + k + j / 8) for j in range(n_in)]


def _entry(name, sums, counts, shape_sums, shape_counts, new_format):
    out = [gb.tensor(name + ".in_sum2", shape_sums, gb.GT_F32, data=f32_bytes(sums)),
           gb.tensor(name + ".counts", shape_counts, gb.GT_F32, data=f32_bytes(counts))]
    if new_format:
        out.append(gb.tensor(name + ".in_sum", shape_sums, gb.GT_F32, data=f32_bytes([0.0] * len(sums))))
        out.append(gb.tensor(name + ".stats", [12], gb.GT_F32, data=f32_bytes([1.0] * 12)))
    return out


def imatrix(layers=(1, 2, 3), n_experts=4, n_embd=16, n_ff=8, kinds=KINDS, counts=None,
            dense_layers=(0,), general_type="imatrix", datasets=("calib.txt",), chunk_count=12,
            chunk_size=512, new_format=False, extra_kvs=(), override=None, drop=()):
    """(kvs, tensors, expect) of a small imatrix of a MoE model.

    counts: {layer: [E floats]} replaces default_counts for those layers. override:
    {tensor name: gb.tensor(...)} replaces a tensor; drop: tensor names to leave out.
    expect = {"count": {layer: [...]}, "act": {layer: [...] (ffn_down_exps in_sum2 sums)},
    "rows": max per-layer count sum}.
    """
    E = n_experts
    counts = counts or {}
    kvs = []
    if general_type is not None:
        kvs.append(("general.type", gb.STRING, general_type))
    if datasets is not None:
        kvs.append(("imatrix.datasets", gb.ARRAY, (gb.STRING, list(datasets))))
    if chunk_count is not None:
        kvs.append(("imatrix.chunk_count", gb.U32, chunk_count))
    if chunk_size is not None:
        kvs.append(("imatrix.chunk_size", gb.U32, chunk_size))
    if new_format:
        kvs.append(("imatrix.stats_schema", gb.ARRAY, (gb.STRING, ["sum_sq", "mean", "elements"])))
    kvs += list(extra_kvs)

    entries = {}   # weight name -> (sums, counts, shape_sums, shape_counts)
    expect = {"count": {}, "act": {}}
    tokens = 100
    for il in dense_layers:
        p = f"blk.{il}."
        for w, n_in in (("attn_q", n_embd), ("ffn_gate", n_embd), ("ffn_up", n_embd), ("ffn_down", n_ff)):
            entries[p + w + ".weight"] = ([1.0] * n_in, [float(tokens)], [n_in], [1])
    for il in layers:
        p = f"blk.{il}."
        cnt = [float(c) for c in counts.get(il, default_counts(il, E))]
        expect["count"][il] = cnt
        entries[p + "attn_q.weight"] = ([1.0] * n_embd, [float(tokens)], [n_embd], [1])
        entries[p + "ffn_gate_inp.weight"] = ([2.0] * n_embd, [float(tokens)], [n_embd], [1])
        entries[p + "ffn_down_shexp.weight"] = ([3.0] * n_ff, [float(tokens)], [n_ff], [1])
        for kind in kinds:
            n_in = n_ff if kind == "ffn_down_exps" else n_embd
            sums = []
            for e in range(E):
                sums += in_sum2_values(il, kind, e, n_in)
            entries[p + kind + ".weight"] = (sums, list(cnt), [n_in, E], [1, E])
            if kind == "ffn_down_exps":
                expect["act"][il] = [math.fsum(in_sum2_values(il, kind, e, n_in)) for e in range(E)]
    tensors = []
    for name in sorted(entries):
        tensors += _entry(name, *entries[name], new_format=new_format)
    override = override or {}
    tensors = [override.get(t["name"], t) for t in tensors if t["name"] not in drop]
    expect["rows"] = max((math.fsum(c) for c in expect["count"].values()), default=0)
    return kvs, tensors, expect


def build(**kw):
    """(file bytes, expect)."""
    kvs, ts, expect = imatrix(**kw)
    return gb.build(kvs, ts), expect


def legacy_dat(entries, chunk_count=10, dataset="calib.txt"):
    """Old binary imatrix: entries [(name, ncall, [floats])] as in save_imatrix_legacy."""
    out = bytearray(struct.pack("<i", len(entries)))
    for name, ncall, vals in entries:
        b = name.encode("utf-8")
        out += struct.pack("<i", len(b)) + b + struct.pack("<ii", ncall, len(vals)) + f32_bytes(vals)
    d = dataset.encode("utf-8")
    out += struct.pack("<i", chunk_count) + struct.pack("<i", len(d)) + d
    return bytes(out)


def retarget(data, offsets):
    """GGUF bytes with the data offsets (relative to the data section) of some tensors replaced:
    offsets {tensor name: new relative offset}. Only the tensor-info records change."""
    from moeatlas import gguf_reader
    h = gguf_reader.parse(io.BytesIO(data), len(data), spans=True)
    out = bytearray(data)
    for t in h["tensors"]:
        if t["name"] in offsets:
            struct.pack_into("<Q", out, t["info_end"] - 8, offsets[t["name"]])
    return bytes(out)


class FakeRange:
    """Replacement for remote.fetch_range over in-memory files (url -> bytes).

    fail: {url: [exceptions raised by the next calls]}; fail_at: {start offset: [exceptions]}
    for calls starting there; total=False hides the file size; size: the total size to report
    instead of len(data) (a header-only copy of a big file). The hosts keyword of the real
    fetch_range is accepted and recorded in hosts_seen.
    """

    def __init__(self, files, fail=None, fail_at=None, total=True, size=None):
        self.files = files
        self.fail = fail or {}
        self.fail_at = fail_at or {}
        self.total = total
        self.size = size
        self.calls = []
        self.hosts_seen = set()
        self.lock = threading.Lock()

    def __call__(self, url, start, end, hosts=None):
        with self.lock:
            self.calls.append((url, start, end))
            if hosts is not None:
                self.hosts_seen.add(hosts)
            errs = self.fail.get(url) or self.fail_at.get(start)
            err = errs.pop(0) if errs else None
        if err is not None:
            raise err
        data = self.files[url]
        total = (len(data) if self.size is None else self.size) if self.total else None
        return data[start:end + 1], total
