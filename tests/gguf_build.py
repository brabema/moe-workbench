"""Write small synthetic GGUF files for tests, in the standard llama.cpp layout.

Layout (same as gguf_write_to_buf in llama.cpp and GGUFWriter in gguf-py):
header, metadata, tensor infos, zero padding to the alignment, then each tensor's
data followed by zero padding to the alignment (the last tensor too). Tensor
offsets are assigned in tensor-info order.

Metadata values are given as (key, type, value) with the GGUF value type ids below;
arrays are (key, ARRAY, (element_type, [values])). Tensor data is generated with a
recognizable pattern per expert slice, so a test can check every byte it copies.
"""
import struct

U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = range(13)
_FMT = {U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i", F32: "<f", BOOL: "<?",
        U64: "<Q", I64: "<q", F64: "<d"}

# ggml type id -> (block size, bytes per block); only the types the tests use
GT_F32, GT_F16, GT_Q8_0, GT_Q4_K = 0, 1, 8, 12
_BLOCKS = {GT_F32: (1, 4), GT_F16: (1, 2), GT_Q8_0: (32, 34), GT_Q4_K: (256, 144)}


def gstr(s):
    b = s.encode("utf-8") if isinstance(s, str) else bytes(s)
    return struct.pack("<Q", len(b)) + b


def encode_value(vtype, value):
    if vtype in _FMT:
        return struct.pack(_FMT[vtype], value)
    if vtype == STRING:
        return gstr(value)
    if vtype == ARRAY:
        etype, items = value
        return struct.pack("<IQ", etype, len(items)) + b"".join(encode_value(etype, v) for v in items)
    raise ValueError(f"unknown GGUF value type {vtype}")


def encode_kv(key, vtype, value):
    return gstr(key) + struct.pack("<I", vtype) + encode_value(vtype, value)


def nbytes(ggml_type, shape):
    block, size = _BLOCKS[ggml_type]
    n = 1
    for d in shape:
        n *= d
    assert n % block == 0, (ggml_type, shape)
    return n // block * size


def pattern(tag, length):
    """Deterministic, recognizable bytes: the tag repeated, then cut to length."""
    unit = f"<{tag}>".encode("utf-8")
    return (unit * (length // len(unit) + 1))[:length]


def tensor(name, shape, ggml_type, experts=False, data=None):
    """Tensor dict for build(). With experts=True the last dim is the expert dim and each
    expert's contiguous slice gets its own pattern ("<name#eN>")."""
    total = nbytes(ggml_type, shape)
    if data is None:
        label = name.decode("utf-8", "replace") if isinstance(name, bytes) else name
        if experts:
            n_e = shape[-1]
            per = total // n_e
            data = b"".join(pattern(f"{label}#e{e}", per) for e in range(n_e))
        else:
            data = pattern(label, total)
    assert len(data) == total, (name, len(data), total)
    return {"name": name, "shape": list(shape), "type": ggml_type, "data": bytes(data)}


def _pad(n, align):
    return (-n) % align


def build(kvs, tensors, alignment=32, version=3, pad_tail=True):
    """Return the GGUF file bytes. kvs: [(key, type, value)]; tensors: [tensor(...)].

    general.alignment is NOT added automatically: pass it in kvs when it is not 32.
    pad_tail=False leaves the last tensor unpadded (some non-llama.cpp writers do that).
    """
    out = bytearray(b"GGUF") + struct.pack("<IQQ", version, len(tensors), len(kvs))
    for key, vtype, value in kvs:
        out += encode_kv(key, vtype, value)
    offset = 0
    offsets = []
    for t in tensors:
        offsets.append(offset)
        offset += len(t["data"]) + _pad(len(t["data"]), alignment)
    for t, off in zip(tensors, offsets):
        out += gstr(t["name"]) + struct.pack("<I", len(t["shape"]))
        out += b"".join(struct.pack("<Q", d) for d in t["shape"])
        out += struct.pack("<IQ", t["type"], off)
    out += bytes(_pad(len(out), alignment))
    for i, t in enumerate(tensors):
        out += t["data"]
        if pad_tail or i + 1 < len(tensors):
            out += bytes(_pad(len(t["data"]), alignment))
    return bytes(out)


def write(path, kvs, tensors, **kw):
    data = build(kvs, tensors, **kw)
    with open(path, "wb") as f:
        f.write(data)
    return data


def all_types_kvs(prefix="test"):
    """Metadata covering every GGUF value type, incl. long and nested arrays and UTF-8."""
    return [
        (f"{prefix}.u8", U8, 200), (f"{prefix}.i8", I8, -100),
        (f"{prefix}.u16", U16, 60000), (f"{prefix}.i16", I16, -30000),
        (f"{prefix}.u32", U32, 4000000000), (f"{prefix}.i32", I32, -2000000000),
        (f"{prefix}.f32", F32, 1.5), (f"{prefix}.bool", BOOL, True),
        (f"{prefix}.string", STRING, "a naïve café visitor"),
        (f"{prefix}.u64", U64, (1 << 64) - 1), (f"{prefix}.i64", I64, -(1 << 63)),
        (f"{prefix}.f64", F64, -2.25),
        (f"{prefix}.empty_string", STRING, ""),
        (f"{prefix}.small_array", ARRAY, (I32, [1, -2, 3])),
        (f"{prefix}.empty_array", ARRAY, (U8, [])),
        (f"{prefix}.long_u8_array", ARRAY, (U8, [i % 256 for i in range(1000)])),
        (f"{prefix}.long_f32_array", ARRAY, (F32, [i / 4 for i in range(300)])),
        (f"{prefix}.nested", ARRAY, (ARRAY, [(U16, [1, 2]), (U16, []), (U16, list(range(70)))])),
        (f"{prefix}.bool_array", ARRAY, (BOOL, [True, False] * 40)),
        ("tokenizer.ggml.model", STRING, "gpt2"),
        ("tokenizer.ggml.tokens", ARRAY, (STRING, [f"tok{i}" if i % 7 else f"é{i}" for i in range(500)])),
        ("tokenizer.ggml.token_type", ARRAY, (I32, [1] * 500)),
        ("tokenizer.ggml.merges", ARRAY, (STRING, ["a b"] * 100 + ["x" * 300])),
    ]


def moe_model(arch="testmoe", n_layers=4, n_experts=8, top_k=2, n_embd=256, n_ff=256,
              dense_layers=(0,), alignment=32, expert_count_type=U32, extra_kvs=(),
              exp_types=(GT_Q8_0, GT_Q8_0, GT_Q4_K), with_probs_b=True, with_shexp=True,
              all_types=True):
    """(kvs, tensors) of a small synthetic MoE model.

    Layers in dense_layers get a plain FFN, the others a router (F32, real float values),
    routed experts
    (gate/up/down with exp_types), optionally exp_probs_b and shared-expert tensors whose
    last dim also equals n_experts (they must NOT be sliced).
    """
    E = n_experts
    kvs = [("general.architecture", STRING, arch), ("general.name", STRING, "Synthetic MoE")]
    if alignment != 32:
        kvs.append(("general.alignment", U32, alignment))
    kvs += [(f"{arch}.block_count", U32, n_layers), (f"{arch}.embedding_length", U32, n_embd),
            (f"{arch}.expert_count", expert_count_type, E), (f"{arch}.expert_used_count", U32, top_k),
            (f"{arch}.expert_feed_forward_length", U32, n_ff)]
    kvs += list(extra_kvs)
    if all_types:
        kvs += all_types_kvs()
    tg, tu, td = exp_types
    ts = [tensor("token_embd.weight", [n_embd, 32], GT_F16)]
    for i in range(n_layers):
        p = f"blk.{i}."
        ts += [tensor(p + "attn_norm.weight", [n_embd], GT_F32),
               tensor(p + "attn_q.weight", [n_embd, n_embd], GT_Q8_0),
               # dense tensor whose last dim happens to equal n_experts: never sliced
               tensor(p + "attn_k.weight", [n_embd, E], GT_F16),
               tensor(p + "ffn_norm.weight", [n_embd], GT_F32)]
        if i in dense_layers:
            ts += [tensor(p + "ffn_gate.weight", [n_embd, n_ff], GT_Q8_0),
                   tensor(p + "ffn_up.weight", [n_embd, n_ff], GT_Q8_0),
                   tensor(p + "ffn_down.weight", [n_ff, n_embd], GT_Q4_K)]
            continue
        # Router row e (n_embd floats, contiguous) holds i*100 + e + j/1024; bias e holds i*10 + e/2.
        router = b"".join(struct.pack(f"<{n_embd}f", *[i * 100 + e + j / 1024 for j in range(n_embd)])
                          for e in range(E))
        ts.append(tensor(p + "ffn_gate_inp.weight", [n_embd, E], GT_F32, data=router))
        if with_probs_b:
            bias = struct.pack(f"<{E}f", *[i * 10 + e / 2 for e in range(E)])
            ts.append(tensor(p + "exp_probs_b.bias", [E], GT_F32, data=bias))
        ts += [tensor(p + "ffn_gate_exps.weight", [n_embd, n_ff, E], tg, experts=True),
               tensor(p + "ffn_up_exps.weight", [n_embd, n_ff, E], tu, experts=True),
               tensor(p + "ffn_down_exps.weight", [n_ff, n_embd, E], td, experts=True)]
        if with_shexp:
            ts += [tensor(p + "ffn_gate_inp_shexp.weight", [E], GT_F32),
                   tensor(p + "ffn_up_shexp.weight", [n_embd, E], GT_F16)]
    ts += [tensor("output_norm.weight", [n_embd], GT_F32),
           tensor("output.weight", [n_embd, 32], GT_Q4_K)]
    return kvs, ts
