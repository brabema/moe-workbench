"""Minimal GGUF header parser (metadata + tensor infos). Never reads tensor data.

Every declared length is checked against the bytes left in the file before it
is read, so a corrupt or hostile header fails fast instead of making us
allocate or download gigabytes.

Also the shared split-set helpers (llama-gguf-split layout: "<prefix>-%05d-of-%05d.gguf",
part 1 holds every KV pair, each part is a complete GGUF), source_fingerprint() and the
virtual-pruning constants that mask writes and prune checks (MASK_WORD, MASK_STATE_SUFFIX).
"""
import io
import os
import re
import stat
import struct

# ggml type id -> (name, block_size, type_size_bytes)
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    # Deprecated repacked types (removed from ggml, still found in late-2024 files).
    31: ("Q4_0_4_4", 32, 18), 32: ("Q4_0_4_8", 32, 18), 33: ("Q4_0_8_8", 32, 18),
    34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    36: ("IQ4_NL_4_4", 32, 18), 37: ("IQ4_NL_4_8", 32, 18), 38: ("IQ4_NL_8_8", 32, 18),
    39: ("MXFP4", 32, 17),
}

_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_T_STRING, _T_ARRAY = 8, 9
BIG_ARRAY = 64  # arrays longer than this are summarized, not stored
MAX_STRING = 1 << 24  # 16 MiB, also applied to strings inside arrays
MAX_DIMS = 4  # GGML_MAX_DIMS
MAX_KV = 1 << 16
MAX_TENSORS = 1 << 18
MAX_NESTING = 8  # arrays of arrays
_INT64_MAX = (1 << 63) - 1
_U64 = struct.Struct("<Q")

# Virtual pruning (mask.py) writes MASK_WORD into the removed experts' exp_probs_b slots and
# keeps the original bytes in "<part 1>" + MASK_STATE_SUFFIX. Shared here so that prune can
# refuse a masked source without importing mask (which imports prune).
MASK_VALUE = -1e9
MASK_WORD = struct.pack("<f", MASK_VALUE)  # exactly -1e9 in F32
MASK_STATE_SUFFIX = ".moeatlas-mask.json"


class GGUFError(ValueError):
    pass


class SourceChangedError(ValueError):
    def __init__(self, message="The source file changed. Reload the model."):
        super().__init__(message)


def file_fingerprint(st):
    """Identity and version of a local file from a stat result."""
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def check_file_fingerprint(path, expected):
    """Raise SourceChangedError if this path no longer names the expected file version."""
    try:
        current = file_fingerprint(os.stat(path))
    except OSError:
        raise SourceChangedError() from None
    if current != as_fingerprint(expected):
        raise SourceChangedError()


def _min_value_size(t):
    """Smallest number of bytes a value of type t can occupy (for count checks)."""
    if t in _SCALARS:
        return struct.calcsize(_SCALARS[t])
    if t == _T_STRING:
        return 8
    if t == _T_ARRAY:
        return 12
    return 1


def _probe_size(f):
    try:
        st = os.fstat(f.fileno())
        if stat.S_ISREG(st.st_mode):
            return st.st_size
    except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
        pass
    try:
        if f.seekable():
            cur = f.tell()
            end = f.seek(0, 2)
            f.seek(cur)
            return end
    except (AttributeError, OSError, ValueError):
        pass
    return None


class _R:
    def __init__(self, f, file_size=None):
        self.f = f
        # Track the position ourselves: BufferedReader.tell() is a syscall per call.
        self.pos = f.tell()
        self._size = file_size
        # Range readers learn their size on the first fetch, so ask them each time.
        self._dynamic = file_size is None and hasattr(f, "size")
        if file_size is None and not self._dynamic:
            self._size = _probe_size(f)

    def size(self):
        return getattr(self.f, "size", None) if self._dynamic else self._size

    def remaining(self):
        size = self.size()
        return None if size is None else size - self.pos

    def need(self, n):
        left = self.remaining()
        if left is not None and n > left:
            raise GGUFError("Invalid GGUF header: the declared length extends past the end of the file")

    def take(self, n):
        self.need(n)
        b = self.f.read(n)
        if len(b) != n:
            raise GGUFError("Invalid GGUF header: unexpected end of file")
        self.pos += n
        return b

    def skip(self, n):
        self.need(n)
        self.pos += n
        self.f.seek(self.pos)

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def str_len(self):
        n = self.u64()
        if n > MAX_STRING:
            raise GGUFError(f"Invalid GGUF header: implausible string length ({n})")
        return n

    def string(self):
        return self.take(self.str_len()).decode("utf-8", errors="replace")

    def skip_strings(self, n):
        """Skip n strings (hot path: tokenizer arrays have ~10^5 entries)."""
        f, unpack, size, pos = self.f, _U64.unpack, self.size(), self.pos
        try:
            for _ in range(n):
                if size is not None and pos + 8 > size:
                    raise GGUFError("Invalid GGUF header: the declared length extends past the end of the file")
                b = f.read(8)
                if len(b) != 8:
                    raise GGUFError("Invalid GGUF header: unexpected end of file")
                k = unpack(b)[0]
                pos += 8
                if k > MAX_STRING:
                    raise GGUFError(f"Invalid GGUF header: implausible string length ({k})")
                if size is not None and pos + k > size:
                    raise GGUFError("Invalid GGUF header: the declared length extends past the end of the file")
                pos += k
                f.seek(pos)
        finally:
            self.pos = pos

    def scalar(self, t):
        fmt = _SCALARS[t]
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def value(self, t, depth=0):
        if t in _SCALARS:
            return self.scalar(t)
        if t == _T_STRING:
            return self.string()
        if t == _T_ARRAY:
            if depth >= MAX_NESTING:
                raise GGUFError("Invalid GGUF header: arrays are nested too deeply")
            et = self.u32()
            n = self.u64()
            if n and et not in _SCALARS and et not in (_T_STRING, _T_ARRAY):
                raise GGUFError(f"Invalid GGUF header: unknown array element type ({et})")
            self.need(n * _min_value_size(et))
            if n <= BIG_ARRAY:
                return [self.value(et, depth + 1) for _ in range(n)]
            if et == _T_STRING:
                self.skip_strings(n)
            elif et in _SCALARS:
                self.skip(n * struct.calcsize(_SCALARS[et]))
            else:
                for _ in range(n):
                    self.value(et, depth + 1)
            return {"_array_of": et, "len": n}
        raise GGUFError(f"Invalid GGUF header: unknown value type ({t})")


def tensor_nbytes(type_id, shape):
    info = GGML_TYPES.get(type_id)
    if not info:
        return None
    _, block, size = info
    n = 1
    for d in shape:
        n *= d
    if n % block:
        return None
    return n // block * size


def tensor_range_fits(offset, nbytes, file_size):
    """Check a tensor's byte range; None means an unknown length or file size."""
    if type(offset) is not int or offset < 0:
        return False
    if nbytes is not None and (type(nbytes) is not int or nbytes < 0):
        return False
    return file_size is None or (type(file_size) is int and offset + (nbytes or 0) <= file_size)


def _alignment(meta):
    align = meta.get("general.alignment", 32)
    if type(align) is not int or align <= 0 or align & (align - 1):
        raise GGUFError(f"Invalid GGUF header: invalid general.alignment ({align!r})")
    return align


def parse(f, file_size=None, spans=False):
    """Parse a GGUF header from a binary file-like object positioned at 0.

    file_size (or f.size for range readers) bounds header reads and tensor ranges.
    spans=True also records where each record sits in the file (for rewriting):
    "kv_spans" [{"key", "type", "start", "end"}] in file order (start = offset of the
    key-length field, end = offset right after the value), "tensor_info_start", and
    "info_start" / "info_end" on every tensor. The default output is unchanged.
    """
    r = _R(f, file_size)
    if r.take(4) != b"GGUF":
        raise GGUFError("Not a GGUF file (invalid magic number)")
    version = r.u32()
    if version not in (2, 3):
        raise GGUFError(f"Unsupported GGUF version: {version}")
    n_tensors = r.u64()
    n_kv = r.u64()
    if n_kv > MAX_KV or n_tensors > MAX_TENSORS:
        raise GGUFError(f"Invalid GGUF header: implausible entry counts ({n_kv} keys, {n_tensors} tensors)")
    # Each kv needs >= 8 (key length) + 4 (type) + 1 bytes, each tensor info >= 8 + 4 + 4 + 8.
    r.need(n_kv * 13 + n_tensors * 24)
    meta = {}
    kv_spans = []
    for _ in range(n_kv):
        start = r.pos
        key = r.string()
        vtype = r.u32()
        meta[key] = r.value(vtype)
        if spans:
            kv_spans.append({"key": key, "type": vtype, "start": start, "end": r.pos})
    tensor_info_start = r.pos
    tensors = []
    for _ in range(n_tensors):
        info_start = r.pos
        name = r.string()
        nd = r.u32()
        if nd > MAX_DIMS:
            raise GGUFError(f"Invalid GGUF header: tensor {name} has too many dimensions ({nd})")
        shape = [r.u64() for _ in range(nd)]
        numel = 1
        for d in shape:
            numel *= d
        if any(d > _INT64_MAX for d in shape) or numel > _INT64_MAX:
            raise GGUFError(f"Invalid GGUF header: invalid shape for tensor {name}")
        ttype = r.u32()
        off = r.u64()
        t = {"name": name, "shape": shape, "type": ttype, "rel_offset": off}
        if spans:
            t["info_start"], t["info_end"] = info_start, r.pos
        tensors.append(t)
    align = _alignment(meta)
    pos = r.pos
    data_start = (pos + align - 1) // align * align
    file_size = r.size()  # range readers know their size by now
    order = sorted(range(len(tensors)), key=lambda i: tensors[i]["rel_offset"])
    for k, i in enumerate(order):
        t = tensors[i]
        t["offset"] = data_start + t["rel_offset"]
        info = GGML_TYPES.get(t["type"])
        t["dtype"] = info[0] if info else f"type{t['type']}"
        nb = tensor_nbytes(t["type"], t["shape"])
        if nb is None:
            if k + 1 < len(order):
                nb = tensors[order[k + 1]]["rel_offset"] - t["rel_offset"]
            elif file_size is not None:
                nb = file_size - t["offset"]
        if not tensor_range_fits(t["offset"], nb, file_size):
            raise GGUFError(f"Invalid GGUF: the byte range for tensor {t['name']} extends past the end of the file")
        t["nbytes"] = nb
        n = 1
        for d in t["shape"]:
            n *= d
        t["numel"] = n
    out = {"version": version, "metadata": meta, "tensors": tensors,
           "data_start": data_start, "alignment": align, "header_bytes": pos}
    if spans:
        out["kv_spans"] = kv_spans
        out["tensor_info_start"] = tensor_info_start
    return out


def parse_local(path, *, include_fingerprint=False):
    with open(path, "rb") as f:
        st = os.fstat(f.fileno())
        fingerprint = file_fingerprint(st)
        try:
            out = parse(f, st.st_size)
        finally:
            if file_fingerprint(os.fstat(f.fileno())) != fingerprint:
                raise SourceChangedError()
    out["file_size"] = st.st_size
    if include_fingerprint:
        out["fingerprint"] = fingerprint
    return out


# ---------------------------------------------------------------- split sets

SPLIT_NAME = re.compile(
    r"(?P<stem>.+)-(?P<number>[0-9]{5})-of-(?P<count>[0-9]{5})\.gguf", re.IGNORECASE,
)
SPLIT_KEYS = ("split.no", "split.count", "split.tensors.count")


def split_count(meta, name=""):
    """Declared number of parts of a header (0 or 1: a single file). GGUFError if malformed."""
    count = meta.get("split.count", 0)
    if type(count) is not int or count < 0:
        raise GGUFError(f"Invalid split.count in the GGUF header: {name}")
    return count


def split_parts(path, count):
    """(paths of every part in part order, index of path among them).

    count is the header's split.count; count <= 1 means a single file: ([path], 0).
    On Windows the names get their real case (source keys are normcased).
    """
    if count <= 1:
        return [path], 0
    directory, name = os.path.split(os.path.abspath(path))
    actual_names = None
    if os.name == "nt":
        actual_names = {os.path.normcase(entry): entry for entry in os.listdir(directory)}
        name = actual_names.get(os.path.normcase(name), name)
    match = SPLIT_NAME.fullmatch(name)
    if not match or int(match["count"]) != count or not 1 <= int(match["number"]) <= count:
        raise GGUFError(f"The GGUF header declares {count} shards, but the file name does not match: {name}")
    prefix = name[:match.start("number")]
    suffix = name[match.end("number"):]
    names = [f"{prefix}{number:05d}{suffix}" for number in range(1, count + 1)]
    if actual_names is not None:
        names = [actual_names.get(os.path.normcase(part), part) for part in names]
    return [os.path.join(directory, part) for part in names], int(match["number"]) - 1


def check_split_part(meta, index, count, name, first_meta):
    """Header of part index (0-based) of a count-part set; first_meta is part 1's metadata."""
    declared = split_count(meta, name)
    if count == 1 and declared <= 1:
        return
    part = meta.get("split.no")
    if declared != count or type(part) is not int or part != index:
        raise GGUFError(f"The GGUF header does not match the expected shard ({index + 1}/{count}): {name}")
    if index and "split.tensors.count" in meta:
        total = meta["split.tensors.count"]
        if type(total) is not int or total != first_meta.get("split.tensors.count"):
            raise GGUFError(f"Conflicting total tensor count in the GGUF shard header: {name}")


def check_split_tensors(meta, tensors):
    """Tensors of all parts against part 1's split.tensors.count; names must be unique."""
    expected = meta.get("split.tensors.count")
    if type(expected) is not int or expected < 0:
        raise GGUFError("Missing or invalid split.tensors.count in the first GGUF shard header")
    if expected != len(tensors):
        raise GGUFError(f"The GGUF shards contain {len(tensors)} tensors, expected {expected}")
    if len({tensor["name"] for tensor in tensors}) != len(tensors):
        raise GGUFError("Duplicate tensor name in the GGUF shards")


def is_split_fingerprint(fp):
    return isinstance(fp, tuple) and len(fp) > 1 and fp[0] == "split"


def as_fingerprint(value):
    """A fingerprint that went through JSON (nested lists) as the tuple form used here."""
    if isinstance(value, (list, tuple)):
        return tuple(as_fingerprint(v) for v in value)
    return value


def source_fingerprint(path, count=None):
    """Version of a local model: file_fingerprint(os.stat(path)) for a single file,
    ("split", fp_part1, fp_part2, ...) in part order for a split set (path: any part).

    count: the set's split.count when known (the number of parts); None reads it from
    path's header, but only when the file name looks like a part.
    """
    if count is None:
        count = 1
        match = SPLIT_NAME.fullmatch(os.path.basename(path))
        if match and int(match["count"]) > 1:
            count = split_count(parse_local(path)["metadata"], os.path.basename(path))
    paths, _ = split_parts(path, count)
    if len(paths) == 1:
        return file_fingerprint(os.stat(path))
    return ("split",) + tuple(file_fingerprint(os.stat(p)) for p in paths)
