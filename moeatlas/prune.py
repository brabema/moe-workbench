"""Manual expert pruning of local GGUF MoE models.

normalize_plan() turns a removal plan from the UI into the kept experts per layer,
export_gguf() streams a smaller GGUF that keeps only those experts (works for every
quant type: the expert dim is outermost, so each expert is a contiguous byte slice),
estimate() predicts the size of the result. A split source (llama-gguf-split parts,
any part given) is exported as ONE single-file GGUF without the split.* keys. A source
that mask.py has masked in place (virtual pruning) is refused: unmask it first.

llama.cpp reads {arch}.expert_count once for the whole model, so every layer with
experts must keep the same number K of experts (which ones may differ per layer),
and K must be at least {arch}.expert_used_count.
"""
import contextlib
import errno
import hashlib
import json
import os
import re
import shutil
import struct
import tempfile
import time

from . import gguf_reader

CHUNK = 16 << 20            # largest single read/write while copying tensor data
SPACE_MARGIN = 64 << 20     # free space required on top of the expected output size
PROGRESS_EVERY = 0.25       # seconds between progress callbacks while copying
PROVENANCE_KEYS = ("moeatlas.version", "moeatlas.source", "moeatlas.plan")

_INT_TYPES = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 10: "<Q", 11: "<q"}
_T_STRING = 8
CHUNK_ERROR = "Pruning grouped experts (experts_per_group, *_chexps) is not supported yet."
MASKED_ERROR = "The model is masked (virtual pruning is active). Run unmask first."
_LEGACY = re.compile(r"^blk\.\d+\.ffn_(gate|up|down)\.\d+\.weight$")
_LAYER = re.compile(r"blk\.(\d+)\.")
_MASK_BIAS = re.compile(r"blk\.[0-9]+\.exp_probs_b\.bias")  # the selection bias mask.py patches
_NUM = re.compile(r"[0-9]{1,9}")
_HEAD = struct.Struct("<4sIQQ")


class PlanError(ValueError):
    """Invalid pruning plan or export request (short English message for the UI)."""


class ExportCancelled(RuntimeError):
    """The export was cancelled (e.g. the server is shutting down)."""

    def __init__(self, msg="Export cancelled."):
        super().__init__(msg)


class ExportError(RuntimeError):
    """The written file did not match the plan (should never happen)."""


# ---------------------------------------------------------------- helpers

def _short(v, limit=40):
    r = repr(v)
    return r if len(r) <= limit else r[:limit - 3] + "..."


def _ranges(nums):
    """[0, 1, 2, 5, 7, 8] -> "0–2, 5, 7–8"."""
    out, nums = [], sorted(nums)
    i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(str(nums[i]) if i == j else f"{nums[i]}–{nums[j]}")
        i = j + 1
    return ", ".join(out)


def _gib(n):
    return f"{n / (1 << 30):.2f} GiB"


def _align(n, a):
    return (n + a - 1) // a * a


def _layer_index(k):
    """Plan layer key: a non-negative int or a numeric string."""
    if type(k) is int and k >= 0:
        return k
    if isinstance(k, str) and _NUM.fullmatch(k):
        return int(k)
    raise PlanError(f"Invalid layer index: {_short(k)}")


def _expert_ids(ids, n, layer):
    """Validated set of expert ids for one layer (duplicates are ignored)."""
    if not isinstance(ids, (list, tuple)):
        raise PlanError(f"Invalid expert list for layer {layer}")
    out = set()
    for e in ids:
        if type(e) is not int:
            raise PlanError(f"Invalid expert ID in layer {layer}: {_short(e)}")
        if not 0 <= e < n:
            raise PlanError(f"Layer {layer} has no expert {e} (valid IDs are 0–{n - 1})")
        out.add(e)
    return out


def _uniform_error(counts):
    """PlanError listing removed experts per layer, grouped: (0–2, 5–15: 16; 3: 8; 4: 0)."""
    groups = {}
    for layer in sorted(counts):
        groups.setdefault(counts[layer], []).append(layer)
    parts = sorted(groups.items(), key=lambda kv: kv[1][0])
    text = "; ".join(f"{_ranges(layers)}: {c}" for c, layers in parts[:6])
    if len(parts) > 6:
        text += "; …"
    return PlanError(f"Remove the same number of experts from every layer ({text})")


def _routed_exps(rest):
    """True for a routed-expert tensor name (without the blk.N. prefix). Arctic's
    ffn_norm_exps is a per-layer norm applied before the MoE block, not per expert."""
    return "_exps" in rest and not rest.startswith("ffn_norm_exps")


def is_expert_tensor(name, layer):
    """Tensors of a layer whose last dim is the expert dim and must be sliced on pruning:
    routed experts (*_exps*), the router (ffn_gate_inp*, not the shared-expert gate) and
    the selection bias (exp_probs_b). The caller also checks that the last dim equals E."""
    prefix = f"blk.{layer}."
    if not name.startswith(prefix):
        return False
    rest = name[len(prefix):]
    if _routed_exps(rest) or "exp_probs_b" in rest:
        return True
    return rest.startswith("ffn_gate_inp") and "_shexp" not in rest


def _chunk_experts(meta, arch, names):
    """GroveMoE-style expert groups: chunk experts (*_chexps) shared by groups of
    experts_per_group experts. Removing single experts would break that mapping."""
    per_group = meta.get(f"{arch}.experts_per_group") if arch else None
    return (type(per_group) is int and per_group > 1) or any("_chexps" in n for n in names)


def _hash_routing(meta, arch, names):
    """Detect token-ID routing from the metadata or the token-to-expert table."""
    count = meta.get(f"{arch}.hash_layer_count")
    return (type(count) is int and count > 0) or any(name.endswith("ffn_gate_tid2eid.weight") for name in names)


# ---------------------------------------------------------------- plan

def _expert_layers(model_map):
    if not isinstance(model_map, dict) or not isinstance(model_map.get("layers"), list):
        raise PlanError("Invalid model map.")
    layers, experts = {}, {}
    for L in model_map["layers"]:
        if not isinstance(L, dict) or type(L.get("index")) is not int:
            continue
        layers[L["index"]] = L
        n = L.get("n_experts")
        if type(n) is int and n > 0:
            experts[L["index"]] = n
    return layers, experts


def normalize_plan(model_map, remove):
    """Removal plan {layer: [expert ids]} -> kept experts for every layer with experts.

    Returns {"keep": {layer: sorted kept ids}, "n_keep": K, "n_experts": E,
    "removed": total removed, "identity": nothing removed}. Raises PlanError.
    """
    layers, experts = _expert_layers(model_map)
    if remove is None:
        remove = {}
    if not isinstance(remove, dict):
        raise PlanError("Invalid pruning plan.")
    removed = {}
    for k, ids in remove.items():
        layer = _layer_index(k)
        if layer not in layers:
            raise PlanError(f"Layer not found: {layer}")
        if layer not in experts:
            raise PlanError(f"Layer {layer} has no experts")
        removed.setdefault(layer, set()).update(_expert_ids(ids, experts[layer], layer))
    cfg = model_map.get("config") if isinstance(model_map.get("config"), dict) else {}
    n_cfg = cfg.get("n_experts")
    E = n_cfg if type(n_cfg) is int and n_cfg > 0 else max(experts.values(), default=0)
    if not experts:
        return {"keep": {}, "n_keep": 0, "n_experts": E, "removed": 0, "identity": True}
    keep = {i: [e for e in range(n) if e not in removed.get(i, ())] for i, n in sorted(experts.items())}
    kept = {i: len(v) for i, v in keep.items()}
    if len(set(kept.values())) > 1:
        raise _uniform_error({i: experts[i] - kept[i] for i in kept})
    K = next(iter(kept.values()))
    if K < 1:
        raise PlanError("Cannot remove every expert.")
    top_k = cfg.get("top_k")
    if type(top_k) is int and K < top_k:
        raise PlanError(f"Keep at least {top_k} experts per layer (top-k). This plan keeps {K}.")
    total = sum(len(s) for s in removed.values())
    if total:
        groups = cfg.get("expert_groups")
        if type(groups) is int and groups > 1:
            raise PlanError("Pruning models with grouped routing is not supported yet.")
        per_group = cfg.get("experts_per_group")
        if (type(per_group) is int and per_group > 1) or any(
                "_chexps" in t.get("name", "") for L in layers.values() for t in (L.get("tensors") or [])):
            raise PlanError(CHUNK_ERROR)
        if model_map.get("format") == "gguf" and any(
                _LEGACY.match(t.get("name", "")) for L in layers.values() for t in (L.get("tensors") or [])):
            raise PlanError("Pruning legacy GGUF models with separate tensors for each expert is not supported.")
    return {"keep": keep, "n_keep": K, "n_experts": E, "removed": total, "identity": total == 0}


def estimate(model_map, keep):
    """Approximate result size {"bytes", "params"}: header + tensor bytes, padding ignored."""
    layers, experts = _expert_layers(model_map)
    keep = keep if isinstance(keep, dict) else {}
    kept = {}
    for k, ids in keep.items():
        try:
            kept[_layer_index(k)] = len(set(ids))
        except (PlanError, TypeError):
            continue
    d_bytes = d_params = 0
    for idx, E in experts.items():
        K = kept.get(idx)
        if K is None or K >= E:
            continue
        L = layers[idx]
        tensors = L.get("tensors")
        if model_map.get("format") == "gguf" and isinstance(tensors, list):
            for t in tensors:
                shape = t.get("shape") or []
                if shape and shape[-1] == E and is_expert_tensor(t.get("name", ""), idx):
                    b, p = t.get("bytes") or 0, t.get("params") or 0
                    d_bytes += b - b // E * K
                    d_params += p - p // E * K
            continue
        # Summary map (no tensors): routed experts plus the router category.
        if L.get("experts"):
            eb, ep = L["experts"][0].get("bytes", 0), L["experts"][0].get("params", 0)
        else:
            eb, ep = L.get("expert_bytes") or 0, L.get("expert_params") or 0
        router = (L.get("by_cat") or {}).get("router") or {}
        rb, rp = router.get("bytes") or 0, router.get("params") or 0
        d_bytes += (E - K) * eb + rb - rb // E * K
        d_params += (E - K) * ep + rp - rp // E * K
    total_b = (model_map.get("header_bytes") or 0) + (model_map.get("total_bytes") or 0)
    return {"bytes": total_b - d_bytes, "params": (model_map.get("total_params") or 0) - d_params}


# ---------------------------------------------------------------- export plan

def _check_keep(keep, E, arch):
    if keep is None:
        keep = {}
    if not isinstance(keep, dict):
        raise PlanError("Invalid pruning plan.")
    if keep and E is None:
        raise PlanError(f"Not a MoE model: missing {arch}.expert_count")
    out = {}
    for k, ids in keep.items():
        layer = _layer_index(k)
        out.setdefault(layer, set()).update(_expert_ids(ids, E, layer))
    return {layer: sorted(ids) for layer, ids in sorted(out.items())}


def _runs(ids):
    """Sorted ids -> [(first, count)] of consecutive runs."""
    runs = []
    for e in ids:
        if runs and runs[-1][0] + runs[-1][1] == e:
            runs[-1][1] += 1
        else:
            runs.append([e, 1])
    return runs


def _read(f, start, end):
    f.seek(start)
    b = f.read(end - start)
    if len(b) != end - start:
        raise OSError("The source file is shorter than expected.")
    return b


def _plan_export(parts, keep, provenance, src_path):
    """Everything export_gguf writes, computed before the output is opened.

    parts: [{"path", "name", "file", "size", "hdr"}] in part order (one for a single file).
    Metadata comes from part 1 (minus the split.* keys for a split set); tensor infos in
    part order then info order; data in part order, rel_offset order inside a part.
    """
    hdr = parts[0]["hdr"]
    src = parts[0]["file"]
    meta = hdr["metadata"]
    split = len(parts) > 1
    tensors, part_of = [], []
    for k, part in enumerate(parts):
        tensors += part["hdr"]["tensors"]
        part_of += [k] * len(part["hdr"]["tensors"])
    arch = meta.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        raise PlanError("Missing general.architecture metadata key.")
    ec_key = f"{arch}.expert_count"
    E = meta.get(ec_key)
    if E is not None and (type(E) is not int or E <= 0):
        raise PlanError(f"Invalid {ec_key}: {_short(E)}")
    keep = _check_keep(keep, E, arch)
    if provenance is not None and not isinstance(provenance, dict):
        raise PlanError("Invalid provenance data.")
    sizes = {len(ids) for ids in keep.values()}
    if len(sizes) > 1:
        raise _uniform_error({layer: E - len(ids) for layer, ids in keep.items()})
    K = sizes.pop() if sizes else E
    identity = K == E
    used = meta.get(f"{arch}.expert_used_count")
    if K is not None and K < 1:
        raise PlanError("Cannot remove every expert.")
    if type(used) is int and K is not None and K < used:
        raise PlanError(f"Keep at least {used} experts per layer (top-k). This plan keeps {K}.")

    by_layer = {}
    for i, t in enumerate(tensors):
        m = _LAYER.match(t["name"])
        if m:
            by_layer.setdefault(int(m.group(1)), []).append(i)
    exp_layers = {L for L, idx in by_layer.items()
                  if any(_routed_exps(tensors[i]["name"][len(f"blk.{L}."):]) for i in idx)}

    sliced = {}  # tensor index -> kept ids
    if not identity:
        if _hash_routing(meta, arch, (t["name"] for t in tensors)):
            raise PlanError("Pruning models with hash-based routing is not supported.")
        for layer in keep:
            if layer not in exp_layers:
                raise PlanError(f"Layer {layer} has no expert tensors")
        groups = meta.get(f"{arch}.expert_group_count")
        if type(groups) is int and groups > 1:
            raise PlanError("Pruning models with grouped routing is not supported yet.")
        if _chunk_experts(meta, arch, (t["name"] for t in tensors)):
            raise PlanError(CHUNK_ERROR)
        missing = exp_layers - set(keep)
        if missing:
            raise PlanError(f"The plan is missing expert layers: {_ranges(missing)}")
        for layer, ids in keep.items():
            for i in by_layer[layer]:
                t = tensors[i]
                if not is_expert_tensor(t["name"], layer):
                    continue
                numel = 1
                for d in t["shape"]:
                    numel *= d
                if numel == 1:
                    continue  # per-tensor scalar (e.g. a scale): not per expert, copy unchanged
                if not t["shape"] or t["shape"][-1] != E:
                    raise PlanError(f"Unexpected shape for tensor {t['name']}")
                nb = gguf_reader.tensor_nbytes(t["type"], t["shape"])
                if nb is None or nb % E:
                    raise PlanError(f"Cannot slice tensor: {t['name']} ({t['dtype']})")
                sliced[i] = ids

    # Metadata: raw records in the original order; only expert_count is re-encoded.
    records = []  # (start, end) of a raw record in part 1, or bytes
    for span in hdr["kv_spans"]:
        if split and span["key"] in gguf_reader.SPLIT_KEYS:
            continue  # the output is one file: llama.cpp must not look for more parts
        if span["key"] == ec_key and not identity:
            fmt = _INT_TYPES.get(span["type"])
            if fmt is None:
                raise PlanError(f"Unsupported type for {ec_key}")
            raw = _read(src, span["start"], span["end"])
            klen = struct.unpack_from("<Q", raw)[0]
            records.append(raw[:8 + klen + 4] + struct.pack(fmt, K))
        elif not identity and provenance is not None and span["key"] in PROVENANCE_KEYS:
            continue  # replaced by the new provenance below (duplicate keys break llama.cpp)
        else:
            records.append((span["start"], span["end"]))
    plan_json = None
    if not identity and provenance is not None:
        plan_json = json.dumps({str(layer): ids for layer, ids in keep.items()}, separators=(",", ":"))
        values = (str(provenance.get("version", "")),
                  str(provenance.get("source", os.path.basename(parts[0]["path"] if split else src_path))),
                  plan_json)
        for key, value in zip(PROVENANCE_KEYS, values):
            k, v = key.encode("utf-8"), value.encode("utf-8")
            records.append(struct.pack("<Q", len(k)) + k + struct.pack("<IQ", _T_STRING, len(v)) + v)

    # Tensor data: part order, rel_offset order inside a part, each padded to the alignment.
    align = hdr["alignment"]
    order = sorted(range(len(tensors)), key=lambda i: (part_of[i], tensors[i]["rel_offset"]))
    last = parts[-1]
    new_off, chunks = {}, []
    off = 0
    for n, i in enumerate(order):
        t = tensors[i]
        nb = t["nbytes"] or 0
        if i in sliced:
            per = nb // E
            ranges = [(t["offset"] + e * per, count * per) for e, count in _runs(sliced[i])]
            nb = per * K
        else:
            ranges = [(t["offset"], nb)]
        pad = _align(nb, align) - nb
        if (n + 1 == len(order) and part_of[i] == len(parts) - 1
                and last["size"] < _align(t["offset"] + (t["nbytes"] or 0), last["hdr"]["alignment"])):
            pad = 0  # the source leaves its last tensor unpadded: so do we
        new_off[i] = off
        chunks.append((i, ranges, pad))
        off += nb + pad

    # Tensor infos in the original order, with the original name bytes.
    infos, expect = [], []
    for i, t in enumerate(tensors):
        raw = _read(parts[part_of[i]]["file"], t["info_start"], t["info_end"])
        nlen = struct.unpack_from("<Q", raw)[0]
        shape = list(t["shape"])
        if i in sliced:
            shape[-1] = K
        infos.append(raw[:8 + nlen] + struct.pack("<I", len(shape))
                     + b"".join(struct.pack("<Q", d) for d in shape) + struct.pack("<IQ", t["type"], new_off[i]))
        expect.append((t["name"], shape, t["type"], new_off[i]))

    rec_len = sum(len(r) if isinstance(r, bytes) else r[1] - r[0] for r in records)
    header_len = _HEAD.size + rec_len + sum(len(b) for b in infos)
    data_start = _align(header_len, align)
    if not tensors and parts[0]["size"] < hdr["data_start"]:
        data_start = header_len  # metadata-only file without the trailing padding
    return {
        "version": hdr["version"], "records": records, "infos": infos, "chunks": chunks,
        "header_len": header_len, "data_start": data_start, "total": data_start + off,
        "expect": expect, "ec_key": ec_key, "E": E, "K": K, "identity": identity,
        "plan_json": plan_json, "tensor_part": part_of, "split": split,
    }


# ---------------------------------------------------------------- writing

class _Sink:
    """Output stream that hashes and counts what it writes and reports progress."""

    def __init__(self, f, total, say, cancel=None):
        self.f, self.total, self.say, self.cancel = f, max(1, total), say, cancel
        self.sha = hashlib.sha256()
        self.n = 0
        self.label = ""
        self.last = time.monotonic()
        self.buf = memoryview(bytearray(max(1, min(CHUNK, total))))

    def write(self, b):
        self.f.write(b)
        self.sha.update(b)
        self.n += len(b)

    def zeros(self, n):
        while n > 0:
            k = min(n, len(self.buf))
            self.write(bytes(k))
            n -= k

    def report(self, force=False):
        now = time.monotonic()
        if force or now - self.last >= PROGRESS_EVERY:
            self.last = now
            self.say(self.label, round(0.98 * self.n / self.total, 4))

    def copy(self, src, start, length):
        src.seek(start)
        buf = self.buf
        while length > 0:
            n = min(length, len(buf))
            got = 0
            while got < n:
                k = src.readinto(buf[got:n])
                if not k:
                    raise OSError("The source file is shorter than expected.")
                got += k
            self.write(buf[:n])
            length -= n
            self.report()
            if self.cancel is not None and self.cancel.is_set():
                raise ExportCancelled()


def _write(files, out, plan, say, cancel=None):
    """Stream the planned file; files are the open source parts (records come from part 1)."""
    sink = _Sink(out, plan["total"], say, cancel)
    sink.label = "Writing header"
    sink.report(force=True)
    sink.write(_HEAD.pack(b"GGUF", plan["version"], len(plan["infos"]), len(plan["records"])))
    for r in plan["records"]:
        if isinstance(r, bytes):
            sink.write(r)
        else:
            sink.copy(files[0], r[0], r[1] - r[0])
    for b in plan["infos"]:
        sink.write(b)
    sink.zeros(plan["data_start"] - plan["header_len"])
    n = len(plan["chunks"])
    part_of = plan["tensor_part"]
    for k, (i, ranges, pad) in enumerate(plan["chunks"], 1):
        sink.label = f"Copying tensors ({k}/{n})"
        sink.report(force=k == 1)
        src = files[part_of[i]]
        for start, length in ranges:
            sink.copy(src, start, length)
        sink.zeros(pad)
    if sink.n != plan["total"]:
        raise ExportError("Verification failed: unexpected output size")
    return sink.sha.hexdigest()


def _verify(path, plan):
    size = os.path.getsize(path)
    if size != plan["total"]:
        raise ExportError("Verification failed: unexpected file size")
    with open(path, "rb") as f:
        chk = gguf_reader.parse(f, size, spans=True)
    if len(chk["tensors"]) != len(plan["expect"]):
        raise ExportError("Verification failed: tensor count differs")
    if len(chk["kv_spans"]) != len(plan["records"]) or chk["data_start"] != plan["data_start"]:
        raise ExportError("Verification failed: invalid header")
    for t, (name, shape, ttype, off) in zip(chk["tensors"], plan["expect"]):
        if (t["name"], t["shape"], t["type"], t["rel_offset"]) != (name, shape, ttype, off):
            raise ExportError(f"Verification failed: {name}")
    if plan["E"] is not None and chk["metadata"].get(plan["ec_key"]) != plan["K"]:
        raise ExportError(f"Verification failed: {plan['ec_key']}")
    if plan["plan_json"] is not None and chk["metadata"].get("moeatlas.plan") != plan["plan_json"]:
        raise ExportError("Verification failed: moeatlas.plan")
    if plan.get("split") and any(k in chk["metadata"] for k in gguf_reader.SPLIT_KEYS):
        raise ExportError("Verification failed: split metadata remains")


def _readonly_error(name):
    return f"The destination file is read-only: {name}. Make it writable or choose a different name."


def _is_link(path):
    """Symlink or Windows junction: never descended into or removed by the sweep
    (os.rmdir removes a junction even when its target is not empty)."""
    isjunction = getattr(os.path, "isjunction", None)  # Python 3.12+
    return os.path.islink(path) or bool(isjunction and isjunction(path))


def sweep_partials(root, min_age=300.0):
    """Remove temporary files that an interrupted export left under root (one folder
    level deep) and the then empty folders. On Windows a file another process still
    writes cannot be removed; elsewhere only files untouched for min_age seconds go.
    Returns the number of files removed."""
    removed = 0
    try:
        dirs = [root] + [e.path for e in os.scandir(root)
                         if e.is_dir(follow_symlinks=False) and not _is_link(e.path)]
    except OSError:
        return 0
    now = time.time()
    for d in dirs:
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        found = False
        for e in entries:
            if not (e.name.startswith(".moeatlas-") and e.name.endswith(".partial")):
                continue
            try:
                if not e.is_file(follow_symlinks=False):
                    continue
                if os.name != "nt" and now - e.stat(follow_symlinks=False).st_mtime < min_age:
                    continue
                os.remove(e.path)
                removed += 1
                found = True
            except OSError:
                pass
        if found and d != root and not _is_link(d):
            try:
                os.rmdir(d)  # only succeeds when nothing else is in it (a real folder)
            except OSError:
                pass
    return removed


def _same_file(a, b):
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _open_parts(stack, src_path, src, size, hdr):
    """Part dicts of the set src belongs to (just src for a single file). The other parts
    are opened (closed by stack) but not parsed yet; see _parse_parts."""
    name = os.path.basename(src_path)
    given = {"path": src_path, "name": name, "file": src, "size": size, "hdr": hdr}
    try:
        count = gguf_reader.split_count(hdr["metadata"], name)
    except gguf_reader.GGUFError as e:
        raise PlanError(str(e)) from None
    if count <= 1:
        return [given]
    try:
        paths, index = gguf_reader.split_parts(src_path, count)
    except gguf_reader.GGUFError:
        raise PlanError(f"The filename does not match the split GGUF ({count} shards): {name}") from None
    parts = []
    for i, path in enumerate(paths):
        if i == index:
            given["path"], given["name"] = path, os.path.basename(path)
            parts.append(given)
            continue
        try:
            f = stack.enter_context(open(path, "rb"))
        except FileNotFoundError:
            raise PlanError(f"Missing GGUF shard: {os.path.basename(path)}") from None
        parts.append({"path": path, "name": os.path.basename(path), "file": f,
                      "size": os.fstat(f.fileno()).st_size, "hdr": None})
    return parts


def _parse_parts(parts):
    """Parse the remaining part headers and validate the split set (no-op for one file)."""
    if len(parts) == 1:
        return
    for part in parts:
        if part["hdr"] is None:
            part["hdr"] = gguf_reader.parse(part["file"], part["size"], spans=True)
    first = parts[0]["hdr"]["metadata"]
    try:
        for i, part in enumerate(parts):
            gguf_reader.check_split_part(part["hdr"]["metadata"], i, len(parts), part["name"], first)
        gguf_reader.check_split_tensors(first, [t for part in parts for t in part["hdr"]["tensors"]])
    except gguf_reader.GGUFError as e:
        raise PlanError(str(e)) from None


def _fingerprint(parts):
    """source_fingerprint() semantics, from the open handles."""
    fps = tuple(gguf_reader.file_fingerprint(os.fstat(p["file"].fileno())) for p in parts)
    return fps[0] if len(fps) == 1 else ("split",) + fps


def masked_bias(parts):
    """Name of the first blk.N.exp_probs_b.bias tensor (F32, 1-D) holding the mask word of
    mask.py (gguf_reader.MASK_WORD), or None. parts: [{"file": binary handle, "hdr": header}]."""
    word = gguf_reader.MASK_WORD
    for part in parts:
        for t in part["hdr"]["tensors"]:
            if not (_MASK_BIAS.fullmatch(t["name"]) and t["dtype"] == "F32" and len(t["shape"]) == 1
                    and t["nbytes"] == 4 * t["shape"][0]):
                continue
            f = part["file"]
            f.seek(t["offset"])
            data = f.read(t["nbytes"])
            if any(data[i:i + 4] == word for i in range(0, len(data) - 3, 4)):
                return t["name"]
    return None


def _mask_state_exists(parts):
    return os.path.lexists(parts[0]["path"] + gguf_reader.MASK_STATE_SUFFIX)


def _check_unmasked(parts):
    """PlanError when the source carries an expert mask (mask.py): its state file next to
    part 1, or, when that file was lost, the mask word in a selection bias."""
    if _mask_state_exists(parts):
        raise PlanError(MASKED_ERROR)
    name = masked_bias(parts)
    if name is not None:
        raise PlanError(f"Found a masked value (-1e9) in tensor {name}, but the mask state file is missing. "
                        "The source differs from the original model.")


def _publish_output(partial, out_path, overwrite):
    """Publish the verified file atomically, replacing an existing target only on request."""
    if overwrite:
        os.replace(partial, out_path)
        return
    if os.name == "nt":
        os.rename(partial, out_path)  # On Windows, rename fails if the destination exists.
        return
    try:
        os.link(partial, out_path)
    except OSError as e:
        if e.errno in {errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM}:
            raise PlanError("The destination does not allow hard links for this export. "
                            "Choose a different output folder.") from None
        raise
    # Once the final name exists, removing the temporary name is best effort.
    with contextlib.suppress(OSError):
        os.unlink(partial)


def export_gguf(src_path, out_path, keep, progress=None, provenance=None, overwrite=False, *,
                expected_fingerprint=None, cancel=None):
    """Write a GGUF that keeps only the experts in keep ({layer: kept ids}).

    Layers not listed keep everything (then K must equal E). An identity plan copies a
    standard-layout file byte for byte. src_path may be any part of a split set: the
    result is one file (see _plan_export). Writes a unique temporary file in the output
    directory and publishes it atomically after a re-parse check. On failure it removes its own file.
    If provided, expected_fingerprint (gguf_reader.source_fingerprint of the source when
    the plan was made; JSON lists are accepted) is checked at the start. The fingerprint
    the parts have when they are opened is checked again before the final rename, so a
    change during the copy (e.g. mask/unmask patching a part in place) raises
    SourceChangedError either way. A masked source (mask.py state file next to part 1,
    or the mask word in an exp_probs_b.bias tensor) is refused with PlanError.
    cancel: optional threading.Event; when set, the copy stops with ExportCancelled.
    Returns {"path", "size", "sha256", "n_experts", "n_tensors", "identity"}.
    """
    def say(msg, frac):
        if progress is not None:
            progress(msg, frac)

    say("Preparing export", 0.0)
    out_path = os.path.abspath(out_path)
    name = os.path.basename(out_path)
    expected = gguf_reader.as_fingerprint(expected_fingerprint)
    with contextlib.ExitStack() as stack:
        src = stack.enter_context(open(src_path, "rb"))
        src_stat = os.fstat(src.fileno())
        if expected is not None:
            own = gguf_reader.file_fingerprint(src_stat)
            if own not in (expected[1:] if gguf_reader.is_split_fingerprint(expected) else (expected,)):
                raise gguf_reader.SourceChangedError()  # before reading anything
        hdr = gguf_reader.parse(src, src_stat.st_size, spans=True)
        parts = _open_parts(stack, src_path, src, src_stat.st_size, hdr)
        opened = _fingerprint(parts)
        if expected is not None and opened != expected:
            raise gguf_reader.SourceChangedError()
        expected = opened  # checked again before the rename: catches in-place patching too
        _parse_parts(parts)
        _check_unmasked(parts)
        plan = _plan_export(parts, keep, provenance, src_path)
        if os.path.isdir(out_path):
            raise PlanError(f"The output path is a directory: {name}")
        if os.path.exists(out_path):
            if not overwrite:
                raise PlanError(f"Already exists: {name}")
            if any(_same_file(p["path"], out_path) for p in parts):
                raise PlanError("Choose an output path other than the source file.")
            if not os.access(out_path, os.W_OK):
                raise PlanError(_readonly_error(name))
        out_dir = os.path.dirname(out_path)
        created = []
        d = out_dir
        while d and not os.path.exists(d):
            created.append(d)
            parent = os.path.dirname(d)
            if parent == d:
                break
            d = parent
        partial = None
        try:
            os.makedirs(out_dir, exist_ok=True)
            free = shutil.disk_usage(out_dir).free
            need = plan["total"] + SPACE_MARGIN
            if free < need:
                raise PlanError(f"Not enough free disk space: {_gib(need)} needed, {_gib(free)} free")
            with tempfile.NamedTemporaryFile(mode="wb", dir=out_dir, prefix=".moeatlas-",
                                             suffix=".partial", delete=False) as out:
                partial = out.name
                sha = _write([p["file"] for p in parts], out, plan, say, cancel)
                say("Flushing output to disk", 0.985)
                out.flush()
                os.fsync(out.fileno())
            say("Verifying output", 0.99)
            _verify(partial, plan)
            if _fingerprint(parts) != expected or _mask_state_exists(parts):
                raise gguf_reader.SourceChangedError()  # e.g. masked or unmasked during the copy
            try:
                _publish_output(partial, out_path, overwrite)
            except FileExistsError:
                raise PlanError(f"Already exists: {name}") from None
            except PermissionError:
                if os.path.exists(out_path) and not os.access(out_path, os.W_OK):
                    raise PlanError(_readonly_error(name)) from None
                raise PlanError("Another program (such as LM Studio) is using the destination file. "
                                "Close it or choose a different name.") from None
        except BaseException:
            if partial is not None:
                try:
                    os.remove(partial)
                except OSError:
                    pass
            for d in created:  # deepest first; only the empty folders we made
                try:
                    os.rmdir(d)
                except OSError:
                    break
            raise
    return {"path": out_path, "size": plan["total"], "sha256": sha,
            "n_experts": plan["K"], "n_tensors": len(plan["expect"]), "identity": plan["identity"]}
