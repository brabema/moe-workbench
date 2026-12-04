"""Virtual expert pruning: mask removed experts in place through the selection bias.

llama.cpp picks experts by (router prob + exp_probs_b) but weights them with the
unbiased probs (llama-graph build_moe_ffn; ggml-cuda topk-moe: selection_wt = wt + bias).
Writing MASK_VALUE into exp_probs_b at the removed experts means they are never
selected. The masked model then computes exactly what the really pruned model computes
when K >= expert_used_count, there are no expert groups and no hash routing, every expert
layer has one F32 [E] blk.N.exp_probs_b.bias (and no vision bias), the kept biases are
finite and far above MASK_VALUE, and each expert's prob does not depend on the other
experts: llama.cpp gating sigmoid (2), softmax_weight (3: the softmax runs over the
selected experts only) or sqrt_softplus (4). Plain softmax (1) is refused: its probs, and
with them the biased selection, change when experts are removed. A missing gating key is
resolved the way llama.cpp b12966 does it for the archs that load exp_probs_b (_gating);
for any other arch it is refused. Used by the CLI (mask, unmask, mask-status).

apply() first writes "<part 1>.moeatlas-mask.json" atomically (the original bytes of
every region), then patches the regions in place; restore() writes the original bytes
back and removes the state file. After a crash in the middle of apply or restore, even
inside one region, restore() still works: every kept slot must hold its original bytes
and every removed slot its original or the mask bytes, checked before anything is
written. restore(forget=True) drops a stale state file once no mask word is left in the
model. apply, restore and status(verify=True) hold an exclusive advisory lock on
"<part 1>.moeatlas-mask.lock" (the file is left in place). Errors are MaskError with a
short English message. Stdlib only, Python >= 3.10.
"""
import base64
import contextlib
import datetime
import errno
import hashlib
import json
import math
import os
import struct
import tempfile

from . import gguf_reader, prune

FORMAT = "moeatlas-mask/1"
MASK_VALUE = gguf_reader.MASK_VALUE           # -1e9, exact in F32
STATE_SUFFIX = gguf_reader.MASK_STATE_SUFFIX  # ".moeatlas-mask.json"; prune checks it as well
LOCK_SUFFIX = ".moeatlas-mask.lock"

_MASK_BYTES = gguf_reader.MASK_WORD
_KEPT_FLOOR = MASK_VALUE / 2  # a kept bias at or below this could tie with the masked ones

# llama.cpp LLAMA_EXPERT_GATING_FUNC_TYPE_*: 0 none, 1 softmax, 2 sigmoid,
# 3 softmax_weight (softmax over the selected experts' logits), 4 sqrt_softplus.
_GATING_SOFTMAX = 1
_GATING_SIGMOID = 2
_GATING_EXACT = (2, 3, 4)
# llama.cpp b12966 archs that load exp_probs_b and use sigmoid when the key is missing or 0
# (their loader's default) ...
_GATING_DEFAULT_SIGMOID = frozenset({
    "afmoe", "beam", "ergo", "glm-dsa", "glm4moe", "glm5-next", "hy_v3", "laguna", "minicpm5_moe", "step35",
})
# ... or always (their graph passes LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID and ignores the key).
_GATING_FIXED_SIGMOID = frozenset({"inkling2", "mimo2", "nemotron_h"})

_ALREADY = "The model is already masked. Restore it first (unmask)."
_INEXACT = "Use a physical export."
_BUSY = "Another mask or restore operation is running on this model. Wait for it to finish."
_RESTORE_HINT = "The model may still be partially masked. Run unmask to restore it."
_LOCK_BUSY_ERRNOS = {errno.EACCES, errno.EAGAIN, getattr(errno, "EWOULDBLOCK", errno.EAGAIN),
                     getattr(errno, "EDEADLK", errno.EAGAIN), getattr(errno, "EDEADLOCK", errno.EAGAIN)}
_RENAME_NOREPLACE = os.name == "nt"  # os.rename refuses an existing target (no-hard-link fallback)


class MaskError(ValueError):
    """Virtual pruning refused or failed (short English message)."""


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _os_error(e, path=None, writing=False, hint=None):
    """MaskError with a readable message for an OSError."""
    filename = e.filename if isinstance(e.filename, str) and e.filename else path
    name = f": {os.path.basename(filename)}" if filename else ""
    if isinstance(e, FileNotFoundError):
        msg = f"Missing file{name}"
    elif isinstance(e, PermissionError):
        msg = (f"The file cannot be {'written' if writing else 'read'} (insufficient permissions "
               f"or another program is using it){name}")
    elif e.errno == errno.ENOSPC:
        msg = f"Not enough disk space{name}"
    elif e.errno == errno.EROFS:
        msg = f"Read-only filesystem{name}"
    else:
        code = f"errno {e.errno}" if e.errno is not None else type(e).__name__
        msg = f"File error ({code}){name}"
    return MaskError(f"{msg}; {hint}" if hint else msg)


def _part_paths(model_path):
    """(all part paths, metadata of model_path's header). A single file is one part."""
    name = os.path.basename(model_path)
    try:
        head = gguf_reader.parse_local(model_path, include_fingerprint=True)
        paths, index = gguf_reader.split_parts(model_path, gguf_reader.split_count(head["metadata"], name))
    except (gguf_reader.GGUFError, gguf_reader.SourceChangedError) as e:
        raise MaskError(str(e)) from None
    except OSError as e:
        raise _os_error(e, model_path) from None
    return paths, index, head


def state_path(model_path):
    """The state file of a model: "<part 1>.moeatlas-mask.json" (model_path: any part)."""
    paths, _, _ = _part_paths(model_path)
    return paths[0] + STATE_SUFFIX


def _load(model_path):
    """(paths, headers) of the model file or split set, validated like prune does."""
    paths, index, head = _part_paths(model_path)
    headers = []
    for i, path in enumerate(paths):
        if i == index:
            headers.append(head)
            continue
        try:
            headers.append(gguf_reader.parse_local(path, include_fingerprint=True))
        except FileNotFoundError:
            raise MaskError(f"Missing GGUF shard: {os.path.basename(path)}") from None
        except (gguf_reader.GGUFError, gguf_reader.SourceChangedError) as e:
            raise MaskError(str(e)) from None
        except OSError as e:
            raise _os_error(e, path) from None
    if len(paths) > 1:
        first = headers[0]["metadata"]
        try:
            for i, (path, h) in enumerate(zip(paths, headers)):
                gguf_reader.check_split_part(h["metadata"], i, len(paths), os.path.basename(path), first)
            gguf_reader.check_split_tensors(first, [t for h in headers for t in h["tensors"]])
        except gguf_reader.GGUFError as e:
            raise MaskError(str(e)) from None
    return paths, headers


def _vocab_size(meta, arch):
    """n_vocab as llama.cpp's deepseek2 loader reads it: {arch}.vocab_size or the token list length."""
    n = meta.get(f"{arch}.vocab_size")
    if type(n) is int:
        return n
    tokens = meta.get("tokenizer.ggml.tokens")
    if isinstance(tokens, dict):  # gguf_reader summarizes long arrays as {"_array_of", "len"}
        return tokens.get("len")
    return len(tokens) if isinstance(tokens, list) else None


def _gating(meta, arch):
    """The expert gating function llama.cpp b12966 uses for this model (a
    LLAMA_EXPERT_GATING_FUNC_TYPE id; the raw value when the key is not an int), or None
    when it cannot be known: the key is missing or 0 and the arch has no known default."""
    if arch in _GATING_FIXED_SIGMOID:
        return _GATING_SIGMOID
    g = meta.get(f"{arch}.expert_gating_func")
    if g is not None and type(g) is not int:
        return g
    if g:
        return g
    if arch in _GATING_DEFAULT_SIGMOID:
        return _GATING_SIGMOID
    if arch == "deepseek2":  # DeepSeek V2/V2.5 GGUFs have no key: softmax, except GLM 4.7 Lite
        blocks, nextn = meta.get(f"{arch}.block_count"), meta.get(f"{arch}.nextn_predict_layers", 0)
        if (type(blocks) is int and type(nextn) is int and blocks - nextn in (47, 48)
                and _vocab_size(meta, arch) == 154880):
            return _GATING_SIGMOID
        return _GATING_SOFTMAX
    return None


def _plan(meta, headers, keep):
    """(E, K, keep, regions) where each region is one exp_probs_b tensor to rewrite."""
    arch = meta.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        raise MaskError("Missing general.architecture metadata key.")
    E = meta.get(f"{arch}.expert_count")
    if type(E) is not int or E <= 0:
        raise MaskError(f"Not a MoE model: missing or invalid {arch}.expert_count")
    try:
        keep = prune._check_keep(keep, E, arch)
    except prune.PlanError as e:
        raise MaskError(str(e)) from None
    named = [(k, t) for k, h in enumerate(headers) for t in h["tensors"]]
    if prune._hash_routing(meta, arch, (t["name"] for _, t in named)):
        raise MaskError("Hash-based routing selects experts by token ID and ignores the bias. "
                        "Virtual pruning is unavailable.")
    groups = meta.get(f"{arch}.expert_group_count")
    if type(groups) is int and groups > 1:
        raise MaskError(f"Virtual pruning is inexact with grouped routing. {_INEXACT}")
    if prune._chunk_experts(meta, arch, (t["name"] for _, t in named)):
        raise MaskError(prune.CHUNK_ERROR)
    gating = _gating(meta, arch)
    if gating is None:
        raise MaskError(f"{arch}.expert_gating_func is missing or 0, and the default "
                        f"routing function for {arch} is unknown. {_INEXACT}")
    if gating == _GATING_SOFTMAX:
        raise MaskError("Virtual pruning is inexact with softmax routing because the probabilities "
                        f"and expert selection depend on the removed experts. {_INEXACT}")
    if type(gating) is not int or gating not in _GATING_EXACT:
        raise MaskError(f"Unknown routing function ({arch}.expert_gating_func = "
                        f"{prune._short(gating)}). {_INEXACT}")

    by_layer = {}
    for k, t in named:
        m = prune._LAYER.match(t["name"])
        if m:
            by_layer.setdefault(int(m.group(1)), []).append((k, t))
    exp_layers = {L for L, items in by_layer.items()
                  if any(prune._routed_exps(t["name"][len(f"blk.{L}."):]) for _, t in items)}
    if not exp_layers:
        raise MaskError("The model contains no expert tensors.")
    for layer in keep:
        if layer not in exp_layers:
            raise MaskError(f"Layer {layer} has no expert tensors")
    missing = exp_layers - set(keep)
    if missing:
        raise MaskError(f"The plan is missing expert layers: {prune._ranges(missing)}")
    sizes = {len(ids) for ids in keep.values()}
    if len(sizes) > 1:
        raise MaskError(str(prune._uniform_error({L: E - len(ids) for L, ids in keep.items()})))
    K = sizes.pop()
    if K < 1:
        raise MaskError("Cannot remove every expert.")
    used = meta.get(f"{arch}.expert_used_count")
    if type(used) is not int or used < 1:
        raise MaskError(f"Missing or invalid {arch}.expert_used_count")
    if K < used:
        raise MaskError(f"Keep at least {used} experts per layer (top-k). This plan keeps {K}.")
    if K == E:
        raise MaskError("The plan leaves every expert active.")

    regions = []
    for layer in sorted(exp_layers):
        name, vision = f"blk.{layer}.exp_probs_b.bias", f"blk.{layer}.exp_probs_b_vl.bias"
        bias = []
        for k, t in by_layer[layer]:
            if t["name"] == name:  # llama.cpp LLM_TENSOR_FFN_EXP_PROBS_B + ".bias"
                bias.append((k, t))
            elif t["name"] == vision:
                raise MaskError(f"Layer {layer} contains a vision (vl) routing bias. Virtual pruning "
                                f"cannot mask it. {_INEXACT}")
            elif "exp_probs_b" in t["name"]:
                raise MaskError(f"Unknown routing bias tensor: {t['name']}. {_INEXACT}")
        if not bias:
            raise MaskError(f"Layer {layer} is missing exp_probs_b. Virtual pruning requires "
                            f"bias-based routing. {_INEXACT}")
        if len(bias) > 1:
            raise MaskError(f"Layer {layer} contains multiple exp_probs_b tensors. {_INEXACT}")
        k, t = bias[0]
        if t["dtype"] != "F32" or t["shape"] != [E] or t["nbytes"] != 4 * E:
            raise MaskError(f"Tensor {t['name']} has an unexpected type or shape (expected F32 [{E}]). {_INEXACT}")
        regions.append({"part": k, "layer": layer, "tensor": t["name"], "offset": t["offset"],
                        "length": t["nbytes"], "removed": sorted(set(range(E)) - set(keep[layer]))})
    return E, K, keep, regions


def _check_original(original, region, E):
    """Refuse original bias bytes that show an earlier mask or would break exactness."""
    removed = set(region["removed"])
    slots = [original[4 * e:4 * e + 4] for e in range(E)]
    if any(slots[e] == _MASK_BYTES for e in removed):
        raise MaskError(f"Tensor {region['tensor']} already contains a masked value. The state file may be missing.")
    for e in range(E):
        if e in removed:
            continue
        if slots[e] == _MASK_BYTES:
            raise MaskError(f"In tensor {region['tensor']}, kept expert {e} has the mask bias "
                            "(-1e9) from an earlier mask. The state file may be missing.")
        v = struct.unpack("<f", slots[e])[0]
        if not math.isfinite(v) or v <= _KEPT_FLOOR:
            raise MaskError(f"In tensor {region['tensor']}, kept expert {e} has bias {v:g}. NaN, "
                            f"infinity, and values at or below -5e8 make virtual pruning inexact. {_INEXACT}")


def _fsync_dir(directory):
    if os.name == "nt":
        return
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _write_exclusive(path, data):
    """Create path exclusively (O_EXCL) with data and fsync it; MaskError(_ALREADY) when path
    exists. A failed write removes the half-written file again."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o644)
    except FileExistsError:
        raise MaskError(_ALREADY) from None
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(path)
        raise


def _write_state(path, state):
    """Write the state file atomically; never replaces an existing one (MaskError).

    A fsynced temporary file is hard-linked to path (atomic, fails when path exists).
    Without hard links Windows renames it (also refuses an existing target) and POSIX
    creates path with O_EXCL instead. I/O errors raise OSError (apply maps them).
    """
    data = json.dumps(state, ensure_ascii=False, indent=1).encode("utf-8")
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".moeatlas-mask-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)  # atomic and fails when the target exists
        except FileExistsError:
            raise MaskError(_ALREADY) from None
        except OSError:  # no hard links on this file system
            if _RENAME_NOREPLACE:
                try:
                    os.rename(tmp, path)  # fails when the target exists
                except FileExistsError:
                    raise MaskError(_ALREADY) from None
                tmp = None
            else:
                _write_exclusive(path, data)
    finally:
        if tmp is not None:
            with contextlib.suppress(OSError):
                os.remove(tmp)
    _fsync_dir(directory)


def _read_at(f, offset, length):
    f.seek(offset)
    b = f.read(length)
    if len(b) != length:
        raise MaskError("The file changed and is shorter than expected.")
    return b


def _write_region(f, offset, data):
    f.seek(offset)
    f.write(data)


def _sync(files):
    for f in files.values():
        f.flush()
        os.fsync(f.fileno())


def _lock_fd(fd):
    if os.name == "nt":
        import msvcrt
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_fd(fd):
    with contextlib.suppress(OSError):  # closing the descriptor releases the lock as well
        if os.name == "nt":
            import msvcrt
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_UN)


@contextlib.contextmanager
def _locked(part1, required=True):
    """Hold the exclusive advisory lock "<part1>.moeatlas-mask.lock" (msvcrt.locking on
    Windows, flock on POSIX); MaskError at once when another apply, restore or status holds
    it. required=False goes on unlocked when the lock file cannot be created (a read-only
    folder, where nothing can be masked or restored either)."""
    path = part1 + LOCK_SUFFIX
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o644)
    except OSError as e:
        if required:
            raise _os_error(e, path, writing=True) from None
        fd = None
    if fd is None:
        yield
        return
    try:
        try:
            _lock_fd(fd)
        except OSError as e:
            if e.errno in _LOCK_BUSY_ERRNOS:
                raise MaskError(_BUSY) from None
            raise _os_error(e, path, writing=True) from None
        try:
            yield
        finally:
            _unlock_fd(fd)
    finally:
        os.close(fd)


def apply(model_path, keep):
    """Mask every expert not in keep ({layer: kept ids}, like prune.export_gguf's keep).

    keep must cover every layer with *_exps tensors with the same K >= expert_used_count;
    each such layer needs one F32 [E] blk.N.exp_probs_b.bias tensor, and the routing must
    make the mask exact (see the module docstring), otherwise MaskError before anything is
    written. model_path: a single file or any part of a split set. Writes the state file
    next to part 1 first, then patches in place (under the lock).
    Returns {"state", "parts", "layers", "n_experts", "n_keep", "masked"}. Raises MaskError.
    """
    paths, headers = _load(model_path)
    sp = paths[0] + STATE_SUFFIX
    with _locked(paths[0]):
        if os.path.lexists(sp):
            raise MaskError(_ALREADY)
        E, K, keep, regions = _plan(headers[0]["metadata"], headers, keep)
        written = False
        try:
            with contextlib.ExitStack() as stack:
                files = {}
                for k in sorted({r["part"] for r in regions}):
                    try:
                        f = stack.enter_context(open(paths[k], "r+b"))
                    except OSError as e:
                        raise _os_error(e, paths[k], writing=True) from None
                    if gguf_reader.file_fingerprint(os.fstat(f.fileno())) != headers[k]["fingerprint"]:
                        raise MaskError(f"The file changed: {os.path.basename(paths[k])}")
                    files[k] = f
                for k, (path, h) in enumerate(zip(paths, headers)):
                    if k not in files and gguf_reader.file_fingerprint(os.stat(path)) != h["fingerprint"]:
                        raise MaskError(f"The file changed: {os.path.basename(path)}")
                entries, patches = [], []
                for r in regions:
                    original = _read_at(files[r["part"]], r["offset"], r["length"])
                    _check_original(original, r, E)
                    masked = bytearray(original)
                    for e in r["removed"]:
                        masked[4 * e:4 * e + 4] = _MASK_BYTES
                    masked = bytes(masked)
                    entries.append({"part": r["part"], "offset": r["offset"], "length": r["length"],
                                    "layer": r["layer"], "tensor": r["tensor"],
                                    "original_b64": base64.b64encode(original).decode("ascii"),
                                    "original_sha256": _sha(original), "masked_sha256": _sha(masked)})
                    patches.append((r["part"], r["offset"], masked))
                state = {
                    "format": FORMAT,
                    "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                    "parts": [{"name": os.path.basename(p), "size": h["file_size"]} for p, h in zip(paths, headers)],
                    "keep": {str(layer): ids for layer, ids in keep.items()},
                    "value": MASK_VALUE, "n_experts": E, "n_keep": K,
                    "regions": entries,
                }
                _write_state(sp, state)
                written = True
                for k, offset, masked in patches:
                    _write_region(files[k], offset, masked)
                _sync(files)
                for (k, offset, masked), entry in zip(patches, entries):
                    if _sha(_read_at(files[k], offset, len(masked))) != entry["masked_sha256"]:
                        raise MaskError(f"Verification failed after masking: {entry['tensor']}; {_RESTORE_HINT}")
        except OSError as e:
            raise _os_error(e, hint=_RESTORE_HINT if written else None) from None
    return {"state": sp, "parts": len(paths), "layers": len(regions), "n_experts": E, "n_keep": K,
            "masked": sum(len(r["removed"]) for r in regions)}


def _read_state(sp):
    try:
        with open(sp, "rb") as f:
            raw = f.read()
    except FileNotFoundError:
        return None
    except OSError as e:
        raise _os_error(e, sp) from None
    name = os.path.basename(sp)
    try:
        state = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise MaskError(f"Corrupt state file: {name}") from None
    if not isinstance(state, dict) or state.get("format") != FORMAT:
        raise MaskError(f"Unknown state file format: {name}")
    return state


def _regions_of(state, sp):
    """(part paths, part sizes, regions) of a validated state. Each region is a dict with
    "part", "offset", "original", "masked" (rebuilt from original and the state's keep list,
    which must reproduce masked_sha256) and "removed" (set of removed expert ids)."""
    bad = MaskError(f"Corrupt state file: {os.path.basename(sp)}")
    parts, regions = state.get("parts"), state.get("regions")
    E, keep = state.get("n_experts"), state.get("keep")
    if (not isinstance(parts, list) or not parts or not isinstance(regions, list)
            or type(E) is not int or E <= 0 or not isinstance(keep, dict)):
        raise bad
    directory = os.path.dirname(os.path.abspath(sp))
    paths = []
    for p in parts:
        if (not isinstance(p, dict) or not isinstance(p.get("name"), str) or type(p.get("size")) is not int
                or os.path.basename(p["name"]) != p["name"] or p["name"] in ("", ".", "..")):
            raise bad
        paths.append(os.path.join(directory, p["name"]))
    out = []
    for r in regions:
        if not isinstance(r, dict):
            raise bad
        k, offset, length, layer = r.get("part"), r.get("offset"), r.get("length"), r.get("layer")
        if (type(k) is not int or not 0 <= k < len(paths) or type(offset) is not int or offset < 0
                or type(length) is not int or length != 4 * E or type(layer) is not int):
            raise bad
        kept = keep.get(str(layer))
        if (not isinstance(kept, list) or any(type(e) is not int or not 0 <= e < E for e in kept)
                or len(set(kept)) != len(kept)):
            raise bad
        try:
            original = base64.b64decode(str(r.get("original_b64")), validate=True)
        except ValueError:
            raise bad from None
        if len(original) != length or _sha(original) != r.get("original_sha256"):
            raise bad
        removed = set(range(E)) - set(kept)
        masked = bytearray(original)
        for e in removed:
            masked[4 * e:4 * e + 4] = _MASK_BYTES
        if _sha(masked) != r.get("masked_sha256"):  # proves the keep list is the one apply wrote
            raise bad
        out.append({"part": k, "offset": offset, "original": original, "masked": bytes(masked),
                    "removed": removed})
    return paths, [p["size"] for p in parts], out


def _classify(current, region):
    """"original", "masked", "partial" (a torn write: every kept slot original, every removed
    slot a byte-wise mix of its original and the mask bytes) or "changed"."""
    original = region["original"]
    if current is None or len(current) != len(original):
        return "changed"
    if current == original:
        return "original"
    if current == region["masked"]:
        return "masked"
    for e in range(len(original) // 4):
        cur, orig = current[4 * e:4 * e + 4], original[4 * e:4 * e + 4]
        if e in region["removed"]:
            if any(c != o and c != m for c, o, m in zip(cur, orig, _MASK_BYTES)):
                return "changed"
        elif cur != orig:
            return "changed"
    return "partial"


def _same_paths(a, b):
    def norm(ps):
        return [os.path.normcase(os.path.abspath(p)) for p in ps]
    return norm(a) == norm(b)


def _write_back(paths, sizes, regions):
    """Check every region (_classify), then write the originals back; (restored, already)."""
    with contextlib.ExitStack() as stack:
        files = {}
        for k in sorted({r["part"] for r in regions}):
            try:
                files[k] = stack.enter_context(open(paths[k], "r+b"))
            except FileNotFoundError:
                raise MaskError(f"Missing GGUF shard: {os.path.basename(paths[k])}") from None
        for k, (path, size) in enumerate(zip(paths, sizes)):
            try:
                now = os.fstat(files[k].fileno()).st_size if k in files else os.stat(path).st_size
            except FileNotFoundError:
                raise MaskError(f"Missing GGUF shard: {os.path.basename(path)}") from None
            if now != size:
                raise MaskError(f"The file changed: {os.path.basename(path)}")
        todo, already = [], 0
        for r in regions:
            kind = _classify(_read_at(files[r["part"]], r["offset"], len(r["original"])), r)
            if kind == "original":
                already += 1
            elif kind == "changed":
                raise MaskError(f"The file changed: {os.path.basename(paths[r['part']])}")
            else:  # masked, or torn by a crash in the middle of apply or restore
                todo.append(r)
        for r in todo:
            _write_region(files[r["part"]], r["offset"], r["original"])
        _sync(files)
        for r in regions:
            if _read_at(files[r["part"]], r["offset"], len(r["original"])) != r["original"]:
                raise MaskError(f"Verification failed after restoring: {os.path.basename(paths[r['part']])}")
    return len(todo), already


def _remove_state(sp):
    try:
        os.remove(sp)
    except FileNotFoundError:
        pass
    except OSError as e:
        raise _os_error(e, sp, writing=True) from None
    _fsync_dir(os.path.dirname(os.path.abspath(sp)))


def _forget(model_path, sp):
    """Drop a stale state file when no exp_probs_b.bias tensor of the model holds the mask word."""
    paths, headers = _load(model_path)
    try:
        with contextlib.ExitStack() as stack:
            parts = [{"file": stack.enter_context(open(p, "rb")), "hdr": h} for p, h in zip(paths, headers)]
            name = prune.masked_bias(parts)
    except OSError as e:
        raise _os_error(e) from None
    if name is not None:
        raise MaskError(f"Tensor {name} contains a masked value. Keep the state file and "
                        "restore the model first (unmask).")
    _remove_state(sp)
    return {"state": sp, "parts": len(paths), "regions": 0, "restored": 0, "already": 0, "forgotten": True}


def restore(model_path, forget=False):
    """Write the original bytes back and remove the state file (model_path: any part).

    Every region is checked slot by slot before anything is written: each kept expert's
    4 bytes must be the original ones and each removed expert's the original or the mask
    bytes (byte by byte), so a crash in the middle of apply or restore, even inside one
    region, is repaired; anything else raises MaskError ("The file changed").
    forget=True instead only drops a stale state file (e.g. the model was replaced by a
    different file of the same name), after checking that no blk.N.exp_probs_b.bias tensor
    of the model holds the mask word; the model itself is not written then.
    Returns {"state", "parts", "regions", "restored", "already"} (+ "forgotten": True).
    """
    model_paths, _, _ = _part_paths(model_path)
    sp = model_paths[0] + STATE_SUFFIX
    nothing = f"Nothing to restore: missing {os.path.basename(sp)}"
    if not os.path.lexists(sp):
        raise MaskError(nothing)
    with _locked(model_paths[0]):
        if forget:
            if not os.path.lexists(sp):
                raise MaskError(nothing)
            return _forget(model_path, sp)
        state = _read_state(sp)
        if state is None:
            raise MaskError(nothing)
        paths, sizes, regions = _regions_of(state, sp)
        if not _same_paths(paths, model_paths):
            raise MaskError(f"The state file belongs to different files: {os.path.basename(sp)}")
        try:
            restored, already = _write_back(paths, sizes, regions)
        except OSError as e:
            raise _os_error(e, writing=True, hint="retry the restore with unmask") from None
        _remove_state(sp)
    return {"state": sp, "parts": len(paths), "regions": len(regions), "restored": restored,
            "already": already}


def status(model_path, verify=False):
    """The state dict of a masked model, or None when it is not masked (model_path: any part).

    verify=True also reads the regions (under the lock) and adds "check": {"masked",
    "original", "partial", "changed"}: region counts. A crash in the middle of apply shows
    masked and original regions; "partial" is a region torn by a crash inside it (restore
    repairs both), "changed" one that restore refuses.
    """
    model_paths, _, _ = _part_paths(model_path)
    sp = model_paths[0] + STATE_SUFFIX
    if not verify:
        return _read_state(sp)
    if not os.path.lexists(sp):
        return None
    with _locked(model_paths[0], required=False):
        state = _read_state(sp)
        if state is None:
            return None
        paths, _, regions = _regions_of(state, sp)
        check = {"masked": 0, "original": 0, "partial": 0, "changed": 0}
        try:
            with contextlib.ExitStack() as stack:
                files = {}
                for r in regions:
                    k = r["part"]
                    if k not in files:
                        try:
                            files[k] = stack.enter_context(open(paths[k], "rb"))
                        except FileNotFoundError:
                            files[k] = None
                    current = None
                    if files[k] is not None:
                        files[k].seek(r["offset"])
                        current = files[k].read(len(r["original"]))
                    check[_classify(current, r)] += 1
        except OSError as e:
            raise _os_error(e) from None
    return dict(state, check=check)
