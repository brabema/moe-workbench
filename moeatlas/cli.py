"""Headless command line: python3 -m moeatlas <command>.

Commands: info, imatrix, plan, prune, mask, unmask, mask-status, curve. Progress goes to
stderr, machine output (JSON) to stdout or -o. Exit codes: 0 ok, 1 user error (English
message on stderr), 2 usage error, 3 unexpected error (traceback), 130 interrupted.

Stdlib only, Python >= 3.10; never imports routing.py (the LM Studio worker).
"""
import argparse
import datetime
import json
import math
import os
import sys
import tempfile
import time
import traceback
import urllib.parse

from . import __version__, gguf_reader

PLAN_FORMAT = "moeatlas-plan/1"
EXPORT_VERSION = "0.2"     # same as server.EXPORT_VERSION: written into exported GGUFs
PROGRESS_EVERY = 3.0       # seconds between progress lines
MAX_JSON_BYTES = 256 << 20


class UserError(ValueError):
    """A readable error for invalid user input."""


# ---------------------------------------------------------------- output helpers

class _Progress:
    """progress(msg, frac) callback printing to stderr at most every PROGRESS_EVERY seconds."""

    def __init__(self, label="", every=PROGRESS_EVERY):
        self.label, self.every, self.last, self.done = label, every, None, False

    def __call__(self, msg, frac):
        now = time.monotonic()
        final = frac is not None and frac >= 1.0
        if final and self.done:
            return
        if self.last is not None and now - self.last < self.every and not final:
            return
        self.last = now
        self.done = self.done or final
        pct = "" if frac is None else f"{max(0, min(100, int(frac * 100))):3d}% "
        _err(f"{self.label}{pct}{msg}")


def _err(msg):
    print(msg, file=sys.stderr, flush=True)


def _dump(obj):
    """JSON to stdout (ASCII-safe on any console)."""
    print(json.dumps(obj, ensure_ascii=True, indent=1))


def write_json(path, obj):
    """Write UTF-8 JSON atomically (temp file in the same folder, then rename)."""
    path = os.path.abspath(path)
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".moeatlas-", suffix=".json.tmp", dir=d)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def read_json(path):
    """Read a JSON file and raise UserError if reading or parsing fails."""
    if os.path.getsize(path) > MAX_JSON_BYTES:
        raise UserError(f"JSON file is too large: {os.path.basename(path)}")
    with open(path, "rb") as f:
        raw = f.read()
    try:
        return json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError):
        raise UserError(f"Invalid JSON file: {os.path.basename(path)}") from None


def _gb(n):
    return f"{n / 1e9:.1f} GB" if n >= 1e8 else f"{n / 1e6:.1f} MB"


def _ranges(nums):
    nums = sorted(nums)
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(str(nums[i]) if i == j else f"{nums[i]}–{nums[j]}")
        i = j + 1
    return ", ".join(out)


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- model header

def _routed(rest):
    return "_exps" in rest and not rest.startswith("ffn_norm_exps")


def load_model(path):
    """Header facts of a local GGUF (any part of a split set).

    Returns {"paths", "sizes", "meta", "arch", "n_experts", "top_k", "expert_layers" {L: n},
    "bias_layers" [L], "vocab", "stem"}. Raises GGUFError / OSError.
    """
    path = os.fspath(path)
    name = os.path.basename(path)
    head = gguf_reader.parse_local(path)
    count = gguf_reader.split_count(head["metadata"], name)
    paths, index = gguf_reader.split_parts(path, count)
    headers = []
    for i, p in enumerate(paths):
        if i == index:
            headers.append(head)
            continue
        try:
            headers.append(gguf_reader.parse_local(p))
        except FileNotFoundError:
            raise UserError(f"Missing GGUF shard: {os.path.basename(p)}") from None
    meta = headers[0]["metadata"]
    if len(paths) > 1:
        for i, (p, h) in enumerate(zip(paths, headers)):
            gguf_reader.check_split_part(h["metadata"], i, len(paths), os.path.basename(p), meta)
        gguf_reader.check_split_tensors(meta, [t for h in headers for t in h["tensors"]])
    arch = meta.get("general.architecture")
    arch = arch if isinstance(arch, str) and arch else None
    E = meta.get(f"{arch}.expert_count") if arch else None
    E = E if type(E) is int and E > 0 else None
    top_k = meta.get(f"{arch}.expert_used_count") if arch else None
    top_k = top_k if type(top_k) is int and top_k > 0 else None
    by_layer = {}
    for h in headers:
        for t in h["tensors"]:
            n = t["name"]
            if n.startswith("blk."):
                head_, _, rest = n[4:].partition(".")
                if head_.isdigit():
                    by_layer.setdefault(int(head_), []).append((rest, t))
    expert_layers, bias_layers = {}, []
    for L in sorted(by_layer):
        exps = [t for rest, t in by_layer[L] if _routed(rest)]
        if not exps or E is None:
            continue
        shape = exps[0]["shape"]
        expert_layers[L] = shape[-1] if shape else E
        if any("exp_probs_b" in rest for rest, _ in by_layer[L]):
            bias_layers.append(L)
    tokens = meta.get("tokenizer.ggml.tokens")
    vocab = meta.get(f"{arch}.vocab_size") if arch else None
    if type(vocab) is not int:
        vocab = tokens.get("len") if isinstance(tokens, dict) else (len(tokens) if isinstance(tokens, list) else None)
    first = os.path.basename(paths[0])
    m = gguf_reader.SPLIT_NAME.fullmatch(first) if len(paths) > 1 else None
    stem = m["stem"] if m else (first[:-5] if first.lower().endswith(".gguf") else first)
    return {"paths": paths, "sizes": [h["file_size"] for h in headers], "meta": meta, "arch": arch,
            "n_experts": E, "top_k": top_k, "expert_layers": expert_layers, "bias_layers": bias_layers,
            "vocab": vocab, "stem": stem}


def _imatrix_meta(meta):
    out = {}
    for key, name in (("quantize.imatrix.file", "file"), ("quantize.imatrix.dataset", "dataset"),
                      ("quantize.imatrix.chunks_count", "chunks"), ("quantize.imatrix.entries_count", "entries")):
        v = meta.get(key)
        if isinstance(v, (str, int)) and not isinstance(v, bool):
            out[name] = v
    return out or None


def model_info(m):
    """The info document of a load_model() result."""
    from . import mask
    layers = m["expert_layers"]
    groups = m["meta"].get(f"{m['arch']}.expert_group_count") if m["arch"] else None
    return {
        "file": os.path.basename(m["paths"][0]),
        "parts": [{"name": os.path.basename(p), "size": s} for p, s in zip(m["paths"], m["sizes"])],
        "size": sum(m["sizes"]),
        "arch": m["arch"], "n_experts": m["n_experts"], "top_k": m["top_k"],
        "expert_layers": {str(L): n for L, n in layers.items()},
        "bias_routed": bool(layers) and all(L in m["bias_layers"] for L in layers),
        "bias_layers": len(m["bias_layers"]),
        "expert_group_count": groups if type(groups) is int else None,
        "vocab": m["vocab"],
        "imatrix": _imatrix_meta(m["meta"]),
        "masked": os.path.exists(m["paths"][0] + mask.STATE_SUFFIX),
    }


# ---------------------------------------------------------------- plans

def _is_url(s):
    return isinstance(s, str) and s.lower().startswith(("http://", "https://"))


def _url_label(url):
    p = urllib.parse.urlsplit(url)
    return f"{p.scheme}://{p.netloc}{p.path}"


def _check_numbers(values, n, what, L):
    if not isinstance(values, list) or len(values) != n:
        raise UserError(f"Expected {n} entries in the {what} list for measurement layer {L}")
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise UserError(f"Invalid value for {what} in measurement layer {L}")


def check_measurement(result, expert_layers):
    """Validate a routing-measurement-shaped dict against the model's expert layers."""
    layers = result.get("layers") if isinstance(result, dict) else None
    if not isinstance(layers, dict) or not layers:
        raise UserError("The measurement contains no layers")
    for key, layer in layers.items():
        try:
            L = int(key)
        except (TypeError, ValueError):
            raise UserError(f"Invalid layer number in the measurement: {str(key)[:20]}") from None
        if L not in expert_layers:
            raise UserError(f"Measurement layer {L} is not an expert layer in this model")
        if not isinstance(layer, dict):
            raise UserError(f"Invalid measurement layer {L}")
        n = expert_layers[L]
        _check_numbers(layer.get("count"), n, "count", L)
        for opt in ("weight", "prob", "reap", "act"):
            if layer.get(opt) is not None:
                _check_numbers(layer[opt], n, opt, L)


def nextn_layers(model):
    """The NextN/MTP blocks of a load_model() result: the last {arch}.nextn_predict_layers of
    {arch}.block_count (empty when the metadata does not say). Missing keys are tolerated."""
    meta = model.get("meta") if isinstance(model.get("meta"), dict) else {}
    arch = model.get("arch")
    if not isinstance(arch, str) or not arch:
        return set()
    nb, nn = meta.get(f"{arch}.block_count"), meta.get(f"{arch}.nextn_predict_layers")
    if type(nb) is int and type(nn) is int and 0 < nn <= nb:
        return set(range(nb - nn, nb))
    return set()


def check_coverage(have, model, what="imatrix"):
    """Every expert layer of the model must have data in `have` (layer indices), except the
    NextN/MTP blocks, which never run during calibration (they keep their lowest ids).
    Use "imatrix" or "measurement" to identify the source in the error."""
    have = {int(L) for L in have}
    missing = sorted(set(model["expert_layers"]) - have - nextn_layers(model))
    if missing:
        src = "imatrix" if what == "imatrix" else "measurement"
        count = len(missing)
        layers = "layer" if count == 1 else "layers"
        raise UserError(f"The {src} is missing {count} expert {layers} ({_ranges(missing)}). "
                        "It was created for a different model.")


def _check_usage(d):
    """A usage dict written by `imatrix -o` (imatrix.read() output) must have per-layer counts."""
    layers = d.get("layers")
    if not isinstance(layers, dict) or not layers or type(d.get("n_experts")) is not int:
        raise UserError("Invalid imatrix summary (layers / n_experts)")
    for L in layers.values():
        if not isinstance(L, dict) or not isinstance(L.get("count"), list):
            raise UserError("Invalid imatrix summary (count)")


def load_source(src, model, metric, progress=None):
    """(routing-result dict, description) of a plan source: imatrix file/URL, usage JSON
    (imatrix -o), or a measurement JSON exported by the app (bare result or record).

    The source must cover every expert layer of the model except its NextN/MTP blocks
    (check_coverage), so no trunk layer is pruned without data."""
    from . import imatrix
    E, top_k, layers = model["n_experts"], model["top_k"], model["expert_layers"]
    act = metric == "act"
    kw = {} if E is None else {"expect_experts": E}   # a wrong E is refused before any counts are read
    if _is_url(src):
        imx = imatrix.read(src, act=act, progress=progress, **kw)
        desc = f"imatrix: {_url_label(src)}"
    else:
        with open(src, "rb") as f:
            head = f.read(8)
        if head[:4] == b"GGUF" or head.lstrip()[:1] not in (b"{", b"\xef"):   # \xef: UTF-8 BOM
            imx = imatrix.read(src, act=act, progress=progress, **kw)   # also explains legacy .dat files
            desc = f"imatrix: {os.path.basename(src)}"
        else:
            d = read_json(src)
            if not isinstance(d, dict):
                raise UserError("The JSON source must be an object")
            if d.get("format") == imatrix.FORMAT:
                _check_usage(d)
                imx, desc = d, f"Imatrix summary: {os.path.basename(src)}"
            else:
                if isinstance(d.get("result"), dict):
                    d = d["result"]
                if not isinstance(d.get("layers"), dict):
                    raise UserError("Unknown JSON source: expected a measurement or an imatrix summary")
                check_measurement(d, layers)
                check_coverage(d["layers"], model, "measurement")
                return d, f"Measurement: {os.path.basename(src)}"
    if imx.get("n_experts") != E:
        raise UserError(f"The imatrix describes {imx.get('n_experts')} experts per layer, but the model has {E}")
    chk = imatrix.check_model(imx, E, layers)
    if chk["extra"]:
        raise UserError(f"The imatrix layers do not match the model (non-expert layers: {_ranges(chk['extra'])})")
    check_coverage(imx["layers"], model, "imatrix")
    result = imatrix.to_measure_result(imx, top_k)
    check_measurement(result, layers)
    return result, desc


def make_plan(model, src, keep, metric="freq", progress=None):
    """The plan document for a model, keeping `keep` experts per expert layer."""
    from . import ranking
    E, top_k, layers = model["n_experts"], model["top_k"], model["expert_layers"]
    if not layers or E is None:
        raise UserError("The model contains no expert layers")
    lo = top_k or 1
    if not lo <= keep <= E:
        raise UserError(f"The number of experts to keep (--keep) must be between {lo} and {E}")
    if src == "blind":
        remove = {L: list(range(keep, n)) for L, n in layers.items()}
        desc, metric = "blind", None
    else:
        if metric not in ranking.METRICS:
            raise UserError(f"Unknown metric: {metric}")
        result, desc = load_source(src, model, metric, progress)
        remove = ranking.suggest_remove(result, metric, keep, expert_layers=layers)
    return {"format": PLAN_FORMAT, "source": os.path.basename(model["paths"][0]), "n_experts": E,
            "remove": {str(L): sorted(remove.get(str(L), remove.get(L, []))) for L in sorted(layers)},
            "n_keep": keep, "metric": metric, "from": desc, "created": _now()}


def keep_from_plan(doc, model):
    """{layer: kept ids} for every expert layer of the model from a plan document."""
    if not isinstance(doc, dict) or doc.get("format") != PLAN_FORMAT:
        raise UserError(f"Expected a plan in {PLAN_FORMAT} format")
    E, layers = model["n_experts"], model["expert_layers"]
    if not layers:
        raise UserError("The model contains no expert layers")
    n_doc = doc.get("n_experts")
    if n_doc is not None and n_doc != E:
        raise UserError(f"The plan was created for a model with {n_doc} experts, but this model has {E}")
    remove = doc.get("remove")
    if not isinstance(remove, dict):
        raise UserError("The plan has no valid remove field")
    removed = {}
    for key, ids in remove.items():
        if not isinstance(key, str) or not key.isdigit() or len(key) > 7:
            raise UserError(f"Invalid layer number in the plan: {str(key)[:20]}")
        L = int(key)
        if L not in layers:
            raise UserError(f"Plan layer {L} is not an expert layer in this model")
        if not isinstance(ids, list):
            raise UserError(f"Invalid expert list in plan layer {L}")
        for e in ids:
            if type(e) is not int or not 0 <= e < layers[L]:
                raise UserError(f"Invalid expert in plan layer {L}: {str(e)[:20]}")
        removed.setdefault(L, set()).update(ids)
    return {L: [e for e in range(n) if e not in removed.get(L, ())] for L, n in sorted(layers.items())}


# ---------------------------------------------------------------- commands

def cmd_info(args):
    m = load_model(args.model)
    info = model_info(m)
    if args.json:
        _dump(info)
        return 0
    parts = info["parts"]
    print(f"Model: {info['file']}" + (f" ({len(parts)} shards)" if len(parts) > 1 else "")
          + f", {_gb(info['size'])}")
    print(f"  architecture: {info['arch'] or '?'} · experts: {info['n_experts'] or '–'} · "
          f"active (top-k): {info['top_k'] or '–'} · expert groups: {info['expert_group_count'] or 1}")
    layers = [int(L) for L in info["expert_layers"]]
    print(f"  expert layers: {len(layers)}" + (f" ({_ranges(layers)})" if layers else ""))
    if layers:
        yes = "virtual pruning is supported" if info["bias_routed"] else \
            f"export only (bias in {info['bias_layers']}/{len(layers)} layers)"
        print(f"  bias-based routing (exp_probs_b): {yes}")
    if info["vocab"]:
        print(f"  vocabulary: {info['vocab']} tokens")
    imx = info["imatrix"]
    if imx:
        bits = [f"{k}: {imx[k]}" for k in ("dataset", "chunks", "entries") if k in imx]
        print(f"  quantization imatrix: {imx.get('file', '?')}" + (f" ({', '.join(bits)})" if bits else ""))
    if info["masked"]:
        print("  WARNING: The model is masked (virtual pruning is active). Run unmask to restore it.")
    if len(parts) > 1:
        print("  shards:")
        for i, p in enumerate(parts, 1):
            print(f"    {i}. {p['name']}  {_gb(p['size'])}")
    return 0


def cmd_imatrix(args):
    from . import imatrix
    src = args.source if _is_url(args.source) else os.path.abspath(args.source)
    imx = imatrix.read(src, act=args.act, progress=_Progress("imatrix: "))
    layers = [int(L) for L in imx["layers"]]
    with_act = sum(1 for L in imx["layers"].values() if "act" in L)
    print(f"imatrix: {os.path.basename(src) if not _is_url(src) else _url_label(src)}")
    print(f"  calibration: {', '.join(imx['datasets']) or '?'} · {imx['chunk_count'] or '?'} chunks × "
          f"{imx['chunk_size'] or '?'} tokens")
    print(f"  expert layers: {len(layers)} ({_ranges(layers)}) · {imx['n_experts']} experts · "
          f"{imx['rows']} routed rows" + (f" · activity: {with_act} layers" if with_act else ""))
    print(f"  bytes read: {imx['bytes_read']} (file size: {imx['file_size']} bytes)")
    if args.output:
        write_json(args.output, imx)
        print(f"  saved: {args.output}")
    return 0


def cmd_plan(args):
    model = load_model(args.model)
    src = args.src if args.src == "blind" or _is_url(args.src) else os.path.abspath(args.src)
    doc = make_plan(model, src, args.keep, args.metric, progress=_Progress("Source: "))
    write_json(args.output, doc)
    n_rem = sum(len(v) for v in doc["remove"].values())
    _err(f"Plan: K={doc['n_keep']} / {doc['n_experts']}, {len(doc['remove'])} layers, {n_rem} experts to remove "
         f"({doc['from']}) -> {args.output}")
    return 0


def cmd_prune(args):
    from . import prune
    model = load_model(args.model)
    keep = keep_from_plan(read_json(args.plan), model)
    res = prune.export_gguf(model["paths"][0], args.output, keep, progress=_Progress("Pruning: "),
                            provenance={"version": EXPORT_VERSION, "source": model["stem"]},
                            overwrite=args.overwrite)
    _err(f"Export complete: {res['path']} ({_gb(res['size'])}, K={res['n_experts']})")
    _dump(res)
    return 0


def cmd_mask(args):
    from . import mask
    model = load_model(args.model)
    keep = keep_from_plan(read_json(args.plan), model)
    res = mask.apply(model["paths"][0], keep)
    _err(f"Masked: {res['layers']} layers, K={res['n_keep']} / {res['n_experts']}, "
         f"{res['masked']} experts disabled")
    _dump(res)
    return 0


def cmd_unmask(args):
    from . import mask
    res = mask.restore(args.model)
    _err(f"Restored {res['restored']} regions ({res['already']} were already original)")
    _dump(res)
    return 0


def cmd_mask_status(args):
    from . import mask
    st = mask.status(args.model, verify=True)
    if st is None:
        _err("The model is not masked")
        _dump({"masked": False})
        return 0
    check = st.get("check") or {}
    _err(f"Masked: K={st.get('n_keep')} / {st.get('n_experts')} · regions: {check}")
    _dump({"masked": True, "state": mask.state_path(args.model), "created": st.get("created"),
           "n_keep": st.get("n_keep"), "n_experts": st.get("n_experts"), "check": check})
    return 0


def cmd_curve(args):
    from . import curve
    meta = read_json(args.meta) if args.meta else None
    if not os.path.isdir(args.logs):
        raise UserError(f"Log directory not found: {args.logs}")
    doc = curve.build_results(args.logs, meta)
    write_json(args.output, doc)
    ok = sum(1 for p in doc["points"] if not p.get("error"))
    _err(f"Curve: {ok}/{len(doc['points'])} points complete, baseline PPL: {doc['base'].get('ppl')} -> {args.output}")
    return 0


# ---------------------------------------------------------------- parser / main

def _positive(v):
    try:
        n = int(v)
    except ValueError:
        raise argparse.ArgumentTypeError("Expected an integer") from None
    if n < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def build_parser():
    p = argparse.ArgumentParser(prog="python3 -m moeatlas",
                                description="Measure and prune GGUF experts and build quality curves.")
    p.add_argument("--version", action="version", version=f"moeatlas {__version__}")
    commands = "{info,imatrix,plan,prune,mask,unmask,mask-status,curve}"
    sub = p.add_subparsers(dest="command", metavar=commands, required=True)

    s = sub.add_parser("info", help="show model header details for experts, layers, and shards")
    s.add_argument("model", metavar="MODEL")
    s.add_argument("--json", action="store_true", help="output JSON")
    s.set_defaults(func=cmd_info)

    s = sub.add_parser("imatrix", help="read a llama-imatrix GGUF file or URL")
    s.add_argument("source", metavar="SOURCE")
    s.add_argument("--act", action="store_true", help="include activity (ffn_down in_sum2)")
    s.add_argument("-o", "--output", metavar="USAGE.json")
    s.set_defaults(func=cmd_imatrix)

    s = sub.add_parser("plan", help="plan pruning to keep K experts per layer")
    s.add_argument("--model", required=True, metavar="MODEL")
    s.add_argument("--from", dest="src", required=True, metavar="SRC",
                   help="imatrix file or URL, imatrix -o JSON, measurement JSON, or 'blind'")
    s.add_argument("--keep", required=True, type=_positive, metavar="K")
    s.add_argument("--metric", default="freq", choices=("freq", "act", "reap", "weight"))
    s.add_argument("-o", "--output", required=True, metavar="PLAN.json")
    s.set_defaults(func=cmd_plan)

    s = sub.add_parser("prune", help="write a pruned GGUF from a plan")
    s.add_argument("model", metavar="MODEL")
    s.add_argument("--plan", required=True, metavar="PLAN.json")
    s.add_argument("-o", "--output", required=True, metavar="OUT.gguf")
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(func=cmd_prune)

    s = sub.add_parser("mask", help="apply virtual pruning (exp_probs_b) in place")
    s.add_argument("model", metavar="MODEL")
    s.add_argument("--plan", required=True, metavar="PLAN.json")
    s.set_defaults(func=cmd_mask)

    s = sub.add_parser("unmask", help="restore the model after masking")
    s.add_argument("model", metavar="MODEL")
    s.set_defaults(func=cmd_unmask)

    s = sub.add_parser("mask-status", help="show whether the model is masked")
    s.add_argument("model", metavar="MODEL")
    s.set_defaults(func=cmd_mask_status)

    s = sub.add_parser("curve", help="build results.json from llama-perplexity logs")
    s.add_argument("--logs", required=True, metavar="DIR")
    s.add_argument("-o", "--output", required=True, metavar="results.json")
    s.add_argument("--meta", metavar="meta.json")
    s.set_defaults(func=cmd_curve)
    return p


def _readable_oserror(e):
    name = os.path.basename(e.filename) if isinstance(e.filename, str) else ""
    where = f": {name}" if name else ""
    if isinstance(e, FileNotFoundError):
        return f"File not found{where}"
    if isinstance(e, PermissionError):
        return f"Permission denied{where}"
    if isinstance(e, IsADirectoryError):
        return f"Expected a file, found a directory{where}"
    return f"File error{where}: {e.strerror or type(e).__name__}"


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    try:
        return args.func(args) or 0
    except KeyboardInterrupt:
        _err("Interrupted")
        return 130
    except ValueError as e:      # PlanError, MaskError, ImatrixError, GGUFError, SourceChangedError, UserError
        _err(f"Error: {e}")
        return 1
    except OSError as e:
        _err(f"Error: {_readable_oserror(e)}")
        return 1
    except Exception:
        traceback.print_exc()
        return 3
