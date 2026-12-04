"""Pruning curve: llama-perplexity logs -> results.json ("moeatlas-curve/1").

The logs may come from any machine that ran llama-perplexity. One folder holds base.log (the
--kl-divergence-base reference run), kld-<series>-k<K>.log for each pruned model (a
--kl-divergence run against that base) and, optionally, time-<name>.txt (elapsed seconds of
<name>.log) and imatrix.log. `python -m moeatlas curve --logs DIR -o results.json` turns them
into the document that the app's pruning-curve panel loads.

The regexes follow the printf formats of tools/perplexity/perplexity.cpp at llama.cpp b12966:
- reference run (--kl-divergence-base FILE, perplexity()):
    "%s: calculating perplexity over %d chunks, n_ctx=%d, batch_size=%d, n_seq=%d"
    "[%d]%.4lf,"  (running PPL per chunk)
    "Final estimate: PPL = %.4lf +/- %.5lf"
- candidate run (--kl-divergence, kl_divergence()):
    "%s: computing over %d chunks, n_ctx=%u, batch_size=%d, n_seq=%d"
    per chunk "%4d" + "    %9.4lf ± %9.4lf" + 2x "    %10.5lf ± %10.5lf" + 2x "    %6.3lf ± %6.3lf %%"
    "Mean PPL(Q)                   : %10.6lf ± %10.6lf" ... "Mean    KLD: %10.6lf ± %10.6lf",
    "Maximum KLD: %10.6f", "99.0%%   KLD: %10.6f", "Median  KLD: %10.6f", ...,
    "RMS Δp    : %6.3lf ± %5.3lf %%", "Same top p: %6.3lf ± %5.3lf %%"
Numbers are C-locale printf output ("." decimal point; nan/inf possible); "±" is UTF-8.
A log that stopped half way gives nulls plus an English "error". Stdlib only, Python >= 3.10.
"""
import json
import math
import os
import re
import time

FORMAT = "moeatlas-curve/1"
MAX_POINTS = 1000
MAX_STR = 300
MAX_NOTES = 100
SERIES_RE = re.compile(r"[a-z][a-z0-9_-]{0,31}")
KNOWN_SERIES = ("task", "general", "blind", "verify", "local")
KLD_LOG_RE = re.compile(r"kld-([a-z][a-z0-9_-]{0,31})-k([0-9]{1,6})\.log")
MAX_LOG_BYTES = 64 << 20   # only the last 64 MiB of a log are parsed

_NUM = r"([-+]?(?:\d+\.\d*|\.\d+|\d+)|[-+]?(?:nan|inf(?:inity)?))"
_PM = r"\s*(?:±|\+/-|Â±|\ufffd{1,3})\s*"
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_FLAGS = re.IGNORECASE

_BASE_FINAL = re.compile(r"Final estimate: PPL = " + _NUM + r"\s*\+/-\s*" + _NUM, _FLAGS)
_BASE_HEAD = re.compile(r"calculating perplexity over (\d+) chunks, n_ctx=(\d+)")
_KLD_HEAD = re.compile(r"computing over (\d+) chunks, n_ctx=(\d+)")
_RUNNING = re.compile(r"\[(\d+)\]" + _NUM + ",", _FLAGS)
_CHUNK_ROW = re.compile(r"(?<![\d.])(\d{1,7})\s+" + _NUM + _PM + _NUM + r"\s+" + _NUM + _PM + _NUM + r"\s+"
                        + _NUM + _PM + _NUM + r"\s+" + _NUM + _PM + _NUM + r"\s*%\s+" + _NUM + _PM + _NUM
                        + r"\s*%", _FLAGS)

# (key, regex, has uncertainty, scale)
_KLD_FINAL = [
    ("ppl", r"Mean PPL\(Q\)\s*:\s*" + _NUM + _PM + _NUM, True, 1.0),
    ("ppl_base", r"Mean PPL\(base\)\s*:\s*" + _NUM + _PM + _NUM, True, 1.0),
    ("ln_ratio", r"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s*" + _NUM + _PM + _NUM, True, 1.0),
    ("ppl_ratio", r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*" + _NUM + _PM + _NUM, True, 1.0),
    ("ppl_diff", r"Mean PPL\(Q\)-PPL\(base\)\s*:\s*" + _NUM + _PM + _NUM, True, 1.0),
    ("kld_mean", r"Mean\s+KLD:\s*" + _NUM + _PM + _NUM, True, 1.0),
    ("kld_max", r"Maximum KLD:\s*" + _NUM, False, 1.0),
    ("kld_p999", r"99\.9%\s+KLD:\s*" + _NUM, False, 1.0),
    ("kld_p99", r"99\.0%\s+KLD:\s*" + _NUM, False, 1.0),
    ("kld_p95", r"95\.0%\s+KLD:\s*" + _NUM, False, 1.0),
    ("kld_p90", r"90\.0%\s+KLD:\s*" + _NUM, False, 1.0),
    ("kld_median", r"Median\s+KLD:\s*" + _NUM, False, 1.0),
    ("kld_min", r"Minimum KLD:\s*" + _NUM, False, 1.0),
    ("dp_mean", r"Mean\s+\S{1,3}p:\s*" + _NUM + _PM + _NUM + r"\s*%", True, 0.01),
    ("dp_rms", r"RMS \S{1,3}p\s*:\s*" + _NUM + _PM + _NUM + r"\s*%", True, 0.01),
    ("top1", r"Same top p:\s*" + _NUM + _PM + _NUM + r"\s*%", True, 0.01),
]
_KLD_FINAL = [(k, re.compile(rx, _FLAGS), unc, scale) for k, rx, unc, scale in _KLD_FINAL]

# llama.cpp failure lines -> short English reason (first match wins)
_FAILURES = [
    (re.compile(r"you need at least (\d+) tokens to evaluate perplexity with a context of (\d+)"),
     lambda m: f"The evaluation text needs at least {m.group(1)} tokens (ctx {m.group(2)})"),
    (re.compile(r"has been computed with (\d+), while the current context is (\d+)"),
     lambda m: f"The reference file uses a different context size (ctx {m.group(1)}, current {m.group(2)})"),
    (re.compile(r"inconsistent vocabulary"), lambda m: "The reference and evaluated models use different vocabularies"),
    (re.compile(r"does not look like a file containing log-probabilities"),
     lambda m: "The reference file is corrupt or uses a format other than KLD"),
    (re.compile(r"failed reading (?:log-probs for chunk|evaluation tokens|n_vocab)"),
     lambda m: "Could not read the reference file (it may be corrupt or truncated)"),
    (re.compile(r"failed to open .*(?:\.kld|for writing)"), lambda m: "Could not open the reference file"),
    (re.compile(r"out of memory|cudaMalloc failed|failed to allocate|std::bad_alloc", re.IGNORECASE),
     lambda m: "Out of memory"),
    (re.compile(r"unable to load model|failed to load model|error loading model"),
     lambda m: "Could not load the model"),
    (re.compile(r"failed to create context"), lambda m: "Could not create the context (memory may be low)"),
    (re.compile(r"Unexpected negative standard deviation"),
     lambda m: "Could not calculate the PPL error (there may be too few chunks)"),
]

_MODEL_SPEC = {"repo": "str", "revision": "str", "files": "strs", "arch": "str", "n_experts": "int",
               "top_k": "int", "size": "int", "label": "str"}
_SETTINGS_SPEC = {"ctx": "int", "eval_tokens": "int", "eval_chunks": "int", "calib_tokens": "int",
                  "calib_chunks": "int", "virtual": "bool", "verify_virtual": "bool", "llama_build": "str",
                  "ngl": "text", "tool_source": "str", "metric": "str", "series": "strs", "ks": "ints",
                  "hardware": "str", "base_ppl_max": "num"}
_MACHINE_SPEC = {"gpu": "str", "ram_gb": "num", "cpus": "int", "cpu": "str", "vram_gb": "num"}
_BASE_SPEC = {"ppl": "num", "ppl_err": "num", "seconds": "num", "chunks": "int", "error": "str"}
POINT_NUMBERS = ("kld_mean", "kld_err", "kld_median", "kld_p99", "kld_max", "top1", "top1_err",
                 "ppl", "ppl_err", "ppl_ratio", "ppl_ratio_err", "seconds")
_POINT_SPEC = dict({k: "num" for k in POINT_NUMBERS}, virtual="bool", log="str", error="str", chunks="int")


# ---------------------------------------------------------------- parsing

def _clean(text):
    if isinstance(text, (bytes, bytearray)):
        text = bytes(text).decode("utf-8", "replace")
    return _ANSI.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))


def _num(s):
    """A finite float from a printf number, else None (nan, inf, garbage)."""
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _failure(text):
    for rx, msg in _FAILURES:
        m = rx.search(text)
        if m:
            return msg(m)
    return None


def parse_base_log(text):
    """Reference (--kl-divergence-base) run log -> {"ppl", "ppl_err", "chunks", "ctx", "tokens",
    "chunks_done", "error"}. Missing values are None; error is None when the final line is there."""
    text = _clean(text)
    out = {"ppl": None, "ppl_err": None, "chunks": None, "ctx": None, "tokens": None,
           "chunks_done": None, "error": None}
    heads = _BASE_HEAD.findall(text)
    if heads:
        out["chunks"], out["ctx"] = int(heads[-1][0]), int(heads[-1][1])
        out["tokens"] = out["chunks"] * out["ctx"]
    running = _RUNNING.findall(text)
    if running:
        out["chunks_done"] = int(running[-1][0])
    finals = _BASE_FINAL.findall(text)
    if finals:
        out["ppl"], out["ppl_err"] = _num(finals[-1][0]), _num(finals[-1][1])
        if out["ppl"] is None:
            out["error"] = "The reference PPL is not finite (the run may have failed)"
        return out
    out["error"] = _failure(text) or (
        f"The run stopped after chunk {out['chunks_done']}" if running
        else "The log has no final result (Final estimate)")
    return out


def parse_kld_log(text):
    """Candidate (--kl-divergence) run log -> dict of the final statistics.

    Keys: kld_mean, kld_err, kld_median, kld_p99, kld_p999, kld_p95, kld_p90, kld_max, kld_min,
    top1, top1_err (fractions), ppl, ppl_err, ppl_base, ppl_base_err, ppl_ratio, ppl_ratio_err,
    ln_ratio, ln_ratio_err, ppl_diff, ppl_diff_err, dp_mean, dp_mean_err, dp_rms, dp_rms_err
    (fractions), chunks (planned), ctx, chunks_done (last chunk row), error (None when complete).
    """
    text = _clean(text)
    out = {"chunks": None, "ctx": None, "chunks_done": None, "error": None}
    for key, _, unc, _ in _KLD_FINAL:
        out[key] = None
        if unc:
            out[{"kld_mean": "kld_err"}.get(key, key + "_err")] = None
    heads = _KLD_HEAD.findall(text)
    if heads:
        out["chunks"], out["ctx"] = int(heads[-1][0]), int(heads[-1][1])
    rows = [m for line in text.split("\n") for m in [_CHUNK_ROW.search(line)] if m]
    if rows:
        out["chunks_done"] = int(rows[-1].group(1))
    found = 0
    for key, rx, unc, scale in _KLD_FINAL:
        ms = rx.findall(text)
        if not ms:
            continue
        found += 1
        m = ms[-1] if isinstance(ms[-1], tuple) else (ms[-1],)
        v = _num(m[0])
        out[key] = None if v is None else v * scale
        if unc:
            e = _num(m[1])
            out[{"kld_mean": "kld_err"}.get(key, key + "_err")] = None if e is None else e * scale
    if out["kld_mean"] is not None and found == len(_KLD_FINAL):
        return out
    if found:
        out["error"] = "The final statistics are incomplete (the log may be truncated)"
        if out["kld_mean"] is None:
            out["error"] = "The log has no mean KL divergence"
        return out
    fail = _failure(text)
    if fail:
        out["error"] = fail
    elif rows and out["chunks"] and out["chunks_done"] == out["chunks"]:
        # every chunk ran but kl_divergence() prints no statistics below 100 scored tokens
        out["error"] = "The final statistics require at least 100 scored tokens"
    elif rows:
        out["error"] = f"The run stopped after chunk {out['chunks_done']}"
    else:
        out["error"] = "The log has no final result (KL divergence statistics)"
    return out


# ---------------------------------------------------------------- building

def _read_log(path):
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - MAX_LOG_BYTES))
        return f.read().decode("utf-8", "replace")


def _read_seconds(logs_dir, name):
    try:
        with open(os.path.join(logs_dir, f"time-{name}.txt"), "r", encoding="utf-8", errors="replace") as f:
            v = _num(f.read(64).strip().split()[0])
    except (OSError, IndexError):
        return None
    return v if v is not None and v >= 0 else None


def _short(s):
    s = str(s)
    return s if len(s) <= MAX_STR else s[:MAX_STR - 1] + "…"


def _trimmed(d):
    """Copy of a meta section with every string cut to MAX_STR (lists of strings too)."""
    if not isinstance(d, dict):
        return {}
    out = {}
    for k, v in d.items():
        if isinstance(v, str):
            v = _short(v)
        elif isinstance(v, list):
            v = [_short(x) if isinstance(x, str) else x for x in v[:64]]
        out[k] = v
    return out


def _series_key(p):
    s = p["series"]
    order = KNOWN_SERIES.index(s) if s in KNOWN_SERIES else len(KNOWN_SERIES)
    return (order, s, -p["k"])


def _expected(meta):
    out = []
    for item in meta.get("expected") or []:
        if isinstance(item, dict):
            s, k = item.get("series"), item.get("k")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            s, k = item
        else:
            continue
        if isinstance(s, str) and SERIES_RE.fullmatch(s) and type(k) is int and 1 <= k <= 100000:
            out.append((s, k))
    return out


def build_results(logs_dir, meta=None):
    """results.json document from a logs folder (base.log, kld-<series>-k<K>.log, time-*.txt,
    optional imatrix.log) and meta (model / settings / machine / notes / expected points, e.g.
    from the optional meta.json of `curve --meta`). Returns the validate_results() copy."""
    meta = meta if isinstance(meta, dict) else {}
    settings = _trimmed(meta.get("settings"))
    notes = [_short(n) for n in (meta.get("notes") or []) if isinstance(n, str)][:MAX_NOTES - 5]
    base = {"ppl": None, "ppl_err": None, "seconds": _read_seconds(logs_dir, "base")}
    base_path = os.path.join(logs_dir, "base.log")
    if os.path.isfile(base_path):
        b = parse_base_log(_read_log(base_path))
        base.update(ppl=b["ppl"], ppl_err=b["ppl_err"], chunks=b["chunks"])
        if b["error"]:
            base["error"] = b["error"]
        if b["ctx"]:
            settings.setdefault("ctx", b["ctx"])
        if b["chunks"] is not None:
            settings.setdefault("eval_chunks", b["chunks"])
            settings.setdefault("eval_tokens", b["tokens"])
    else:
        base["error"] = "The reference run log (base.log) is missing"
    imx_path = os.path.join(logs_dir, "imatrix.log")
    if os.path.isfile(imx_path) and settings.get("calib_tokens") is None:
        heads = _KLD_HEAD.findall(_clean(_read_log(imx_path)))
        if heads:
            settings["calib_tokens"] = int(heads[-1][0]) * int(heads[-1][1])
    virtual = settings.get("virtual") if isinstance(settings.get("virtual"), bool) else None

    points = {}
    names = sorted(os.listdir(logs_dir)) if os.path.isdir(logs_dir) else []
    for name in names:
        m = KLD_LOG_RE.fullmatch(name)
        if not m or not 1 <= int(m.group(2)) <= 100000:
            continue
        series, k = m.group(1), int(m.group(2))
        r = parse_kld_log(_read_log(os.path.join(logs_dir, name)))
        p = {"series": series, "k": k, "virtual": False if series == "verify" else virtual}
        for key in POINT_NUMBERS:
            p[key] = r.get(key)
        p["seconds"] = _read_seconds(logs_dir, name[:-4])
        p["chunks"] = r["chunks_done"]
        p["log"] = name
        if r["error"]:
            p["error"] = r["error"]
        points[(series, k)] = p
    missing = 0
    for series, k in _expected(meta):
        if (series, k) not in points:
            missing += 1
            p = {"series": series, "k": k, "virtual": False if series == "verify" else virtual}
            p.update({key: None for key in POINT_NUMBERS})
            p["error"] = "This point has no run log"
            points[(series, k)] = p
    plist = sorted(points.values(), key=_series_key)
    bad = sum(1 for p in plist if p.get("error"))
    if missing:
        notes.append(f"Points pending: {missing}")
    if bad - missing > 0:
        notes.append(f"Incomplete points: {bad - missing} (see the error field)")
    doc = {
        "format": FORMAT,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": _trimmed(meta.get("model")),
        "settings": settings,
        "machine": _trimmed(meta.get("machine")),
        "base": base,
        "points": plist,
        "notes": notes,
    }
    return validate_results(doc)


# ---------------------------------------------------------------- validation

def _bad(where, what):
    return ValueError(f"Invalid results file: {where}: {what}")


def _value(kind, v, where):
    if v is None:
        return None
    if kind in ("num", "int"):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise _bad(where, "expected a number")
        if not math.isfinite(v):
            raise _bad(where, "expected a finite number")
        if kind == "int":
            if isinstance(v, float):
                if not v.is_integer():
                    raise _bad(where, "expected an integer")
                v = int(v)
            if abs(v) > 10 ** 15:
                raise _bad(where, "number is too large")
        return v
    if kind == "bool":
        if not isinstance(v, bool):
            raise _bad(where, "expected a boolean")
        return v
    if kind in ("str", "text"):
        if kind == "text" and isinstance(v, (int, float)) and not isinstance(v, bool):
            v = str(v)
        if not isinstance(v, str):
            raise _bad(where, "expected text")
        if len(v) > MAX_STR:
            raise _bad(where, f"text is too long (limit {MAX_STR} characters)")
        return v
    if kind in ("strs", "ints"):
        if not isinstance(v, list) or len(v) > 64:
            raise _bad(where, "invalid list")
        return [_value(kind[:-1] if kind == "ints" else "str", x, f"{where}[{i}]") for i, x in enumerate(v)]
    raise AssertionError(kind)


def _section(doc, name, spec):
    d = doc.get(name)
    if d is None:
        return {}
    if not isinstance(d, dict):
        raise _bad(name, "expected an object")
    return {k: _value(kind, d[k], f"{name}.{k}") for k, kind in spec.items() if k in d}


def validate_results(doc):
    """Normalized copy of a results.json document, or ValueError with an English message.

    format must be moeatlas-curve/1; <= 1000 points; series [a-z][a-z0-9_-]{0,31}; k int
    1..100000; numbers finite or null; strings <= 300 chars; top1 a fraction; unknown keys dropped.
    """
    if not isinstance(doc, dict):
        raise ValueError("Invalid results file: expected a JSON object")
    if doc.get("format") != FORMAT:
        raise ValueError(f"Invalid results file: expected {FORMAT} format")
    out = {"format": FORMAT, "created": _value("str", doc.get("created"), "created")}
    out["model"] = _section(doc, "model", _MODEL_SPEC)
    out["settings"] = _section(doc, "settings", _SETTINGS_SPEC)
    out["machine"] = _section(doc, "machine", _MACHINE_SPEC)
    out["base"] = _section(doc, "base", _BASE_SPEC)
    points = doc.get("points", [])
    if not isinstance(points, list):
        raise _bad("points", "expected a list")
    if len(points) > MAX_POINTS:
        raise ValueError(f"Invalid results file: too many points (limit {MAX_POINTS})")
    seen, plist = set(), []
    for i, p in enumerate(points):
        where = f"points[{i}]"
        if not isinstance(p, dict):
            raise _bad(where, "expected an object")
        s, k = p.get("series"), p.get("k")
        if not isinstance(s, str) or not SERIES_RE.fullmatch(s):
            raise _bad(where + ".series", "invalid series name")
        if isinstance(k, float) and k.is_integer():
            k = int(k)
        if type(k) is not int or not 1 <= k <= 100000:
            raise _bad(where + ".k", "K must be an integer between 1 and 100000")
        if (s, k) in seen:
            raise _bad(where, f"duplicate point ({s}, K={k})")
        seen.add((s, k))
        q = {"series": s, "k": k}
        for key, kind in _POINT_SPEC.items():
            if key in p:
                q[key] = _value(kind, p[key], f"{where}.{key}")
        for key in ("top1", "top1_err"):
            if q.get(key) is not None and not 0 <= q[key] <= 1:
                raise _bad(f"{where}.{key}", "top-1 agreement must be between 0 and 1")
        plist.append(q)
    out["points"] = plist
    notes = doc.get("notes", [])
    if not isinstance(notes, list) or len(notes) > MAX_NOTES:
        raise _bad("notes", "invalid list")
    out["notes"] = [_value("str", n, f"notes[{i}]") for i, n in enumerate(notes)]
    return out


def load_json(path):
    """A JSON file as a Python value (ValueError with an English message on bad JSON)."""
    with open(path, "rb") as f:
        raw = f.read()
    try:
        return json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as e:
        raise ValueError(f"Invalid JSON file: {os.path.basename(path)} ({type(e).__name__})") from None
