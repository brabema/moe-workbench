"""Expert routing measurement.

Finds LM Studio's bundled llama.cpp engine, runs routing_worker.py in a separate process on the
user's texts and turns the per-expert statistics into per-layer pruning suggestions.
"""
import contextlib
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from collections import deque

from . import remote
from .procutil import kill_on_close
from .ranking import METRICS, ranking, scores, suggest_remove  # noqa: F401 (re-export)
from .routing_worker import KNOWN_BUILDS

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "routing_worker.py")
MAX_TEXTS = 2000
MAX_CHARS = 4_000_000      # all texts together
CACHE_VERSION = 2          # 2: every layer sees every token; REAP from gate x output
_SURROGATE = re.compile("[\ud800-\udfff]")


class RoutingError(Exception):
    """Measurement failed with a message suitable for the UI.
    code (optional) lets the UI show its own translation; info holds its variables."""

    def __init__(self, msg, code=None, **info):
        super().__init__(msg)
        self.code, self.info = code, info


class MeasureCancelled(RoutingError):
    def __init__(self):
        super().__init__("Measurement cancelled.")


# ---------------------------------------------------------------- engine

_HASHES = {}  # (path, size, mtime_ns) -> sha256


def _sha256(path):
    st = os.stat(path)
    key = (path, st.st_size, st.st_mtime_ns)
    if key not in _HASHES:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        _HASHES[key] = h.hexdigest()
    return _HASHES[key]


def _version_key(path):
    tail = os.path.basename(path).rsplit("-", 1)[-1]
    return tuple(int(p) if p.isdigit() else 0 for p in tail.split("."))


def backend_candidates():
    """LM Studio CPU engine folders, newest first (MOEATLAS_LLAMA_DIR overrides)."""
    env = os.environ.get("MOEATLAS_LLAMA_DIR", "").strip()
    if env:
        return [os.path.abspath(env)]
    root = os.path.join(os.path.expanduser("~"), ".lmstudio", "extensions", "backends")
    found = [p for p in glob.glob(os.path.join(root, "llama.cpp-win-x86_64-avx2-*")) if os.path.isdir(p)]
    return sorted(found, key=_version_key, reverse=True)


def find_backend():
    """(folder, label) of a verified engine, or RoutingError explaining what is missing."""
    if os.name != "nt":
        raise RoutingError("Measurements currently require Windows and the LM Studio CPU runtime.", "platform")
    cands = backend_candidates()
    if not cands:
        raise RoutingError("The LM Studio llama.cpp CPU runtime could not be found. "
                           "Install the CPU llama.cpp runtime in LM Studio under Runtime.", "no_engine")
    readable = []
    for d in cands:
        dll = os.path.join(d, "llama.dll")
        try:
            label = KNOWN_BUILDS.get(_sha256(dll))
        except OSError:
            continue
        readable.append(d)
        if label:
            return d, label
    if not readable:
        if os.environ.get("MOEATLAS_LLAMA_DIR", "").strip():
            raise RoutingError(f"MOEATLAS_LLAMA_DIR ({cands[0]}) does not contain a readable llama.dll.",
                               "no_dll_env", dir=cands[0])
        raise RoutingError("llama.dll is missing or unreadable in the LM Studio runtime directory. "
                           "Reinstall the CPU llama.cpp runtime in LM Studio under Runtime.", "no_dll")
    names = ", ".join(os.path.basename(d) for d in readable)
    raise RoutingError(f"No installed LM Studio runtime version ({names}) has been verified for measurements yet.",
                       "unverified", names=names)


def engine_status():
    """{"ok": bool, "label" | "error": str, "max_texts", "max_chars"} for the UI."""
    limits = {"max_texts": MAX_TEXTS, "max_chars": MAX_CHARS}
    try:
        _, label = find_backend()
        return {"ok": True, "label": label, **limits}
    except RoutingError as e:
        out = {"ok": False, "error": str(e), **limits}
        if e.code:
            out.update(code=e.code, info=e.info)
        return out


# ---------------------------------------------------------------- measure

def clean_text(t):
    """NUL ends a C string; a lone UTF-16 surrogate (valid in JSON) cannot be UTF-8 encoded."""
    return _SURROGATE.sub("�", t.replace("\x00", ""))


def text_hash(t):
    """Short identity of a cleaned text: shows which evaluation texts were also measured."""
    return hashlib.sha256(t.encode("utf-8")).hexdigest()[:16]


def check_texts(texts):
    """Validated list of non-empty strings, or ValueError with a readable message."""
    if not isinstance(texts, list) or not texts:
        raise ValueError("Provide at least one text.")
    if len(texts) > MAX_TEXTS:
        raise ValueError(f"Provide at most {MAX_TEXTS} texts.")
    out = []
    for t in texts:
        if not isinstance(t, str):
            raise ValueError("Texts must be strings.")
        t = clean_text(t)
        if t.strip():
            out.append(t)
    if not out:
        raise ValueError("All texts are empty.")
    if sum(len(t) for t in out) > MAX_CHARS:
        raise ValueError(f"The texts may total at most {MAX_CHARS // 1_000_000} million characters.")
    return out


def run_worker(job, progress=None, cancel=None, python=None, worker=WORKER, report=None):
    """Run the worker on a job dict and return its result dict (RoutingError on failure).
    progress(msg, frac) gets measurement messages; report(event) gets the raw progress events."""
    if cancel is not None and cancel.is_set():
        raise MeasureCancelled()  # do not even write the texts to disk
    # the held file closes before the folder is removed (an ExitStack exits first)
    with tempfile.TemporaryDirectory(prefix="moeatlas-measure-") as td, contextlib.ExitStack() as hold:
        job_path, out_path = os.path.join(td, "job.json"), os.path.join(td, "out.json")
        with open(job_path, "w", encoding="utf-8") as f:
            json.dump(job, f, ensure_ascii=False)
        # an open file keeps another instance's sweep_temp from renaming (and so deleting) the folder
        hold.enter_context(open(job_path, "rb"))
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen([python or sys.executable, worker, job_path, out_path],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                                    encoding="utf-8", errors="replace", creationflags=flags)
        except OSError as e:
            raise RoutingError("Could not start the measurement process.") from e
        killer = kill_on_close(proc)  # the worker never outlives this server
        err_tail = deque(maxlen=30)
        cancelled = threading.Event()

        def drain_err():
            for line in proc.stderr:
                err_tail.append(line.rstrip())

        def watch():
            while cancel is not None and proc.poll() is None:
                if cancel.wait(0.25):
                    cancelled.set()
                    proc.kill()
                    return
        threads = [threading.Thread(target=drain_err, daemon=True), threading.Thread(target=watch, daemon=True)]
        for t in threads:
            t.start()
        try:
            for line in proc.stdout:
                if progress is None and report is None:
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(ev, dict):
                    continue
                if report is not None:
                    report(ev)
                else:
                    _report(ev, progress)
            proc.wait()
        except BaseException:
            proc.kill()  # never leave the measuring process running behind a failed caller
            raise
        finally:
            proc.wait()
            threads[0].join(5)
            proc.stdout.close()
            proc.stderr.close()
            killer.close()
        if cancelled.is_set():
            raise MeasureCancelled()
        try:
            with open(out_path, encoding="utf-8") as f:
                result = json.load(f)
        except (OSError, ValueError):
            tail = "\n".join(err_tail)
            if tail:
                sys.stderr.write(f"moeatlas: routing worker stderr:\n{tail}\n")
            raise RoutingError(f"The measurement process stopped unexpectedly (exit code {proc.returncode}).") from None
    if not result.get("ok"):
        if result.get("traceback"):
            sys.stderr.write(result["traceback"])
        code = result.get("code")
        raise RoutingError(result.get("error") or "Unknown measurement error.",
                           code=code if isinstance(code, str) and code else None)
    return result


def _report(ev, progress):
    stage = ev.get("stage")
    p = ev.get("progress")
    if not isinstance(p, (int, float)):
        return
    if stage == "load":
        progress("Loading model", 0.15 * p)
    elif stage == "run":
        msg = f"Measuring: {ev.get('tokens_done', 0)} / {ev.get('tokens', '?')} tokens"
        if ev.get("tok_s"):
            msg += f" ({ev['tok_s']} tokens/s)"
        progress(msg, 0.15 + 0.85 * p)


def measure(model_path, texts, n_expert, progress=None, cancel=None, reap=True, ppl=False,
            n_ctx=2048, threads=None, *, expected_fingerprint=None):
    """Measure expert routing of a local GGUF on texts. Returns the worker's result dict."""
    texts = check_texts(texts)
    backend, _ = find_backend()
    job = {"dll_dir": backend, "model": model_path, "texts": texts, "n_expert": int(n_expert),
           "routing": True, "reap": bool(reap), "ppl": bool(ppl), "n_ctx": int(n_ctx),
           "threads": threads}
    if expected_fingerprint is not None:
        job["expected_fingerprint"] = expected_fingerprint
    return run_worker(job, progress=progress, cancel=cancel)


def perplexity(model_path, texts, progress=None, cancel=None, n_ctx=2048, threads=None):
    """Exact perplexity of a local GGUF on texts (no routing capture)."""
    texts = check_texts(texts)
    backend, _ = find_backend()
    job = {"dll_dir": backend, "model": model_path, "texts": texts, "routing": False, "ppl": True,
           "n_ctx": int(n_ctx), "threads": threads}
    return run_worker(job, progress=progress, cancel=cancel)


# ---------------------------------------------------------------- suggestions

# scores / ranking / suggest_remove / METRICS live in the pure ranking module (the headless
# CLI imports it without this module's LM Studio worker); re-exported here.


# ---------------------------------------------------------------- cache

def cache_file(key):
    return remote.cache_path("routing", key)


def bad_marker(path):
    """Where a corrupt measurement file is moved: proof that a measurement existed (its texts are
    unknown), until the next measurement of that model replaces it."""
    return path + ".bad"


def read_measure_file(path):
    """The stored JSON of a measurement file, or None. Unlike remote.read_json_cache a corrupt
    file is not deleted but moved to bad_marker(path)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except OSError:
        return None
    except ValueError:   # truncated or garbage
        try:
            os.replace(path, bad_marker(path))
        except OSError:
            pass
        return None


def save_cached(key, record):
    rec = dict(record, cache_version=CACHE_VERSION)
    if rec.get("fingerprint") is not None:
        rec["fingerprint"] = list(rec["fingerprint"])
    path = cache_file(key)
    remote.write_json_atomic(path, rec)
    try:
        os.remove(bad_marker(path))   # the new record carries the unknown history on (past_unknown)
    except OSError:
        pass


def load_cached(key, fingerprint):
    """The stored measurement of a model, or None when missing or measured on another file version.

    Both fingerprints are compared in gguf_reader.as_fingerprint form, so a split set's nested
    ("split", (...), ...) tuple matches its JSON copy (nested lists) at every level."""
    from .gguf_reader import as_fingerprint
    d = read_measure_file(cache_file(key))
    if not isinstance(d, dict) or d.get("cache_version") != CACHE_VERSION:
        return None
    stored = d.get("fingerprint")
    if fingerprint is None or stored is None or as_fingerprint(stored) != as_fingerprint(fingerprint):
        return None
    return d
