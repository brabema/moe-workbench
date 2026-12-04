"""MoE Atlas local server. Binds to 127.0.0.1 only.

Run:  py -3.12 server.py  [--port 8765]
"""
import argparse
import errno
import itertools
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import uuid
from collections import OrderedDict
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from moeatlas import gguf_reader, modelmap, remote, sources  # noqa: E402
from moeatlas import chat_api  # noqa: E402

WEB = os.path.join(ROOT, "web")
MAX_BODY = 1 << 16          # largest accepted POST body (bytes)
MAX_EXPORT_BODY = 1 << 20   # /api/export: a removal plan for a big model can exceed MAX_BODY
MAX_MEASURE_BODY = 16 << 20  # /api/measure: the texts to measure on (at most 4 million characters)
MAX_EVAL_BODY = 8 << 20     # /api/eval: task texts (at most 400 thousand characters) and prompts
MAX_CURVE_BODY = 4 << 20    # /api/curve: a results.json (at most 1000 points)
MAX_MEASURES = 3            # routing measurements kept in memory (LRU); the rest stay on disk
MAX_EVALS = 3               # verification results kept in memory (LRU); the rest stay on disk
MAX_MAPS = 3                # loaded model maps kept in memory (LRU); one big map is ~100 MB
MAX_FINISHED_JOBS = 50      # finished jobs kept for polling; older ones are dropped
JOBS = {}                   # job id -> job dict, in creation order
MAPS = OrderedDict()        # canonical key -> model map, least recently used first
LOCK = threading.Lock()     # guards JOBS, MAPS and every job dict
SHUTDOWN = threading.Event()  # set on Ctrl+C: a running export stops and cleans up
_FINISHED = {}              # job id -> finish order, so pruning drops the oldest finished first
_FINISH_SEQ = itertools.count()
EXPORT_THREADS = []         # running export threads, joined on shutdown
MEASURES = OrderedDict()    # model key -> routing measurement record, least recently used first
CANCELS = {}                # running measure / eval job id -> threading.Event that stops it
MEASURE_THREADS = []        # running measure and eval threads, joined on shutdown
EVALS = OrderedDict()       # model key -> verification record, least recently used first
CURVES = OrderedDict()      # model key -> pruning-curve document (or None), least recently used first
MAX_CURVES = 8

EXPORT_VERSION = "0.2"      # written into exported GGUFs as moeatlas.version
LMSTUDIO_NS = "moe-atlas"   # publisher folder under LM Studio's models dir

_DIGITS = re.compile(r"[0-9]{1,18}")  # bounded: int() refuses strings over 4300 digits
_EXPORT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
# Windows device names: "CON", "nul.txt" etc. would open a device instead of a folder.
_RESERVED_NAMES = frozenset({"CON", "PRN", "AUX", "NUL"}
                            | {f"COM{i}" for i in range(10)} | {f"LPT{i}" for i in range(10)})


def _public_error(e, writing=False):
    """Short message for the UI. Raw OSError text can leak local paths, so it is
    replaced by a generic message; the full traceback goes to the console."""
    if isinstance(e, urllib.error.HTTPError):
        return f"HTTP error {e.code}: {e.reason}"
    if isinstance(e, urllib.error.URLError):
        return f"Network error: {e.reason}"
    if isinstance(e, TimeoutError):
        return "Request timed out"
    if isinstance(e, ConnectionError):
        return "Network connection lost"
    if isinstance(e, FileNotFoundError):
        return "File not found"
    if isinstance(e, PermissionError):
        return "Access to the file was denied"
    if isinstance(e, OSError):
        if e.errno == errno.ENOSPC:
            return "Not enough free disk space"
        if e.errno is None and e.filename is None and str(e):
            return str(e)  # raised by our own code with a readable message
        return "File error during export" if writing else "File read error"
    if isinstance(e, MemoryError):
        return "Not enough memory"
    return str(e) or e.__class__.__name__


def _get_map(key):
    with LOCK:
        m = MAPS.get(key)
        if m is not None:
            MAPS.move_to_end(key)
        return m


def _store_map(key, m):
    with LOCK:
        MAPS[key] = m
        MAPS.move_to_end(key)
        while len(MAPS) > MAX_MAPS:
            MAPS.popitem(last=False)


def _prune_jobs():
    """Drop the jobs that finished longest ago above MAX_FINISHED_JOBS. Caller holds LOCK."""
    finished = sorted((_FINISHED.get(jid, -1), jid) for jid, j in JOBS.items() if j["status"] != "running")
    for _, jid in finished[:max(0, len(finished) - MAX_FINISHED_JOBS)]:
        del JOBS[jid]
        _FINISHED.pop(jid, None)


def _finish(job, result):
    """Record a job's final state; it is the newest finished job. Caller holds LOCK."""
    job.update(result)
    _FINISHED[job["id"]] = next(_FINISH_SEQ)
    _prune_jobs()


def _progress_fn(job):
    """progress(msg, frac) callback that updates a job dict under LOCK."""
    def progress(msg, frac):
        with LOCK:
            job["message"] = str(msg)
            if frac is not None:
                try:
                    f = float(frac)
                except (TypeError, ValueError):
                    return
                if math.isfinite(f):  # NaN/inf would make the job JSON unparsable
                    job["progress"] = round(min(max(f, 0.0), 1.0), 3)
    return progress


def run_job(job_id, src, reload=False):
    with LOCK:
        job = JOBS[job_id]
    progress = _progress_fn(job)

    try:
        key, m, fetched = sources.load(src, progress=progress, use_cache=not reload)
        fetched = int(fetched or 0)
        _store_map(key, m)
        result = {"status": "done", "key": key, "progress": 1, "fetched": fetched,
                  "cached": fetched == 0 and not str(key).startswith("file:"), "message": "Done"}
    except Exception as e:  # report to UI
        traceback.print_exc()
        result = {"status": "error", "error": _public_error(e)}
    with LOCK:
        _finish(job, result)


def start_job(src, reload=False):
    """Start a load job, or return the running job for the same normalized source."""
    with LOCK:
        for jid, j in JOBS.items():
            if j["status"] == "running" and j.get("kind", "load") == "load" and j.get("source") == src:
                return jid
        job_id = uuid.uuid4().hex[:12]
        JOBS[job_id] = {"id": job_id, "kind": "load", "status": "running", "progress": 0.0,
                        "message": "Starting", "source": src}
        _prune_jobs()
    try:
        threading.Thread(target=run_job, args=(job_id, src, reload), daemon=True, name=f"load-{job_id}").start()
    except RuntimeError:
        with LOCK:
            _finish(JOBS[job_id], {"status": "error", "error": "Could not start a new job"})
    return job_id


# ---------------------------------------------------------------- export

def _prune_module():
    """moeatlas.prune, imported on first use (only the export needs it)."""
    from moeatlas import prune
    return prune


def export_root():
    """Folder for exported models: MOEATLAS_EXPORT_DIR, else LM Studio's models/moe-atlas."""
    env = os.environ.get("MOEATLAS_EXPORT_DIR", "").strip()
    if env:
        return os.path.abspath(env)
    return os.path.join(os.path.expanduser("~"), ".lmstudio", "models", LMSTUDIO_NS)


def lmstudio_id(name):
    """LM Studio model id of an export, or None when MOEATLAS_EXPORT_DIR points elsewhere."""
    if os.environ.get("MOEATLAS_EXPORT_DIR", "").strip():
        return None
    return f"{LMSTUDIO_NS}/{name}"


def export_name(raw):
    """Validated export name with a trailing ".gguf" stripped, or None.

    The name becomes a folder and a file name, so separators, device names and
    a trailing dot (Windows drops it silently) are rejected.
    """
    if not isinstance(raw, str):
        return None
    name = raw[:-5] if raw.lower().endswith(".gguf") else raw
    if not _EXPORT_NAME.fullmatch(name) or name.endswith("."):
        return None
    if name.split(".", 1)[0].upper() in _RESERVED_NAMES:
        return None
    return name


def _real_basename(path):
    """File name as spelled on disk. Source keys are normcased (lower case on Windows)."""
    name = os.path.basename(path)
    if os.name != "nt":
        return name
    try:
        with os.scandir(os.path.dirname(path) or ".") as it:
            for entry in it:
                if os.path.normcase(entry.name) == os.path.normcase(name):
                    return entry.name
    except OSError:
        pass
    return name


def _parts(src_path, m):
    """Every part path of a loaded local model (just src_path for a single file)."""
    try:
        return gguf_reader.split_parts(src_path, len(m.get("files") or []))[0]
    except (OSError, ValueError):
        return [src_path]


def _set_name(src_path, split):
    """File name of a model as one file: a split set's name without "-00001-of-0000N"."""
    name = _real_basename(src_path)
    match = gguf_reader.SPLIT_NAME.fullmatch(name) if split else None
    return match["stem"] + ".gguf" if match else name


def _same_file(a, b):
    try:
        if os.path.samefile(a, b):
            return True
    except (OSError, ValueError):
        pass
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def _export_running():
    """True while an export job runs. Caller holds LOCK."""
    return any(j.get("kind") == "export" and j["status"] == "running" for j in JOBS.values())


def _export_blocker():
    """"export" or "eval" when a new export has to wait, else None. Caller holds LOCK. An export
    must not replace a file that a verification is reading, and both need the disk and the RAM."""
    if _export_running():
        return "export"
    if _running_eval() is not None:
        return "eval"
    return None


def _export_busy(blocker):
    if blocker == "eval":
        return {"error": "An evaluation is running. Wait for it to finish or cancel it.", "code": "busy",
                "kind": "eval"}
    return {"error": "An export is already running"}


def run_export(job_id, src_path, out_path, keep, overwrite, name, expected_fingerprint):
    with LOCK:
        job = JOBS[job_id]
    progress = _progress_fn(job)
    out_dir = os.path.dirname(out_path)
    made_dir = False
    try:
        prune = _prune_module()
        if not os.path.isdir(out_dir):
            os.makedirs(out_dir, exist_ok=True)
            made_dir = True
        split = gguf_reader.is_split_fingerprint(gguf_reader.as_fingerprint(expected_fingerprint))
        provenance = {"version": EXPORT_VERSION, "source": _set_name(src_path, split)}
        r = prune.export_gguf(src_path, out_path, keep, progress=progress,
                              provenance=provenance, overwrite=overwrite,
                              expected_fingerprint=expected_fingerprint, cancel=SHUTDOWN)
        result = {"status": "done", "progress": 1, "message": "Done", "result": {
            "path": r.get("path", out_path), "size": r.get("size"), "sha256": r.get("sha256"),
            "n_experts": r.get("n_experts"), "identity": bool(r.get("identity")),
            "lmstudio_id": lmstudio_id(name)}}
    except Exception as e:  # report to UI
        traceback.print_exc()
        if made_dir:
            try:
                os.rmdir(out_dir)  # only succeeds while the folder is still empty
            except OSError:
                pass
        result = {"status": "error", "error": _public_error(e, writing=True)}
        if isinstance(e, gguf_reader.SourceChangedError):
            result["code"] = "source_changed"
    with LOCK:
        _finish(job, result)


def start_export(src_path, out_path, keep, overwrite, name, expected_fingerprint):
    """Start the export job; None if an export or a verification is already running."""
    with LOCK:
        if _export_blocker():
            return None
        job_id = uuid.uuid4().hex[:12]
        JOBS[job_id] = {"id": job_id, "kind": "export", "status": "running", "progress": 0.0,
                        "message": "Starting", "name": name, "path": out_path}
        _prune_jobs()
    t = threading.Thread(target=run_export,
                         args=(job_id, src_path, out_path, keep, overwrite, name, expected_fingerprint),
                         daemon=True, name=f"export-{job_id}")
    try:
        t.start()
    except RuntimeError:
        with LOCK:
            _finish(JOBS[job_id], {"status": "error", "error": "Could not start a new job"})
    else:
        with LOCK:
            EXPORT_THREADS[:] = [x for x in EXPORT_THREADS if x.is_alive()] + [t]
    return job_id


# ---------------------------------------------------------------- routing measurement

def _routing_module():
    """moeatlas.routing, imported on first use (only the measurement needs it)."""
    from moeatlas import routing
    return routing


def _readable_error(e):
    """True for errors whose message is written for the UI (RoutingError, ValueError)."""
    if isinstance(e, ValueError):
        return True
    try:
        return isinstance(e, _routing_module().RoutingError)
    except Exception:
        return False


def _running_measure():
    """{"job", "key"} of the running measure job, or None. Caller holds LOCK."""
    for jid, j in JOBS.items():
        if j.get("kind") == "measure" and j["status"] == "running":
            return {"job": jid, "key": j.get("key")}
    return None


def _running_eval():
    """{"job", "key"} of the running verification job, or None. Caller holds LOCK."""
    for jid, j in JOBS.items():
        if j.get("kind") == "eval" and j["status"] == "running":
            return {"job": jid, "key": j.get("key")}
    return None


def _running_heavy():
    """{"job", "key", "kind"} of the running measurement or verification, or None. Caller holds
    LOCK. They run one at a time: both load whole models and use every CPU core."""
    for jid, j in JOBS.items():
        if j.get("kind") in ("measure", "eval") and j["status"] == "running":
            return {"job": jid, "key": j.get("key"), "kind": j["kind"]}
    return None


def _running_imatrix(key=None):
    """{"job", "key", "kind"} of a running imatrix import (of model key when given), or None.
    Caller holds LOCK."""
    for jid, j in JOBS.items():
        if j.get("kind") == "imatrix" and j["status"] == "running" and (key is None or j.get("key") == key):
            return {"job": jid, "key": j.get("key"), "kind": "imatrix"}
    return None


_BUSY = {"eval": "An evaluation is already running", "measure": "A measurement is already running", "export": "An export is already running",
         "imatrix": "An imatrix is already being imported for this model"}


def _fp_json(fp):
    """A fingerprint in its JSON form (tuples become lists): stored and fresh ones then compare,
    also the nested ("split", fp1, fp2, ...) form of a split set."""
    if isinstance(fp, (list, tuple)):
        return [_fp_json(v) for v in fp]
    return fp


def _remote_fingerprint(key, m):
    """Stand-in version of a remote model, which has no file stats: key, total size, file count."""
    files = [f for f in m.get("files") or [] if isinstance(f, dict)]
    size = sum(f["size"] for f in files if isinstance(f.get("size"), int))
    return ["remote", key, size, len(files)]


def _record_fingerprint(key, m):
    """The model version a routing record belongs to: the file fingerprint of a local model, a
    pseudo one of a remote model (its imatrix record is found again after a reload), else None."""
    fp = m.get("_source_fingerprint")
    if fp is not None:
        return _fp_json(fp)
    source = m.get("source")
    if isinstance(source, str) and source.startswith(("hf:", "hf-gguf:")):
        return _remote_fingerprint(key, m)
    return None


def _source_check(m, src_path):
    """(current fingerprint, None) while the loaded model's file(s) are unchanged, else
    (None, (status, error body)). Split sets compare every part."""
    files = m.get("files") or []
    try:
        current = gguf_reader.source_fingerprint(src_path, count=len(files) or None)
    except OSError:
        return None, (400, {"error": "Source file not found"})
    except ValueError:  # the name and the header of a part no longer agree: another file now
        current = None
    if current is None or gguf_reader.as_fingerprint(m.get("_source_fingerprint")) != gguf_reader.as_fingerprint(current):
        return None, (409, {"error": str(gguf_reader.SourceChangedError()), "code": "source_changed"})
    return current, None


def _measure_matches(rec, fp):
    return rec is not None and fp is not None and _fp_json(rec.get("fingerprint") or []) == _fp_json(fp)


def get_measure(key, m):
    """The routing record of a loaded model (memory, then disk cache), or None: a measurement or
    an imported imatrix."""
    fp = _record_fingerprint(key, m)
    with LOCK:
        seen = MEASURES.get(key)
        if seen is not None:
            MEASURES.move_to_end(key)
    if _measure_matches(seen, fp):
        return seen
    try:
        rec = _routing_module().load_cached(key, fp)
    except Exception:
        traceback.print_exc()
        return None
    with LOCK:
        now = MEASURES.get(key)
        if now is not seen:
            # a measurement finished while the disk was read: never replace it with the older file
            return now if _measure_matches(now, fp) else rec
        if rec is not None:
            MEASURES[key] = rec
            MEASURES.move_to_end(key)
            while len(MEASURES) > MAX_MEASURES:
                MEASURES.popitem(last=False)
    return rec


def _store_measure(key, rec):
    with LOCK:
        MEASURES[key] = rec
        MEASURES.move_to_end(key)
        while len(MEASURES) > MAX_MEASURES:
            MEASURES.popitem(last=False)


MAX_PAST_HASHES = 20000


def _stored_measure(key):
    """The stored measurement of this model on any version of the file and of the cache format
    (only its text hashes are used), or None when there is none. A file that exists but cannot
    be read (or was moved aside as corrupt) gives a record without texts: the overlap is unknown."""
    try:
        routing = _routing_module()
        path = routing.cache_file(key)
        if not os.path.exists(path):
            return {"past_unknown": True} if os.path.exists(routing.bad_marker(path)) else None
        d = routing.read_measure_file(path)
    except Exception:
        traceback.print_exc()
        return {"past_unknown": True}
    return d if isinstance(d, dict) else {"past_unknown": True}


def _earlier_measures(key):
    """The measurement records of this model in memory and on disk, whatever file version they
    were made on (a pruned export may come from any of them)."""
    with LOCK:
        mem = MEASURES.get(key)
    return [r for r in (mem, _stored_measure(key)) if isinstance(r, dict)]


def _past_hashes(key, current):
    """Text hashes of the earlier measurements of this model, without the current ones; at most
    MAX_PAST_HASHES, newest first. Returns (hashes, complete): complete is False when an earlier
    measurement did not record its texts or the list had to be cut."""
    cur, out, complete = set(current), [], True
    for old in _earlier_measures(key):
        if not isinstance(old.get("text_hashes"), list) or old.get("past_unknown"):
            complete = False
        for h in list(old.get("text_hashes") or []) + list(old.get("past_hashes") or []):
            if isinstance(h, str) and h not in cur:
                cur.add(h)
                out.append(h)
    if len(out) > MAX_PAST_HASHES:
        out, complete = out[:MAX_PAST_HASHES], False
    return out, complete


def _stop_chat(reason):
    """Unload the chat page's models before a measurement or verification: both need the memory
    and every CPU core. The chat page shows why its models were unloaded. Never called under
    LOCK (stopping a llama-server takes a moment)."""
    try:
        CHAT.manager.stop_all(reason=reason)
    except Exception:  # a failed unload must not leave the job stuck in "running"
        traceback.print_exc()


def run_measure(job_id, key, model_path, fingerprint, n_expert, texts, reap, cancel):
    _stop_chat("measurement")
    with LOCK:
        job = JOBS[job_id]
    progress = _progress_fn(job)
    try:
        routing = _routing_module()
        res = routing.measure(model_path, texts, n_expert, progress=progress, cancel=cancel, reap=reap,
                              expected_fingerprint=fingerprint)
        hashes = [routing.text_hash(t) for t in texts]
        past, complete = _past_hashes(key, hashes)
        rec = {"key": key, "fingerprint": _fp_json(fingerprint) if fingerprint else None,
               "created": time.strftime("%Y-%m-%d %H:%M:%S"),
               "n_texts": len(texts), "chars": sum(len(t) for t in texts),
               "text_hashes": hashes, "past_hashes": past, "result": res}
        if not complete:
            rec["past_unknown"] = True   # an earlier measurement's texts are not known
        gguf_reader.check_file_fingerprint(model_path, fingerprint)
        _store_measure(key, rec)
        try:
            routing.save_cached(key, rec)
        except OSError:
            traceback.print_exc()  # the measurement is still usable from memory
        result = {"status": "done", "progress": 1, "message": "Done", "result": {
            "key": key, "tokens": res.get("tokens"), "seconds": res.get("seconds"),
            "run_seconds": res.get("run_seconds"), "n_texts": len(texts)}}
    except Exception as e:  # report to UI
        cancelled = cancel.is_set()
        source_changed = isinstance(e, gguf_reader.SourceChangedError) or getattr(e, "code", None) == "source_changed"
        if not cancelled and not source_changed:
            traceback.print_exc()
        msg = str(e) if _readable_error(e) else _public_error(e)
        result = {"status": "error", "error": msg or "Measurement failed"}
        if cancelled:
            result["code"] = "cancelled"
        elif source_changed:
            result["code"] = "source_changed"
    with LOCK:
        CANCELS.pop(job_id, None)
        _finish(job, result)


def start_measure(key, model_path, fingerprint, n_expert, texts, reap):
    """Start the measure job. Returns (job_id, None), or (None, running) where running is the
    {"job", "key"} of the measurement already running (they run one at a time), or (None, None)
    when the server is shutting down. All in one LOCK section, so shutdown_exports either sees
    the new thread or the new job sees SHUTDOWN."""
    cancel = threading.Event()
    with LOCK:
        if SHUTDOWN.is_set():
            return None, None
        running = _running_heavy() or _running_imatrix(key)
        if running is not None:
            return None, running
        job_id = uuid.uuid4().hex[:12]
        job = {"id": job_id, "kind": "measure", "status": "running", "progress": 0.0,
               "message": "Starting", "key": key}
        t = threading.Thread(target=run_measure,
                             args=(job_id, key, model_path, fingerprint, n_expert, texts, reap, cancel),
                             daemon=True, name=f"measure-{job_id}")
        JOBS[job_id] = job
        CANCELS[job_id] = cancel
        try:
            t.start()  # run_measure waits for LOCK, which is released below
        except RuntimeError:
            CANCELS.pop(job_id, None)
            _finish(job, {"status": "error", "error": "Could not start a new job"})
        else:
            MEASURE_THREADS[:] = [x for x in MEASURE_THREADS if x.is_alive()] + [t]
        _prune_jobs()
    return job_id, None


# ---------------------------------------------------------------- verification (eval)

def _evaluate_module():
    """moeatlas.evaluate, imported on first use (only the verification needs it)."""
    from moeatlas import evaluate
    return evaluate


def get_eval(key, m):
    """The last verification of a loaded model (memory, then disk cache), or None."""
    fp = m.get("_source_fingerprint")
    with LOCK:
        seen = EVALS.get(key)
        if seen is not None:
            EVALS.move_to_end(key)
    if _measure_matches(seen, fp):
        return seen
    try:
        rec = _evaluate_module().load_cached(key, fp)
    except Exception:
        traceback.print_exc()
        return None
    with LOCK:
        now = EVALS.get(key)
        if now is not seen:
            return now if _measure_matches(now, fp) else rec
        if rec is not None:
            EVALS[key] = rec
            EVALS.move_to_end(key)
            while len(EVALS) > MAX_EVALS:
                EVALS.popitem(last=False)
    return rec


def _store_eval(key, rec):
    with LOCK:
        EVALS[key] = rec
        EVALS.move_to_end(key)
        while len(EVALS) > MAX_EVALS:
            EVALS.popitem(last=False)


def _changed_files(rec):
    """Compared files that changed or disappeared since the verification ran."""
    out = []
    for f in rec.get("files") or []:
        try:
            now = list(gguf_reader.file_fingerprint(os.stat(f["path"])))
        except (OSError, KeyError, TypeError):
            now = None
        if now != f.get("fingerprint"):
            out.append(f.get("path"))
    return out


_EVAL_STAGES = {"load": "Loading model", "ppl": "Perplexity", "serve": "Starting llama-server",
                "speed": "Measuring speed", "answers": "Answers", "done": "Done"}


def run_eval_job(job_id, key, fingerprint, spec, meta, cancel):
    _stop_chat("verification")
    with LOCK:
        job = JOBS[job_id]

    def progress(step, frac):
        with LOCK:
            job["step"] = step
            eta = step.get("eta")
            job["eta"] = eta if isinstance(eta, int) and eta >= 0 else None
            msg = f"{step.get('model', 0) + 1}/{step.get('of', 1)} · {step.get('label', '')} · " \
                  f"{_EVAL_STAGES.get(step.get('stage'), step.get('stage'))}"
            if step.get("total"):
                msg += f": {step.get('done', 0)} / {step['total']}"
            job["message"] = msg
            try:
                f = float(frac)
            except (TypeError, ValueError):
                return
            if math.isfinite(f):
                job["progress"] = round(min(max(f, 0.0), 1.0), 3)

    def on_model(snapshot):
        """The record so far after every finished model: the page shows the rows as they come."""
        with LOCK:
            job["_partial"] = snapshot
            job["models_done"] = len(snapshot.get("models") or [])

    def record(res, **extra):
        return dict(meta, key=key, fingerprint=list(fingerprint) if fingerprint else None,
                    created=time.strftime("%Y-%m-%d %H:%M:%S"), result=res, **extra)

    def keep(rec):
        _store_eval(key, rec)
        try:
            _evaluate_module().save_cached(key, rec)
        except OSError:
            traceback.print_exc()  # still usable from memory
    try:
        evaluate = _evaluate_module()
        res = evaluate.run_eval(spec, progress=progress, cancel=cancel, on_model=on_model)
        keep(record(res))
        result = {"status": "done", "progress": 1, "message": "Done",
                  "result": {"key": key, "models": len(res.get("models") or [])}}
    except Exception as e:  # report to UI
        cancelled = cancel.is_set()
        if not cancelled:
            traceback.print_exc()
        msg = str(e) if _readable_error(e) else _public_error(e)
        result = {"status": "error", "error": msg or "Evaluation failed"}
        if cancelled:
            result["code"] = "cancelled"
        with LOCK:
            partial = job.get("_partial")
        if partial and partial.get("models"):
            # the finished models stay visible: "stopped at model k of n"
            keep(record(partial, stopped={"reason": "cancelled" if cancelled else "error",
                                          "done": len(partial["models"]), "of": len(spec["models"]),
                                          "error": None if cancelled else result["error"]}))
            result["partial"] = len(partial["models"])
    with LOCK:
        CANCELS.pop(job_id, None)
        job.pop("_partial", None)
        _finish(job, result)


def start_eval(key, fingerprint, spec, meta):
    """Start the verification job: (job_id, None), (None, running) or (None, None) on shutdown.
    One LOCK section, like start_measure."""
    cancel = threading.Event()
    with LOCK:
        if SHUTDOWN.is_set():
            return None, None
        running = _running_heavy()
        if running is not None:
            return None, running
        if _export_running():
            jid = next(j for j, x in JOBS.items() if x.get("kind") == "export" and x["status"] == "running")
            return None, {"job": jid, "key": None, "kind": "export"}
        job_id = uuid.uuid4().hex[:12]
        job = {"id": job_id, "kind": "eval", "status": "running", "progress": 0.0,
               "message": "Starting", "key": key, "models_done": 0,
               "_meta": dict({k: v for k, v in meta.items() if k != "files"},
                             started=time.strftime("%Y-%m-%d %H:%M:%S"))}
        t = threading.Thread(target=run_eval_job, args=(job_id, key, fingerprint, spec, meta, cancel),
                             daemon=True, name=f"eval-{job_id}")
        JOBS[job_id] = job
        CANCELS[job_id] = cancel
        try:
            t.start()
        except RuntimeError:
            CANCELS.pop(job_id, None)
            _finish(job, {"status": "error", "error": "Could not start a new job"})
        else:
            MEASURE_THREADS[:] = [x for x in MEASURE_THREADS if x.is_alive()] + [t]
        _prune_jobs()
    return job_id, None


def _local_single_gguf(m):
    """Error text when the loaded model is not one local single-file MoE GGUF, else None."""
    source = m.get("source")
    if not (isinstance(source, str) and source.startswith("file:") and m.get("format") == "gguf"):
        return "Only local GGUF models can be evaluated"
    if len(m.get("files") or []) > 1:
        return "Evaluation of split GGUF models is not supported"
    n_expert = (m.get("config") or {}).get("n_experts")
    if not isinstance(n_expert, int) or n_expert < 2 or not any(L.get("experts") for L in m.get("layers", [])):
        return "This model has no Mixture of Experts to compare"
    return None


def _expert_layers(m):
    """{layer index: expert count} of the loaded model's expert layers (MTP / NextN included)."""
    out = {}
    for L in m.get("layers") or []:
        n = L.get("n_experts")
        if not isinstance(n, int) or isinstance(n, bool):
            n = len(L.get("experts") or [])
        if n > 0 and isinstance(L.get("index"), int):
            out[L["index"]] = n
    return out


def _model_e(m):
    """Routed experts per layer of a MoE model, or None."""
    n = (m.get("config") or {}).get("n_experts")
    if isinstance(n, int) and not isinstance(n, bool) and n > 1:
        return n
    layers = _expert_layers(m)
    return max(layers.values()) if layers and max(layers.values()) > 1 else None


def _top_k(m):
    k = (m.get("config") or {}).get("top_k")
    return k if isinstance(k, int) and not isinstance(k, bool) and k > 0 else None


def _short_list(nums, limit=12):
    nums = list(nums)
    return ", ".join(str(n) for n in nums[:limit]) + (f" … (+{len(nums) - limit})" if len(nums) > limit else "")


def _hf_gguf_parts(source):
    """(repo id, revision, folder of the model files) of an "hf-gguf:" source key."""
    owner, repo_ref, *parts = source[len("hf-gguf:"):].split("/")
    repo, revision = sources._hf_repo_revision(owner, repo_ref)
    sub = "/".join(parts)
    if sub.lower().endswith(".gguf"):
        sub = sub.rpartition("/")[0]
    return repo, revision, sub


# ---------------------------------------------------------------- imatrix import

IMATRIX_HOSTS = frozenset({"huggingface.co", "www.huggingface.co", "hf.co"})
_IMX_SUFFIX = re.compile(r"[._-][A-Za-z0-9]{1,12}")   # a short tail such as Unsloth's "_file"
_IMX_MAX_SOURCE = 4096


def _imatrix_module():
    """moeatlas.imatrix, imported on first use."""
    from moeatlas import imatrix
    return imatrix


def _imatrix_names(meta_file):
    """(path, path without its first folder or None, base name) of a quantize.imatrix.file value,
    "/"-separated; None when it holds no file name."""
    parts = [p for p in str(meta_file).replace("\\", "/").split("/") if p and p not in (".", "..")]
    if parts and re.fullmatch(r"[A-Za-z]:", parts[0]):
        parts = parts[1:]
    if not parts:
        return None
    return "/".join(parts), "/".join(parts[1:]) or None, parts[-1]


def imatrix_match(meta_file, paths, fold=False):
    """The file among paths ("/"-separated) that quantize.imatrix.file names: the same path, the
    path without its first folder, or the same base name, each also with a short tail such as
    "_file" (Unsloth's "imatrix_unsloth.gguf_file"). Exact names win over tailed ones, then the
    shortest path. fold: compare case-insensitively (Windows folders). None when nothing matches."""
    names = _imatrix_names(meta_file)
    if names is None:
        return None
    low = (lambda x: x.lower()) if fold else (lambda x: x)
    full, rest, base = (low(n) if n else n for n in names)
    best = None
    for p in paths:
        if not isinstance(p, str) or not p:
            continue
        lp = low(p)
        for want, cand in ((full, lp), (rest, lp), (base, lp.rsplit("/", 1)[-1])):
            if not want or not cand.startswith(want):
                continue
            tail = cand[len(want):]
            if tail and not _IMX_SUFFIX.fullmatch(tail):
                continue
            rank = (bool(tail), len(p), p)
            if best is None or rank < best:
                best = rank
            break
    return best[2] if best else None


def imatrix_auto(key, m):
    """Where the quantizer's imatrix of a loaded model is (from quantize.imatrix.* metadata):
    {"available", "source", "file", "size", "dataset", "chunks", "entries"}, plus "reason" when not
    available. A local model looks next to its file; an HF GGUF reads at most 4 cached tree listings."""
    info = (m.get("config") or {}).get("imatrix")
    info = info if isinstance(info, dict) else {}
    out = {"available": False, "source": None, "file": None, "size": None,
           "dataset": info.get("dataset"), "chunks": info.get("chunks"), "entries": info.get("entries")}
    names = _imatrix_names(info["file"]) if isinstance(info.get("file"), str) else None
    if names is None:
        out["reason"] = "The model metadata has no imatrix file"
        return out
    source = m.get("source") if isinstance(m.get("source"), str) else ""
    if source.startswith("file:"):
        folder = os.path.dirname(source[len("file:"):])
        sizes = {}
        try:
            with os.scandir(folder) as it:
                for e in it:
                    try:
                        if e.is_file():
                            sizes[e.name] = e.stat().st_size
                    except OSError:
                        continue
        except OSError:
            pass
        name = imatrix_match(info["file"], list(sizes), fold=os.name == "nt")
        if name is None:
            out["reason"] = f"File not found next to the model: {names[2]}"
            return out
        out.update(available=True, source=os.path.join(folder, name), file=name, size=sizes[name])
        return out
    if not source.startswith("hf-gguf:"):
        out["reason"] = "Imatrix lookup is unavailable for this source"
        return out
    repo, revision, folder = _hf_gguf_parts(source)
    dirs = []
    for d in ("", folder, names[0].rpartition("/")[0], (names[1] or "").rpartition("/")[0]):
        if d not in dirs:
            dirs.append(d)
    files, answered = {}, 0
    for d in dirs[:4]:
        try:
            tree = remote.fetch_json(remote.hf_tree_url(repo, d, revision=revision))
        except urllib.error.HTTPError as e:
            answered += e.code == 404   # no such folder: the server answered
            continue
        except Exception:  # network or JSON error: try the next folder
            traceback.print_exc()
            continue
        if not isinstance(tree, list):
            continue
        answered += 1
        for x in tree:
            if isinstance(x, dict) and x.get("type") == "file" and isinstance(x.get("path"), str):
                lfs = x.get("lfs") if isinstance(x.get("lfs"), dict) else {}
                size = lfs.get("size", x.get("size"))
                files[x["path"]] = size if isinstance(size, int) and not isinstance(size, bool) else None
    if not answered:
        out["reason"] = "The Hugging Face file list is unavailable"
        return out
    path = imatrix_match(info["file"], list(files))
    if path is None:
        out["reason"] = f"File not found in the repository: {names[2]}"
        return out
    out.update(available=True, source=remote.hf_resolve(repo, path, revision=revision), file=path, size=files[path])
    return out


def imatrix_source(raw):
    """(source for imatrix.read, display name) of a user-given absolute local path or an https
    Hugging Face file link. ValueError for anything else."""
    if not isinstance(raw, str):
        raise ValueError("Invalid imatrix source")
    s = raw.strip().strip('"').strip()
    if not s:
        raise ValueError("Provide an imatrix file or link")
    if len(s) > _IMX_MAX_SOURCE or any(ord(c) < 32 for c in s):
        raise ValueError("Invalid imatrix source")
    if "://" in s or s.lower().startswith(("http:", "https:")):
        u = urllib.parse.urlsplit(s)
        host = (u.hostname or "").lower()
        if u.scheme.lower() != "https":
            raise ValueError("Provide an HTTPS link")
        try:
            port = u.port
        except ValueError:
            port = -1
        if host not in IMATRIX_HOSTS or u.username or u.password or port not in (None, 443):
            raise ValueError("Imatrix downloads must use huggingface.co")
        segs = u.path.strip("/").split("/")
        if len(segs) >= 5 and segs[2] == "blob":
            segs[2] = "resolve"   # the page link of a file: its download link
        if len(segs) < 5 or segs[2] != "resolve" or any(x in ("", ".", "..") for x in segs):
            raise ValueError("Provide a Hugging Face file link (…/resolve/main/<file>)")
        return urllib.parse.urlunsplit(("https", host, "/" + "/".join(segs), "", "")), urllib.parse.unquote(segs[-1])
    if sources._two_seps(s):
        raise ValueError("Network (UNC) and device paths are not allowed")
    if not os.path.isabs(s) or (os.name == "nt" and not re.match(r"[A-Za-z]:[\\/]", s)):
        raise ValueError("Provide the full file path (e.g. C:\\folder\\imatrix.gguf)")
    if not os.path.isfile(s):
        raise ValueError("Imatrix file not found")
    return os.path.abspath(s), os.path.basename(s)


def run_imatrix(job_id, key, source, label, act, model, fingerprint, cancel):
    with LOCK:
        job = JOBS[job_id]
    progress = _progress_fn(job)
    try:
        imatrix = _imatrix_module()
        # the model's E is checked right after the header (before any counts are read); a URL
        # and its redirects must stay on Hugging Face hosts; the byte budget is imatrix.HARD_MAX
        imx = imatrix.read(source, act=act, progress=progress, cancel=cancel,
                           expect_experts=model["n_experts"], hosts=imatrix.HF_HOSTS)
        chk = imatrix.check_model(imx, model["n_experts"], model["layers"])
        if chk["extra"]:
            raise imatrix.ImatrixError(f"The imatrix lists extra expert layers ({_short_list(chk['extra'])}). "
                                       "It belongs to another model.")
        missing = [i for i in chk["missing"] if i not in model["mtp"]]
        if missing:
            layer_label = "layer" if len(missing) == 1 else "layers"
            raise imatrix.ImatrixError(f"The imatrix is missing expert data for {len(missing)} {layer_label} "
                                       f"({_short_list(missing)}). It belongs to another model.")
        res = imatrix.to_measure_result(imx, model["top_k"])
        has_act = any(isinstance(L.get("act"), list) for L in res["layers"].values())
        past, _ = _past_hashes(key, [])
        rec = {"key": key, "fingerprint": fingerprint, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
               "source": "imatrix",
               "imatrix": {"datasets": list(imx.get("datasets") or []), "chunk_count": imx.get("chunk_count"),
                           "chunk_size": imx.get("chunk_size"), "source": source, "file": label,
                           "bytes_read": imx.get("bytes_read"), "act": has_act},
               "n_texts": None, "chars": None, "past_hashes": past,
               "past_unknown": True,   # the calibration texts are unknown: a later verification says so
               "result": res}
        _store_measure(key, rec)
        try:
            _routing_module().save_cached(key, rec)
        except OSError:
            traceback.print_exc()  # still usable from memory
        result = {"status": "done", "progress": 1, "message": "Done", "result": {
            "key": key, "layers": len(res["layers"]), "tokens": res.get("tokens"),
            "bytes_read": imx.get("bytes_read"), "act": has_act, "missing": chk["missing"]}}
    except Exception as e:  # report to UI
        cancelled = cancel.is_set()
        if not cancelled:
            traceback.print_exc()
        msg = str(e) if _readable_error(e) else _public_error(e)
        result = {"status": "error", "error": msg or "Imatrix import failed"}
        if cancelled:
            result["code"] = "cancelled"
    with LOCK:
        CANCELS.pop(job_id, None)
        _finish(job, result)


def start_imatrix(key, source, label, act, model, fingerprint):
    """Start an imatrix import: (job_id, None), (None, running) or (None, None) on shutdown. It is
    light (header + counts only), so it may run beside an export or a verification, but not
    beside a measurement or another imatrix import of the same model (both write its record)."""
    cancel = threading.Event()
    with LOCK:
        if SHUTDOWN.is_set():
            return None, None
        running = _running_imatrix(key)
        if running is None:
            m = _running_measure()
            if m is not None and m["key"] == key:
                running = dict(m, kind="measure")
        if running is not None:
            return None, running
        job_id = uuid.uuid4().hex[:12]
        job = {"id": job_id, "kind": "imatrix", "status": "running", "progress": 0.0,
               "message": "Starting", "key": key, "act": act}
        t = threading.Thread(target=run_imatrix, args=(job_id, key, source, label, act, model, fingerprint, cancel),
                             daemon=True, name=f"imatrix-{job_id}")
        JOBS[job_id] = job
        CANCELS[job_id] = cancel
        try:
            t.start()
        except RuntimeError:
            CANCELS.pop(job_id, None)
            _finish(job, {"status": "error", "error": "Could not start a new job"})
        else:
            MEASURE_THREADS[:] = [x for x in MEASURE_THREADS if x.is_alive()] + [t]
        _prune_jobs()
    return job_id, None


# ---------------------------------------------------------------- pruning curve

def _curve_module():
    """moeatlas.curve, imported on first use."""
    from moeatlas import curve
    return curve


def _jsonable(x):
    return json.loads(json.dumps(x, default=str))


def _curve_file(key):
    return remote.cache_path("curve", key)


def get_curve(key):
    """The stored results.json of a model (memory, then disk), or None."""
    with LOCK:
        if key in CURVES:
            CURVES.move_to_end(key)
            return CURVES[key]
    d = remote.read_json_cache(_curve_file(key))
    doc = d.get("doc") if isinstance(d, dict) and d.get("key") == key and isinstance(d.get("doc"), dict) else None
    with LOCK:
        if key in CURVES:   # a POST stored a newer one while the disk was read
            return CURVES[key]
        _store_curve(key, doc)
    return doc


def _store_curve(key, doc):
    """Caller holds LOCK."""
    CURVES[key] = doc
    CURVES.move_to_end(key)
    while len(CURVES) > MAX_CURVES:
        CURVES.popitem(last=False)


# The chat page (web/chat.html): the /api/chat/* endpoints and the chat llama-servers. Chat loads
# are polled with /api/job like every other job.
CHAT = chat_api.ChatAPI(chat_api.ServerHost.from_module(sys.modules[__name__]))


class Handler(SimpleHTTPRequestHandler):
    timeout = 60  # seconds; a stalled client cannot pin a handler thread forever

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=WEB, **kw)

    # ---------- request guard (CSRF / DNS rebinding) ----------
    def _allowed_hosts(self):
        port = self.server.server_address[1]
        names = ("127.0.0.1", "localhost")
        hosts = {f"{n}:{port}" for n in names}
        if port == 80:  # browsers omit the default port
            hosts.update(names)
        return hosts

    def _guard_ok(self):
        hosts = self._allowed_hosts()
        host = self.headers.get_all("Host") or []
        if len(host) != 1 or host[0].strip().lower() not in hosts:
            return False
        origins = {"http://" + h for h in hosts}
        if any(o.strip().lower() not in origins for o in self.headers.get_all("Origin") or []):
            return False
        if self.command == "POST":
            # Only application/json; a cross-site page cannot send it without a CORS
            # preflight, which this server never approves.
            if not (self.headers.get("Content-Type") or "").strip().lower().startswith("application/json"):
                return False
        return True

    def parse_request(self):
        if not super().parse_request():
            return False
        if self._guard_ok():
            return True
        self._discard_body()
        self.send_json({"error": "Forbidden request"}, 403)
        return False

    def _discard_body(self):
        """Read a small declared body so closing the socket does not reset the connection."""
        values = self.headers.get_all("Content-Length") or []
        if len(values) != 1 or not _DIGITS.fullmatch(values[0].strip()):
            self._drain_pending()
            return
        n = int(values[0].strip())
        if 0 < n <= MAX_BODY:
            try:
                self.rfile.read(n)
            except OSError:
                pass
        elif n:
            self._drain_pending()

    def _drain_pending(self, limit=MAX_BODY, wait=0.05):
        """Before an error reply to a body of unknown or refused size: read what the client
        already sent (at most limit bytes, waiting wait seconds per read) and close the
        connection afterwards. Windows resets a socket closed with unread data, and the
        client can then lose the reply."""
        self.close_connection = True
        sock = self.connection
        try:
            old = sock.gettimeout()
            sock.settimeout(wait)
        except OSError:
            return
        try:
            got = 0
            while got < limit:
                b = self.rfile.read1(min(1 << 16, limit - got))
                if not b:
                    break
                got += len(b)
        except (OSError, ValueError):
            pass  # timeout: nothing more is coming
        finally:
            try:
                sock.settimeout(old)
            except OSError:
                pass

    # ---------- plumbing ----------
    def end_headers(self):
        # self.path is missing when send_error() runs for a malformed request line
        if not getattr(self, "path", "").startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")
        # no page of this app may be framed by another site (click-jacking of Load / Unload)
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        super().end_headers()

    def log_message(self, fmt, *args):
        # send_error() logs with a non-string first arg (HTTPStatus); skip only job / chat status polling
        if args and isinstance(args[0], str) and ("/api/job" in args[0] or "/api/chat/status" in args[0]):
            return
        sys.stderr.write("%s\n" % (fmt % args))

    def send_json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self, limit):
        """Read a JSON object body of at most `limit` bytes.

        Returns the dict, or None after an error response has been sent."""
        if self.headers.get("Transfer-Encoding"):
            self._drain_pending()
            self.send_json({"error": "Unsupported Transfer-Encoding"}, 400)
            return None
        values = self.headers.get_all("Content-Length") or []
        if len(values) > 1 or (values and not _DIGITS.fullmatch(values[0].strip())):
            self._drain_pending()
            self.send_json({"error": "Invalid Content-Length"}, 400)
            return None
        n = int(values[0].strip()) if values else 0
        if n > limit:
            self._drain_pending()
            self.send_json({"error": "Request body too large"}, 413)
            return None
        try:
            raw = self.rfile.read(n) if n else b""
        except TimeoutError:
            self.send_json({"error": "Request timed out"}, 408)
            return None
        if len(raw) < n:
            self.send_json({"error": "Incomplete request"}, 400)
            return None
        try:
            body = json.loads(raw or b"{}")
        except (ValueError, RecursionError):  # RecursionError: deeply nested arrays
            self.send_json({"error": "Invalid JSON"}, 400)
            return None
        if not isinstance(body, dict):
            self.send_json({"error": "Invalid request"}, 400)
            return None
        return body

    # ---------- endpoints ----------
    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/api/presets":
            try:
                local = list(sources.local_presets())
            except Exception:  # a broken local folder must not hide the remote presets
                traceback.print_exc()
                local = []
            return self.send_json({"remote": sources.PRESETS, "local": local})
        if u.path == "/api/job":
            with LOCK:
                job = JOBS.get(q.get("id", ""))
                job = {k: v for k, v in job.items() if not k.startswith("_")} if job else None
            if job is None:
                return self.send_json({"status": "error", "error": "Unknown job"}, 404)
            return self.send_json(job)
        if u.path == "/api/model":
            m = _get_map(q.get("key", ""))
            if m is None:
                return self.send_json({"error": "Model is not loaded"}, 404)
            return self.send_json(modelmap.summary(m))
        if u.path == "/api/engine":
            with LOCK:
                running, running_eval = _running_measure(), _running_eval()
                running_imatrix = [{"job": jid, "key": j.get("key")} for jid, j in JOBS.items()
                                   if j.get("kind") == "imatrix" and j["status"] == "running"]
            try:
                status = _routing_module().engine_status()
            except Exception:
                traceback.print_exc()
                status = {"ok": False, "error": "The measurement module is unavailable"}
            out = dict(status, running=running, running_eval=running_eval)
            if running_imatrix:   # only while one runs (the page follows it after a reload)
                out["running_imatrix"] = running_imatrix
            return self.send_json(out)
        if u.path == "/api/eval":
            key = q.get("key", "")
            m = _get_map(key)
            if m is None:
                return self.send_json({"error": "Model is not loaded", "code": "not_loaded"}, 404)
            with LOCK:
                run = next((j for j in JOBS.values() if j.get("kind") == "eval" and j["status"] == "running"
                            and j.get("key") == key and j.get("_partial")), None)
                live = dict(run["_meta"], key=key, result=run["_partial"], running=run["id"]) if run else None
            if live is not None:
                return self.send_json(dict(live, changed=[]))
            rec = get_eval(key, m)
            if rec is None:
                return self.send_json({"error": "No evaluation found", "code": "none"}, 404)
            out = {k: v for k, v in rec.items() if k not in ("fingerprint", "files")}
            out["changed"] = _changed_files(rec)
            return self.send_json(out)
        if u.path == "/api/eval/candidates":
            key = q.get("key", "")
            m = _get_map(key)
            if m is None:
                return self.send_json({"error": "Model is not loaded", "code": "not_loaded"}, 404)
            why = _local_single_gguf(m)
            if why:
                return self.send_json({"error": why}, 400)
            try:
                return self.send_json(_evaluate_module().list_candidates(m["source"][len("file:"):]))
            except (OSError, ValueError) as e:
                return self.send_json({"error": _public_error(e) if isinstance(e, OSError) else str(e)}, 400)
            except Exception:
                traceback.print_exc()
                return self.send_json({"error": "Could not read the model list"}, 500)
        if u.path == "/api/measure":
            key = q.get("key", "")
            m = _get_map(key)
            if m is None:
                return self.send_json({"error": "Model is not loaded", "code": "not_loaded"}, 404)
            rec = get_measure(key, m)
            if rec is None:
                return self.send_json({"error": "No measurement found", "code": "none"}, 404)
            return self.send_json({k: v for k, v in rec.items()
                                   if k not in ("fingerprint", "text_hashes", "past_hashes", "past_unknown")})
        if u.path == "/api/imatrix/auto":
            key = q.get("key", "")
            m = _get_map(key)
            if m is None:
                return self.send_json({"error": "Model is not loaded", "code": "not_loaded"}, 404)
            try:
                return self.send_json(imatrix_auto(key, m))
            except Exception:
                traceback.print_exc()
                return self.send_json({"available": False, "source": None, "file": None, "size": None,
                                       "dataset": None, "chunks": None, "entries": None,
                                       "reason": "Could not look up the imatrix"})
        if u.path == "/api/curve":
            key = q.get("key", "")
            if _get_map(key) is None:
                return self.send_json({"error": "Model is not loaded", "code": "not_loaded"}, 404)
            return self.send_json({"doc": get_curve(key)})
        if u.path == "/api/layer":
            m = _get_map(q.get("key", ""))
            if m is None:
                return self.send_json({"error": "Model is not loaded"}, 404)
            try:
                i = int(q.get("i", "-1"))
            except ValueError:
                i = -1
            L = next((L for L in m.get("layers", []) if L.get("index") == i), None)
            if L is None:
                return self.send_json({"error": "Layer not found"}, 404)
            return self.send_json(L)
        if u.path.startswith("/api/chat/"):
            return CHAT.handle_get(self, u.path)
        if u.path.startswith("/api/"):
            return self.send_json({"error": "Unknown endpoint"}, 404)
        return super().do_GET()

    def do_POST(self):
        u = urlparse(self.path)
        if u.path.startswith("/api/chat/"):
            return CHAT.handle_post(self, u.path)
        if u.path == "/api/load":
            body = self._read_json(MAX_BODY)
            if body is not None:
                self._post_load(body)
            return
        if u.path == "/api/export":
            body = self._read_json(MAX_EXPORT_BODY)
            if body is not None:
                self._post_export(body)
            return
        if u.path == "/api/measure":
            body = self._read_json(MAX_MEASURE_BODY)
            if body is not None:
                self._post_measure(body)
            return
        if u.path in ("/api/measure/cancel", "/api/eval/cancel", "/api/imatrix/cancel"):
            kind = u.path.split("/")[2]
            body = self._read_json(MAX_BODY)
            if body is not None:
                jid = body.get("job") if isinstance(body.get("job"), str) else ""
                with LOCK:
                    ev = CANCELS.get(jid)
                    if ev is not None and (JOBS.get(jid) or {}).get("kind") != kind:
                        ev = None
                if ev is None:
                    return self.send_json({"error": {"measure": "No running measurement found", "eval": "No running evaluation found",
                                                     "imatrix": "No running imatrix import found"}[kind]}, 404)
                ev.set()
                return self.send_json({"ok": True})
            return
        if u.path == "/api/imatrix":
            body = self._read_json(MAX_BODY)
            if body is not None:
                self._post_imatrix(body)
            return
        if u.path == "/api/curve":
            body = self._read_json(MAX_CURVE_BODY)
            if body is not None:
                self._post_curve(body)
            return
        if u.path == "/api/eval":
            body = self._read_json(MAX_EVAL_BODY)
            if body is not None:
                self._post_eval(body)
            return
        self._discard_body()
        return self.send_json({"error": "Unknown endpoint"}, 404)

    def _post_load(self, body):
        source = body.get("source", "")
        if not isinstance(source, str):
            return self.send_json({"error": "Invalid source"}, 400)
        reload = body.get("reload", False) is True
        try:
            src = sources.normalize(source)
        except ValueError as e:
            return self.send_json({"error": str(e) or "Invalid source"}, 400)
        except Exception:
            traceback.print_exc()
            return self.send_json({"error": "Invalid source"}, 400)
        job_id = start_job(src, reload)
        return self.send_json({"job": job_id, "source": src})

    def _post_export(self, body):
        key = body.get("key", "")
        if not isinstance(key, str):
            return self.send_json({"error": "Invalid request"}, 400)
        m = _get_map(key)
        if m is None:
            return self.send_json({"error": "Model is not loaded"}, 404)
        source = m.get("source")
        if not (isinstance(source, str) and source.startswith("file:") and m.get("format") == "gguf"):
            return self.send_json({"error": "Only local GGUF models can be exported"}, 400)
        name = export_name(body.get("name"))
        if name is None:
            return self.send_json({"error": "Invalid name"}, 400)
        remove = body.get("remove")
        if not isinstance(remove, dict):
            return self.send_json({"error": "Invalid plan"}, 400)
        try:
            prune = _prune_module()
        except Exception:  # missing or broken module: export is unavailable, the rest works
            traceback.print_exc()
            return self.send_json({"error": "The pruning module is unavailable"}, 500)
        try:
            plan = prune.normalize_plan(m, remove)
        except prune.PlanError as e:
            return self.send_json({"error": str(e) or "Invalid plan"}, 400)
        except Exception:  # malformed plan that slipped past validation
            traceback.print_exc()
            return self.send_json({"error": "Invalid plan"}, 400)

        if not plan.get("n_keep"):
            return self.send_json({"error": "This model has no Mixture of Experts to prune"}, 400)
        src_path = source[len("file:"):]  # part 1 of a split set: the export writes one file
        _, err = _source_check(m, src_path)
        if err:
            return self.send_json(err[1], err[0])
        expected_fingerprint = m.get("_source_fingerprint")
        out_path = os.path.join(export_root(), name, name + ".gguf")
        if any(_same_file(out_path, p) for p in _parts(src_path, m)):
            return self.send_json({"error": "The source file cannot be overwritten"}, 400)

        overwrite = body.get("overwrite", False) is True
        with LOCK:
            blocker = _export_blocker()
        if blocker:
            return self.send_json(_export_busy(blocker), 409)
        if not overwrite and os.path.lexists(out_path):
            return self.send_json({"error": f"Already exists: {name}"}, 409)
        job_id = start_export(src_path, out_path, plan["keep"], overwrite, name, expected_fingerprint)
        if job_id is None:  # another export or a verification started in the meantime
            with LOCK:
                blocker = _export_blocker() or "export"
            return self.send_json(_export_busy(blocker), 409)
        return self.send_json({"job": job_id, "path": out_path})


    def _post_measure(self, body):
        key = body.get("key", "")
        if not isinstance(key, str):
            return self.send_json({"error": "Invalid request"}, 400)
        m = _get_map(key)
        if m is None:
            return self.send_json({"error": "Model is not loaded", "code": "not_loaded"}, 404)
        source = m.get("source")
        if not (isinstance(source, str) and source.startswith("file:") and m.get("format") == "gguf"):
            return self.send_json({"error": "Only local GGUF models can be measured"}, 400)
        if len(m.get("files") or []) > 1:
            return self.send_json({"error": "Measurement of split GGUF models is not supported"}, 400)
        n_expert = (m.get("config") or {}).get("n_experts")
        if not isinstance(n_expert, int) or n_expert < 2 or not any(L.get("experts") for L in m.get("layers", [])):
            return self.send_json({"error": "This model has no Mixture of Experts to measure"}, 400)
        try:
            routing = _routing_module()
            texts = routing.check_texts(body.get("texts"))
            routing.find_backend()
        except ValueError as e:
            return self.send_json({"error": str(e)}, 400)
        except Exception as e:
            if not _readable_error(e):
                traceback.print_exc()
                return self.send_json({"error": "The measurement module is unavailable", "code": "engine"}, 500)
            return self.send_json({"error": str(e) or "Could not start the measurement", "code": "engine"}, 400)
        src_path = source[len("file:"):]
        current, err = _source_check(m, src_path)
        if err:
            return self.send_json(err[1], err[0])
        reap = body.get("reap", True) is not False
        job_id, running = start_measure(key, src_path, current, n_expert, texts, reap)
        if running is not None:
            # Name the running job, so the page can show it and offer to wait or cancel.
            return self.send_json({"error": _BUSY.get(running.get("kind"), "A job is already running"), "code": "busy",
                                   **running}, 409)
        if job_id is None:
            return self.send_json({"error": "The server is shutting down", "code": "shutdown"}, 503)
        return self.send_json({"job": job_id})

    def _loaded(self, body):
        """(key, map) of the request's model, or None after a 400 / 404 reply."""
        key = body.get("key", "")
        if not isinstance(key, str):
            self.send_json({"error": "Invalid request"}, 400)
            return None
        m = _get_map(key)
        if m is None:
            self.send_json({"error": "Model is not loaded", "code": "not_loaded"}, 404)
            return None
        return key, m

    def _post_imatrix(self, body):
        got = self._loaded(body)
        if got is None:
            return
        key, m = got
        layers, E = _expert_layers(m), _model_e(m)
        if not layers or not E:
            return self.send_json({"error": "This model has no Mixture of Experts to measure"}, 400)
        raw = body.get("source", "auto")
        if raw == "auto":
            try:
                auto = imatrix_auto(key, m)
            except Exception:
                traceback.print_exc()
                auto = {"available": False, "reason": "Could not look up the imatrix"}
            if not auto.get("available"):
                return self.send_json({"error": auto.get("reason") or "No imatrix is available for this quantization", "code": "no_auto"}, 400)
            source, label = auto["source"], str(auto["file"]).rsplit("/", 1)[-1]
        else:
            try:
                source, label = imatrix_source(raw)
            except ValueError as e:
                return self.send_json({"error": str(e)}, 400)
        fingerprint = _record_fingerprint(key, m)
        if fingerprint is None:
            return self.send_json({"error": "The model version could not be identified. Reload the model."}, 400)
        if m.get("_source_fingerprint") is not None and isinstance(m.get("source"), str) and m["source"].startswith("file:"):
            _, err = _source_check(m, m["source"][len("file:"):])
            if err:
                return self.send_json(err[1], err[0])
        model = {"n_experts": E, "layers": layers, "top_k": _top_k(m),
                 "mtp": {L["index"] for L in m.get("layers") or [] if L.get("kind") == "mtp" and "index" in L}}
        job_id, running = start_imatrix(key, source, label, body.get("act", False) is True, model, fingerprint)
        if running is not None:
            return self.send_json({"error": _BUSY.get(running.get("kind"), "A job is already running"), "code": "busy",
                                   **running}, 409)
        if job_id is None:
            return self.send_json({"error": "The server is shutting down", "code": "shutdown"}, 503)
        return self.send_json({"job": job_id, "source": source})

    def _post_curve(self, body):
        got = self._loaded(body)
        if got is None:
            return
        key, m = got
        if "action" in body:
            if body["action"] != "clear" or "doc" in body:
                return self.send_json({"error": "Invalid curve action"}, 400)
            try:
                os.remove(_curve_file(key))
            except FileNotFoundError:
                pass
            except OSError as e:
                return self.send_json({"error": _public_error(e, writing=True)}, 500)
            with LOCK:
                _store_curve(key, None)
            return self.send_json({"ok": True, "doc": None})
        if "doc" not in body:
            return self.send_json({"error": "Missing result (doc)"}, 400)
        try:
            curve = _curve_module()
        except Exception:
            traceback.print_exc()
            return self.send_json({"error": "The curve module is unavailable", "code": "module"}, 500)
        try:
            norm = curve.validate_results(body["doc"])
        except ValueError as e:
            return self.send_json({"error": str(e) or "Invalid results.json"}, 400)
        except Exception:
            traceback.print_exc()
            return self.send_json({"error": "Invalid results.json"}, 400)
        E = _model_e(m)
        n = (norm.get("model") or {}).get("n_experts") if isinstance(norm, dict) else None
        if isinstance(n, int) and E and n != E:
            return self.send_json({"error": f"The result describes a model with {n} experts. The loaded model has {E}."}, 400)
        norm = _jsonable(norm)
        try:
            remote.write_json_atomic(_curve_file(key), {"key": key, "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                         "doc": norm})
        except OSError:
            traceback.print_exc()   # still usable from memory
        with LOCK:
            _store_curve(key, norm)
        return self.send_json({"ok": True, "doc": norm})

    def _post_eval(self, body):
        key = body.get("key", "")
        if not isinstance(key, str):
            return self.send_json({"error": "Invalid request"}, 400)
        m = _get_map(key)
        if m is None:
            return self.send_json({"error": "Model is not loaded", "code": "not_loaded"}, 404)
        why = _local_single_gguf(m)
        if why:
            return self.send_json({"error": why}, 400)
        try:
            evaluate = _evaluate_module()
            texts = evaluate.check_eval_texts(body.get("texts"))
            prompts = evaluate.check_prompts(body.get("prompts"))
            max_tokens = evaluate.check_max_tokens(body.get("max_tokens"))
        except ValueError as e:
            return self.send_json({"error": str(e)}, 400)
        except Exception:
            traceback.print_exc()
            return self.send_json({"error": "The evaluation module is unavailable", "code": "engine"}, 500)
        control = body.get("control", False) is True
        rerun = body.get("rerun", False) is True
        src_path = m["source"][len("file:"):]
        cands = body.get("candidates")
        if not isinstance(cands, list) or not cands or not all(isinstance(c, str) for c in cands):
            return self.send_json({"error": "Choose at least one model to compare"}, 400)
        if len(cands) > evaluate.MAX_CANDIDATES:
            return self.send_json({"error": f"Compare up to {evaluate.MAX_CANDIDATES} models at a time"}, 400)
        try:
            ref = evaluate.header_summary(src_path)
        except (OSError, ValueError):
            return self.send_json({"error": "Could not read the source file"}, 400)
        models, files, seen = [{"path": src_path, "label": _real_basename(src_path)}], [], set()
        for c in cands:
            try:
                norm = sources.normalize(c)
            except Exception:
                norm = None
            if not isinstance(norm, str) or not norm.startswith("file:"):
                return self.send_json({"error": "Only local GGUF files can be compared"}, 400)
            path = norm[len("file:"):]
            if _same_file(path, src_path):
                return self.send_json({"error": "Select candidates other than the original model"}, 400)
            if os.path.normcase(path) in seen:
                continue
            seen.add(os.path.normcase(path))
            try:
                h = evaluate.header_summary(path)
            except (OSError, ValueError):
                return self.send_json({"error": f"Could not read: {_real_basename(path)}"}, 400)
            if (h.get("split") or 1) > 1:
                return self.send_json({"error": f"Split GGUF models cannot be compared: {_real_basename(path)}"}, 400)
            if not evaluate.same_model(ref, h):
                return self.send_json({"error": f"This is a different model: {_real_basename(path)}"}, 400)
            models.append({"path": path, "label": _real_basename(path), "fingerprint": list(h["fingerprint"])})
            files.append({"path": path, "fingerprint": h["fingerprint"]})
        try:
            routing = _routing_module()
            backend, _ = routing.find_backend()
            evaluate.server_exe(backend)
        except Exception as e:
            if not _readable_error(e):
                traceback.print_exc()
                return self.send_json({"error": "The evaluation module is unavailable", "code": "engine"}, 500)
            return self.send_json({"error": str(e) or "Could not start the evaluation", "code": "engine"}, 400)
        current, err = _source_check(m, src_path)
        if err:
            return self.send_json(err[1], err[0])
        models[0]["fingerprint"] = _fp_json(current)
        # evaluation texts that the routing measurement also read: their numbers are optimistic
        seen, overlap_known = [], None
        try:
            mrec = get_measure(key, m)
        except Exception:
            traceback.print_exc()
            mrec = None
        if mrec is None:
            # no measurement of this file version: an export may still come from an earlier one
            olds = _earlier_measures(key)
            mrec = olds[0] if olds else None
        if mrec is not None:
            known = isinstance(mrec.get("text_hashes"), list)
            if known:
                hashes = set(mrec["text_hashes"]) | set(mrec.get("past_hashes") or [])
                seen = [i for i, t in enumerate(texts) if evaluate.text_hash(t) in hashes]
            # False: some earlier measurement's texts are unknown (made before the text hashes,
            # unreadable or a cut list); only the known ones are flagged
            overlap_known = known and not mrec.get("past_unknown")
        spec = {"models": models, "texts": texts, "control": evaluate.CONTROL_SETS if control else {},
                "seen": seen, "prompts": prompts, "max_tokens": max_tokens, "rerun": rerun}
        meta = {"n_texts": len(texts), "chars": sum(len(t) for t in texts), "control": control,
                "prompts": prompts, "max_tokens": max_tokens, "rerun": rerun, "overlap_known": overlap_known,
                "files": [{"path": src_path, "fingerprint": _fp_json(current)}] + files}
        job_id, running = start_eval(key, current, spec, meta)
        if running is not None:
            return self.send_json({"error": _BUSY.get(running.get("kind"), "A job is already running"), "code": "busy",
                                   **running}, 409)
        if job_id is None:
            return self.send_json({"error": "The server is shutting down", "code": "shutdown"}, 503)
        return self.send_json({"job": job_id})


def sweep_temp(max_age=6 * 3600):
    """Remove the temporary folders that killed measurements / verifications left behind: ones
    older than max_age that can be renamed (a running job of a second instance holds a file open
    in its folder, which blocks the rename on Windows)."""
    base = tempfile.gettempdir()
    try:
        names = os.listdir(base)
    except OSError:
        return 0
    now, n = time.time(), 0
    for name in names:
        if not name.startswith(("moeatlas-measure-", "moeatlas-eval-")):
            continue
        path = os.path.join(base, name)
        try:
            if os.path.islink(path) or not os.path.isdir(path) or now - os.path.getmtime(path) < max_age:
                continue
        except OSError:
            continue
        # a long job of another instance keeps a file open in its folder: renaming fails then
        # (Windows), so a live folder is never deleted however old its timestamp looks
        gone = path + ".sweep" if not name.endswith(".sweep") else path
        try:
            if gone != path:
                os.rename(path, gone)
        except OSError:
            continue
        shutil.rmtree(gone, ignore_errors=True)
        if not os.path.exists(gone):
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    swept = _prune_module().sweep_partials(export_root())
    if swept:
        print(f"MoE Atlas: Removed {swept} temporary files from interrupted exports", flush=True)
    old = sweep_temp()
    if old:
        print(f"MoE Atlas: Removed {old} old temporary measurement directories", flush=True)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"MoE Atlas: http://127.0.0.1:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        shutdown_exports()
    finally:
        srv.server_close()


def shutdown_exports(timeout=60):
    """Stop a running export, measurement or verification; wait until the export has removed
    its temporary file and the child processes have been killed."""
    SHUTDOWN.set()
    try:
        CHAT.manager.close()   # the chat llama-servers
        CHAT.stop_streamed(min(timeout, 10))
    except Exception:
        traceback.print_exc()
    with LOCK:
        for ev in CANCELS.values():
            ev.set()
        threads = [t for t in EXPORT_THREADS if t.is_alive()]
        measuring = [t for t in MEASURE_THREADS if t.is_alive()]
    if threads:
        print("MoE Atlas: Stopping the running export…", flush=True)
    for t in threads + measuring:
        t.join(timeout)


if __name__ == "__main__":
    main()
