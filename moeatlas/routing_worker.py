"""Routing capture worker. Runs in its own process, so a native crash cannot take the server down.

Loads a GGUF with LM Studio's bundled llama.cpp (CPU backend) through ctypes, runs texts through
it and records, for every MoE layer and expert:

    count   how many tokens the router sent to the expert
    weight  the summed gate weight of those tokens
    reap    the summed L2 norm of the expert's weighted contribution, gate weight x expert output
            (REAP saliency numerator)
    prob    the summed router probability over all tokens, chosen or not

It can also compute the exact negative log-likelihood (perplexity) of the texts, and compare the
model's next-token distributions with a reference model's (KL divergence and top-1 agreement):
the reference run saves its top-K log-probabilities for every scored position ("kl_save"), a
later run of a pruned model on the same texts reads them ("kl_ref").

Usage:  python routing_worker.py <job.json> <out.json>
Progress goes to stdout, one JSON object per line. The result (or the error) goes to out.json.

The llama.dll ABI is LM Studio's fork, not upstream llama.cpp: llama_model_load_from_file and
llama_init_from_model take a third argument (std::string *error), and llama_context_params has
fork-only fields. The offsets below were read from the disassembly of the builds in
KNOWN_BUILDS and are checked against the library's own defaults before anything is loaded.
"""
import ctypes
import hashlib
import json
import os
import struct
import sys
import time
from collections import deque

if __package__:
    from . import gguf_reader, procutil
else:  # also launched directly by routing.run_worker
    import gguf_reader
    import procutil

# sha256 of llama.dll -> label. Only these builds have a verified ABI.
KNOWN_BUILDS = {
    "cbd24697c02722b64195316099adce9a9e7618686052c9fe256837bd7b341991":
        "LM Studio llama.cpp CPU (avx2) 2.83.0",
}

MODEL_PARAMS_SIZE = 0x50
CTX_PARAMS_SIZE = 0xB0
CTX = {"n_ctx": 0x00, "n_batch": 0x04, "n_ubatch": 0x08, "n_seq_max": 0x0C,
       "n_threads": 0x1C, "n_threads_batch": 0x20, "cb_eval": 0x58, "cb_eval_user_data": 0x60,
       "type_k": 0x68, "type_v": 0x6C}
MODEL = {"n_gpu_layers": 0x10, "split_mode": 0x14, "progress_callback": 0x30,
         "progress_callback_user_data": 0x38}

GGML_TYPE_F32, GGML_TYPE_I32 = 0, 26
TENSOR_TYPE, TENSOR_NE, TENSOR_NB = 0, 16, 48   # ggml_tensor field offsets (x64)

# Router tensors of llama.cpp's build_moe_ffn, in graph order. The gate weights are refined in
# steps (raw -> softmax for gpt-oss -> normalised -> scaled); the last one seen in a layer wins.
ROUTER = ("ffn_moe_probs", "ffn_moe_topk", "ffn_moe_weights", "ffn_moe_weights_softmax",
          "ffn_moe_weights_norm", "ffn_moe_weights_scaled")
# Expert outputs, in graph order (the last one seen is the final output of the expert).
OUTPUT = ("ffn_moe_down", "ffn_moe_down_biased", "ffn_moe_post_exp_norm")
# Gate x expert output. Seen before the expert outputs only when the gate scales the expert's
# input instead (Llama 4); then it is not needed and the output norm alone is the contribution.
WEIGHTED = "ffn_moe_weighted"
WATCH = ROUTER + OUTPUT + (WEIGHTED,)


KL_TOP = 32          # reference log-probs kept per scored position
KL_SAMPLES = 8       # tokens drawn from the rest of the reference distribution, per position
KL_BLOCK = 32        # rows processed at once (a row is n_vocab floats, a few copies are made)
BLOCK_ROWS = 128     # scored positions per reported block (paired error bars over blocks)


class WorkerError(Exception):
    """An error with a readable message for the UI."""

    def __init__(self, message, code=None):
        super().__init__(message)
        self.code = code


def token_stream_hash(chunks, n_ctx, n_ubatch, n_vocab):
    """Identifies the exact sequence of scored positions: same hash = same rows in the same order."""
    h = hashlib.sha256(struct.pack("<IIII", n_ctx, n_ubatch, n_vocab, len(chunks)))
    for ti, piece in chunks:
        h.update(struct.pack("<II", ti, len(piece)))
        h.update(struct.pack(f"<{len(piece)}i", *piece))
    return h.hexdigest()


def topk_rows(np, logits, lse, k):
    """Top-k token ids (most likely first) and their log-probs for rows of raw logits."""
    k = min(k, logits.shape[1])
    ids = np.argpartition(logits, -k, axis=1)[:, -k:]
    vals = np.take_along_axis(logits, ids, axis=1)
    order = np.argsort(-vals, axis=1, kind="stable")
    ids = np.take_along_axis(ids, order, axis=1)
    lp = np.take_along_axis(vals, order, axis=1).astype(np.float64) - lse[:, None]
    return ids.astype(np.int32), lp.astype(np.float32)


def _rest(np, logits, ids):
    """Per row: log of the summed softmax numerators outside ids (float64, summed directly, never
    as 1 - top-k mass), plus the masked rows and their shift for sampling. -inf when ids cover
    the whole vocabulary."""
    masked = logits.copy()
    np.put_along_axis(masked, ids.astype(np.int64), -np.inf, axis=1)
    m = masked.max(axis=1)
    finite = np.isfinite(m)
    m = np.where(finite, m, 0.0).astype(np.float32)
    w = np.exp(masked - m[:, None])
    s = w.sum(axis=1, dtype=np.float64)
    with np.errstate(divide="ignore"):
        log_rest = np.where(finite, m.astype(np.float64) + np.log(s), -np.inf)
    return log_rest, w


def reference_rows(np, logits, lse, k, n_samples, rng):
    """What a later model is compared with, for rows of the reference's raw logits:
    ids, lp   the top-k token ids (most likely first) and their log-probs
    lpr       log of the probability mass outside the top-k
    samp, slp n_samples tokens drawn from the distribution restricted to that rest, and their
              log-probs (for an unbiased estimate of the KL inside the rest)."""
    ids, lp = topk_rows(np, logits, lse, k)
    log_rest, w = _rest(np, logits, ids)
    lpr = log_rest - lse
    rows, V = logits.shape
    samp = np.zeros((rows, n_samples), np.int32)
    slp = np.zeros((rows, n_samples), np.float32)
    if n_samples:
        cdf = np.cumsum(w, axis=1, dtype=np.float64)
        u = rng.random((rows, n_samples)) * cdf[:, -1:]
        for r in range(rows):
            if cdf[r, -1] > 0:
                # first index whose cumulative weight exceeds u: never a masked (zero-weight) token
                idx = np.minimum(np.searchsorted(cdf[r], u[r], side="right"), V - 1)
                samp[r] = idx
                slp[r] = logits[r, idx].astype(np.float64) - lse[r]
    return ids, lp, lpr.astype(np.float32), samp, slp


def kl_rows(np, ref, logits, lse):
    """Per-row comparison of a candidate (raw logits) with the reference rows ref = (ids, lp,
    lpr, samp, slp). Returns (bound, estimate, agree, cover):

    bound     KL(P_ref || Q) with everything outside P_ref's top-k merged into one bucket on
              both sides. Merging outcomes never increases a KL divergence: a lower bound,
              exact when the top-k hold all of P_ref's mass.
    estimate  the bound plus P_ref(rest) x a Monte Carlo estimate of the KL inside the rest from
              the stored samples: an unbiased estimate of the full KL.
    agree     the candidate's most likely token is the reference's
    cover     P_ref's mass on its top-k (how tight the bound is)"""
    ids, lp, lpr, samp, slp = ref
    p_lp = lp.astype(np.float64)
    q_lp = np.take_along_axis(logits, ids.astype(np.int64), axis=1).astype(np.float64) - lse[:, None]
    top = (np.exp(p_lp) * (p_lp - q_lp)).sum(axis=1)
    lqr = _rest(np, logits, ids)[0] - lse
    lpr = lpr.astype(np.float64)
    has_rest = np.isfinite(lpr)          # False only when the top-k cover the whole vocabulary
    lpr, lqr = np.where(has_rest, lpr, 0.0), np.where(has_rest, lqr, 0.0)
    p_rest = np.where(has_rest, np.exp(lpr), 0.0)
    bound = np.maximum(top + p_rest * (lpr - lqr), 0.0)   # >= 0 in exact arithmetic; tiny negatives are rounding
    estimate = bound
    if samp.shape[1]:
        q_s = np.take_along_axis(logits, samp.astype(np.int64), axis=1).astype(np.float64) - lse[:, None]
        inner = ((slp.astype(np.float64) - lpr[:, None]) - (q_s - lqr[:, None])).mean(axis=1)
        estimate = bound + p_rest * inner
    agree = logits.argmax(axis=1) == ids[:, 0]
    return bound, estimate, agree, 1.0 - p_rest


def emit(**kw):
    sys.stdout.write(json.dumps(kw, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Fat(ctypes.Structure):
    """Generous buffer for structs passed or returned by value. On Windows x64 every struct
    larger than 8 bytes travels through a hidden pointer, so an oversized buffer is safe as
    long as the callee only touches the real struct's bytes."""
    _fields_ = [("b", ctypes.c_ubyte * 1024)]


class Batch(ctypes.Structure):
    """llama_batch: identical to upstream in the verified builds (checked in llama_batch_get_one)."""
    _fields_ = [("n_tokens", ctypes.c_int32),
                ("token", ctypes.POINTER(ctypes.c_int32)),
                ("embd", ctypes.c_void_p),
                ("pos", ctypes.POINTER(ctypes.c_int32)),
                ("n_seq_id", ctypes.POINTER(ctypes.c_int32)),
                ("seq_id", ctypes.POINTER(ctypes.POINTER(ctypes.c_int32))),
                ("logits", ctypes.POINTER(ctypes.c_int8))]


def msvc_string():
    """An empty MSVC std::string (32 bytes: inline buffer, size, capacity)."""
    b = ctypes.create_string_buffer(32)
    struct.pack_into("<QQ", b, 16, 0, 15)
    return b


def read_msvc_string(b):
    size, cap = struct.unpack_from("<QQ", b.raw, 16)
    if size > 1 << 16:
        return ""
    if cap > 15:
        ptr = struct.unpack_from("<Q", b.raw, 0)[0]
        return ctypes.string_at(ptr, size).decode("utf-8", "replace")
    return b.raw[:size].decode("utf-8", "replace")


class Llama:
    def __init__(self, dll_dir):
        llama_path = os.path.join(dll_dir, "llama.dll")
        if not os.path.isfile(llama_path):
            raise WorkerError("llama.dll is missing from the LM Studio runtime directory.")
        digest = sha256_file(llama_path)
        self.build = KNOWN_BUILDS.get(digest)
        if self.build is None:
            raise WorkerError("This LM Studio runtime version has not been verified yet "
                              f"(llama.dll SHA-256 {digest[:12]}…). Measurements require a verified version.")
        os.add_dll_directory(dll_dir)
        self.ll = ll = ctypes.CDLL(llama_path)
        self.gb = gb = ctypes.CDLL(os.path.join(dll_dir, "ggml-base.dll"))
        vp, i32, c_bool = ctypes.c_void_p, ctypes.c_int32, ctypes.c_bool
        ll.llama_backend_init.argtypes = []
        ll.llama_log_set.argtypes = [vp, vp]
        ll.llama_model_default_params.restype = Fat
        ll.llama_context_default_params.restype = Fat
        ll.llama_model_load_from_file.argtypes = [ctypes.c_char_p, Fat, vp]
        ll.llama_model_load_from_file.restype = vp
        ll.llama_init_from_model.argtypes = [vp, Fat, vp]
        ll.llama_init_from_model.restype = vp
        ll.llama_model_get_vocab.argtypes = [vp]
        ll.llama_model_get_vocab.restype = vp
        ll.llama_vocab_n_tokens.argtypes = [vp]
        ll.llama_vocab_n_tokens.restype = i32
        ll.llama_model_n_layer.argtypes = [vp]
        ll.llama_model_n_layer.restype = i32
        ll.llama_tokenize.argtypes = [vp, ctypes.c_char_p, i32, ctypes.POINTER(i32), i32, c_bool, c_bool]
        ll.llama_tokenize.restype = i32
        ll.llama_decode.argtypes = [vp, Batch]
        ll.llama_decode.restype = i32
        ll.llama_get_logits.argtypes = [vp]
        ll.llama_get_logits.restype = ctypes.POINTER(ctypes.c_float)
        ll.llama_get_memory.argtypes = [vp]
        ll.llama_get_memory.restype = vp
        ll.llama_memory_clear.argtypes = [vp, c_bool]
        ll.llama_free.argtypes = [vp]
        ll.llama_model_free.argtypes = [vp]
        gb.ggml_get_name.argtypes = [vp]
        gb.ggml_get_name.restype = ctypes.c_char_p
        gb.ggml_nbytes.argtypes = [vp]
        gb.ggml_nbytes.restype = ctypes.c_size_t
        gb.ggml_backend_tensor_get.argtypes = [vp, vp, ctypes.c_size_t, ctypes.c_size_t]

        self.log = deque(maxlen=40)
        LOGCB = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)

        def on_log(level, text, _ud):
            if level >= 3 and text:  # GGML_LOG_LEVEL_WARN, ERROR
                self.log.append(text.decode("utf-8", "replace").rstrip())
        self._logcb = LOGCB(on_log)
        ll.llama_log_set(ctypes.cast(self._logcb, vp), None)
        ll.llama_backend_init()
        self._check_defaults()

    def _check_defaults(self):
        """Refuse to go on if the library's defaults do not look like the verified layout."""
        mp = bytes(self.ll.llama_model_default_params().b)
        cp = bytes(self.ll.llama_context_default_params().b)
        ok = (struct.unpack_from("<ii", mp, MODEL["n_gpu_layers"]) == (-1, 1)
              and struct.unpack_from("<QQ", mp, MODEL["progress_callback"]) == (0, 0)
              and struct.unpack_from("<IIII", cp, 0) == (512, 2048, 512, 1)
              and struct.unpack_from("<ii", cp, CTX["n_threads"]) == (4, 4)
              and struct.unpack_from("<QQ", cp, CTX["cb_eval"]) == (0, 0)
              and struct.unpack_from("<ii", cp, CTX["type_k"]) == (1, 1)
              and struct.unpack_from("<4f", cp, 0x40) == (-1.0, -1.0, -1.0, -1.0))
        if not ok:
            raise WorkerError("The llama.dll defaults differ from the verified layout.")
        self.model_defaults, self.ctx_defaults = mp, cp

    def last_error(self):
        return next((x for x in reversed(self.log) if x), "")


class Capture:
    """Per-layer accumulators fed by the cb_eval callback."""

    def __init__(self, np, gb, n_expert, reap):
        self.np, self.gb, self.n_expert, self.reap = np, gb, n_expert, reap
        self.layers = {}
        self.pending = {}
        self.asked_output = set()   # layers whose expert output was offered in the current decode
        self.gate_first = set()     # layers where the gate scales the expert input (Llama 4)
        self.shape_errors = 0

    def wants(self, name):
        """Called for every graph node in execution order, before it is computed."""
        kind, sep, il = name.rpartition("-")
        if not sep or not il.isdigit() or kind not in WATCH:
            return False
        il = int(il)
        if kind in ROUTER:
            return True
        if not self.reap:
            return False
        if kind in OUTPUT:
            self.asked_output.add(il)
            return il in self.gate_first
        # WEIGHTED: after the expert output it is gate x output, the REAP numerator itself;
        # before it, it is the gated input of a Llama 4 style layer.
        if il not in self.asked_output:
            self.gate_first.add(il)
            return False
        return il not in self.gate_first

    def read(self, t):
        np = self.np
        raw = ctypes.string_at(t, 80)
        typ = struct.unpack_from("<i", raw, TENSOR_TYPE)[0]
        ne = struct.unpack_from("<4q", raw, TENSOR_NE)
        nb = struct.unpack_from("<4Q", raw, TENSOR_NB)
        if typ == GGML_TYPE_F32:
            dt = np.float32
        elif typ == GGML_TYPE_I32:
            dt = np.int32
        else:
            return None, ne
        n = self.gb.ggml_nbytes(t)
        buf = np.empty(n, dtype=np.uint8)
        self.gb.ggml_backend_tensor_get(t, buf.ctypes.data, 0, n)
        arr = np.ndarray(shape=(ne[3], ne[2], ne[1], ne[0]), dtype=dt, buffer=buf,
                         strides=(nb[3], nb[2], nb[1], nb[0]))
        return np.array(arr), ne

    def observe(self, t, name):
        kind, _, il = name.rpartition("-")
        il = int(il)
        arr, ne = self.read(t)
        if arr is None:
            self.shape_errors += 1
            return
        p = self.pending.setdefault(il, {})
        if kind == "ffn_moe_probs":
            if ne[0] == self.n_expert and ne[2] == 1 and ne[3] == 1:
                p["probs"] = arr.reshape(ne[1], ne[0])          # (n_tok, n_expert)
        elif kind == "ffn_moe_topk":
            p["sel"] = arr.reshape(ne[1], ne[0])                # (n_tok, n_used)
        elif kind.startswith("ffn_moe_weights"):
            p["w"] = arr.reshape(-1)                            # last variant wins
            if kind == "ffn_moe_weights_softmax":
                p["probs_are_logits"] = True                    # gpt-oss: ffn_moe_probs held raw logits
        elif kind in OUTPUT or kind == WEIGHTED:
            # (n_embd, n_used, n_tok) -> L2 norms (n_tok, n_used)
            norm = self.np.sqrt(self.np.einsum("tue,tue->tu", arr[0], arr[0], dtype=self.np.float64))
            p["contrib" if kind == WEIGHTED else "norm"] = norm

    def flush(self):
        """Fold the tensors of the last decode into the accumulators."""
        np = self.np
        E = self.n_expert
        for il, p in self.pending.items():
            sel = p.get("sel")
            if sel is None:
                continue
            n_tok, n_used = sel.shape
            if sel.min() < 0 or sel.max() >= E:
                self.shape_errors += 1
                continue
            L = self.layers.setdefault(il, {
                "count": np.zeros(E), "weight": np.zeros(E), "prob": np.zeros(E),
                "reap": np.zeros(E) if self.reap else None, "tokens": 0, "has_prob": False,
                "reap_missing": 0})
            flat = sel.reshape(-1)
            L["count"] += np.bincount(flat, minlength=E)[:E]
            L["tokens"] += n_tok
            w = p.get("w")
            if w is not None and w.size == flat.size:
                w = w.astype(np.float64)
                L["weight"] += np.bincount(flat, weights=w, minlength=E)[:E]
            if self.reap:
                # contribution = ||gate x output||; for gate-first layers the output already is it
                mode = "norm" if il in self.gate_first else "contrib"
                contrib = p.get(mode)
                if L.setdefault("reap_mode", mode) != mode:
                    L["reap_missing"] += n_tok  # the graph order changed mid-run: never mix the two
                elif contrib is not None and contrib.shape == sel.shape:
                    L["reap"] += np.bincount(flat, weights=contrib.reshape(-1), minlength=E)[:E]
                else:
                    L["reap_missing"] += n_tok
            probs = p.get("probs")
            if probs is not None and probs.shape[0] == n_tok:
                probs = probs.astype(np.float64)
                if p.get("probs_are_logits"):
                    probs = np.exp(probs - probs.max(axis=1, keepdims=True))
                    probs /= probs.sum(axis=1, keepdims=True)
                L["prob"] += probs.sum(axis=0)
                L["has_prob"] = True
        self.pending.clear()
        self.asked_output.clear()

    def result(self):
        out = {}
        for il in sorted(self.layers):
            L = self.layers[il]
            # REAP of a layer is only valid if every decode delivered the expert contributions
            reap = L["reap"] is not None and not L["reap_missing"]
            out[str(il)] = {
                "tokens": int(L["tokens"]),
                "count": [int(x) for x in L["count"]],
                "weight": [round(float(x), 6) for x in L["weight"]],
                "reap": [round(float(x), 6) for x in L["reap"]] if reap else None,
                "prob": [round(float(x), 6) for x in L["prob"]] if L["has_prob"] else None,
            }
        return out


def run(job):
    """Keep the verified source open through inference when a fingerprint was provided."""
    expected = gguf_reader.as_fingerprint(job.get("expected_fingerprint"))
    if expected is None:
        return _run(job)
    path = job["model"]
    try:
        try:
            resolved_path = os.path.realpath(path, strict=True)
            source = procutil.open_measurement_source(resolved_path)
        except OSError:
            gguf_reader.check_file_fingerprint(path, expected)
            raise WorkerError("Could not open the model for protected reading. "
                              "Check its permissions and close any program writing to it.") from None
        with source:
            if gguf_reader.file_fingerprint(os.fstat(source.fileno())) != expected:
                raise gguf_reader.SourceChangedError()
            gguf_reader.check_file_fingerprint(path, expected)
            result = _run(dict(job, model=resolved_path))
            gguf_reader.check_file_fingerprint(path, expected)
            return result
    except gguf_reader.SourceChangedError as e:
        raise WorkerError(str(e), code="source_changed") from None


def _run(job):
    try:
        import numpy as np
    except ImportError:
        raise WorkerError("Measurements require NumPy (pip install numpy).") from None

    t_start = time.time()
    lib = Llama(job["dll_dir"])
    ll = lib.ll
    vp = ctypes.c_void_p
    routing = bool(job.get("routing", True))
    want_ppl = bool(job.get("ppl", False))
    reap = routing and bool(job.get("reap", True))
    n_expert = int(job.get("n_expert") or 0)
    n_ctx = int(job.get("n_ctx", 2048))
    n_ubatch = int(job.get("n_ubatch", 512))
    threads = int(job.get("threads") or max(1, os.cpu_count() or 4))
    kl_save, kl_ref_path = job.get("kl_save"), job.get("kl_ref")
    kl_k = int(job.get("kl_k") or KL_TOP)
    if routing and n_expert < 2:
        raise WorkerError("Unknown expert count.")
    if (kl_save or kl_ref_path) and not want_ppl:
        raise WorkerError("Divergence measurement requires perplexity measurement.")

    # ---- model
    PROG = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_float, ctypes.c_void_p)
    last = [-1]

    def on_load(frac, _ud):
        pct = int(frac * 100)
        if pct != last[0] and pct % 5 == 0:
            last[0] = pct
            emit(stage="load", progress=round(float(frac), 3))
        return True
    load_cb = PROG(on_load)
    mp = bytearray(lib.model_defaults)
    struct.pack_into("<Q", mp, MODEL["progress_callback"], ctypes.cast(load_cb, vp).value)
    err = msvc_string()
    emit(stage="load", progress=0.0, build=lib.build)
    t0 = time.time()
    model = ll.llama_model_load_from_file(job["model"].encode("utf-8"), Fat.from_buffer_copy(bytes(mp)),
                                          ctypes.addressof(err))
    if not model:
        raise WorkerError("Could not load the model: " + (read_msvc_string(err) or lib.last_error() or "unknown error"))
    load_seconds = time.time() - t0
    n_layer = ll.llama_model_n_layer(model)
    vocab = ll.llama_model_get_vocab(model)
    n_vocab = ll.llama_vocab_n_tokens(vocab)

    # ---- context with the eval callback
    cap = Capture(np, lib.gb, n_expert, reap) if routing else None
    CB = ctypes.CFUNCTYPE(ctypes.c_bool, vp, ctypes.c_bool, vp)
    failure = []

    def on_eval(t, ask, _ud):
        try:
            name = lib.gb.ggml_get_name(t)
            name = name.decode("utf-8", "replace") if name else ""
            if ask:
                return cap.wants(name)
            cap.observe(t, name)
        except Exception as e:  # never let a Python exception unwind through C
            failure.append(repr(e))
        return True
    eval_cb = CB(on_eval)
    cp = bytearray(lib.ctx_defaults)
    struct.pack_into("<IIII", cp, 0, n_ctx, n_ubatch, n_ubatch, 1)
    struct.pack_into("<ii", cp, CTX["n_threads"], threads, threads)
    if routing:
        struct.pack_into("<Q", cp, CTX["cb_eval"], ctypes.cast(eval_cb, vp).value)
    err2 = msvc_string()
    ctx = ll.llama_init_from_model(model, Fat.from_buffer_copy(bytes(cp)), ctypes.addressof(err2))
    if not ctx:
        ll.llama_model_free(model)
        raise WorkerError("Could not create the model context: " + (read_msvc_string(err2) or lib.last_error() or "unknown error"))
    mem = ll.llama_get_memory(ctx)

    # ---- tokenize
    texts = job["texts"]
    chunks = []
    for ti, text in enumerate(texts):
        data = text.encode("utf-8")
        cap_n = len(data) + 16
        buf = (ctypes.c_int32 * cap_n)()
        n = ll.llama_tokenize(vocab, data, len(data), buf, cap_n, True, False)
        if n < 0:
            cap_n = -n
            buf = (ctypes.c_int32 * cap_n)()
            n = ll.llama_tokenize(vocab, data, len(data), buf, cap_n, True, False)
        toks = list(buf[:max(n, 0)])
        for s in range(0, len(toks), n_ctx):
            piece = toks[s:s + n_ctx]
            if len(piece) >= 2 or (piece and not want_ppl):
                chunks.append((ti, piece))
    total = sum(len(c) for _, c in chunks)
    if not total:
        raise WorkerError("The texts produced no tokens.")
    stream = token_stream_hash(chunks, n_ctx, n_ubatch, n_vocab)
    REF_KEYS = ("ids", "lp", "lpr", "samp", "slp")
    kl_status, ref, saved = None, None, None
    if kl_save:
        kl_status, saved = "saved", {k: [] for k in REF_KEYS}
        # the same draws every time for the same texts: two runs give identical numbers
        rng = np.random.default_rng(int(stream[:16], 16))
    elif kl_ref_path:
        try:
            with np.load(kl_ref_path, allow_pickle=False) as z:
                ref = {k: z[k] for k in REF_KEYS}
                ref["hash"] = str(z["hash"])
        except (OSError, ValueError, KeyError):
            ref = None
        if ref is None:
            kl_status = "missing"
        elif ref["hash"] != stream:
            kl_status, ref = "tokens_differ", None   # another tokenizer or vocabulary: rows do not line up
        else:
            kl_status = "ok"
    emit(stage="run", progress=0.0, tokens=total, chunks=len(chunks))

    # ---- decode
    nll_text = {}
    done = 0
    t_run = time.time()
    ref_row = 0
    kl_text = {}   # text -> [estimate sum, bound sum, agreements, rows, top-k coverage sum]
    use_kl = kl_status in ("saved", "ok")
    blocks = {}    # text -> [[nll, rows, KL estimate, agreements], ...] per BLOCK_ROWS scored rows

    def compare(ti, rows, row_lse):
        """KL bookkeeping for scored rows (raw logits, in scoring order) of text ti. Returns the
        per-row KL estimates and agreements when comparing with a reference, else None."""
        nonlocal ref_row
        ests, agrees = [], []
        for b in range(0, rows.shape[0], KL_BLOCK):
            blk, blse = rows[b:b + KL_BLOCK], row_lse[b:b + KL_BLOCK]
            if saved is not None:
                for k, v in zip(REF_KEYS, reference_rows(np, blk, blse, kl_k, KL_SAMPLES, rng)):
                    saved[k].append(v)
            else:
                m = blk.shape[0]
                if ref_row + m > ref["ids"].shape[0]:
                    raise WorkerError("The divergence reference is shorter than expected.")
                part_ref = tuple(ref[k][ref_row:ref_row + m] for k in REF_KEYS)
                bound, est, agree, cover = kl_rows(np, part_ref, blk, blse)
                ref_row += m
                acc = kl_text.setdefault(ti, [0.0, 0.0, 0, 0, 0.0])
                acc[0] += float(est.sum())
                acc[1] += float(bound.sum())
                acc[2] += int(agree.sum())
                acc[3] += m
                acc[4] += float(cover.sum())
                ests.append(est)
                agrees.append(agree)
        if saved is not None or not ests:
            return None
        return np.concatenate(ests), np.concatenate(agrees)

    def add_rows(ti, nll_rows, kl=None):
        """Adds scored rows (in order) of text ti to its blocks."""
        bl = blocks.setdefault(ti, [])
        i, m = 0, len(nll_rows)
        while i < m:
            if not bl or bl[-1][1] >= BLOCK_ROWS:
                bl.append([0.0, 0, 0.0, 0])
            cur = bl[-1]
            take = min(BLOCK_ROWS - cur[1], m - i)
            cur[0] += float(nll_rows[i:i + take].sum())
            cur[1] += take
            if kl is not None:
                cur[2] += float(kl[0][i:i + take].sum())
                cur[3] += int(kl[1][i:i + take].sum())
            i += take

    for ti, piece in chunks:
        ll.llama_memory_clear(mem, True)
        prev_logp = None  # log-probs predicted by the last token of the previous piece
        prev_raw = None   # the same row as raw logits, with its log-sum-exp (for KL)
        for s in range(0, len(piece), n_ubatch):
            part = piece[s:s + n_ubatch]
            n = len(part)
            tok = (ctypes.c_int32 * n)(*part)
            pos = (ctypes.c_int32 * n)(*range(s, s + n))
            nseq = (ctypes.c_int32 * n)(*([1] * n))
            seq0 = (ctypes.c_int32 * 1)(0)
            seqp = (ctypes.POINTER(ctypes.c_int32) * n)(*([ctypes.cast(seq0, ctypes.POINTER(ctypes.c_int32))] * n))
            # Every token is an output when routing is measured too: llama.cpp computes the last
            # layer only for output tokens, so a single output would starve that layer's routing.
            out = (ctypes.c_int8 * n)(*([1] * n if want_ppl or routing else [0] * (n - 1) + [1]))
            batch = Batch(n, tok, None, pos, nseq, seqp, out)
            r = ll.llama_decode(ctx, batch)
            if failure:
                raise WorkerError("Error reading tensors: " + failure[0])
            if r != 0:
                raise WorkerError(f"Decoding failed (code {r}): " + lib.last_error())
            if cap is not None:
                cap.flush()
            if want_ppl:
                # float32 view of the output buffer; used before the next decode overwrites it
                logits = np.ctypeslib.as_array(ll.llama_get_logits(ctx), shape=(n, n_vocab))
                mx = logits.max(axis=1, keepdims=True)
                lse = mx[:, 0].astype(np.float64) + np.log(np.exp(logits - mx).sum(axis=1, dtype=np.float64))
                if not np.isfinite(lse).all():
                    raise WorkerError("The model produced invalid probabilities (NaN or infinity).")
                tgt = np.array(part, dtype=np.int64)
                acc = nll_text.setdefault(ti, [0.0, 0])
                # negative log-likelihood of every scored row of this ubatch, in scoring order:
                # the previous ubatch's last row predicts this one's first token
                nll_rows = []
                if prev_logp is not None:
                    nll_rows.append(np.array([-prev_logp[tgt[0]]]))
                if n > 1:
                    nll_rows.append(-(logits[np.arange(n - 1), tgt[1:]].astype(np.float64) - lse[:-1]))
                nll_rows = np.concatenate(nll_rows) if nll_rows else np.zeros(0)
                acc[0] += float(nll_rows.sum())
                acc[1] += len(nll_rows)
                kl = None
                if use_kl:
                    # the same scored rows as above, in the same order
                    parts = []
                    if prev_raw is not None:
                        parts.append(compare(ti, prev_raw[0][None, :], np.array([prev_raw[1]])))
                    if n > 1:
                        parts.append(compare(ti, logits[:n - 1], lse[:-1]))
                    prev_raw = (logits[-1].copy(), float(lse[-1]))
                    parts = [x for x in parts if x is not None]
                    if parts:
                        kl = (np.concatenate([x[0] for x in parts]), np.concatenate([x[1] for x in parts]))
                add_rows(ti, nll_rows, kl)
                prev_logp = logits[-1].astype(np.float64) - lse[-1]
            done += n
            el = time.time() - t_run
            emit(stage="run", progress=round(done / total, 4), tokens_done=done, tokens=total,
                 tok_s=round(done / el, 1) if el > 0 else None)

    result = {"ok": True, "build": lib.build, "model": os.path.basename(job["model"]),
              "n_layer": n_layer, "n_vocab": n_vocab, "n_expert": n_expert,
              "tokens": total, "texts": len(texts), "chunks": len(chunks),
              "n_ctx": n_ctx, "threads": threads,
              "load_seconds": round(load_seconds, 1), "seconds": round(time.time() - t_start, 1),
              "run_seconds": round(time.time() - t_run, 1)}
    if cap is not None:
        layers = cap.result()
        if not layers:
            raise WorkerError("No MoE routing was found in the model (missing ffn_moe_topk tensor).")
        result["layers"] = layers
        result["n_used"] = None
        first = next(iter(layers.values()))
        if first["tokens"]:
            result["n_used"] = round(sum(first["count"]) / first["tokens"])
        result["reap"] = reap and all(L["reap"] is not None for L in layers.values())
        result["shape_errors"] = cap.shape_errors
        # layers that saw fewer tokens than the text has (should not happen; the UI warns)
        result["short_layers"] = [int(il) for il, L in layers.items() if L["tokens"] != total]
    if want_ppl:
        nll = sum(v[0] for v in nll_text.values())
        cnt = sum(v[1] for v in nll_text.values())
        per_text = []
        for ti, v in sorted(nll_text.items()):
            row = {"text": ti, "nll": v[0], "n": v[1], "ppl": float(np.exp(v[0] / v[1])) if v[1] else None}
            if ti in kl_text:
                a = kl_text[ti]
                row.update(kl_sum=a[0], kl_bound_sum=a[1], agree=a[2], kl_n=a[3], cover_sum=a[4])
            per_text.append(row)
        result["ppl"] = {"nll": nll, "n": cnt, "ppl": float(np.exp(nll / cnt)) if cnt else None,
                         "per_text": per_text,
                         # [text, nll sum, rows, KL estimate sum, agreements] per block, in order
                         "blocks": [[ti, round(b[0], 6), b[1], round(b[2], 6), b[3]]
                                    for ti in sorted(blocks) for b in blocks[ti]]}
        result["stream_hash"] = stream
    if saved is not None:
        arrays = {k: np.concatenate(v) for k, v in saved.items() if v}
        if not arrays:
            arrays = {"ids": np.zeros((0, kl_k), np.int32), "lp": np.zeros((0, kl_k), np.float32),
                      "lpr": np.zeros(0, np.float32), "samp": np.zeros((0, KL_SAMPLES), np.int32),
                      "slp": np.zeros((0, KL_SAMPLES), np.float32)}
        if arrays["ids"].shape[0] != cnt:
            raise WorkerError("Internal error: divergence and perplexity rows do not match.")
        tmp = kl_save + ".tmp.npz"
        np.savez(tmp, hash=np.array(stream), **arrays)
        os.replace(tmp, kl_save)
        result["kl"] = {"status": "saved", "n": int(arrays["ids"].shape[0]), "k": int(arrays["ids"].shape[1]),
                        "samples": KL_SAMPLES}
    elif kl_ref_path:
        if kl_status == "ok" and ref_row != ref["ids"].shape[0]:
            raise WorkerError("The divergence reference is longer than expected.")
        n_kl = sum(v[3] for v in kl_text.values())
        tot = lambda i: sum(v[i] for v in kl_text.values()) / n_kl if n_kl else None  # noqa: E731
        result["kl"] = {"status": kl_status, "kl": tot(0), "kl_bound": tot(1), "agree": tot(2),
                        "cover": tot(4), "n": n_kl}
    ll.llama_free(ctx)
    ll.llama_model_free(model)
    return result


def main(argv):
    if len(argv) != 3:
        sys.stderr.write(__doc__)
        return 2
    job_path, out_path = argv[1], argv[2]
    try:
        with open(job_path, encoding="utf-8") as f:
            job = json.load(f)
        result = run(job)
    except WorkerError as e:
        result = {"ok": False, "error": str(e)}
        if e.code is not None:
            result["code"] = e.code
    except Exception as e:  # unexpected: keep the type, the server logs the traceback text
        import traceback
        result = {"ok": False, "error": f"Unexpected measurement worker error: {e.__class__.__name__}",
                  "traceback": traceback.format_exc()}
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    os.replace(tmp, out_path)
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
