"""Read llama.cpp importance-matrix (imatrix) files: per-layer, per-expert routed-token counts.

GGUF imatrix layout (llama.cpp tools/imatrix/imatrix.cpp, save_imatrix): general.type = "imatrix",
imatrix.datasets [str], imatrix.chunk_count u32, imatrix.chunk_size u32. Every observed weight W
has two F32 tensors, "W.in_sum2" and "W.counts" (newer builds add "W.in_sum" and "W.stats", which
are ignored here). For an expert weight (used through MUL_MAT_ID) counts is [1, E]: the number of
token rows routed to each expert; in_sum2 is [n_in, E]: per input dim the sum of squared
activations over those rows, expert e's n_in floats contiguous.

Only the header, one counts tensor per layer and (act=True) the ffn_down_exps in_sum2 are read:
local files with seek + read, URLs with HTTP Range requests. Every read has a finite byte budget
that the header cannot raise: the header itself (HEADER_MAX_BYTES for URLs), at most
COUNT_MAX_BYTES of counts and ACT_MAX_BYTES of in_sum2 (HARD_MAX in all, or a smaller max_bytes),
and the header must describe a plausible llama.cpp file (at most MAX_EXPERTS experts and
MAX_LAYERS expert layers, unique tensor names, tensor data at the running padded offsets as
ggml's GGUF loader requires, so no two tensors share bytes). remote.fetch_range never reads
more than it asked for. The legacy .dat format keeps no per-expert counts, so it is rejected
with a clear message.
Stdlib only, Python >= 3.10 (the headless CLI uses it too, with gguf_reader and remote).
"""
import http.client
import math
import os
import queue
import re
import struct
import threading
import time
import urllib.error
import urllib.request

from . import gguf_reader, remote

FORMAT = "gguf-imatrix"
# Counts of gate / up / down are identical; down is preferred because its in_sum2 is the
# expert-internal activation (the "act" metric).
KIND_ORDER = ("ffn_down_exps", "ffn_gate_exps", "ffn_up_exps", "ffn_gate_up_exps")
ACT_KIND = "ffn_down_exps"
HEADER_CHUNK = 256 << 10        # Range request size while parsing a remote header
HEADER_MAX_BYTES = 4 << 20      # remote header budget (the GLM-5.3 header is 141 KB)
MAX_EXPERTS = 1024              # llama.cpp LLAMA_MAX_EXPERTS (src/llama-hparams.h)
MAX_LAYERS = 512                # llama.cpp LLAMA_MAX_LAYERS: expert layer indices stay below it
COUNT_MAX_BYTES = 4 << 20       # counts bytes of all layers (a valid file needs <= 1024*512*4 = 2 MiB)
ACT_MAX_BYTES = 512 << 20       # refuse act reads above this many in_sum2 bytes
HARD_MAX = HEADER_MAX_BYTES + COUNT_MAX_BYTES + ACT_MAX_BYTES   # default byte budget of read()
PART_BYTES = 4 << 20            # in_sum2 is read in expert-aligned parts of at most this size
WORKERS = 6                     # parallel Range requests (daemon threads)
RETRY_DELAY = 0.5               # seconds before the one retry of a transient network error
HF_HOSTS = ("huggingface.co", "hf.co")   # Hugging Face and its CDNs (*.hf.co, e.g. cas-bridge.xethub.hf.co)
_EXP_RE = re.compile(r"^blk\.(\d+)\.(\w*_exps)\.weight\.(counts|in_sum2)$", re.ASCII)
_IMATRIX_SUFFIXES = (".in_sum2", ".counts", ".in_sum", ".stats")
_LEGACY_NAME_MAX = 4096
_LEGACY_PROBE = 8 + _LEGACY_NAME_MAX

LEGACY_MSG = ("Legacy imatrix (.dat) files lack per-expert token counts. "
              "Regenerate the file as GGUF (the default output of llama-imatrix).")
NO_PER_EXPERT_MSG = ("The imatrix has no per-expert token counts. It may have been converted from a legacy "
                     ".dat file. Regenerate it with llama-imatrix.")


class ImatrixError(ValueError):
    """Unusable imatrix file or failed read. The message is suitable for display."""


class ImatrixCancelled(ImatrixError):
    def __init__(self):
        super().__init__("Imatrix read cancelled.")


class _Stopped(Exception):
    """A worker gave up because the read was stopped (its result is never used)."""


class _DownloadLinkExpired(Exception):
    """The signed redirect must be resolved again before starting a new read."""


def _is_url(source):
    return isinstance(source, str) and source[:8].lower().startswith(("http://", "https://"))


def _check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise ImatrixCancelled()


def _mib(n):
    return f"{n / (1 << 20):.1f}"


def _check_read_size(need, cap):
    if need > cap:
        raise ImatrixError(f"Reading the imatrix requires {_mib(need)} MiB, the limit is {_mib(cap)} MiB")


def _transient(e):
    """Network errors worth one retry (timeouts, resets, 408/429/5xx)."""
    if isinstance(e, urllib.error.HTTPError):
        return e.code in (408, 429) or e.code >= 500
    return isinstance(e, (OSError, http.client.HTTPException))


def _net_error(e):
    if isinstance(e, ImatrixError):
        return e
    if isinstance(e, urllib.error.HTTPError):
        return ImatrixError(f"Could not download the imatrix (HTTP {e.code})")
    if isinstance(e, remote.RangeNotSupported):
        return ImatrixError(str(e))
    return ImatrixError(f"Could not download the imatrix (network error: {type(e).__name__})")


def _final_url(url):
    """(URL after redirects, bytes read) found with a 1-byte Range request, or (url, 0).

    Hugging Face answers every resolve/ request with a slow redirect to its CDN (~2 s vs ~0.15 s
    per Range request in practice), so the Range requests go to the final URL directly. The
    resolved URL is kept only when it is http(s) and an https URL stayed https; otherwise the
    original URL is returned (its Range requests then refuse the downgrade themselves).
    """
    req = urllib.request.Request(url, headers={"User-Agent": remote.UA, "Range": "bytes=0-0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            if resp.status != 206:
                return url, 0     # the normal path reports a server without Range support
            final = resp.geturl()
            n = len(resp.read(2))
    except Exception:
        return url, 0
    if not _is_url(final) or remote.redirect_problem(url, final) is not None:
        return url, n
    return final, n


def looks_legacy(head):
    """True when bytes look like the start of a legacy .dat imatrix (save_imatrix_legacy):
    int32 n_entries, int32 name length, then the first tensor name."""
    if len(head) < 9:
        return False
    n_entries, name_len = struct.unpack_from("<ii", head)
    if not (1 <= n_entries <= 1 << 20 and 1 <= name_len <= _LEGACY_NAME_MAX) or len(head) < 8 + name_len:
        return False
    try:
        name = head[8:8 + name_len].decode("ascii")
    except UnicodeDecodeError:
        return False
    return name.isprintable() and "." in name and " " not in name


def _not_gguf(head):
    if looks_legacy(head):
        raise ImatrixError(LEGACY_MSG)
    raise ImatrixError("Expected an imatrix file (GGUF or legacy .dat format)")


# ---------------------------------------------------------------- sources

class _Local:
    def __init__(self, path):
        self.path = path
        try:
            self.f = open(path, "rb")
        except OSError as e:
            raise ImatrixError(f"Could not open the imatrix file: {path}") from e
        st = os.fstat(self.f.fileno())
        self.fingerprint = gguf_reader.file_fingerprint(st)
        self.size = st.st_size
        self.bytes_read = 0
        self.budget = None

    def check_data_budget(self, size, cap):
        self.budget = self.bytes_read + size
        _check_read_size(self.budget, cap)

    def header(self, cancel):
        head = self.f.read(4)
        if head != b"GGUF":
            self.f.seek(0)
            _not_gguf(self.f.read(_LEGACY_PROBE))
        self.f.seek(0)
        try:
            h = gguf_reader.parse(self.f, self.size)
        except gguf_reader.GGUFError as e:
            raise ImatrixError(str(e)) from e
        self.bytes_read += h["header_bytes"]
        return h

    def read_many(self, tasks, cancel, handle):
        for key, off, n in tasks:
            _check_cancel(cancel)
            if self.budget is not None and self.bytes_read + n > self.budget:
                raise ImatrixError("The imatrix read exceeded its byte limit")
            self.f.seek(off)
            data = self.f.read(n)
            if len(data) != n:
                raise ImatrixError("Invalid imatrix: unexpected end of file")
            self.bytes_read += n
            handle(key, data)

    def finish(self):
        if gguf_reader.file_fingerprint(os.fstat(self.f.fileno())) != self.fingerprint:
            raise ImatrixError("The imatrix file changed while being read")

    def close(self):
        self.f.close()


class _HeaderReader(remote.HttpRangeReader):
    """HttpRangeReader that checks cancel before every chunk it fetches."""

    def __init__(self, url, cancel, **kw):
        super().__init__(url, **kw)
        self.cancel = cancel

    def _get(self, idx):
        if idx not in self._cache:
            _check_cancel(self.cancel)
        return super()._get(idx)


class _DownloadLimits:
    """Share the download budget and parallel request slots across attempts."""

    def __init__(self, limit):
        self.limit = limit
        self.slots = threading.BoundedSemaphore(WORKERS)
        self._read = 0
        self._reserved = 0
        self._lock = threading.Lock()

    @property
    def bytes_read(self):
        with self._lock:
            return self._read

    def remaining(self):
        with self._lock:
            return self.limit - self._read - self._reserved

    def reserve(self, size, stop=None):
        with self._lock:
            if stop is not None and stop.is_set():
                raise _Stopped()
            if self._read + self._reserved + size > self.limit:
                raise ImatrixError("The imatrix read exceeded its download limit")
            self._reserved += size

    def complete(self, reserved, received):
        with self._lock:
            self._reserved -= reserved
            self._read += received


class _Remote:
    def __init__(self, url, budget, hosts=None, *, refreshing=False):
        self.url = url
        self.data_url = url     # the redirect target once resolved
        self.refreshing = refreshing
        self.size = None
        self.download = budget
        self.hosts = None if hosts is None else tuple(hosts)
        self._fetch_kw = {} if self.hosts is None else {"hosts": self.hosts}

    @property
    def bytes_read(self):
        return self.download.bytes_read

    def check_data_budget(self, size, cap):
        _check_read_size(cap - self.download.remaining() + size, cap)

    def _link_expired(self, e):
        return (self.data_url != self.url and isinstance(e, urllib.error.HTTPError)
                and e.code in (401, 403, 404, 410))

    def header(self, cancel):
        if self.hosts is not None:
            problem = remote.redirect_problem(self.url, self.url, self.hosts)
            if problem:
                raise ImatrixError(f"The imatrix can only be downloaded from these hosts: {', '.join(self.hosts)}")
        self.download.reserve(2)  # the 1-byte probe reads at most two bytes to detect an oversized response
        n = 0
        try:
            self.data_url, n = _final_url(self.url)
        finally:
            self.download.complete(2, n)
        if self.refreshing and self.data_url == self.url:
            raise ImatrixError("The imatrix download link expired and could not be refreshed")
        if self.data_url != self.url and self.hosts is not None:
            problem = remote.redirect_problem(self.url, self.data_url, self.hosts)
            if problem:
                raise ImatrixError(problem)
        _check_cancel(cancel)
        remaining = self.download.remaining()
        header_budget = min(HEADER_MAX_BYTES, remaining)
        self.download.reserve(header_budget)
        rd = _HeaderReader(self.data_url, cancel, chunk=HEADER_CHUNK,
                           max_chunks=max(1, -(-header_budget // HEADER_CHUNK)),
                           max_bytes=header_budget, hosts=self.hosts)
        try:
            for attempt in (0, 1):
                try:
                    rd.seek(0)
                    if rd.read(4) != b"GGUF":
                        rd.seek(0)
                        _not_gguf(rd.read(_LEGACY_PROBE))
                    if rd.size is None:
                        raise ImatrixError("The server did not report the imatrix file size")
                    rd.seek(0)
                    h = gguf_reader.parse(rd)
                    break
                except ImatrixError:
                    raise
                except remote.BudgetExceeded as e:
                    if self.refreshing and remaining < HEADER_MAX_BYTES:
                        raise ImatrixError("The remaining download limit is too small to restart the imatrix read") from e
                    raise ImatrixError(f"The imatrix header exceeds the {_mib(header_budget)} MiB limit. "
                                       "Check that the file is an imatrix.") from e
                except gguf_reader.GGUFError as e:
                    raise ImatrixError(str(e)) from e
                except Exception as e:
                    if self._link_expired(e):
                        raise _DownloadLinkExpired() from e
                    if attempt or not _transient(e):
                        raise _net_error(e) from e
                    if cancel is None:
                        time.sleep(RETRY_DELAY)
                    elif cancel.wait(RETRY_DELAY):
                        raise ImatrixCancelled() from None
        finally:
            self.download.complete(header_budget, rd.bytes_fetched)
            rd.close()
        self.size = rd.size
        return h

    def _fetch(self, off, n, stop):
        """Read bytes [off, off + n), retrying one transient error on the same URL."""
        retried = False
        while True:
            self.download.reserve(n, stop)
            try:
                data, total = remote.fetch_range(self.data_url, off, off + n - 1, **self._fetch_kw)
            except Exception as e:
                self.download.complete(n, 0)
                if self._link_expired(e):
                    stop.set()
                    raise _DownloadLinkExpired() from e
                if retried or not _transient(e):
                    raise _net_error(e) from e
                retried = True
                if stop.wait(RETRY_DELAY):
                    raise _Stopped() from None
                continue
            self.download.complete(n, len(data))
            if total is not None and total != self.size:
                raise ImatrixError("The imatrix file changed while being read")
            if len(data) != n:
                raise ImatrixError(f"Invalid server response: received {len(data)} bytes, expected {n}")
            return data

    def read_many(self, tasks, cancel, handle):
        """Fetch tasks on up to WORKERS daemon threads, handing results to handle() here.

        On cancel or an error the workers are told to stop and this attempt returns at once. A request
        already running ends on its own (remote.fetch_range has a deadline), and as daemon threads
        the workers never keep the interpreter from exiting."""
        if not tasks:
            return
        stop = threading.Event()
        todo, results = queue.SimpleQueue(), queue.SimpleQueue()
        for t in tasks:
            todo.put(t)

        def worker():
            while not stop.is_set():
                try:
                    key, off, n = todo.get_nowait()
                except queue.Empty:
                    return
                try:
                    with self.download.slots:
                        data = self._fetch(off, n, stop)
                    results.put((key, data, None))
                except _Stopped:
                    return
                except BaseException as e:     # handed to the reading thread
                    results.put((key, None, e))
                    return

        for _ in range(min(WORKERS, len(tasks))):
            threading.Thread(target=worker, name="imatrix-range", daemon=True).start()
        try:
            for _ in range(len(tasks)):
                while True:
                    _check_cancel(cancel)
                    try:
                        key, data, err = results.get(timeout=0.25)
                        break
                    except queue.Empty:
                        continue
                if err is not None:
                    raise err
                handle(key, data)
        finally:
            stop.set()

    def finish(self):
        pass

    def close(self):
        pass


# ---------------------------------------------------------------- header checks

def _check_type(meta, tensors):
    t = meta.get("general.type")
    if t is not None:
        if t != "imatrix":
            raise ImatrixError(f"This GGUF is not an imatrix file (general.type: {t!r})")
        return
    # Older or foreign writers: accept only W.in_sum2 / W.counts pairs (plus .in_sum / .stats).
    pairs = {}
    for ten in tensors:
        name = ten["name"]
        suffix = next((s for s in _IMATRIX_SUFFIXES if name.endswith(s)), None)
        if suffix is None or ten["dtype"] != "F32":
            raise ImatrixError("This GGUF is not an imatrix file (missing general.type and paired .in_sum2/.counts tensors)")
        if suffix in (".in_sum2", ".counts"):
            pairs.setdefault(name[:-len(suffix)], set()).add(suffix)
    if not pairs or any(len(v) != 2 for v in pairs.values()):
        raise ImatrixError("This GGUF is not an imatrix file (missing general.type and paired .in_sum2/.counts tensors)")


def _check_f32(t):
    if t["dtype"] != "F32":
        raise ImatrixError(f"Invalid imatrix: tensor {t['name']} has type {t['dtype']}, expected F32")


def _check_range(t, file_size):
    if not gguf_reader.tensor_range_fits(t["offset"], t["nbytes"], file_size) or t["nbytes"] != 4 * t["numel"]:
        raise ImatrixError(f"Invalid imatrix: the byte range for tensor {t['name']} extends past the end of the file")


def _check_in_sum2(t, n_experts, file_size):
    _check_f32(t)
    shape = t["shape"]
    if len(shape) != 2 or shape[0] < 1:
        raise ImatrixError(f"Invalid imatrix: tensor {t['name']} has shape {shape}, expected [n_in, {n_experts}]")
    if shape[1] != n_experts:
        raise ImatrixError(f"Invalid imatrix: tensor {t['name']} has an expert count of {shape[1]}, but the "
                           f"token counts cover {n_experts} experts")
    _check_range(t, file_size)


def _meta_int(v):
    return v if type(v) is int else None


def _check_layout(h):
    """llama.cpp's GGUF rules (ggml gguf.cpp): unique tensor names, and each tensor's data offset
    equals the running sum of the padded sizes of the tensors before it (in info order), so the
    data is aligned and no two tensors overlap or share bytes."""
    align = h.get("alignment") or 32
    seen, expect = set(), 0
    for t in h["tensors"]:
        name = t["name"]
        if name in seen:
            raise ImatrixError(f"Invalid imatrix: duplicate tensor name {name}")
        seen.add(name)
        rel, nb = t.get("rel_offset"), t.get("nbytes")
        if rel != expect or type(nb) is not int:
            raise ImatrixError(f"Invalid imatrix: tensor {name} has offset {rel}, expected {expect} "
                               "(overlapping or misaligned tensor data)")
        expect += (nb + align - 1) // align * align


def _plan(h, file_size, act=False, act_layers=None):
    """Pick the tensors to read from a parsed imatrix header.

    Returns {"n_experts", "layers": {layer: {"kind", "counts": tensor, "down": tensor|None,
    "act": bool}}, "count_bytes", "act_bytes"}. Raises ImatrixError on a non-imatrix or
    malformed header (also: more than MAX_EXPERTS experts, an expert layer index of MAX_LAYERS
    or more, counts above COUNT_MAX_BYTES, duplicate names, misplaced tensor data). Reads nothing.
    """
    meta, tensors = h["metadata"], h["tensors"]
    _check_type(meta, tensors)
    found = {}
    for t in tensors:
        m = _EXP_RE.match(t["name"])
        if m:
            il = int(m.group(1))
            if il >= MAX_LAYERS:
                raise ImatrixError(f"Invalid imatrix: implausible layer index ({str(il)[:12]}). "
                                   f"llama.cpp supports at most {MAX_LAYERS} layers")
            found.setdefault(il, {}).setdefault(m.group(2), {})[m.group(3)] = t
    if not found:
        raise ImatrixError("The imatrix has no expert (MoE) data")
    if len(found) > MAX_LAYERS:      # cannot happen with indices below MAX_LAYERS; kept as a guard
        raise ImatrixError(f"Invalid imatrix: {len(found)} expert layers, at most {MAX_LAYERS} supported")
    _check_layout(h)
    try:
        want = None if act_layers is None else {int(x) for x in act_layers}
    except (TypeError, ValueError):
        raise ImatrixError("Invalid layer index in act_layers") from None
    read_act = bool(act) or act_layers is not None
    n_exp = None
    layers = {}
    for il in sorted(found):
        kinds = found[il]
        with_counts = [k for k in KIND_ORDER if "counts" in kinds.get(k, {})]
        with_counts += sorted(k for k in kinds if k not in KIND_ORDER and "counts" in kinds[k])
        if not with_counts:
            continue
        kind = with_counts[0]
        c = kinds[kind]["counts"]
        _check_f32(c)
        n = c["numel"]
        if n <= 1:
            raise ImatrixError(NO_PER_EXPERT_MSG)
        if n > MAX_EXPERTS:
            raise ImatrixError(f"Invalid imatrix: implausible expert count ({n}, layer {il}). "
                               f"llama.cpp supports at most {MAX_EXPERTS} experts")
        if c["shape"] not in ([1, n], [n]):
            raise ImatrixError(f"Invalid imatrix: tensor {c['name']} has shape {c['shape']}, expected [1, E] or [E]")
        if n_exp is None:
            n_exp = n
        elif n != n_exp:
            raise ImatrixError(f"Invalid imatrix: expert counts differ between layers ({n_exp} and {n}, layer {il})")
        _check_range(c, file_size)
        for k in sorted({kind, ACT_KIND}):
            s = kinds.get(k, {}).get("in_sum2")
            if s is not None:
                _check_in_sum2(s, n_exp, file_size)
        down = kinds.get(ACT_KIND, {}).get("in_sum2")
        layers[il] = {"kind": kind, "counts": c, "down": down,
                      "act": bool(read_act and down is not None and (want is None or il in want))}
    if not layers:
        raise ImatrixError("The imatrix has no per-expert token counts")
    count_bytes = sum(L["counts"]["nbytes"] for L in layers.values())
    if count_bytes > COUNT_MAX_BYTES:
        raise ImatrixError(f"Invalid imatrix: reading token counts requires {_mib(count_bytes)} MiB, "
                           f"the limit is {_mib(COUNT_MAX_BYTES)} MiB")
    return {"n_experts": n_exp, "layers": layers, "count_bytes": count_bytes,
            "act_bytes": sum(L["down"]["nbytes"] for L in layers.values() if L["act"])}


def _tasks(plan):
    """[(key, offset, nbytes)]: counts first, then expert-aligned in_sum2 parts."""
    out = [(("count", il), L["counts"]["offset"], L["counts"]["nbytes"]) for il, L in plan["layers"].items()]
    n_exp = plan["n_experts"]
    for il, L in plan["layers"].items():
        if not L["act"]:
            continue
        row = L["down"]["shape"][0] * 4
        per = max(1, PART_BYTES // row)
        for e0 in range(0, n_exp, per):
            k = min(per, n_exp - e0)
            out.append((("act", il, e0, k), L["down"]["offset"] + e0 * row, k * row))
    return out


def _decode_counts(name, data):
    vals = struct.unpack(f"<{len(data) // 4}f", data)
    for v in vals:
        if not (math.isfinite(v) and v >= 0):
            raise ImatrixError(f"Invalid imatrix: tensor {name} contains invalid (negative or non-finite) token counts")
    return list(vals)


def _expert_sums(name, data, k, n_in):
    vals = struct.unpack(f"<{k * n_in}f", data)
    out = []
    for i in range(k):
        try:
            s = math.fsum(vals[i * n_in:(i + 1) * n_in])
        except (ValueError, OverflowError):
            s = math.nan
        if not (math.isfinite(s) and s >= 0):
            raise ImatrixError(f"Invalid imatrix: tensor {name} contains an invalid (negative or non-finite) value")
        out.append(s)
    return out


# ---------------------------------------------------------------- public API

def read(source, *, act=False, act_layers=None, progress=None, cancel=None, max_bytes=None,
         expect_experts=None, hosts=None):
    """Read per-expert routed-token counts (and optionally activations) from a GGUF imatrix.

    source: local path or http(s) URL (HTTP Range reads, header + counts only by default).
    act=True also sums each expert's ffn_down_exps in_sum2 floats ("act"); act_layers limits
    that to the given layer indices (and implies act). progress(msg, frac) is optional; cancel is
    an optional threading.Event checked between reads (and between header chunks). max_bytes caps
    all bytes read (header included); without it the cap is HARD_MAX. Before reading tensors,
    each attempt checks that the remaining budget covers them. A signed link can be refreshed once,
    starting a new read within the same download budget. expect_experts: the model's expert count;
    a different one is refused right after the header, before any counts are read. hosts: for a
    URL, the allowed hosts (or their subdomains) of the URL and of every redirect target, e.g.
    HF_HOSTS. An https URL redirected to plain http is always refused.
    Raises ImatrixError, ImatrixCancelled on cancel.
    """
    say = progress or (lambda msg, frac: None)
    _check_cancel(cancel)
    try:
        want_e = None if expect_experts is None else int(expect_experts)
    except (TypeError, ValueError):
        raise ImatrixError(f"Invalid expert count: {expect_experts!r}") from None
    if act_layers is not None:
        try:
            act_layers = tuple(act_layers)
        except TypeError:
            raise ImatrixError("Invalid layer index in act_layers") from None
    cap = HARD_MAX if max_bytes is None else min(max_bytes, HARD_MAX)
    options = dict(cap=cap, act=act, act_layers=act_layers, want_e=want_e, say=say, cancel=cancel)
    if not _is_url(source):
        return _read_once(_Local(os.fspath(source)), source, **options)

    hosts = None if hosts is None else tuple(hosts)
    budget = _DownloadLimits(cap)
    try:
        return _read_once(_Remote(source, budget, hosts), source, **options)
    except _DownloadLinkExpired:
        _check_cancel(cancel)
        say("Imatrix download link expired. Restarting the read.", 0.0)
    try:
        return _read_once(_Remote(source, budget, hosts, refreshing=True), source, **options)
    except _DownloadLinkExpired:
        raise ImatrixError("The imatrix download link expired again. Try the import again.") from None


def _read_once(src, source, *, cap, act, act_layers, want_e, say, cancel):
    try:
        _check_cancel(cancel)
        say("Reading the imatrix header", 0.0)
        h = src.header(cancel)
        _check_cancel(cancel)
        plan = _plan(h, src.size, act=act, act_layers=act_layers)
        if want_e is not None and plan["n_experts"] != want_e:
            raise ImatrixError(f"The imatrix describes {plan['n_experts']} experts per layer, "
                               f"but the model has {want_e}")
        if plan["act_bytes"] > ACT_MAX_BYTES:
            raise ImatrixError(f"Reading activation data (act) requires {_mib(plan['act_bytes'])} MiB, "
                               f"the limit is {_mib(ACT_MAX_BYTES)} MiB")
        src.check_data_budget(plan["count_bytes"] + plan["act_bytes"], cap)
        tasks = _tasks(plan)
        n_exp = plan["n_experts"]
        counts, acts = {}, {il: [0.0] * n_exp for il, L in plan["layers"].items() if L["act"]}
        total = sum(n for _, _, n in tasks) or 1
        done = [0, 0]

        def handle(key, data):
            L = plan["layers"][key[1]]
            if key[0] == "count":
                counts[key[1]] = _decode_counts(L["counts"]["name"], data)
            else:
                _, il, e0, k = key
                acts[il][e0:e0 + k] = _expert_sums(L["down"]["name"], data, k, L["down"]["shape"][0])
            done[0] += 1
            done[1] += len(data)
            say(f"Reading the imatrix: {done[0]}/{len(tasks)}", 0.05 + 0.95 * done[1] / total)

        say("Reading the imatrix", 0.05)
        src.read_many(tasks, cancel, handle)
        src.finish()
    finally:
        src.close()
    layers = {}
    for il in sorted(counts):
        d = {"count": counts[il]}
        if il in acts:
            d["act"] = acts[il]
        layers[str(il)] = d
    ds = h["metadata"].get("imatrix.datasets")
    return {
        "format": FORMAT,
        "datasets": [x for x in ds if isinstance(x, str)] if isinstance(ds, list) else [],
        "chunk_count": _meta_int(h["metadata"].get("imatrix.chunk_count")),
        "chunk_size": _meta_int(h["metadata"].get("imatrix.chunk_size")),
        "n_experts": n_exp,
        "layers": layers,
        "rows": int(round(max(math.fsum(L["count"]) for L in layers.values()))),
        "bytes_read": src.bytes_read,
        "file_size": src.size,
        "source": source if isinstance(source, str) else os.fspath(source),
    }


def to_measure_result(imx, top_k=None):
    """A routing-measurement-shaped dict from read()'s result.

    Per-layer dicts have "count" and optional "act" only (no "weight", "prob" or "reap").
    tokens = rows / top_k (every token is routed to top_k experts), None without top_k.
    """
    if top_k is not None and (type(top_k) is not int or top_k < 0):
        raise ImatrixError(f"Invalid active expert count (top_k): {top_k!r}")
    layers = {}
    for il, L in imx["layers"].items():
        d = {"count": list(L["count"])}
        if L.get("act") is not None:
            d["act"] = list(L["act"])
        layers[str(il)] = d
    rows = imx.get("rows") or 0
    return {
        "layers": layers,
        "tokens": round(rows / top_k) if top_k else None,
        "n_expert": imx.get("n_experts"),
        "n_used": top_k or None,
        "source": "imatrix",
        "imatrix": {"datasets": list(imx.get("datasets") or []), "chunk_count": imx.get("chunk_count"),
                    "chunk_size": imx.get("chunk_size"), "source": imx.get("source")},
    }


def check_model(imx, n_experts, expert_layers):
    """Compare an imatrix with a model's expert layers.

    expert_layers: iterable of layer indices, or {layer index: expert count} (layers with a
    falsy count are ignored). Returns {"missing": [model expert layers without imatrix data,
    e.g. NextN], "extra": [imatrix layers the model has no experts in]}, both sorted ints.
    Raises ImatrixError when the expert count differs.
    """
    have_e = imx.get("n_experts")
    try:
        n = int(n_experts)
    except (TypeError, ValueError):
        n = None
    if n != have_e:
        raise ImatrixError(f"The imatrix describes {have_e} experts per layer, but the model has {n_experts}")
    if isinstance(expert_layers, dict):
        model = set()
        for il, k in expert_layers.items():
            if not k:
                continue
            if int(k) != have_e:
                raise ImatrixError(f"The imatrix describes {have_e} experts per layer, but model layer {il} has {k}")
            model.add(int(il))
    else:
        model = {int(il) for il in expert_layers}
    have = {int(il) for il in imx["layers"]}
    return {"missing": sorted(model - have), "extra": sorted(have - model)}
