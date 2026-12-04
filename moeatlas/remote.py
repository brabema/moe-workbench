"""HTTP helpers: JSON fetch with disk cache and a seekable HTTP Range reader.

Only Range requests are used for large files. If a server ignores the Range
header (status 200 instead of 206), we abort instead of downloading the file.
fetch_range never reads more than the requested length (+1 byte to detect an
oversize body), checks Content-Range against the request and gives up after an
overall deadline, so a hostile or broken server cannot make it buffer an
unbounded body or trickle forever. An https request that is redirected to plain
http is refused. HttpRangeReader also has a hard byte budget, so a corrupt or
hostile header can never make us download a whole weight file.
"""
import hashlib
import http.client
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

UA = "moeatlas/0.1 (+https://github.com/brabema/moe-workbench)"
HF = "https://huggingface.co"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(ROOT, "cache")

# Serializes cache writes inside this process, so two jobs writing the same
# cache file cannot interleave in the shared ".tmp" file.
_WRITE_LOCK = threading.Lock()


# fetch_range limits (module globals so tests can shorten them)
RANGE_TIMEOUT = 60          # socket timeout of one Range request (seconds, per blocking read)
RANGE_DEADLINE = 120.0      # overall time limit of one Range request (seconds) ...
RANGE_MIN_RATE = 16 << 10   # ... plus requested bytes / this rate (bytes per second)
RANGE_PIECE = 1 << 20       # bytes asked from the socket per read
_CONTENT_RANGE = re.compile(r"\s*bytes\s+(\d+)-(\d+)/(\d+|\*)\s*", re.ASCII | re.IGNORECASE)


class RangeNotSupported(RuntimeError):
    pass


class BadRangeResponse(RangeNotSupported):
    """A 206 answer that does not match the request (range, length, redirect target)."""


class BudgetExceeded(Exception):
    """Raised when a range reader would fetch more than its byte budget."""


def _open(url, headers=None, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def host_allowed(host, hosts):
    """True when host is one of hosts or a subdomain of one (case-insensitive)."""
    host = (host or "").lower().rstrip(".")
    return bool(host) and any(host == h or host.endswith("." + h) for h in (x.lower() for x in hosts))


def redirect_problem(url, final, hosts=None):
    """Why the redirect target `final` of `url` must not be used, or None.

    An https URL must stay https; with hosts given, the target host must be one of them
    (or a subdomain)."""
    if url[:8].lower() == "https://" and final[:8].lower() != "https://":
        return f"The server redirected to an unencrypted HTTP address: {url}"
    if hosts is not None:
        host = urllib.parse.urlsplit(final).hostname
        if not host_allowed(host, hosts):
            return f"The server redirected to a disallowed address ({host or '?'}): {url}"
    return None


def _content_range(cr, start, end, url):
    """(last byte, total or None) of a Content-Range header that answers bytes=start-end.

    The start must match; the end must match too, or be the last byte of the file when the
    server clamped the request at EOF."""
    m = _CONTENT_RANGE.fullmatch(cr or "")
    if m is None:
        raise BadRangeResponse(f"Invalid server response (Content-Range: {str(cr)[:60]!r}): {url}")
    a, b = int(m.group(1)), int(m.group(2))
    total = None if m.group(3) == "*" else int(m.group(3))
    clamped = total is not None and b < end and b == total - 1
    if a != start or b < a or (total is not None and b >= total) or not (b == end or clamped):
        raise BadRangeResponse(f"The server sent range {a}-{b} for a request for {start}-{end}: {url}")
    return b, total


def fetch_range(url, start, end, *, hosts=None):
    """Return bytes [start, end] inclusive and the total file size (or None).

    The answer must be a 206 whose Content-Range starts at `start` and ends at `end` (or at
    the last byte of a shorter file); its body is read in pieces, never more than the
    requested length + 1 byte, within RANGE_DEADLINE + length / RANGE_MIN_RATE seconds.
    hosts: optional allowed host names for the (redirected) final URL. Raises
    RangeNotSupported (BadRangeResponse for a mismatching or oversize answer), TimeoutError
    on the deadline, http.client.IncompleteRead for a body cut short, urllib errors as they
    come.
    """
    want = end - start + 1
    if start < 0 or want < 1:
        raise ValueError(f"Invalid range: {start}-{end}")
    deadline = time.monotonic() + RANGE_DEADLINE + want / RANGE_MIN_RATE
    with _open(url, {"Range": f"bytes={start}-{end}"}, timeout=RANGE_TIMEOUT) as resp:
        if resp.status != 206:
            raise RangeNotSupported(f"The server does not support partial downloads (Range): {url}")
        final = resp.geturl() if hasattr(resp, "geturl") else url
        problem = redirect_problem(url, final or url, hosts)
        if problem:
            raise BadRangeResponse(problem)
        last, total = _content_range(resp.headers.get("Content-Range"), start, end, url)
        expect = last - start + 1
        cl = (resp.headers.get("Content-Length") or "").strip()
        if cl.isdigit() and int(cl) > expect:
            raise BadRangeResponse(f"Invalid server response: it would send {cl} bytes, but {expect} were requested: {url}")
        read = getattr(resp, "read1", None) or resp.read
        buf = bytearray()
        while len(buf) <= expect:
            piece = read(min(RANGE_PIECE, expect + 1 - len(buf)))
            if not piece:
                break
            buf += piece
            if len(buf) <= expect and time.monotonic() > deadline:
                raise TimeoutError(f"The partial download timed out ({len(buf)}/{expect} bytes): {url}")
        if len(buf) > expect:
            raise BadRangeResponse(f"Invalid server response: received more than the requested {expect} bytes: {url}")
        if len(buf) < expect:     # the connection ended early: a network error (worth a retry)
            raise http.client.IncompleteRead(bytes(buf), expect - len(buf))
        return bytes(buf), total


def cache_path(*parts):
    key = hashlib.sha1("|".join(parts).encode()).hexdigest()[:20]
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, key + ".json")


def read_json_cache(path):
    """Load a JSON cache file. Missing/unreadable -> None; corrupt -> deleted, None."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except OSError:
        return None
    except ValueError:  # JSONDecodeError / UnicodeDecodeError: truncated or garbage file
        try:
            os.remove(path)
        except OSError:
            pass
        return None


def write_json_atomic(path, obj):
    """Write JSON to path+'.tmp' and atomically move it into place."""
    tmp = path + ".tmp"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with _WRITE_LOCK:
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(obj, f)
            # On Windows the target cannot be replaced while a reader holds it open.
            for attempt in range(20):
                try:
                    os.replace(tmp, path)
                    return
                except PermissionError:
                    if attempt == 19:
                        raise
                    time.sleep(0.1)
        except BaseException:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise


def save_cache(path, obj):
    """Best-effort cache write: a failed write must not fail an otherwise good load."""
    try:
        write_json_atomic(path, obj)
        return True
    except OSError as e:
        sys.stderr.write(f"moeatlas: cache write failed for {path}: {e}\n")
        return False


def fetch_json_counted(url, use_cache=True):
    """Like fetch_json, but also returns the number of bytes fetched from the network."""
    path = cache_path("json", url)
    if use_cache:
        data = read_json_cache(path)
        if data is not None:
            return data, 0
    with _open(url) as resp:
        raw = resp.read()
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError as e:
        raise ValueError(f"Invalid JSON response: {url}") from e
    save_cache(path, data)
    return data, len(raw)


def fetch_json(url, use_cache=True):
    return fetch_json_counted(url, use_cache)[0]


def hf_resolve(repo, path, revision="main"):
    revision_segment = urllib.parse.quote(revision, safe="")
    return f"{HF}/{repo}/resolve/{revision_segment}/{urllib.parse.quote(path)}"


def hf_tree_url(repo, folder="", revision="main"):
    revision_segment = urllib.parse.quote(revision, safe="")
    url = f"{HF}/api/models/{repo}/tree/{revision_segment}"
    if folder:
        url += "/" + urllib.parse.quote(folder)
    return url


def hf_tree(repo, folder="", use_cache=True, revision="main"):
    return fetch_json(hf_tree_url(repo, folder, revision), use_cache=use_cache)


class HttpRangeReader:
    """File-like reader over HTTP Range requests with a small chunk cache.

    max_bytes is a hard network budget: a fetch that would push bytes_fetched
    above it raises BudgetExceeded instead of downloading more (fetch_range never
    returns more than it asked for). hosts: allowed redirect target hosts, passed
    to fetch_range.
    """

    def __init__(self, url, chunk=4 << 20, max_chunks=4, max_bytes=256 << 20, hosts=None):
        self.url = url
        self.chunk = chunk
        self.max_chunks = max_chunks
        self.max_bytes = max_bytes
        self._fetch_kw = {} if hosts is None else {"hosts": tuple(hosts)}
        self.pos = 0
        self.size = None
        self.bytes_fetched = 0
        self._cache = {}
        self._order = []

    def _get(self, idx):
        if idx in self._cache:
            return self._cache[idx]
        start = idx * self.chunk
        end = start + self.chunk - 1
        if self.size is not None:
            if start >= self.size:
                return b""
            end = min(end, self.size - 1)
        if self.max_bytes is not None and self.bytes_fetched + (end - start + 1) > self.max_bytes:
            raise BudgetExceeded(
                f"Reading the header exceeded the download budget ({self.max_bytes >> 20} MiB)")
        data, total = fetch_range(self.url, start, end, **self._fetch_kw)
        if len(data) > end - start + 1:      # only a replaced fetch_range could do this
            raise BudgetExceeded("The server sent more bytes than requested.")
        if total is not None:
            self.size = total
        self.bytes_fetched += len(data)
        self._cache[idx] = data
        self._order.append(idx)
        while len(self._order) > self.max_chunks:
            self._cache.pop(self._order.pop(0), None)
        return data

    def read(self, n=-1):
        if n is None or n < 0:
            raise ValueError("HttpRangeReader.read requires a size.")
        out = bytearray()
        while n > 0:
            if self.size is not None:  # never ask for bytes past EOF
                n = min(n, max(0, self.size - self.pos))
                if n == 0:
                    break
            idx, off = divmod(self.pos, self.chunk)
            buf = self._get(idx)
            if off >= len(buf):
                break
            take = min(n, len(buf) - off)
            out += buf[off:off + take]
            self.pos += take
            n -= take
        return bytes(out)

    def seek(self, pos, whence=0):
        if whence == 1:
            pos += self.pos
        elif whence == 2:
            if self.size is None:
                raise ValueError("Unknown file size.")
            pos += self.size
        if pos < 0:
            raise ValueError("Negative position.")
        self.pos = pos
        return self.pos

    def tell(self):
        return self.pos

    def close(self):
        self._cache.clear()
        self._order.clear()
