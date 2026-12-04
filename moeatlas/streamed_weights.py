"""Read demand-paged GGUF weights from a pinned, public Hugging Face model."""

import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from concurrent.futures import Future
from types import MappingProxyType

from . import gguf_reader, remote, sources


_HOSTS = ("huggingface.co", "hf.co")
_SHA = re.compile(r"[0-9a-f]{40}", re.IGNORECASE | re.ASCII)
_NEXT = re.compile(r'<([^>]+)>\s*;\s*rel="next"')
_METADATA_BYTES = 2 << 20
_BLOCK_BYTES = 1 << 20
_PARALLEL_REQUESTS = 6
_DOWNLOAD_HOSTS = ("cdn.hf.co", "cdn-lfs.huggingface.co", "cas-bridge.xethub.hf.co")
_EXPIRED_LINK_STATUS = (401, 403, 404, 410)


class StreamedWeightsError(ValueError):
    """The selected GGUF or a requested range could not be read."""


class _HubHTTPError(StreamedWeightsError):
    def __init__(self, status):
        super().__init__(f"Hugging Face returned HTTP {status}.")
        self.status = status


def _check_url(url):
    parsed = urllib.parse.urlsplit(url)
    if (parsed.scheme != "https" or parsed.username is not None or parsed.password is not None
            or parsed.port not in (None, 443) or not remote.host_allowed(parsed.hostname, _HOSTS)):
        raise StreamedWeightsError("The GGUF source redirected outside HTTPS Hugging Face hosts.")
    return parsed


class _HubRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_HubRedirect())


def _open(url, timeout, headers):
    _check_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": remote.UA, **headers})
    try:
        return _OPENER.open(req, timeout=timeout)
    except urllib.error.HTTPError as error:
        error.close()
        raise _HubHTTPError(error.code) from None
    except OSError as error:
        raise StreamedWeightsError("Could not connect to Hugging Face.") from error


def _metadata(url, limit):
    with _open(url, 20, {"Accept": "application/json"}) as response:
        raw = response.read(limit + 1)
        link = response.headers.get("Link", "")
    if len(raw) > limit:
        raise StreamedWeightsError("The Hugging Face metadata exceeded the size limit.")
    try:
        return json.loads(raw), link, len(raw)
    except ValueError as error:
        raise StreamedWeightsError("Hugging Face returned invalid model metadata.") from error


def _pin_revision(repo, revision):
    if _SHA.fullmatch(revision):
        return revision.lower()
    segment = urllib.parse.quote(revision, safe="")
    url = f"{remote.HF}/api/models/{repo}/revision/{segment}?expand%5B%5D=sha"
    data, _, _ = _metadata(url, _METADATA_BYTES)
    sha = data.get("sha") if isinstance(data, dict) else None
    if not isinstance(sha, str) or not _SHA.fullmatch(sha):
        raise StreamedWeightsError("Hugging Face did not return an immutable model revision.")
    return sha.lower()


def _tree(repo, folder, revision):
    url = remote.hf_tree_url(repo, folder, revision)
    origin = _check_url(url)
    seen = set()
    remaining = _METADATA_BYTES
    while True:
        if url in seen or len(seen) >= 128:
            raise StreamedWeightsError("The Hugging Face file listing did not finish.")
        seen.add(url)
        page, link, used = _metadata(url, remaining)
        remaining -= used
        if not isinstance(page, list):
            raise StreamedWeightsError("Hugging Face returned an invalid file listing.")
        yield from page
        next_page = _NEXT.search(link)
        if not next_page:
            return
        url = urllib.parse.urljoin(url, next_page[1])
        nxt = _check_url(url)
        if nxt.hostname != origin.hostname or urllib.parse.unquote(nxt.path) != urllib.parse.unquote(origin.path):
            raise StreamedWeightsError("The file listing continued outside the pinned repository folder.")


def _model_parts(path):
    split = gguf_reader.SPLIT_NAME.fullmatch(path)
    if split is None:
        return [path]
    count, number = int(split["count"]), int(split["number"])
    if not 1 <= number <= count:
        raise StreamedWeightsError("The GGUF filename contains an invalid shard number.")
    return sources._split_names(path, split)


def _pick_gguf(repo, sub, revision):
    explicit = sub.lower().endswith(".gguf")
    folder = sub.rpartition("/")[0] if explicit else sub
    sizes = {}
    for obj in _tree(repo, folder, revision):
        if not isinstance(obj, dict) or obj.get("type") != "file":
            continue
        name, size = obj.get("path"), obj.get("size")
        if not isinstance(name, str):
            continue
        parent, _, base = name.rpartition("/")
        if parent != folder or base.lower().startswith("mmproj") or not base.lower().endswith(".gguf"):
            continue
        if name in sizes or type(size) is not int or size <= 0:
            raise StreamedWeightsError("The GGUF file listing contains an invalid file entry.")
        sizes[name] = size

    if explicit:
        paths = _model_parts(sub)
    else:
        variants = {_model_parts(name)[0] for name in sizes}
        if len(variants) != 1:
            raise StreamedWeightsError("Choose a Hugging Face GGUF file or a folder with exactly one GGUF variant.")
        paths = _model_parts(variants.pop())
    for path in paths:
        if path not in sizes:
            raise StreamedWeightsError(f"Missing GGUF shard: {path.rsplit('/', 1)[-1]}")
    return {path: sizes[path] for path in paths}


def _read_range(url, start, end, size):
    length = end - start + 1
    deadline = time.monotonic() + remote.RANGE_DEADLINE + length / remote.RANGE_MIN_RATE
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    with _open(url, remote.RANGE_TIMEOUT, headers) as response:
        if response.status != 206:
            raise StreamedWeightsError("The server did not honor the GGUF byte range request.")
        final_url = response.geturl()
        _check_url(final_url)
        try:
            last, total = remote._content_range(response.headers.get("Content-Range"), start, end, "GGUF")
        except remote.BadRangeResponse as error:
            raise StreamedWeightsError("The server returned an invalid GGUF byte range.") from error
        if last != end or total != size:
            raise StreamedWeightsError("The server reported a different size for the pinned GGUF shard.")
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise StreamedWeightsError("The server encoded a GGUF byte range.")
        content_length = response.headers.get("Content-Length")
        if content_length is not None and (not content_length.isascii() or not content_length.isdigit()
                                           or int(content_length) != length):
            raise StreamedWeightsError("The server returned a mismatching GGUF byte range length.")
        read = getattr(response, "read1", response.read)
        result = bytearray()
        while len(result) < length:
            if time.monotonic() > deadline:
                raise StreamedWeightsError("The GGUF byte range timed out.")
            part = read(min(remote.RANGE_PIECE, length - len(result)))
            if not part:
                raise StreamedWeightsError("The GGUF byte range ended early.")
            result.extend(part)
        return bytes(result), final_url


class RemoteWeights:
    """Immutable shard manifest plus a bounded, shared RAM cache of requested blocks."""

    @classmethod
    def from_source(cls, source, *, cache_bytes, max_download_bytes):
        key = sources.normalize(source)
        if not key.startswith("hf-gguf:"):
            raise StreamedWeightsError("Choose a public Hugging Face GGUF file or variant folder.")
        owner, repo_ref, *parts = key[8:].split("/")
        repo, revision = sources._hf_repo_revision(owner, repo_ref)
        revision = _pin_revision(repo, revision)
        files = _pick_gguf(repo, "/".join(parts), revision)
        return cls(repo, revision, files, cache_bytes=cache_bytes, max_download_bytes=max_download_bytes)

    def __init__(self, repo, revision, files, *, cache_bytes, max_download_bytes, block_bytes=_BLOCK_BYTES):
        if type(cache_bytes) is not int or cache_bytes < 0:
            raise StreamedWeightsError("The GGUF cache limit must be a nonnegative byte count.")
        if type(max_download_bytes) is not int or max_download_bytes <= 0:
            raise StreamedWeightsError("The GGUF download limit must be a positive byte count.")
        if type(block_bytes) is not int or block_bytes <= 0:
            raise StreamedWeightsError("The GGUF block size must be a positive byte count.")
        if not isinstance(revision, str) or not _SHA.fullmatch(revision):
            raise StreamedWeightsError("The GGUF manifest needs a pinned Hugging Face revision.")
        if not files:
            raise StreamedWeightsError("The GGUF manifest is empty.")
        paths = _model_parts(next(iter(files)))
        if set(paths) != set(files):
            raise StreamedWeightsError("The GGUF manifest must contain one complete model or shard set.")
        repo = sources._repo_id(*repo.split("/"))
        self.revision = revision.lower()
        self.first = paths[0].rsplit("/", 1)[-1]
        self._urls = {}
        sizes = {}
        for path in paths:
            size = files[path]
            name = path.rsplit("/", 1)[-1]
            if name in sizes or type(size) is not int or size <= 0 or not name.lower().endswith(".gguf"):
                raise StreamedWeightsError("The GGUF manifest contains an invalid file entry.")
            sources._hf_gguf_key(repo, path, self.revision)
            self._urls[name] = remote.hf_resolve(repo, path, revision=self.revision)
            sizes[name] = size
        self.files = MappingProxyType(sizes)
        self._cache_limit = cache_bytes
        self._download_limit = max_download_bytes
        self._block_bytes = min(block_bytes, max_download_bytes)
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(_PARALLEL_REQUESTS)
        self._cache = OrderedDict()
        self._inflight = {}
        self._download_links = {}
        self._cached_bytes = 0
        self._downloaded = 0
        self._charged = 0
        self._requests = 0

    def read(self, name, offset, length):
        """Return the requested bytes, stopping at EOF and fetching only overlapping blocks."""
        if name not in self.files:
            raise FileNotFoundError(name)
        if type(offset) is not int or type(length) is not int or offset < 0 or length < 0:
            raise StreamedWeightsError("Invalid GGUF read range.")
        end = min(offset + length, self.files[name])
        parts = []
        while offset < end:
            start = offset - offset % self._block_bytes
            block = self._block(name, start)
            take = min(end, start + len(block)) - offset
            parts.append(block[offset - start:offset - start + take])
            offset += take
        return b"".join(parts)

    def _reserve_range(self, length):
        """Charge one range attempt while the caller owns the instance lock."""
        if self._charged + length > self._download_limit:
            raise StreamedWeightsError("The streamed GGUF download limit was reached.")
        self._charged += length  # Failed replies may already have sent some data.
        self._requests += 1

    def _fetch_block(self, name, start, length, size):
        origin = self._urls[name]
        with self._lock:
            url = self._download_links.get(name, origin)
        try:
            data, final_url = _read_range(url, start, start + length - 1, size)
        except _HubHTTPError as error:
            if url == origin or error.status not in _EXPIRED_LINK_STATUS:
                raise
            with self._lock:
                if self._download_links.get(name) == url:
                    del self._download_links[name]
                self._reserve_range(length)
            url = origin
            data, final_url = _read_range(origin, start, start + length - 1, size)
        if url == origin and final_url != origin:
            target = _check_url(final_url)
            # Only known object CDNs with signed URLs may bypass the pinned origin.
            signed = any(key.lower() in ("signature", "x-amz-signature") and value
                         for key, value in urllib.parse.parse_qsl(target.query))
            if signed and remote.host_allowed(target.hostname, _DOWNLOAD_HOSTS):
                with self._lock:
                    self._download_links.setdefault(name, final_url)
        return data

    def _block(self, name, start):
        key = (name, start)
        size = self.files[name]
        length = min(self._block_bytes, size - start)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached
            pending = self._inflight.get(key)
            if pending is None:
                self._reserve_range(length)
                pending = self._inflight[key] = Future()
                owns_request = True
            else:
                owns_request = False
        if not owns_request:
            return pending.result()

        try:
            with self._slots:
                data = self._fetch_block(name, start, length, size)
        except BaseException as error:
            pending.set_exception(error)
            raise
        else:
            with self._lock:
                self._downloaded += len(data)
                if length <= self._cache_limit:
                    while self._cached_bytes + length > self._cache_limit:
                        _, evicted = self._cache.popitem(last=False)
                        self._cached_bytes -= len(evicted)
                    self._cache[key] = data
                    self._cached_bytes += length
            pending.set_result(data)
            return data
        finally:
            with self._lock:
                del self._inflight[key]

    def stats(self):
        with self._lock:
            return {"revision": self.revision, "bytes_downloaded": self._downloaded, "bytes_charged": self._charged,
                    "cache_bytes": self._cached_bytes, "cache_blocks": len(self._cache),
                    "cache_limit_bytes": self._cache_limit, "max_download_bytes": self._download_limit,
                    "model_bytes": sum(self.files.values()), "range_requests": self._requests}
