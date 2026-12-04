"""Read safetensors headers of a Hugging Face repo via HTTP Range (no weight data)."""
import http.client
import json
import struct
import threading
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import remote

DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1,
               "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1, "F4": 0.5}

MAX_HEADER = 16 << 20  # real shard headers are ~20-110 KB; the format allows 100 MB
RETRIES = 2  # extra attempts per shard on transient network errors
RETRY_DELAY = 1.0  # seconds, doubled on each retry


class _Cancelled(Exception):
    pass


def read_header(url):
    """Return (header dict, data_start, total file size or None)."""
    head, total = remote.fetch_range(url, 0, 7)
    if len(head) != 8:
        raise ValueError(f"Invalid safetensors file (too short): {url}")
    n = struct.unpack("<Q", head)[0]
    if n < 2 or n > MAX_HEADER or (total is not None and 8 + n > total):
        raise ValueError(f"Unreasonable safetensors header size ({n}): {url}")
    raw, _ = remote.fetch_range(url, 8, 8 + n - 1)
    if len(raw) != n:
        raise ValueError(f"Incomplete safetensors header ({len(raw)}/{n} bytes): {url}")
    try:
        hdr = json.loads(raw.decode("utf-8"))
    except ValueError as e:
        raise ValueError(f"Invalid JSON in safetensors header: {url}") from e
    if not isinstance(hdr, dict):
        raise ValueError(f"Invalid safetensors header: {url}")
    return hdr, 8 + n, total


def _tensors(shard, hdr, data_start, total):
    """Validate a parsed header and turn it into tensor records."""
    out = []
    data_len = None if total is None else total - data_start
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        try:
            dtype, shape, (s, e) = info["dtype"], info["shape"], info["data_offsets"]
        except (TypeError, KeyError, ValueError):
            raise ValueError(f"Invalid tensor description in header: {shard} / {name}") from None
        if (not isinstance(dtype, str) or not isinstance(shape, list)
                or not all(type(d) is int and d >= 0 for d in shape)
                or type(s) is not int or type(e) is not int
                or not 0 <= s <= e or (data_len is not None and e > data_len)):
            raise ValueError(f"Invalid tensor description in header: {shard} / {name}")
        numel = 1
        for d in shape:
            numel *= d
        out.append({"name": name, "dtype": dtype, "shape": shape,
                    "file": shard, "offset": data_start + s, "nbytes": e - s, "numel": numel})
    return out


def _transient(exc):
    """Network errors worth retrying (timeouts, resets, 408/429/5xx)."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (408, 429) or exc.code >= 500
    return isinstance(exc, (OSError, http.client.HTTPException))


def _shard_list(repo, use_cache, revision="main"):
    """Return (shard names, network bytes). Falls back to one file only on 404."""
    try:
        index, nbytes = remote.fetch_json_counted(
            remote.hf_resolve(repo, "model.safetensors.index.json", revision), use_cache=use_cache)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return ["model.safetensors"], 0
        raise
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if (not isinstance(weight_map, dict) or not weight_map
            or not all(isinstance(v, str) and v for v in weight_map.values())):
        raise ValueError(f"Invalid model.safetensors.index.json: {repo}")
    return sorted(set(weight_map.values())), nbytes


def _read_cache(path):
    cached = remote.read_json_cache(path)
    if not (isinstance(cached, dict) and isinstance(cached.get("files"), list)
            and isinstance(cached.get("tensors"), list)):
        return None
    # Caches written by older code have no header_bytes; derive it from the tensors.
    first = {}
    for t in cached["tensors"]:
        if isinstance(t, dict) and isinstance(t.get("offset"), int):
            f = t.get("file")
            first[f] = min(first.get(f, t["offset"]), t["offset"])
    for f in cached["files"]:
        if isinstance(f, dict) and f.get("header_bytes") is None and f.get("name") in first:
            f["header_bytes"] = first[f["name"]]
    return cached


def load_repo(repo, progress=None, workers=8, use_cache=True, revision="main"):
    """Return {'config', 'files', 'tensors', 'fetched'} for a safetensors repo on Hugging Face.

    revision is the decoded branch, tag, or commit to read.
    use_cache=False re-reads everything from the network and refreshes the caches.
    'fetched' is the number of network bytes used by this call (0 on a full cache hit).
    """
    def say(msg, frac=None):
        if progress:
            progress(msg, frac)

    say("config.json", 0.0)
    config_url = remote.hf_resolve(repo, "config.json", revision)
    config, fetched = remote.fetch_json_counted(config_url, use_cache=use_cache)
    say("model.safetensors.index.json", 0.02)
    shards, nbytes = _shard_list(repo, use_cache, revision)
    fetched += nbytes

    if revision == "main":
        cache = remote.cache_path("st-headers", repo, ",".join(shards))
    else:
        cache = remote.cache_path("st-headers-revision", json.dumps([repo, revision, shards]))
    if use_cache:
        cached = _read_cache(cache)
        if cached is not None:
            say("cache", 1.0)
            return {"config": config, **cached, "fetched": fetched}

    stop = threading.Event()

    def one(shard):
        url = remote.hf_resolve(repo, shard, revision)
        for attempt in range(RETRIES + 1):
            if stop.is_set():
                raise _Cancelled()
            try:
                hdr, data_start, total = read_header(url)
                return shard, hdr, data_start, total
            except Exception as e:
                if attempt == RETRIES or not _transient(e):
                    raise
            if stop.wait(RETRY_DELAY * (2 ** attempt)):
                raise _Cancelled()

    files, tensors = [], []
    done = 0
    ex = ThreadPoolExecutor(max_workers=workers)
    try:
        futs = [ex.submit(one, s) for s in shards]
        for fut in as_completed(futs):
            shard, hdr, data_start, total = fut.result()
            tensors.extend(_tensors(shard, hdr, data_start, total))
            files.append({"name": shard, "size": total, "header_bytes": data_start})
            fetched += data_start
            done += 1
            say(f"Reading headers {done}/{len(shards)}", 0.05 + 0.95 * done / len(shards))
    except BaseException:
        # Fail fast: drop queued shards and tell running ones to stop retrying.
        stop.set()
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    ex.shutdown(wait=True)
    files.sort(key=lambda x: x["name"])
    out = {"files": files, "tensors": tensors}
    remote.save_cache(cache, out)
    return {"config": config, **out, "fetched": fetched}
