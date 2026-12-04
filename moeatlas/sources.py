"""Resolve a user-given source string into a loaded model map.

Source keys (also used as cache keys, so keep them stable):
  hf:<owner>/<repo>[@<rev>]              safetensors repo on Hugging Face
  hf-gguf:<owner>/<repo>[@<rev>][/<sub>]  GGUF folder or file on Hugging Face
  file:<normcase(abspath)>               local .gguf file on a local drive

Revisions are URL-encoded as one segment. Omit @main to keep existing keys.
"""
import os
import re
import sys
import urllib.error
import urllib.parse

from . import gguf_reader, modelmap, remote, safetensors_reader

LMSTUDIO_MODELS = os.path.join(os.path.expanduser("~"), ".lmstudio", "models")
_GGUF_SPLIT_NAME = gguf_reader.SPLIT_NAME  # shared with prune/mask (local split sets)

PRESETS = [
    {"id": "hf:zai-org/GLM-5.3", "label": "GLM-5.3 · official FP8 · Hugging Face", "label_en": "GLM-5.3 · official FP8 · Hugging Face",
     "note": "141 files, 756 GB", "note_en": "141 files, 756 GB"},
    {"id": "hf:zai-org/GLM-5.3-Flash", "label": "GLM-5.3-Flash · FP8 · Hugging Face",
     "note": "62 files, 328 GB", "note_en": "62 files, 328 GB"},
    {"id": "hf-gguf:unsloth/GLM-5.3-GGUF/UD-IQ1_S", "label": "GLM-5.3 · Unsloth UD-IQ1_S GGUF",
     "note": "6 files, 217 GB", "note_en": "6 files, 217 GB"},
    {"id": "hf-gguf:unsloth/GLM-5.3-GGUF/UD-Q2_K_XL", "label": "GLM-5.3 · Unsloth UD-Q2_K_XL GGUF", "note": "254 GB"},
]

# Local scan limits. LM Studio uses models/<publisher>/<model>/<file>.gguf.
_SCAN_MAX_DEPTH = 6
_SCAN_MAX_FILES = 20000

_MAX_SOURCE_LEN = 4096
_ERR_UNKNOWN = "Unknown source. Enter a local .gguf path or a Hugging Face repository (e.g. zai-org/GLM-5.3)."
_ERR_UNC = "Network (UNC) and device paths are not allowed."
_ERR_PATH = "Invalid path."

_HF_HOSTS = {"huggingface.co", "www.huggingface.co", "hf.co"}
_HF_NAME = re.compile(r"[A-Za-z0-9_.-]{1,96}")
_HF_BARE = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/.*)?")

# Windows reserved names and characters (same rules as ntpath.isreserved in 3.13).
_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"COM{c}" for c in "123456789\xb9\xb2\xb3"}
    | {f"LPT{c}" for c in "123456789\xb9\xb2\xb3"}
)
_RESERVED_CHARS = frozenset({chr(i) for i in range(32)} | set('"*:<>?|'))


# ---------------------------------------------------------------- local files

def _file_key(path):
    return "file:" + os.path.normcase(os.path.abspath(path))


def _two_seps(s):
    """True for UNC / device prefixes: \\\\host, //host, \\\\?\\, \\\\.\\ and mixed forms."""
    return len(s) >= 2 and s[0] in "\\/" and s[1] in "\\/"


def _reserved_component(name):
    if name in (".", ".."):
        return False
    if name[-1:] in (".", " "):
        return True
    if _RESERVED_CHARS.intersection(name):
        return True
    return name.partition(".")[0].rstrip(" ").upper() in _RESERVED_NAMES


def _check_local_path(raw):
    """Validate a local path WITHOUT touching the filesystem; return normcase(abspath).

    Rejects UNC/device paths (they make Windows contact remote hosts or open
    devices), reserved device names, alternate data streams and non-.gguf files.
    """
    if not raw or "\x00" in raw:
        raise ValueError(_ERR_PATH)
    if _two_seps(raw):
        raise ValueError(_ERR_UNC)
    try:
        p = os.path.abspath(raw)  # pure string operation, no I/O
    except (ValueError, OSError):
        raise ValueError(_ERR_PATH) from None
    if _two_seps(p):  # e.g. "CON" -> \\.\CON, or a relative path under a UNC cwd
        raise ValueError(_ERR_UNC)
    if os.name == "nt":
        drive, tail = os.path.splitdrive(p)
        if not re.fullmatch(r"[A-Za-z]:", drive):
            raise ValueError(_ERR_UNC)
        if any(_reserved_component(c) for c in re.split(r"[\\/]", tail) if c):
            raise ValueError("The path contains a reserved device name or a disallowed character.")
    if not p.lower().endswith(".gguf"):
        raise ValueError("Local sources must be .gguf files.")
    return os.path.normcase(p)


def _local_source(raw):
    p = _check_local_path(raw)
    if not os.path.isfile(p):
        raise ValueError(f"File not found: {p}")
    return "file:" + p


def _definitely_local(s):
    return bool(re.match(r"[A-Za-z]:", s)) or s[0] in "\\/" or "\\" in s or s.startswith(("./", "../"))


def local_presets():
    """GGUF files under the LM Studio models folder.

    Split sets are listed once (part 00001) with the summed size in bytes.
    Unreadable entries are skipped; this never raises on filesystem errors.
    """
    singles, groups = [], {}
    seen = 0
    try:
        walker = os.walk(LMSTUDIO_MODELS)  # errors from scandir are ignored by default
        for root, dirs, files in walker:
            rel = os.path.relpath(root, LMSTUDIO_MODELS)
            depth = 0 if rel == os.curdir else rel.count(os.sep) + 1
            if depth >= _SCAN_MAX_DEPTH:
                dirs[:] = []
            for fn in files:
                seen += 1
                if seen > _SCAN_MAX_FILES:
                    break
                low = fn.lower()
                if not low.endswith(".gguf") or low.startswith("mmproj"):
                    continue
                path = os.path.join(root, fn)
                try:
                    size = os.path.getsize(path)  # follows symlinks; broken ones raise
                except OSError:
                    continue
                m = _GGUF_SPLIT_NAME.fullmatch(fn)
                if m:
                    number, count = int(m["number"]), int(m["count"])
                    if count > 1 and 1 <= number <= count:
                        key = (os.path.normcase(os.path.join(root, m["stem"])), count)
                        groups.setdefault(key, {})[number] = (path, size, m["stem"])
                        continue
                singles.append({"id": _file_key(path), "label": fn, "size": size, "parts": 1})
            if seen > _SCAN_MAX_FILES:
                break
    except (OSError, ValueError) as e:
        sys.stderr.write(f"moeatlas: local model scan failed: {e}\n")

    out = singles
    for (_, count), parts in groups.items():
        if 1 not in parts:  # a set can only be opened through its first part
            continue
        path, _, stem = parts[1]
        entry = {"id": _file_key(path), "label": stem,
                 "size": sum(size for _, size, _ in parts.values()), "parts": len(parts)}
        if len(parts) != count:
            entry["note"] = f"incomplete: {len(parts)}/{count} files"
            entry["note_en"] = f"incomplete: {len(parts)}/{count} files"
        out.append(entry)
    out.sort(key=lambda p: (p["label"].lower(), p["id"]))
    return out


# ---------------------------------------------------------------- Hugging Face

def _repo_id(owner, repo):
    for name in (owner, repo):
        if not _HF_NAME.fullmatch(name) or name.startswith(".") or ".." in name:
            raise ValueError(f"Invalid Hugging Face repository name: {owner}/{repo}")
    if owner.lower() in ("datasets", "spaces"):
        raise ValueError("Only model repositories can be loaded.")
    return f"{owner}/{repo}"


def _hf_revision(encoded):
    error = "Invalid Hugging Face revision."
    if re.search(r"%(?![0-9A-Fa-f]{2})", encoded):
        raise ValueError(error)
    try:
        revision = urllib.parse.unquote(encoded, errors="strict")
    except UnicodeDecodeError:
        raise ValueError(error) from None
    if (any(part in ("", ".", "..") for part in revision.split("/"))
            or any(c == "\\" or ord(c) <= 32 or ord(c) == 127 for c in revision)):
        raise ValueError(error)
    return revision


def _hf_repo_revision(owner, repo_ref):
    repo, sep, encoded = repo_ref.partition("@")
    return _repo_id(owner, repo), _hf_revision(encoded) if sep else "main"


def _hf_repo_ref(repo_id, revision):
    if revision == "main":
        return repo_id
    return repo_id + "@" + urllib.parse.quote(revision, safe="")


def _hf_gguf_key(repo_id, sub, revision="main"):
    repo_ref = _hf_repo_ref(repo_id, revision)
    if sub:
        if len(sub) > 1024:
            raise ValueError("The repository path is too long.")
        for seg in sub.split("/"):
            if seg in ("", ".", "..") or any(c in "\\?#" or ord(c) < 32 for c in seg):
                raise ValueError(f"Invalid repository path: {sub}")
        return f"hf-gguf:{repo_ref}/{sub}"
    return f"hf-gguf:{repo_ref}"


def _route_hf(owner, repo, sub="", file_link=False, revision="main"):
    repo_id = _repo_id(owner, repo)
    if sub and (sub.lower().endswith(".gguf") or not file_link):
        return _hf_gguf_key(repo_id, sub, revision)  # a .gguf file, or a folder (tree link)
    # Repo root, or a link to some other file in the repo (config.json, README): whole repo.
    if repo.lower().endswith("-gguf"):
        return _hf_gguf_key(repo_id, "", revision)
    return "hf:" + _hf_repo_ref(repo_id, revision)


def _norm_hf_url(s):
    if any(ord(c) < 32 for c in s):
        raise ValueError(_ERR_UNKNOWN)
    u = urllib.parse.urlsplit(s)  # drops ?download=true and #fragments
    host = (u.hostname or "").lower()
    if u.scheme.lower() not in ("http", "https") or host not in _HF_HOSTS:
        raise ValueError(_ERR_UNKNOWN)
    segs = u.path.strip("/").split("/")
    if len(segs) < 2:
        raise ValueError(_ERR_UNKNOWN)
    owner, repo = urllib.parse.unquote(segs[0]), urllib.parse.unquote(segs[1])
    if len(segs) == 2:
        return _route_hf(owner, repo)
    kind = segs[2]
    if kind not in ("tree", "blob", "resolve") or len(segs) < 4:
        raise ValueError(_ERR_UNKNOWN)
    revision = _hf_revision(segs[3])
    sub = "/".join(urllib.parse.unquote(x) for x in segs[4:])
    file_link = kind in ("blob", "resolve")
    if file_link and not sub:
        raise ValueError(_ERR_UNKNOWN)
    return _route_hf(owner, repo, sub, file_link=file_link, revision=revision)


def normalize(src):
    """Turn user input into a canonical source key (see module docstring).

    Raises ValueError for anything unsupported or unsafe.
    Local paths are validated before any filesystem call.
    """
    if not isinstance(src, str):
        raise ValueError(_ERR_UNKNOWN)
    s = src.strip().strip('"').strip()
    if not s:
        raise ValueError("Enter a source.")
    if len(s) > _MAX_SOURCE_LEN:
        raise ValueError("The source is too long.")
    low = s.lower()

    if low.startswith("file:"):
        rest = s[5:]
        m = re.match(r"(/{1,3})(?=[A-Za-z]:[\\/])", rest)  # file:///C:/x.gguf URI form
        if m:
            rest = rest[len(m.group(1)):]
            if len(m.group(1)) == 3:
                rest = urllib.parse.unquote(rest)
        return _local_source(rest)
    if low.startswith("hf-gguf:"):
        parts = s[8:].strip().rstrip("/").split("/")
        if len(parts) < 2:
            raise ValueError(_ERR_UNKNOWN)
        repo, revision = _hf_repo_revision(parts[0], parts[1])
        return _hf_gguf_key(repo, "/".join(parts[2:]), revision)
    if low.startswith("hf:"):
        parts = s[3:].strip().rstrip("/").split("/")
        if len(parts) != 2:
            raise ValueError("Use hf:owner/repository[@revision] (e.g. hf:zai-org/GLM-5.3).")
        repo, revision = _hf_repo_revision(*parts)
        return "hf:" + _hf_repo_ref(repo, revision)
    if low.startswith(("huggingface.co/", "www.huggingface.co/", "hf.co/")):
        s, low = "https://" + s, "https://" + low
    if low.startswith(("http://", "https://")):
        return _norm_hf_url(s)

    if _definitely_local(s):
        return _local_source(s)
    if low.endswith(".gguf"):
        # Could be a relative local path or "owner/repo/file.gguf": local wins if it exists.
        try:
            p = _check_local_path(s)
        except ValueError:
            p = None
        if p and os.path.isfile(p):
            return "file:" + p

    bare = s.rstrip("/")
    if _HF_BARE.fullmatch(bare):
        parts = bare.split("/")
        repo_id = _repo_id(parts[0], parts[1])
        sub = "/".join(parts[2:])
        if sub or parts[1].lower().endswith(("-gguf", ".gguf")):
            return _hf_gguf_key(repo_id, sub)
        return "hf:" + repo_id
    raise ValueError(_ERR_UNKNOWN)


# ---------------------------------------------------------------- GGUF split validation
# Shared with prune/mask; they raise gguf_reader.GGUFError (a ValueError).

_gguf_split_count = gguf_reader.split_count
_validate_split_part = gguf_reader.check_split_part
_validate_split_tensors = gguf_reader.check_split_tensors


# ---------------------------------------------------------------- caches

def _save_cache(path, obj):
    """Best-effort atomic cache write: a failed write must not fail a good load."""
    try:
        remote.write_json_atomic(path, obj)
    except OSError as e:
        sys.stderr.write(f"moeatlas: cache write failed for {path}: {e}\n")


def _read_gguf_cache(path, sub):
    """Load a gguf-headers cache ({tensors, meta, files, fetched}); None if missing or bad."""
    d = remote.read_json_cache(path)
    if not isinstance(d, dict):
        return None
    tensors, meta, files = d.get("tensors"), d.get("meta"), d.get("files")
    if not isinstance(tensors, list) or not isinstance(meta, dict):
        return None
    if files is not None and not isinstance(files, list):
        return None
    sizes = {f["name"]: f.get("size") for f in files or ()
             if isinstance(f, dict) and isinstance(f.get("name"), str)}
    try:
        # Older caches only retained metadata from the first part.
        if sub.lower().endswith(".gguf"):
            match = _GGUF_SPLIT_NAME.fullmatch(sub)
            count = int(match["count"]) if _is_split(match) else 1
        elif files is not None:
            count = len(files)
        else:
            count = max(1, _gguf_split_count(meta, sub))
        if count == 0 or (files is not None and (len(files) != count or len(sizes) != count)):
            return None
        _validate_split_part(meta, 0, count, sub, meta)
    except ValueError:
        return None

    for t in tensors:
        if not (isinstance(t, dict) and isinstance(t.get("name"), str) and isinstance(t.get("shape"), list)):
            return None
        name = t.get("file")
        if count > 1 and files is not None and (not isinstance(name, str) or name not in sizes):
            return None
        file_size = sizes.get(name) if isinstance(name, str) else None
        if not gguf_reader.tensor_range_fits(t.get("offset"), t.get("nbytes"), file_size):
            return None
    if count > 1:
        try:
            _validate_split_tensors(meta, tensors)
        except ValueError:
            return None
    return {"tensors": tensors, "meta": meta, "files": files}


# ---------------------------------------------------------------- GGUF on Hugging Face

def _tree(repo, sub, use_cache, revision):
    """Folder listing and the network bytes it cost (0 from cache)."""
    if hasattr(remote, "fetch_json_counted") and hasattr(remote, "hf_tree_url"):
        url = remote.hf_tree_url(repo, sub, revision=revision)
        return remote.fetch_json_counted(url, use_cache=use_cache)
    return remote.hf_tree(repo, sub, use_cache=use_cache, revision=revision), 0


def _split_names(path, m):
    count = int(m["count"])
    pre, post = path[:m.start("number")], path[m.end("number"):]
    return [f"{pre}{i:05d}{post}" for i in range(1, count + 1)]


def _is_split(m):
    return m is not None and int(m["count"]) > 1 and 1 <= int(m["number"]) <= int(m["count"])


def _shown(names, limit=12):
    names = list(names)
    text = ", ".join(names[:limit])
    return text + (f" … (+{len(names) - limit})" if len(names) > limit else "")


def _gguf_files(repo, sub, use_cache=True, revision="main"):
    """Return (list of repo paths to read, tree network bytes) for one GGUF model."""
    if sub.lower().endswith(".gguf"):
        m = _GGUF_SPLIT_NAME.fullmatch(sub)
        return (_split_names(sub, m) if _is_split(m) else [sub]), 0
    tree, nbytes = _tree(repo, sub, use_cache, revision)
    if not isinstance(tree, list):
        raise ValueError(f"Unexpected response for the file list: {repo}/{sub}")
    groups, dirs = {}, []
    for x in tree:
        if not isinstance(x, dict) or not isinstance(x.get("path"), str):
            continue
        path = x["path"]
        if x.get("type") == "directory":
            dirs.append(path)
            continue
        base = path.rsplit("/", 1)[-1].lower()
        if not base.endswith(".gguf") or base.startswith("mmproj"):
            continue
        m = _GGUF_SPLIT_NAME.fullmatch(path)
        if _is_split(m):
            first = _split_names(path, m)[0]
            groups.setdefault((m["stem"].lower(), int(m["count"])), first)
        else:
            groups.setdefault((path.lower(), 0), path)
    repo_ref = _hf_repo_ref(repo, revision)
    where = f"{repo_ref}/{sub}".rstrip("/")
    if not groups:
        if dirs:
            dirs.sort()
            raise ValueError(f"No .gguf files found in {where}. Subfolders: {_shown(dirs)}. "
                             f"Specify a folder, e.g. hf-gguf:{repo_ref}/{dirs[0]}")
        raise ValueError(f"No .gguf files found in {where}")
    if len(groups) > 1:
        # Several quants (or shard sets) here: do not guess which one the user meant.
        cands = sorted(groups.values(), key=str.lower)
        raise ValueError(f"Found {len(cands)} GGUF variants: {_shown(cands)}. "
                         f"Specify one file, e.g. hf-gguf:{repo_ref}/{cands[0]}")
    (_, count), first = next(iter(groups.items()))
    if count:
        return _split_names(first, _GGUF_SPLIT_NAME.fullmatch(first)), nbytes
    return [first], nbytes


def _load_hf_gguf(src, rest, say, use_cache):
    owner, repo_ref, *parts = rest.split("/")
    repo, revision = _hf_repo_revision(owner, repo_ref)
    sub = "/".join(parts)
    cache = remote.cache_path("gguf-headers", src)  # key format kept for existing caches
    d = _read_gguf_cache(cache, sub) if use_cache else None
    fetched = 0
    if d is not None:
        say("cache", 1.0)
    else:
        files, fetched = _gguf_files(repo, sub, use_cache=use_cache, revision=revision)
        count = len(files)
        tensors, meta, finfo = [], {}, []
        for i, fn in enumerate(files):
            say(f"Reading GGUF header {i + 1}/{count}", 0.05 + 0.9 * i / count)
            url = remote.hf_resolve(repo, fn, revision=revision)
            rd = remote.HttpRangeReader(url, chunk=1 << 20, max_chunks=8)
            name = fn.rsplit("/", 1)[-1]
            try:
                r = gguf_reader.parse(rd)
            except urllib.error.HTTPError as e:
                if count > 1 and e.code == 404:
                    raise ValueError(f"Missing GGUF shard: {name}") from e
                raise
            fetched += rd.bytes_fetched
            _validate_split_part(r["metadata"], i, count, name, meta)
            if i == 0:
                meta = dict(r["metadata"])
            for t in r["tensors"]:
                t["file"] = name
            tensors += r["tensors"]
            finfo.append({"name": name, "size": rd.size, "header_bytes": r["header_bytes"]})
        if count > 1:
            _validate_split_tensors(meta, tensors)
        d = {"tensors": tensors, "meta": meta, "files": finfo, "fetched": fetched}
        _save_cache(cache, d)
    m = modelmap.build("gguf", d["tensors"], meta=d["meta"], files=d["files"], source=src)
    return src, m, fetched


# ---------------------------------------------------------------- local GGUF

_local_gguf_parts = gguf_reader.split_parts


def _load_local_gguf(path, say):
    say("Reading local GGUF header", 0.1)
    selected = gguf_reader.parse_local(path, include_fingerprint=True)
    count = _gguf_split_count(selected["metadata"], os.path.basename(path))
    parts, selected_index = _local_gguf_parts(path, count)

    files, tensors, fingerprints = [], [], []
    meta = {}
    for index, part in enumerate(parts):
        name = os.path.basename(part)
        if count > 1:
            say(f"Reading local GGUF header {index + 1}/{count}", 0.1 + 0.8 * index / count)
        try:
            header = selected if index == selected_index else gguf_reader.parse_local(
                part, include_fingerprint=True)
        except FileNotFoundError as e:
            raise ValueError(f"Missing GGUF shard: {name}") from e
        fingerprints.append(header["fingerprint"])
        part_meta = header["metadata"]
        if count > 1:
            _validate_split_part(part_meta, index, count, name, meta)
        if index == 0:
            meta = part_meta
        files.append({"name": name, "size": header["file_size"], "header_bytes": header["header_bytes"]})
        for tensor in header["tensors"]:
            tensor["file"] = name
        tensors.extend(header["tensors"])

    if count > 1:
        _validate_split_tensors(meta, tensors)

    key = _file_key(parts[0])  # canonical: same key whichever part was opened
    model = modelmap.build("gguf", tensors, meta=meta, files=files, source=key)
    # Same value as gguf_reader.source_fingerprint(), from the stats taken while reading.
    if len(parts) == 1:
        model["_source_fingerprint"] = selected["fingerprint"]
    else:
        model["_source_fingerprint"] = ("split",) + tuple(fingerprints)
    return key, model, 0


# ---------------------------------------------------------------- entry point

def load(src, progress=None, use_cache=True):
    """Return (canonical key, model map, network bytes fetched by this call).

    use_cache=False ignores (and refreshes) the on-disk header caches.
    fetched is 0 for local files and for full cache hits.
    """
    def say(msg, frac=None):
        if progress:
            progress(msg, frac)

    src = normalize(src)
    kind, _, rest = src.partition(":")
    if kind == "file":
        return _load_local_gguf(rest, say)

    if kind == "hf":
        repo, revision = _hf_repo_revision(*rest.split("/"))
        data = safetensors_reader.load_repo(repo, progress=progress, use_cache=use_cache, revision=revision)
        m = modelmap.build("safetensors", data["tensors"], config=data["config"], files=data["files"], source=src)
        return src, m, int(data.get("fetched") or 0)

    if kind == "hf-gguf":
        return _load_hf_gguf(src, rest, say, use_cache)

    raise ValueError("Unknown source type.")
