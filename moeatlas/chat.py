"""Multi-turn chat with local GGUF models (an original or its pruned exports) through LM Studio's
llama-server.exe.

ChatManager keeps at most MAX_SERVERS llama-servers alive, one per model, so two models can be
compared side by side. Every request carries the full message history (system prompt plus the
user / assistant turns); llama-server reuses the cached prefix of the previous turn, so a long
conversation does not re-read everything each time. (The exception is a comparison with one model
in both columns: its single slot keeps only the last request's prefix, and the two columns differ
from their first answer on, so each column re-reads its turns after that point.) A server that has
not been used for
IDLE_SHUTDOWN seconds is stopped, and every server stops when the app exits (atexit here, plus
the Windows job object that evaluate.LlamaServer puts every child into).

Starting and stopping the process reuses evaluate.LlamaServer. Only the streamed request lives
here: a chat answer must be abortable at any moment (Stop button, closed tab) without killing the
server, also while llama-server is still reading the prompt and sends nothing.
"""
import atexit
import http.client
import json
import math
import os
import re
import socket
import sys
import threading
import time
from collections import deque

from . import evaluate, expert_events, gguf_reader, routing, sources
from .procutil import total_ram
from .routing import RoutingError

CHAT_CTX = 8192                      # default context window of a chat server (tokens)
CTX_RANGE = (512, 131072)
CTX_CHOICES = (2048, 4096, 8192, 16384, 32768)   # offered by the page; any value in CTX_RANGE is accepted
MAX_SERVERS = 2                      # one per model: enough for a side-by-side comparison
IDLE_SHUTDOWN = 15 * 60              # s without a request before a server is stopped
# s without a byte from llama-server. It pings (every 30 s by default) only once a request has
# its slot; a request queued behind another one gets nothing, so send() keeps a second request
# for the same model (one slot: -np 1) waiting in the app instead of in llama-server's queue.
READ_TIMEOUT = 600
RAM_BASE_MARGIN = 256 << 20          # per server: compute buffers and the process itself
RAM_CTX_BYTES = 128 << 10            # per context token when the GGUF header does not tell
                                     # (f16 K and V of OLMoE: 16 layers x 16 heads x 128 x 2 x 2)
KV_TOKEN_MAX = 64 << 20              # a per-token KV figure above this is a broken header
CHAT_ALIAS = "moeatlas-chat"
# The page sends the sampling settings with every request, so the server keeps llama.cpp's
# defaults (and the GGUF's own sampling defaults) for everything else. The prompt cache of the
# single slot stays on: the next turn only reads the new messages. --cache-ram 0 turns off the
# extra host-memory prompt cache (8 GB by default), which two chat servers cannot afford here.
# Thinking is switched per request (chat_template_kwargs), not with --reasoning-budget, so the
# "show reasoning" toggle needs no restart. Warmup stays on: the load reads the weights once,
# behind a progress bar, instead of the first answer paying for it.
# -b / -ub 256: llama-server reads the prompt in chunks of this many tokens and only drops a
# cancelled request between chunks. With the default 2048, Stop during a long prompt left the
# CPU busy for up to ~20 s on a 4-core CPU (the next answer waited); with 256 it is a few seconds,
# the page gets a progress event per chunk, and prompt speed stays about the same.
CHAT_FLAGS = ["-np", "1", "-ngl", "0", "--no-webui", "--cache-ram", "0", "-b", "256", "-ub", "256",
              "--cors-origins", "localhost", "--no-cors-credentials", "--alias", CHAT_ALIAS]

MAX_MESSAGES = 400
MAX_MESSAGE_CHARS = 200_000
MAX_CHAT_CHARS = 600_000             # all messages of one request together
MAX_SYSTEM_CHARS = 20_000
TEMPERATURE_RANGE = (0.0, 2.0)
TOP_P_RANGE = (0.0, 1.0)
MAX_TOKENS_RANGE = (1, 8192)
THREADS_RANGE = (1, 256)
DEFAULT_PARAMS = {"temperature": 0.7, "top_p": 0.95, "max_tokens": 1024, "reasoning": False, "parallel": False}
ROLES = ("system", "user", "assistant")

_SPLIT_NAME = re.compile(r"(?P<stem>.+)-(?P<number>\d{5})-of-(?P<count>\d{5})\.gguf", re.IGNORECASE)


class ChatError(RoutingError):
    """A chat request or model start failed with a message written for the UI.
    code: invalid, not_loaded, loaded, limit, memory, busy, engine, load, cancelled, context,
    unloaded, crashed, timeout, server."""

    def __init__(self, msg, code="error"):
        RoutingError.__init__(self, msg, code)


class ChatCancelled(ChatError):
    def __init__(self, msg="Stopped."):
        ChatError.__init__(self, msg, "cancelled")


# ---------------------------------------------------------------- engine and memory

def engine_dir():
    """(folder, label, verified) of the LM Studio runtime whose llama-server.exe the chat runs.
    The measurement needs a verified llama.dll; the chat only talks to llama-server, so an
    unverified (newer) runtime is used too."""
    try:
        d, label = routing.find_backend()
        return d, label, True
    except RoutingError as e:
        if e.code != "unverified":
            raise
        first = e
    for d in routing.backend_candidates():
        if os.path.isfile(os.path.join(d, "llama-server.exe")):
            return d, f"LM Studio runtime {os.path.basename(d)} (not verified for measurements)", False
    raise first


def engine_status():
    """{"ok": True, "label", "verified"} or {"ok": False, "error", "code"} for the page."""
    try:
        d, label, verified = engine_dir()
        evaluate.server_exe(d)
        return {"ok": True, "label": label, "verified": verified}
    except RoutingError as e:
        return {"ok": False, "error": str(e), "code": e.code}
    except Exception as e:   # a broken runtime folder must not break the status call
        return {"ok": False, "error": f"The LM Studio runtime could not be checked ({e.__class__.__name__}).",
                "code": "engine"}


def default_exe():
    return evaluate.server_exe(engine_dir()[0])


def _memory_status():
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class Status(ctypes.Structure):
            _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = Status()
        st.dwLength = ctypes.sizeof(st)
        if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(st)):
            return None
        return st
    except Exception:
        return None


def available_ram():
    """Available physical memory in bytes (Windows GlobalMemoryStatusEx), else None."""
    st = _memory_status()
    return int(st.ullAvailPhys) if st is not None else None


def working_set(proc):
    """Current working set of a running child in bytes (Windows), else None."""
    if os.name != "nt" or proc is None or proc.poll() is not None:
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        if not k32.K32GetProcessMemoryInfo(int(proc._handle), ctypes.byref(c), c.cb):
            return None
        return int(c.WorkingSetSize)
    except Exception:
        return None


def ram_margin(n_ctx, kv_tok=RAM_CTX_BYTES):
    """Memory a chat server needs beyond the weights: the KV cache (n_ctx tokens of kv_tok bytes,
    see kv_bytes_per_token) plus a base for the compute buffers and the process. For the OLMoE
    models of this project, file size plus this margin stays about 0.1 GB above the measured
    need (private commit plus the mapped weights) at every context size from 2,048 to 32,768."""
    return RAM_BASE_MARGIN + int(n_ctx) * int(kv_tok)


def _is_count(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _per_layer(v, n_layer):
    """A list of n_layer counts from a scalar or a per-layer array field, else None."""
    if _is_count(v):
        return [v] * n_layer
    if isinstance(v, list) and len(v) == n_layer and all(_is_count(x) for x in v):
        return list(v)
    return None


def kv_from_metadata(meta):
    """KV-cache bytes per context token (f16 K and V over every layer) from GGUF metadata, or
    None when the fields are missing. Key / value lengths default to embedding_length /
    head_count; an MLA model (DeepSeek-2 style) caches kv_lora_rank + the rope dimensions per
    layer, and a hybrid model with full_attention_interval N (Qwen3-Next style) has attention
    only in every N-th layer."""
    arch = meta.get("general.architecture") if isinstance(meta, dict) else None
    if not isinstance(arch, str):
        return None

    def get(name):
        return meta.get(f"{arch}.{name}")
    n_layer = get("block_count")
    if not _is_count(n_layer) or n_layer == 0:
        return None
    lora, rope = get("attention.kv_lora_rank"), get("rope.dimension_count")
    if _is_count(lora) and lora > 0:
        return n_layer * (lora + (rope if _is_count(rope) else 0)) * 2
    n_embd = get("embedding_length")
    heads = _per_layer(get("attention.head_count"), n_layer)
    kv_heads = _per_layer(get("attention.head_count_kv"), n_layer) if get("attention.head_count_kv") is not None \
        else heads
    if heads is None or kv_heads is None:
        return None
    interval = get("full_attention_interval")
    interval = interval if _is_count(interval) and interval > 1 else 1
    total = 0
    for i, (h, h_kv) in enumerate(zip(heads, kv_heads)):
        if not h_kv or (i + 1) % interval:
            continue                  # a layer without attention (hybrid / recurrent models)
        k, v = get("attention.key_length"), get("attention.value_length")
        if not _is_count(k) or not _is_count(v):
            if not _is_count(n_embd) or not h:
                return None
            k = k if _is_count(k) else n_embd // h
            v = v if _is_count(v) else n_embd // h
        total += h_kv * (k + v) * 2
    return total


def kv_bytes_per_token(path):
    """KV-cache bytes per context token of a model file; RAM_CTX_BYTES when its header cannot
    be read or lacks the fields (the first part of a split set holds the metadata)."""
    try:
        kv = kv_from_metadata(gguf_reader.parse_local(path)["metadata"])
    except Exception:   # unreadable or not a GGUF here: the generic figure
        return RAM_CTX_BYTES
    return kv if isinstance(kv, int) and 0 < kv <= KV_TOKEN_MAX else RAM_CTX_BYTES


def _gb(b):
    return f"{b / 1e9:.1f} GB"


# ---------------------------------------------------------------- input validation

def model_key(path):
    """Identity of a model file: another spelling of the same file (letter case, a junction or
    symlink, an 8.3 short name) gives the same key, so the file is not loaded twice."""
    p = os.path.abspath(path)
    try:
        p = os.path.realpath(p)
    except (OSError, ValueError):
        pass
    return os.path.normcase(p)


def _true_case(path):
    """The path with the file system's own letter case (local presets are normcase'd, so the
    label would otherwise be all lower case on Windows)."""
    try:
        real = os.path.realpath(path)
    except (OSError, ValueError):
        return path
    return real if os.path.normcase(real) == os.path.normcase(os.path.abspath(path)) else path


def display_name(path):
    """File name for messages, in the file system's own letter case."""
    return os.path.basename(_true_case(path))


def model_size(path):
    """Bytes of a model file; for the first part of a split set, all of its parts."""
    m = _SPLIT_NAME.fullmatch(os.path.basename(path))
    if not m or int(m["count"]) <= 1:
        return os.path.getsize(path)
    folder, total = os.path.dirname(path), 0
    for i in range(1, int(m["count"]) + 1):
        part = os.path.join(folder, f"{m['stem']}-{i:05d}-of-{m['count']}.gguf")
        try:
            total += os.path.getsize(part)
        except OSError:
            pass
    return total


def _strip_preset(raw):
    if not isinstance(raw, str):
        raise ValueError("Choose a model.")
    raw = raw.strip().strip('"')
    if raw.startswith("file:"):
        raw = raw[len("file:"):]
    return raw


def check_model_path(raw):
    """Absolute path of an existing local .gguf (a local preset id "file:..." also works);
    ValueError with a readable message otherwise."""
    p = _strip_preset(raw)
    if not p:
        raise ValueError("Choose a model.")
    if len(p) > 4096 or "\x00" in p:
        raise ValueError("Invalid model path.")
    if not os.path.isabs(p):
        raise ValueError("Give the full path of the .gguf file (for example C:\\models\\model.gguf).")
    if not p.lower().endswith(".gguf"):
        raise ValueError("The model must be a .gguf file.")
    sources._check_local_path(p)   # no UNC / device paths, reserved names or streams (no I/O)
    p = os.path.abspath(p)
    if not os.path.isfile(p):
        raise ValueError("The model file was not found: " + os.path.basename(p))
    m = _SPLIT_NAME.fullmatch(os.path.basename(p))
    if m and int(m["count"]) > 1 and int(m["number"]) != 1:
        raise ValueError("This is a later part of a split GGUF. Choose its first part (…-00001-of-"
                         + m["count"] + ".gguf).")
    return p


def stop_key(raw):
    """Model key for a stop request: the file does not have to exist any more."""
    p = _strip_preset(raw)
    if not p or len(p) > 4096 or "\x00" in p or not os.path.isabs(p):
        raise ValueError("Invalid model path.")
    sources._check_local_path(p)
    return model_key(p)


def check_ctx(v):
    if v is None:
        return CHAT_CTX
    lo, hi = CTX_RANGE
    if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
        raise ValueError(f"The context size must be a whole number of tokens between {lo} and {hi}.")
    return v


def check_threads(v):
    if v is None:
        return None
    lo, hi = THREADS_RANGE
    if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
        raise ValueError(f"The thread count must be a whole number between {lo} and {hi}.")
    return v


def check_messages(messages):
    """[{"role", "content"}] validated and cleaned: roles system / user / assistant, at most one
    system message and only first, the last message from the user. ValueError otherwise."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("The conversation is empty: write a message first.")
    if len(messages) > MAX_MESSAGES:
        raise ValueError(f"The conversation has more than {MAX_MESSAGES} messages. Start a new conversation.")
    out, total = [], 0
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") not in ROLES or not isinstance(m.get("content"), str):
            raise ValueError("Invalid message: every message needs a role (system, user or assistant) and a text.")
        role, content = m["role"], routing.clean_text(m["content"])
        if role == "system":
            if i != 0:
                raise ValueError("The system prompt must be the first message.")
            if len(content) > MAX_SYSTEM_CHARS:
                raise ValueError(f"The system prompt can contain at most {MAX_SYSTEM_CHARS:,} characters.")
            if not content.strip():
                continue          # an empty system prompt is the same as none
        if len(content) > MAX_MESSAGE_CHARS:
            raise ValueError(f"A message can contain at most {MAX_MESSAGE_CHARS:,} characters.")
        total += len(content)
        out.append({"role": role, "content": content})
    if total > MAX_CHAT_CHARS:
        raise ValueError(f"The conversation is longer than {MAX_CHAT_CHARS:,} characters. "
                         "Start a new conversation or shorten this one.")
    if not out or out[-1]["role"] != "user":
        raise ValueError("The last message must be the user's.")
    if not out[-1]["content"].strip():
        raise ValueError("The message is empty.")
    return out


def _number(params, name, lo, hi, what, integer=False):
    v = params.get(name)
    if v is None:
        return DEFAULT_PARAMS[name]
    if isinstance(v, bool) or not isinstance(v, int if integer else (int, float)) \
            or (not integer and not math.isfinite(v)) or not lo <= v <= hi:
        kind = "a whole number" if integer else "a number"
        raise ValueError(f"{what} must be {kind} between {lo:g} and {hi:g}.")
    return v if integer else float(v)


def check_params(params):
    """Sampling settings with defaults: temperature 0-2, top_p 0-1, max_tokens 1-8192,
    reasoning and parallel booleans. Unknown keys are ignored."""
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise ValueError("Invalid settings.")
    out = {"temperature": _number(params, "temperature", *TEMPERATURE_RANGE, "Temperature"),
           "top_p": _number(params, "top_p", *TOP_P_RANGE, "Top-p"),
           "max_tokens": _number(params, "max_tokens", *MAX_TOKENS_RANGE, "Max tokens", integer=True)}
    for name in ("reasoning", "parallel"):
        v = params.get(name, DEFAULT_PARAMS[name])
        if not isinstance(v, bool):
            raise ValueError(f"Invalid setting: {name} must be true or false.")
        out[name] = v
    return out


def build_payload(messages, params):
    """The /v1/chat/completions request for llama-server."""
    p = {"messages": messages, "stream": True, "temperature": params["temperature"], "top_p": params["top_p"],
         "max_tokens": params["max_tokens"], "cache_prompt": True, "return_progress": True}
    if params.get("reasoning"):
        p["chat_template_kwargs"] = {"enable_thinking": True}
    else:
        # like evaluate's SERVER_FLAGS (--reasoning-budget 0), per request
        p["chat_template_kwargs"] = {"enable_thinking": False}
        p["reasoning_budget_tokens"] = 0
    return p


def chat_command(exe, path, n_ctx, threads):
    return [exe, "-m", path, "-c", str(n_ctx), "-t", str(threads)] + CHAT_FLAGS


# ---------------------------------------------------------------- upstream errors

_CTX_NUMBERS = re.compile(r"\((\d+) tokens\).*?\((\d+) tokens\)")


def _error_obj(body):
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict):
        return err
    return {"message": str(err)} if err else {}


def context_error(err, n_ctx=None):
    """ChatError for llama-server's "exceeds the available context size", else None."""
    msg = str(err.get("message") or "")
    if err.get("type") != "exceed_context_size_error" and not ("exceed" in msg.lower() and "context" in msg.lower()):
        return None
    need, have = err.get("n_prompt_tokens"), err.get("n_ctx") or n_ctx
    if not isinstance(need, int):
        m = _CTX_NUMBERS.search(msg)
        if m:
            need, have = int(m.group(1)), have or int(m.group(2))
    detail = f" (it needs about {need:,} tokens, the window holds {have:,})" if isinstance(need, int) and isinstance(have, int) else ""
    return ChatError("The conversation no longer fits in the model's context window" + detail + ". "
                     "Start a new conversation, or shorten this one by deleting earlier messages.",
                     "context")


def upstream_error(status, body, n_ctx=None):
    err = _error_obj(body)
    ctx = context_error(err, n_ctx)
    if ctx is not None:
        return ctx
    msg = str(err.get("message") or "")[:300]
    where = f" ({status})" if status else ""
    return ChatError("llama-server returned an error" + where + (": " + msg if msg else ""), "server")


def _rate(n, ms):
    try:
        return round(1000.0 * n / ms, 2) if n and ms and ms > 0 else None
    except TypeError:
        return None


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


# ---------------------------------------------------------------- the manager

class _Server:
    """One chat model: its llama-server (once started) and its bookkeeping. Fields change under
    ChatManager._lock."""

    def __init__(self, path, n_ctx, threads, size, kv_tok=RAM_CTX_BYTES):
        self.path, self.key, self.label = path, model_key(path), display_name(path)
        self.n_ctx, self.threads, self.size, self.kv_tok = n_ctx, threads, size, kv_tok
        self.gen = threading.Lock()     # one answer at a time: llama-server runs with one slot
        self.state = "loading"          # loading -> ready
        self.srv = None
        self.cancel = threading.Event()   # set: a loading server is killed (LlamaServer watches it)
        self.stopping = False
        self.active = 0                 # requests being answered
        self.conns = set()              # their upstream sockets, shut on stop
        self.created = time.time()
        self.loaded_at = None
        self.load_seconds = None
        self.last_used = time.monotonic()
        self.elapsed = 0.0              # seconds spent loading so far
        self.routing = None             # did the last answer report expert routing (None: no answer yet)
        self.server_ctx = None          # n_ctx reported by llama-server's /props

    @property
    def ctx(self):
        return self.server_ctx or self.n_ctx

    def info(self, now):
        out = {"path": self.path, "label": self.label, "state": self.state, "n_ctx": self.ctx,
               "threads": self.threads, "size": self.size, "busy": self.active > 0, "routing": self.routing}
        if self.state == "loading":
            out["elapsed"] = round(self.elapsed, 1)
        else:
            out["loaded_at"] = int(self.loaded_at or 0)
            out["load_seconds"] = self.load_seconds
            out["idle_seconds"] = 0 if self.active else int(max(0.0, now - self.last_used))
            ws = working_set(self.srv.proc if self.srv else None)
            if ws is not None:
                out["memory"] = ws
        return out


class ChatManager:
    """At most max_servers llama-servers (one per model) for chatting.

    exe:         callable returning llama-server.exe's path (default: the LM Studio runtime)
    cmd_factory: callable(exe, path, n_ctx, threads) -> command line (tests: a fake server)
    ram_reader:  callable returning available physical memory in bytes, or None to skip the check
    idle_timeout: seconds without a request before a server is stopped
    """

    def __init__(self, exe=None, cmd_factory=None, ram_reader=available_ram, idle_timeout=IDLE_SHUTDOWN,
                 max_servers=MAX_SERVERS, start_timeout=None, read_timeout=READ_TIMEOUT, held_reader=None):
        self._exe = exe or default_exe
        self._cmd = cmd_factory or chat_command
        self._ram = ram_reader
        self._held = held_reader or (lambda e: working_set(e.srv.proc if e.srv else None))
        self.idle_timeout = idle_timeout
        self.max_servers = max_servers
        self.start_timeout = start_timeout
        self.read_timeout = read_timeout
        self._lock = threading.Lock()
        self._gen = threading.Lock()     # one answer at a time unless params.parallel (and then
                                         # still one per model: _Server.gen)
        self._servers = {}               # model key -> _Server
        self._events = deque(maxlen=10)  # recent automatic unloads, for the page
        self._reaper = None
        self._closed = False
        atexit.register(self.close)

    # ---- queries
    def status(self):
        now = time.monotonic()
        with self._lock:
            entries = list(self._servers.values())
        return [e.info(now) for e in entries]

    def events(self):
        with self._lock:
            return list(self._events)

    def get(self, path):
        with self._lock:
            return self._servers.get(model_key(path))

    def is_ready(self, path):
        e = self.get(path)
        return e is not None and e.state == "ready"

    def busy(self):
        """True while any chat server answers."""
        with self._lock:
            return any(e.active for e in self._servers.values())

    # ---- start
    def reserve(self, model_path, n_ctx=CHAT_CTX, threads=None):
        """Claim a slot for model_path: the existing entry when it is already loaded or loading,
        else a new "loading" entry. ChatError when two models are loaded, the RAM clearly does
        not suffice, or the model runs with another context size (the one asked for or the one
        llama-server serves both count as the same)."""
        path = os.path.abspath(model_path)
        key = model_key(path)
        n_ctx = check_ctx(n_ctx)
        threads = threads or max(1, os.cpu_count() or 4)
        try:
            size = model_size(path)
        except OSError:
            raise ChatError("The model file was not found: " + os.path.basename(path), "invalid") from None
        with self._lock:
            e = self._servers.get(key)
        kv_tok = e.kv_tok if e is not None else kv_bytes_per_token(path)   # header read: not under _lock
        with self._lock:
            if self._closed:
                raise ChatError("The app is shutting down.", "busy")
            e = self._servers.get(key)
            if e is not None:
                if n_ctx not in (e.n_ctx, e.server_ctx):
                    asked = f" ({e.n_ctx:,} asked; the model allows {e.ctx:,})" \
                        if e.server_ctx and e.server_ctx != e.n_ctx else ""
                    raise ChatError(f"{e.label} is already loaded with a context of {e.ctx:,} tokens{asked}. "
                                    "Unload it first to change the context size.", "loaded")
                return e
            if len(self._servers) >= self.max_servers:
                names = " and ".join(x.label for x in self._servers.values())
                raise ChatError(f"{len(self._servers)} models are already loaded ({names}). "
                                "Unload one of them before loading another.", "limit")
            self._check_ram(path, size, n_ctx, kv_tok)
            e = _Server(path, n_ctx, threads, size, kv_tok)
            self._servers[key] = e
            return e

    def _check_ram(self, path, size, n_ctx, kv_tok=RAM_CTX_BYTES):
        """Refuse when the chat models' file sizes plus a margin clearly exceed the memory that is
        free or held by the running chat servers. Caller holds _lock.

        A running server's whole working set counts as available, also the part above its
        estimate: most of that surplus is clean file pages of repacked weights that are never
        read again, which Windows trims for free when the next model needs the memory."""
        if self._ram is None:
            return
        avail = self._ram()
        if not isinstance(avail, (int, float)) or avail <= 0:
            return       # unknown (not Windows): no check
        others = list(self._servers.values())
        need = size + ram_margin(n_ctx, kv_tok) + sum(o.size + ram_margin(o.n_ctx, o.kv_tok) for o in others)
        held = 0
        for o in others:
            try:
                held += self._held(o) or 0
            except Exception:
                pass
        have = avail + held
        if need > have:
            label = display_name(path)
            what = "the two chat models need" if others else f"{label} needs"
            raise ChatError(f"Not enough memory to load {label}: {what} about {_gb(need)} "
                            f"(file sizes plus working memory), but only about {_gb(have)} is available. "
                            "Unload a model or close other programs first.", "memory")

    def load(self, entry, progress=None):
        """Start the reserved entry's llama-server (blocking; seconds to minutes). progress(seconds)
        is called while it loads. Returns the entry's info; ChatError on failure (the entry is
        then gone), ChatCancelled when stop() ran meanwhile."""
        e = entry
        with self._lock:
            if e.state == "ready":
                return e.info(time.monotonic())
        t0 = time.time()
        try:
            if e.cancel.is_set():
                raise ChatCancelled("Loading was stopped.")
            try:
                exe = self._exe()
            except RoutingError as ex:
                raise ChatError(str(ex), "engine") from None
            srv = evaluate.LlamaServer(exe, e.path, e.threads, cancel=e.cancel, n_ctx=e.n_ctx,
                                       cmd=self._cmd(exe, e.path, e.n_ctx, e.threads))
            with self._lock:
                e.srv = srv
            timeout = self.start_timeout or (120 + 30 * e.size / 1e9)

            def on_progress(s):
                e.elapsed = s
                if progress:
                    progress(s)
            try:
                srv.start(timeout=timeout, progress=on_progress)
            except evaluate.EvalCancelled:
                raise ChatCancelled("Loading was stopped.") from None
            except RoutingError as ex:
                if e.cancel.is_set():
                    raise ChatCancelled("Loading was stopped.") from None
                raise ChatError(f"Could not load {e.label}: {ex}", "load") from None
            e.server_ctx = self._server_ctx(srv)
        except BaseException:
            self._discard(e)
            raise
        with self._lock:
            if e.stopping or self._servers.get(e.key) is not e:
                cancelled = True
            else:
                cancelled = False
                e.state = "ready"
                e.loaded_at = time.time()
                e.load_seconds = round(time.time() - t0, 1)
                e.last_used = time.monotonic()
                self._ensure_reaper()
        if cancelled:
            self._discard(e)
            raise ChatCancelled("Loading was stopped.")
        return e.info(time.monotonic())

    def start(self, model_path, n_ctx=CHAT_CTX, threads=None, progress=None):
        """reserve() + load(): the model's server is ready when this returns."""
        e = self.reserve(model_path, n_ctx, threads)
        if e.state == "ready":
            return e.info(time.monotonic())
        return self.load(e, progress)

    @staticmethod
    def _server_ctx(srv):
        try:
            code, props = srv._request("GET", "/props", None, timeout=10)
        except (OSError, http.client.HTTPException):
            return None
        settings = props.get("default_generation_settings") if code == 200 else None
        n = settings.get("n_ctx") if isinstance(settings, dict) else None
        return n if isinstance(n, int) and n > 0 else None

    def _discard(self, e):
        """Remove a failed / cancelled entry and stop its process."""
        with self._lock:
            if self._servers.get(e.key) is e:
                del self._servers[e.key]
            srv = e.srv
        if srv is not None:
            srv.stop()

    # ---- stop
    def stop(self, model_path, reason=None):
        """Stop one model's server (also while it loads or answers). True when one was found."""
        with self._lock:
            e = self._servers.pop(model_key(model_path), None)
        if e is None:
            return False
        self._shutdown(e, reason)
        return True

    def stop_all(self, reason=None):
        """Stop every chat server; the measurement and the verification call this before they
        start (they need the memory and every CPU core). Returns how many were stopped."""
        with self._lock:
            entries = list(self._servers.values())
            self._servers.clear()
        for e in entries:
            self._shutdown(e, reason)
        return len(entries)

    def close(self):
        """Stop everything for good (app exit)."""
        with self._lock:
            self._closed = True
        self.stop_all()

    _REASONS = {"idle": "Unloaded {label} after {minutes} minutes without use.",
                "crashed": "llama-server of {label} stopped unexpectedly.",
                "measurement": "Unloaded {label}: a measurement needs the memory and every CPU core.",
                "verification": "Unloaded {label}: a verification needs the memory and every CPU core."}

    def _note(self, e, reason, detail=""):
        text = self._REASONS.get(reason)
        if text is None:
            return
        msg = text.format(label=e.label, minutes=max(1, round(self.idle_timeout / 60)))
        if detail:
            msg += " " + detail
        with self._lock:
            self._events.append({"path": e.path, "label": e.label, "reason": reason, "message": msg,
                                 "at": int(time.time())})

    def _shutdown(self, e, reason):
        with self._lock:
            e.stopping = True
            socks = list(e.conns)
            srv = e.srv
            was_ready = e.state == "ready"
        if was_ready or reason in ("measurement", "verification"):
            self._note(e, reason)         # before the (slower) process stop: the page sees it at once
        e.cancel.set()                    # a loading server: LlamaServer's watcher kills it
        for s in socks:
            _abort(s)
        if srv is not None:
            srv.stop()

    # ---- idle shutdown
    def _ensure_reaper(self):
        """Caller holds _lock."""
        if self._reaper is None or not self._reaper.is_alive():
            self._reaper = threading.Thread(target=self._reap_loop, daemon=True, name="chat-idle")
            self._reaper.start()

    def _reap_loop(self):
        interval = min(30.0, max(0.05, self.idle_timeout / 4))
        while True:
            time.sleep(interval)
            now = time.monotonic()
            idle, dead = [], []
            with self._lock:
                if self._closed or not self._servers:
                    self._reaper = None
                    return
                for key, e in list(self._servers.items()):
                    if e.state != "ready":
                        continue
                    if e.srv is not None and e.srv.proc is not None and e.srv.proc.poll() is not None:
                        dead.append(self._servers.pop(key))
                    elif not e.active and now - e.last_used >= self.idle_timeout:
                        idle.append(self._servers.pop(key))
            for e in idle:
                self._shutdown(e, "idle")
            for e in dead:
                self._shutdown(e, None)
                self._note(e, "crashed", self._hint(e))

    @staticmethod
    def _hint(e):
        srv = e.srv
        lines = list(srv.err) if srv is not None else []
        hint = next((x for x in reversed(lines) if "error" in x.lower()), "")
        return hint[:200]

    # ---- chat
    def send(self, model_path, messages, params, on_delta, cancel=None):
        """Stream one answer to the full message history. on_delta(obj) gets, in order:
        {"status": "waiting"} while another answer is generated (with params["parallel"] only
        while the same model answers: its llama-server has one slot),
        {"status": "prompt"} when the request goes out, {"progress": {"done", "total", "cached"}}
        while llama-server reads the prompt, {"reasoning": text} (only when params["reasoning"])
        and {"delta": text} pieces, plus the expert-routing events of an engine that reports them
        (docs/chat-expert-events.md: experts_meta, route, route_sum, route_note; checked by
        expert_events.RouteFilter). Returns the summary (tokens, ttft, tps, finish, context use,
        "experts": the routing summary or None).
        ChatCancelled when cancel (a threading.Event) is set or on_delta raises it; ChatError
        with code "context" when the history does not fit into the context window."""
        cancel = cancel or threading.Event()
        messages = check_messages(messages)
        params = check_params(params)
        key = model_key(model_path)
        with self._lock:
            e = self._servers.get(key)
            if e is None or e.state != "ready":
                label = e.label if e is not None else display_name(model_path)
                if e is not None:
                    raise ChatError(f"{label} is still loading. Wait until it is ready.", "not_loaded")
                raise ChatError(f"{label} is not loaded. Load it first.", "not_loaded")
            e.active += 1
            e.last_used = time.monotonic()
        try:
            # The model's own lock always: a second request for the same model would otherwise
            # sit silently in llama-server's queue (no headers, no pings) and could hit the read
            # timeout. The global lock first (always in this order) unless params["parallel"].
            locks = [e.gen] if params["parallel"] else [self._gen, e.gen]
            held = []
            try:
                waited = False
                for lock in locks:
                    while not lock.acquire(timeout=0.1):
                        if cancel.is_set():
                            raise ChatCancelled()
                        if e.stopping:
                            raise ChatError(f"{e.label} was unloaded.", "unloaded")
                        if not waited:
                            waited = True
                            on_delta({"status": "waiting"})
                    held.append(lock)
                return self._generate(e, messages, params, on_delta, cancel)
            finally:
                for lock in reversed(held):
                    lock.release()
        finally:
            with self._lock:
                e.active -= 1
                e.last_used = time.monotonic()

    def _generate(self, e, messages, params, on_delta, cancel):
        if cancel.is_set():
            raise ChatCancelled()
        srv = e.srv
        payload = build_payload(messages, params)
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=self.read_timeout)
        done = threading.Event()
        # the raw socket: http.client hands it to the response (and sets conn.sock to None) when
        # the response ends with the connection, so the abort and the cleanup keep their own handle
        held = {"sock": None, "resp": None}

        def watch():   # Stop / closed tab: shut the socket, llama-server then drops the request
            while not done.wait(0.1):
                if cancel.is_set():
                    _abort(held["sock"])
        st = {"finish": None, "timings": None, "chunks": 0, "t_first": None, "hidden": 0, "ended": False,
              "progress": None, "route": expert_events.RouteFilter()}
        t0 = time.perf_counter()
        try:
            try:
                conn.connect()
                held["sock"] = conn.sock
                with self._lock:
                    if e.stopping:
                        raise ChatError(f"{e.label} was unloaded.", "unloaded")
                    e.conns.add(held["sock"])
                threading.Thread(target=watch, daemon=True, name="chat-cancel").start()
                conn.request("POST", "/v1/chat/completions", body=json.dumps(payload).encode("utf-8"),
                             headers=srv._headers())
                on_delta({"status": "prompt"})   # the request is with llama-server: it reads the prompt
                r = held["resp"] = conn.getresponse()
                if r.status != 200:
                    try:
                        body = json.loads(r.read() or b"{}")
                    except ValueError:
                        body = {}
                    raise upstream_error(r.status, body, e.ctx)
                while True:
                    if cancel.is_set():
                        raise ChatCancelled()
                    line = r.readline()
                    if not line:
                        break
                    line = line.strip()
                    if line.startswith(b"error:"):
                        raise upstream_error(None, _json(line[6:]), e.ctx)
                    if not line.startswith(b"data:"):
                        continue             # blank separators and ": ping" comments
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        st["ended"] = True
                        break
                    obj = _json(data)
                    if obj.get("error") is not None and not obj.get("choices"):
                        raise upstream_error(None, obj, e.ctx)
                    self._event(obj, st, params, on_delta)
            except (OSError, http.client.HTTPException) as ex:
                if cancel.is_set():
                    raise ChatCancelled() from None
                raise self._lost(e, isinstance(ex, TimeoutError)) from None
        finally:
            done.set()
            if held["resp"] is not None:
                held["resp"].close()   # owns the socket when the response ends the connection
            conn.close()
            with self._lock:
                e.conns.discard(held["sock"])
                e.last_used = time.monotonic()
        if cancel.is_set():
            raise ChatCancelled()
        if not st["ended"] and st["finish"] is None:
            raise self._lost(e, False)
        return self._summary(e, st, t0)

    @staticmethod
    def _event(obj, st, params, on_delta):
        if isinstance(obj.get("timings"), dict):
            st["timings"] = obj["timings"]
        if "moeatlas" in obj:                   # expert routing (docs/chat-expert-events.md)
            for ev in st["route"].feed(obj["moeatlas"]):
                on_delta(ev)
        pp = obj.get("prompt_progress")
        if isinstance(pp, dict):
            prog = {"done": _num(pp.get("processed")), "total": _num(pp.get("total")), "cached": _num(pp.get("cache"))}
            if prog != st["progress"]:
                st["progress"] = prog
                on_delta({"progress": prog})
        for ch in obj.get("choices") or []:
            if not isinstance(ch, dict):
                continue
            d = ch.get("delta") or ch.get("message") or {}
            if isinstance(d, dict):
                think = d.get("reasoning_content")
                piece = d.get("content")
                if isinstance(think, str) and think:
                    st["chunks"] += 1
                    st["t_first"] = st["t_first"] or time.perf_counter()
                    if params.get("reasoning"):
                        on_delta({"reasoning": think})
                    else:
                        st["hidden"] += len(think)
                if isinstance(piece, str) and piece:
                    st["chunks"] += 1
                    st["t_first"] = st["t_first"] or time.perf_counter()
                    on_delta({"delta": piece})
            if ch.get("finish_reason"):
                st["finish"] = ch["finish_reason"]

    def _summary(self, e, st, t0):
        tm = st["timings"] or {}
        end = time.perf_counter()
        n, ms = _num(tm.get("predicted_n")), _num(tm.get("predicted_ms"))
        tps = _num(tm.get("predicted_per_second"))
        if not n and st["chunks"] and st["t_first"]:     # no timings: one chunk ~ one token
            n, ms = st["chunks"], 1000.0 * (end - st["t_first"])
        if tps is None:
            tps = _rate(n, ms)
        prompt_n, cache_n = _num(tm.get("prompt_n")), _num(tm.get("cache_n"))
        used = None
        if prompt_n is not None:
            used = int((cache_n or 0) + prompt_n + (n or 0))
        out = {"model": e.label, "tokens": int(n) if n else 0, "prompt_tokens": prompt_n, "cached_tokens": cache_n,
               "context_used": used, "n_ctx": e.ctx,
               "ttft": round(st["t_first"] - t0, 2) if st["t_first"] else None,
               "tps": round(tps, 2) if tps else None,
               "prompt_tps": _rate(prompt_n, _num(tm.get("prompt_ms"))),
               "seconds": round(end - t0, 2), "finish": st["finish"],
               "truncated": st["finish"] == "length",
               "context_full": bool(st["finish"] == "length" and used is not None and used >= e.ctx - 1)}
        if st["hidden"]:
            out["reasoning_hidden"] = st["hidden"]
        out["experts"] = st["route"].summary()
        e.routing = st["route"].reported
        return out

    def _lost(self, e, timed_out):
        """The error for an answer that broke off: unloaded, crashed, stalled or a dropped connection."""
        if e.stopping:
            return ChatError(f"{e.label} was unloaded while it was answering.", "unloaded")
        proc = e.srv.proc if e.srv else None
        if proc is not None:
            try:
                proc.wait(2)     # a reset connection usually means the process is exiting
            except Exception:
                pass
        if proc is not None and proc.poll() is not None:
            with self._lock:
                if self._servers.get(e.key) is e:
                    del self._servers[e.key]
            hint = self._hint(e)
            self._shutdown(e, None)
            self._note(e, "crashed", hint)
            return ChatError(f"llama-server of {e.label} stopped while answering"
                             + (": " + hint if hint else "") + ". Load the model again.", "crashed")
        if timed_out:
            t = self.read_timeout
            span = f"{t // 60:g} minutes" if t >= 120 else f"{t:g} seconds"
            return ChatError(f"llama-server sent no data for {span}.", "timeout")
        return ChatError("The connection to llama-server was lost.", "server")


def _json(data):
    try:
        obj = json.loads(data)
    except ValueError:
        return {}
    return obj if isinstance(obj, dict) else {}


def _abort(sock):
    """Shut an upstream socket from another thread: the blocked read returns at once."""
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def memory_info():
    """{"total", "available"} physical memory in bytes (None when unknown)."""
    return {"total": total_ram(), "available": available_ram()}


_DEFAULT = None
_DEFAULT_LOCK = threading.Lock()


def default_manager():
    """The process-wide manager (created on first use)."""
    global _DEFAULT
    with _DEFAULT_LOCK:
        if _DEFAULT is None:
            _DEFAULT = ChatManager()
        return _DEFAULT


def _repl(path):   # pragma: no cover - manual smoke test: python -m moeatlas.chat C:\models\model.gguf
    mgr = ChatManager()
    try:
        info = mgr.start(path, progress=lambda s: print(f"loading {s:.0f} s", end="\r"))
        print("ready:", info)
        history = []
        while True:
            question = input("> ")
            history.append({"role": "user", "content": question})
            parts = []

            def show(ev):
                if "delta" in ev:
                    parts.append(ev["delta"])
                    print(ev["delta"], end="", flush=True)
            stats = mgr.send(path, history, {}, show)
            history.append({"role": "assistant", "content": "".join(parts)})
            print("\n", stats)
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        mgr.close()


if __name__ == "__main__":   # pragma: no cover
    _repl(sys.argv[1])
