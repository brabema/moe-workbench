"""Verification: compare an original GGUF with pruned versions of it on the user's own task.

For every model, in order (the original first):

1. Perplexity on the task texts and on general English control texts, computed
   by routing_worker.py with LM Studio's verified llama.dll. The original's run also saves its
   top-K next-token log-probabilities, so every later model is compared with it position by
   position: KL divergence and top-1 agreement, with paired error bars over blocks of positions.
2. llama-server.exe from the same engine folder serves the model: a fixed speed probe (CPU
   prompt processing and generation tokens/s) and greedy answers to the user's prompts,
   optionally checked against expected words.

Models never run at the same time. A failing pruned model is recorded and the run goes on; a
failing original stops the run (nothing to compare with). The raw results of every finished
model are cached per (original, evaluation set): a later check with the same texts and prompts
only runs the models it has not seen yet.
"""
import hashlib
import http.client
import json
import math
import os
import re
import secrets
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import unicodedata
from collections import deque

from . import gguf_reader, routing, routing_worker, sources
from .procutil import cpu_snapshot, kill_on_close, memory_stats, other_cpu_share, total_ram
from .routing import MeasureCancelled, RoutingError

MAX_CANDIDATES = 4
MAX_TEXTS = 500
MAX_CHARS = 400_000          # task texts together; every model reads all of them
MAX_PROMPTS = 50
MAX_PROMPT_CHARS = 8000
MAX_EXPECT = 8               # expected words per prompt
MAX_TOKENS_RANGE = (16, 1024)
DEFAULT_MAX_TOKENS = 200
PPL_CTX = 2048
SERVER_CTX = 4096
CACHE_VERSION = 2            # the last record per original (server page state)
RUNS_VERSION = 2             # cached raw rows per (original, evaluation set); 2: warm-up probe,
                             # CPU contention and the memory breakdown
MAX_RUN_DIRS = 6             # evaluation sets kept on disk (each holds the original's reference)
MIN_BLOCKS = 4               # fewer blocks of positions give no error bar
# Student-t 95% quantiles (two-sided 90% interval) by degrees of freedom: with few blocks the
# normal 1.645 would cover only ~80% (k=4) to ~87% (k=13) and call noise a clear change.
T90 = {3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812, 11: 1.796,
       12: 1.782, 13: 1.771, 14: 1.761, 15: 1.753, 16: 1.746, 17: 1.740, 18: 1.734, 19: 1.729, 20: 1.725,
       25: 1.708, 30: 1.697, 40: 1.684, 60: 1.671, 120: 1.658}
BUSY_OTHER_LIMIT = 0.10      # other programs used more of the CPU than this during the speed probe

# Rough speeds for the time estimate before the original has run (i5-class CPU, 4 threads,
# a few-GB MoE); after the original the estimate uses its measured times.
EST_LOAD_S = 30.0
EST_PPL_TPS = 26.0
EST_GEN_TPS = 12.0
EST_CHARS_PER_TOKEN = 3.5

# General English prose: what pruning for one task costs elsewhere.
CONTROL_EN = [
    "The old harbour town wakes up slowly. Fishing boats return before sunrise, and the market stalls open "
    "while the streets are still wet from the night's rain. Merchants call out the prices of fresh sardines, "
    "and the smell of coffee drifts from the small cafes near the water. By noon the square is crowded with "
    "visitors who come to see the medieval church and the narrow lanes that climb the hill behind it.",
    "Bread making is one of the oldest crafts in the world. Flour, water, salt and yeast are mixed into a dough, "
    "which is kneaded until it becomes smooth and elastic. The dough then rests, giving the yeast time to produce "
    "gas that makes it rise. A long, slow fermentation develops flavour, while a hot oven creates the crisp crust "
    "that so many people love. Every region has its own traditions, from flat breads to dense rye loaves.",
    "In the eighteenth century, scientists began to measure the world with new precision. Expeditions travelled "
    "to the equator and to the Arctic to determine the exact shape of the Earth. Their results showed that the "
    "planet is slightly flattened at the poles, just as Newton had predicted. These measurements laid the "
    "foundation for modern geodesy and for the maps that we still use today.",
    "Learning a new language as an adult can feel slow at first. Words seem to slip away, and grammar rules "
    "appear endless. Yet steady practice brings results: reading short stories, listening to podcasts, and "
    "speaking with patient friends all help. After a few months, many learners notice that they no longer "
    "translate every sentence in their heads, and conversation starts to flow more naturally.",
    "The forest was quiet except for the sound of a distant woodpecker. Sunlight fell through the tall pines "
    "and painted bright patches on the moss. A narrow path led down to a stream, where the water was so clear "
    "that every stone on the bottom could be seen. Hikers often stop here to rest, fill their bottles, and "
    "listen to the gentle rush of the current before continuing toward the mountain pass.",
    "Good public transport changes the life of a city. When buses and trams run often and on time, people "
    "leave their cars at home, the air becomes cleaner and the streets feel safer. Planners must balance the "
    "cost of new lines with the needs of growing neighbourhoods, and they often begin with simple measures, "
    "such as dedicated bus lanes and clear timetables, before investing in larger projects.",
    "A small vegetable garden can feed a family for much of the summer. The work begins in early spring, when "
    "the soil is turned and mixed with compost. Tomatoes and peppers need warmth and plenty of sun, while "
    "lettuce and spinach prefer cooler days. Regular watering in the evening, a layer of straw to keep the "
    "ground moist, and a little patience are usually enough for a generous harvest.",
    "The first bicycles had no pedals at all. Riders pushed themselves along with their feet, which made the "
    "machines tiring on long trips and dangerous on hills. Pedals attached to the front wheel came next, and "
    "later the chain drive allowed two wheels of equal size. With air-filled tyres and simple brakes, the "
    "bicycle soon became an affordable way for workers to travel to factories and offices.",
    "When a storm approaches the coast, the sky turns a heavy grey and the wind changes direction several "
    "times. Fishermen pull their boats higher onto the beach, and shopkeepers bring their signs inside. The "
    "first drops of rain are large and warm, but within minutes the water falls in sheets. By the next "
    "morning the air is cool and clean, and the sand is covered with seaweed and broken shells.",
    "Libraries have changed a great deal over the past few decades. Besides books, they now lend films, "
    "music and even tools, and many of them offer free internet access and quiet rooms for study. Librarians "
    "help visitors find reliable information, organise reading clubs for children, and teach older people "
    "how to use a computer. For many towns, the library is one of the last truly public spaces.",
    "Most people underestimate how much sleep affects their daily life. After a short night, attention "
    "drifts, small decisions take longer, and even the mood becomes fragile. Doctors recommend going to bed "
    "at a regular time, keeping the bedroom dark and cool, and avoiding bright screens late in the evening. "
    "Such habits sound simple, yet they often help more than any coffee.",
    "Glass is made by melting sand together with soda ash and lime at a very high temperature. The glowing "
    "liquid can be blown into bottles, pressed into moulds or floated on a bath of molten tin to produce "
    "perfectly flat window panes. As it cools, the glass must be heated and cooled again slowly, otherwise "
    "hidden stresses remain inside and the finished piece may crack without warning.",
    "The village football club plays its home matches on a field behind the old school. On Saturday "
    "afternoons parents and grandparents gather along the fence, and the children who are too young to play "
    "chase each other near the goal. The team rarely wins the league, but the season always ends with a "
    "long dinner where coaches, players and neighbours tell stories about the year.",
    "The small town's market comes alive on Saturday morning. Farmers set out fresh vegetables, homemade cheese, "
    "and baskets of eggs at dawn, and shoppers stroll between the stalls. Many come to catch up with friends, "
    "talk about the week's events, and try the new season's apples with a savory scone.",
    "Baking bread takes patience. Mix the flour, water, salt, and starter thoroughly, then cover the dough and "
    "let it rest. The yeasts and bacteria in the starter produce gas, which makes the dough rise and gives it "
    "a mild tang. In a hot oven, the loaf develops a crisp crust and stays soft and airy inside.",
    "Pest, Buda, and Old Buda united in 1873 to form Budapest. The new capital grew quickly, gaining broad avenues, "
    "apartment buildings, bridges, factories, and a Parliament building on the Danube. The Chain Bridge had linked "
    "the two banks since the mid-nineteenth century, but the city's rapid expansion began after unification.",
    "Learning a language as an adult can feel slow at first. Words are easy to forget, and the grammar rules "
    "seem endless. Regular practice pays off. Short stories, audiobooks, and conversations with patient friends "
    "all help. After a few months, many learners realize they can follow a conversation without mentally "
    "translating every sentence.",
    "The only sound in the forest was a distant woodpecker. Sunlight filtered through the tall beech trees "
    "and cast bright patches on the moss. A narrow trail led down to a stream so clear that every pebble "
    "was visible. Hikers often rested there before continuing toward the ridge.",
    "Good public transit can change how a city functions. When buses and trams run frequently and on time, "
    "people leave their cars at home, the air gets cleaner, and the streets become safer. Planners have to "
    "balance costs with the needs of growing neighborhoods, so they often start by adding bus lanes.",
    "Goulash soup is one of Hungary's best-known dishes. Fry onions in fat, then add diced beef, paprika, "
    "and a little caraway. When the meat starts to soften, add potatoes, carrots, and parsley root. "
    "Many cooks add small pinched noodles and serve the soup with fresh bread.",
    "Vineyards are especially busy in autumn. The whole family gathers for the harvest, cutting bunches into "
    "buckets and carrying them to the press house in baskets. The grape juice ferments for several weeks "
    "and fills the cellar with a sweet smell. Growers often taste the previous year's wine and compare the vintages.",
    "The school year begins in early September. During the first few days, children tell stories about their "
    "summer holidays and teachers help them settle back into a learning routine. Tests, field trips, and school "
    "celebrations follow throughout the year. In June, the students receive their report cards.",
    "Water is densest at about four degrees Celsius, so lakes freeze from the surface down. Beneath the ice, "
    "the water stays above freezing, allowing fish and other organisms to survive the winter. If water "
    "behaved like most liquids, lakes would freeze from the bottom up and life at depth would be much harder.",
    "The village library is small and rarely empty. In the afternoon, children browse picture books, older "
    "readers catch up on the news, and the librarian helps people find novels they have been looking for. "
    "Once a month an author comes to meet readers, filling the room and keeping the conversation going well "
    "into the evening.",
]

CONTROL_SETS = {"en": CONTROL_EN}


class EvalCancelled(MeasureCancelled):
    def __init__(self):
        RoutingError.__init__(self, "Evaluation cancelled.")


# ---------------------------------------------------------------- input validation

def check_prompts(prompts):
    """[{"prompt": str, "expect": [str]}] validated; ValueError with a readable message."""
    if prompts is None:
        return []
    if not isinstance(prompts, list):
        raise ValueError("Invalid question list.")
    if len(prompts) > MAX_PROMPTS:
        raise ValueError(f"Provide at most {MAX_PROMPTS} questions.")
    out = []
    for p in prompts:
        if not isinstance(p, dict) or not isinstance(p.get("prompt"), str):
            raise ValueError("Invalid question.")
        text = routing.clean_text(p["prompt"]).strip()
        if not text:
            continue
        if len(text) > MAX_PROMPT_CHARS:
            raise ValueError(f"Each question can contain at most {MAX_PROMPT_CHARS} characters.")
        expect = p.get("expect") or []
        if not isinstance(expect, list) or len(expect) > MAX_EXPECT or not all(isinstance(e, str) for e in expect):
            raise ValueError("Invalid expected answer.")
        expect = [e for e in (routing.clean_text(e).strip() for e in expect) if e]
        if any(len(e) > 500 for e in expect):
            raise ValueError("Each expected answer can contain at most 500 characters.")
        out.append({"prompt": text, "expect": expect})
    return out


def check_max_tokens(v):
    if v is None:
        return DEFAULT_MAX_TOKENS
    lo, hi = MAX_TOKENS_RANGE
    if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
        raise ValueError(f"Answer length must be between {lo} and {hi} tokens.")
    return v


def check_eval_texts(texts):
    texts = routing.check_texts(texts)
    if len(texts) > MAX_TEXTS:
        raise ValueError(f"Provide at most {MAX_TEXTS} evaluation texts.")
    if sum(len(t) for t in texts) > MAX_CHARS:
        raise ValueError(f"The evaluation texts can contain at most {MAX_CHARS:,} characters in total.")
    return texts


text_hash = routing.text_hash


def _norm(s):
    s = unicodedata.normalize("NFKC", s).casefold()
    return " ".join(s.split())


def _contains(text, part):
    """part occurs in text as a whole word at its alphanumeric edges ("4" is not found in "14",
    "no" not in "notebook"); text and part are already normalised."""
    if not part:
        return True
    start = 0
    while True:
        i = text.find(part, start)
        if i < 0:
            return False
        j = i + len(part)
        left_ok = not part[0].isalnum() or i == 0 or not text[i - 1].isalnum()
        right_ok = not part[-1].isalnum() or j == len(text) or not text[j].isalnum()
        if left_ok and right_ok:
            return True
        start = i + 1


def answer_ok(answer, expect):
    """True / False when expectations are set (every expected part appears as a whole word),
    else None."""
    if not expect:
        return None
    a = _norm(answer or "")
    return all(_contains(a, _norm(e)) for e in expect)


# ---------------------------------------------------------------- candidates

_HEADERS = {}  # (path, dev, ino, size, mtime_ns) -> header summary


def header_summary(path):
    """Architecture, vocabulary, block and expert count, provenance of a local GGUF (cached)."""
    st = os.stat(path)
    key = (os.path.normcase(path),) + tuple(gguf_reader.file_fingerprint(st))
    hit = _HEADERS.get(key)
    if hit is not None:
        return hit
    h = gguf_reader.parse_local(path)
    meta = h["metadata"]
    arch = meta.get("general.architecture")
    tokens = meta.get("tokenizer.ggml.tokens")
    vocab = tokens.get("len") if isinstance(tokens, dict) else (len(tokens) if isinstance(tokens, list) else None)
    out = {"arch": arch, "vocab": vocab, "blocks": meta.get(f"{arch}.block_count"),
           "experts": meta.get(f"{arch}.expert_count"), "used": meta.get(f"{arch}.expert_used_count"),
           "source": meta.get("moeatlas.source"), "version": meta.get("moeatlas.version"),
           "split": meta.get("split.count") or 1,
           "size": st.st_size, "mtime": int(st.st_mtime), "fingerprint": list(gguf_reader.file_fingerprint(st))}
    if len(_HEADERS) > 256:
        _HEADERS.clear()
    _HEADERS[key] = out
    return out


def same_model(ref, cand):
    """A candidate is comparable when it has the original's architecture, vocabulary and depth
    (a pruned export keeps all three; only the expert count changes)."""
    return (ref["arch"] is not None and cand["arch"] == ref["arch"] and cand["vocab"] == ref["vocab"]
            and cand["blocks"] == ref["blocks"])


def list_candidates(ref_path):
    """Local GGUFs that can be compared with the original at ref_path: exports of it first
    (newest first), then other files of the same model."""
    ref = header_summary(ref_path)
    ref_name = os.path.normcase(os.path.basename(ref_path))
    out = []
    for p in sources.local_presets():
        if p.get("parts", 1) != 1:
            continue
        path = p["id"][len("file:"):]
        if os.path.normcase(os.path.abspath(path)) == os.path.normcase(os.path.abspath(ref_path)):
            continue
        try:
            h = header_summary(path)
        except (OSError, ValueError):
            continue
        if not same_model(ref, h):
            continue
        out.append({"id": p["id"], "label": p["label"], "file": p["label"], "size": h["size"],
                    "experts": h["experts"], "mtime": h["mtime"],
                    "export": isinstance(h["source"], str) and os.path.normcase(h["source"]) == ref_name})
    out.sort(key=lambda c: (not c["export"], -(c["mtime"] or 0), c["label"].lower()))
    return {"reference": {"experts": ref["experts"], "used": ref["used"], "size": ref["size"]}, "candidates": out}


# ---------------------------------------------------------------- llama-server

IDLE_TIMEOUT = 300           # s without a byte from the server; it pings every 30 s while it works
PROBE_CHARS = 2000           # speed-probe prompt (~500 tokens), the same for every model
PROBE_PREDICT = 32
PROBE_RUNS = 3               # speed probes per model (median, min-max), after one warm-up probe
PROBE_REPEAT_LIMIT = 30      # s: a slower first probe is not repeated (very big models)
SERVER_ALIAS = "moeatlas-eval"
# Fixed settings: greedy decoding with no penalties (the GGUF's own sampling defaults are
# overridden), nothing cached between requests, no warmup (it would read every expert of a huge
# model once more), and no access from web pages (CORS) to the temporary server.
# -lv 4: the debug log carries the memory breakdown (mapped weights, repacked copy, KV cache,
# compute buffers) that the memory estimate needs; it does not slow the probes (measured).
SERVER_FLAGS = ["-np", "1", "-ngl", "0", "--no-webui", "--no-warmup", "--reasoning-budget", "0", "-lv", "4",
                "--cache-ram", "0", "--no-cache-prompt", "--cors-origins", "localhost", "--no-cors-credentials",
                "--alias", SERVER_ALIAS, "--samplers", "top_k", "--top-k", "1", "--repeat-penalty", "1"]
GREEDY = {"samplers": ["top_k"], "top_k": 1, "temperature": 0, "seed": 1, "repeat_penalty": 1.0,
          "presence_penalty": 0.0, "frequency_penalty": 0.0, "dry_multiplier": 0.0, "mirostat": 0,
          "cache_prompt": False}


_ANSI = re.compile(r"\x1b\[[0-9;]*m")
# "common_memory_breakdown_print: |   - Host   |   1594 =  1010 +   512 +    72   |" (MiB):
# self = model + context + compute per buffer type (device rows have more columns before it)
_BREAKDOWN = re.compile(r"memory_breakdown_print:\s*\|\s*-\s*([^|]+?)\s*\|[^=|]*?(\d+)\s*=\s*(\d+)\s*\+\s*(\d+)\s*\+\s*(\d+)")


class RequestError(RoutingError):
    """One request failed but the server still runs: an error of that answer, not of the model.
    transient: a stall or a dropped connection, worth measuring again (an error answer of the
    server comes back the same way every time)."""

    def __init__(self, msg, transient=False):
        super().__init__(msg)
        self.transient = transient


class _PortTaken(Exception):
    pass


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def server_exe(dll_dir):
    exe = os.path.join(dll_dir, "llama-server.exe")
    if not os.path.isfile(exe):
        raise RoutingError("The LM Studio runtime directory does not contain llama-server.exe", "no_server")
    return exe


def _same_path(a, b):
    try:
        return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))
    except (OSError, ValueError):
        return False


def _error_text(body):
    err = body.get("error") if isinstance(body, dict) else None
    msg = err.get("message") if isinstance(err, dict) else err
    return str(msg)[:200] if msg else ""


class LlamaServer:
    """llama-server.exe serving one model on 127.0.0.1 with a random port and API key. Talks
    plain http.client (no proxies apply to it) and streams every generation, so a long answer
    is never cut by a timeout and a hung server is noticed within IDLE_TIMEOUT."""

    def __init__(self, exe, model, threads, cancel=None, n_ctx=SERVER_CTX, cmd=None):
        self.exe, self.model, self.threads, self.cancel, self.n_ctx = exe, model, threads, cancel, n_ctx
        self.cmd = cmd  # tests: a replacement command line (gets --host/--port/--api-key appended)
        self.proc = self.job = None
        self.port = self.key = None
        self.err = deque(maxlen=40)
        self.breakdown = {}   # buffer type -> (self, model, context, compute) MiB from the debug log
        self.cancelled = threading.Event()

    # ---- process
    def start(self, timeout, progress=None):
        for _ in range(3):
            try:
                return self._start_once(timeout, progress)
            except _PortTaken:
                self.stop()   # another program took the port between choosing and binding it
        raise RoutingError("Could not find an available port for llama-server")

    def _start_once(self, timeout, progress):
        self.port, self.key = _free_port(), secrets.token_urlsafe(24)
        base = self.cmd or ([self.exe, "-m", self.model, "-c", str(self.n_ctx), "-t", str(self.threads)] + SERVER_FLAGS)
        cmd = list(base) + ["--host", "127.0.0.1", "--port", str(self.port), "--api-key", self.key]
        # LLAMA_ARG_* / LLAMA_API_KEY of the user's own setup would change this server's settings
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("LLAMA_")}
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.err = deque(maxlen=40)
        self.breakdown = {}
        try:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                         stdin=subprocess.DEVNULL, env=env, creationflags=flags,
                                         encoding="utf-8", errors="replace")
        except OSError as e:
            raise RoutingError("Could not start llama-server") from e
        self.job = kill_on_close(self.proc)
        proc = self.proc
        drain = threading.Thread(target=self._drain, args=(proc,), daemon=True)
        drain.start()
        threading.Thread(target=self._watch, args=(proc,), daemon=True).start()
        t0 = time.time()
        while True:
            if self.cancelled.is_set():
                raise EvalCancelled()
            if proc.poll() is not None:
                drain.join(2)   # the last lines tell why it stopped
                if any("bind" in x.lower() and "port" in x.lower() for x in list(self.err)):
                    raise _PortTaken()
                raise RoutingError(self._died("llama-server stopped while loading the model"))
            try:
                code, body = self._request("GET", "/health", None, timeout=5)
                if code == 200 and body.get("status") == "ok":
                    # /health needs no key: an authenticated call that names our model proves
                    # the port is ours (another program may have taken it before the bind)
                    code, props = self._request("GET", "/props", None, timeout=10)
                    if code != 200:
                        raise RoutingError(f"Another program responded on the llama-server port ({code})")
                    mp = props.get("model_path")
                    if isinstance(mp, str) and not _same_path(mp, self.model):
                        raise RoutingError("The llama-server port is serving a different model")
                    return
            except (OSError, http.client.HTTPException):
                pass
            if time.time() - t0 > timeout:
                raise RoutingError("llama-server did not start in time")
            if progress:
                progress(time.time() - t0)
            time.sleep(0.5)

    def _drain(self, proc):
        try:
            for line in proc.stderr:
                line = _ANSI.sub("", line.rstrip())
                self.err.append(line)
                if "memory_breakdown" in line:
                    m = _BREAKDOWN.search(line)
                    if m:
                        self.breakdown[m.group(1).strip()] = tuple(int(m.group(j)) for j in range(2, 6))
        except (OSError, ValueError):
            pass

    def _watch(self, proc):
        while self.cancel is not None and proc.poll() is None:
            if self.cancel.wait(0.25):
                self.cancelled.set()
                try:
                    proc.kill()
                except OSError:
                    pass
                return

    def _died(self, msg):
        tail = "\n".join(self.err)
        if tail:
            sys.stderr.write(f"moeatlas: llama-server stderr:\n{tail}\n")
        hint = next((x for x in reversed(self.err) if "error" in x.lower()), "")
        return msg + (": " + hint[:200] if hint else "")

    def memory(self):
        """Peak resident / private memory, plus "mapped": the weights the process reads from the
        memory-mapped file (llama-server's own breakdown; a repacked copy is private instead)."""
        mem = memory_stats(self.proc) if self.proc else None
        if mem is not None and self.breakdown:
            mapped = sum(v[1] for k, v in self.breakdown.items() if "REPACK" not in k.upper())
            mem["mapped"] = mapped * 1024 * 1024
            mem["buffers"] = sum(v[0] for v in self.breakdown.values()) * 1024 * 1024
        return mem

    def cpu(self):
        return cpu_snapshot(self.proc) if self.proc else None

    def stop(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                try:
                    self.proc.kill()
                except OSError:
                    pass
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                pass
            if self.proc.stderr is not None and self.proc.poll() is not None:
                try:
                    self.proc.stderr.close()   # the drain thread has seen the end of the pipe
                except OSError:
                    pass
        if self.job is not None:
            self.job.close()
            self.job = None

    # ---- HTTP
    def _headers(self):
        return {"Content-Type": "application/json", "Authorization": "Bearer " + self.key}

    def _request(self, method, path, payload, timeout):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request(method, path, body=data, headers=self._headers())
            r = conn.getresponse()
            raw = r.read()
        finally:
            conn.close()
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            body = {}
        return r.status, body if isinstance(body, dict) else {}

    def _lost(self, what):
        """The error for a request that broke off: cancel, a dead server or a request problem."""
        if self.cancelled.is_set():
            return EvalCancelled()
        try:
            self.proc.wait(2)   # a reset connection usually means the process is exiting
        except subprocess.TimeoutExpired:
            pass
        if self.cancelled.is_set():
            return EvalCancelled()
        if self.proc.poll() is not None:
            return RoutingError(self._died("llama-server stopped"))
        return RequestError(what, transient=True)

    def stream(self, path, payload, on_event):
        """POST with "stream": true; on_event(obj) for every server-sent JSON object."""
        if self.cancelled.is_set():
            raise EvalCancelled()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=IDLE_TIMEOUT)
        r = None
        try:
            try:
                conn.request("POST", path, body=json.dumps(dict(payload, stream=True)).encode("utf-8"),
                             headers=self._headers())
                r = conn.getresponse()
                if r.status != 200:
                    try:
                        body = json.loads(r.read() or b"{}")
                    except ValueError:
                        body = {}
                    msg = _error_text(body)
                    raise RequestError(f"llama-server returned an error ({r.status})" + (f": {msg}" if msg else ""))
                while True:
                    line = r.readline()
                    if not line:
                        break
                    line = line.strip()
                    if not line.startswith(b"data:"):
                        continue   # blank separators and ": ping" comments
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except ValueError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    if obj.get("error") is not None and not obj.get("choices"):
                        raise RequestError("llama-server returned an error: " + (_error_text(obj) or "?"))
                    on_event(obj)
            except TimeoutError:
                raise self._lost(f"llama-server sent no data for {IDLE_TIMEOUT // 60} minutes") from None
            except (OSError, http.client.HTTPException):
                raise self._lost("megszakadt a kapcsolat a llama-serverrel") from None
        finally:
            if r is not None:
                r.close()   # the stream may end before the socket does ([DONE])
            conn.close()
        if self.cancelled.is_set():
            raise EvalCancelled()

    # ---- the two kinds of request
    def probe(self, text):
        """Prompt processing and generation speed on a fixed prompt."""
        last = {}

        def on(obj):
            if isinstance(obj.get("timings"), dict):
                last.update(obj["timings"])
        self.stream("/completion", dict(GREEDY, prompt=text, n_predict=PROBE_PREDICT, ignore_eos=True), on)
        if not last:
            raise RequestError("llama-server did not return timing data")
        return {"prompt_tokens": last.get("prompt_n"),
                "prompt_tps": _timing_rate(last.get("prompt_n"), last.get("prompt_ms")),
                "gen_tokens": last.get("predicted_n"),
                "gen_tps": _timing_rate(last.get("predicted_n"), last.get("predicted_ms"))}

    def chat(self, prompt, max_tokens, on_token=None):
        """Greedy answer to one user message (thinking off)."""
        content, reasoning = [], []
        st = {"finish": None, "timings": None, "chunks": 0, "t_first": None}

        def on(obj):
            if isinstance(obj.get("timings"), dict):
                st["timings"] = obj["timings"]
            for ch in obj.get("choices") or []:
                if not isinstance(ch, dict):
                    continue
                d = ch.get("delta") or ch.get("message") or {}
                piece = d.get("content") if isinstance(d, dict) else None
                think = d.get("reasoning_content") if isinstance(d, dict) else None
                got = False
                if isinstance(piece, str) and piece:
                    content.append(piece)
                    got = True
                if isinstance(think, str) and think:
                    reasoning.append(think)
                    got = True
                if got:
                    st["chunks"] += 1
                    st["t_first"] = st["t_first"] or time.perf_counter()
                    if on_token:
                        on_token(st["chunks"])
                if ch.get("finish_reason"):
                    st["finish"] = ch["finish_reason"]
        t0 = time.time()
        self.stream("/v1/chat/completions", dict(GREEDY, messages=[{"role": "user", "content": prompt}],
                                                 max_tokens=max_tokens,
                                                 chat_template_kwargs={"enable_thinking": False}), on)
        tm = st["timings"] or {}
        n, ms = tm.get("predicted_n"), tm.get("predicted_ms")
        if not n and st["chunks"] and st["t_first"]:   # no timings in the stream: one chunk ~ one token
            n, ms = st["chunks"], 1000.0 * (time.perf_counter() - st["t_first"])
        out = {"content": "".join(content), "finish": st["finish"], "tokens": n,
               "prompt_tokens": tm.get("prompt_n"), "gen_tps": _timing_rate(n, ms),
               "seconds": round(time.time() - t0, 2)}
        if reasoning:
            out["reasoning"] = "".join(reasoning)
        return out


def _timing_rate(n, ms):
    try:
        return round(1000.0 * n / ms, 2) if n and ms and ms > 0 else None
    except TypeError:
        return None


def probe_text(texts):
    """A fixed ~PROBE_CHARS prompt from the task texts (repeated when they are short)."""
    joined = "\n\n".join(texts)
    if not joined.strip():
        return ""
    while len(joined) < PROBE_CHARS:
        joined = joined + "\n\n" + joined
    return joined[:PROBE_CHARS]


def _spread(values):
    vals = sorted(v for v in values if isinstance(v, (int, float)) and math.isfinite(v))
    if not vals:
        return None, None, None
    return round(statistics.median(vals), 2), vals[0], vals[-1]


def serve_model(srv, prompts, max_tokens, probe, step):
    """Speed probes and answers on a running server. step(stage, done, total) reports progress;
    done may be fractional while an answer streams."""
    out = {"speed": None, "answers": []}
    if probe:
        runs, error, retry, total = [], None, False, PROBE_RUNS + 1
        step("speed", 0, total)
        t0 = time.time()
        try:
            srv.probe(probe)    # warm-up: the first run pays for page faults and thread start-up
        except RequestError as e:
            error, retry = str(e), e.transient
        slow = time.time() - t0 > PROBE_REPEAT_LIMIT
        before = srv.cpu()
        for r in range(0 if error else PROBE_RUNS):
            step("speed", r + 1, total)
            t0 = time.time()
            try:
                runs.append(srv.probe(probe))
            except RequestError as e:
                error, retry = str(e), e.transient
                break
            if slow or time.time() - t0 > PROBE_REPEAT_LIMIT:
                break
        busy = other_cpu_share(before, srv.cpu()) if runs else None
        if runs:
            pp, pp_lo, pp_hi = _spread(r["prompt_tps"] for r in runs)
            tg, tg_lo, tg_hi = _spread(r["gen_tps"] for r in runs)
            out["speed"] = {"runs": len(runs), "prompt_tokens": runs[0]["prompt_tokens"], "prompt_tps": pp,
                            "prompt_tps_min": pp_lo, "prompt_tps_max": pp_hi, "gen_tokens": runs[0]["gen_tokens"],
                            "gen_tps": tg, "gen_tps_min": tg_lo, "gen_tps_max": tg_hi,
                            "busy_other": None if busy is None else round(busy, 3)}
        if error:
            out["speed_error"] = error
            if retry:
                out["speed_retry"] = True
    n = len(prompts)
    for i, p in enumerate(prompts):
        step("answers", i, n)
        try:
            a = srv.chat(p["prompt"], max_tokens,
                         on_token=lambda k, i=i: k % 8 == 0 and step("answers", i + min(k / max_tokens, 0.99), n))
        except RequestError as e:
            out["answers"].append(dict({"error": str(e), "ok": None}, **({"retry": True} if e.transient else {})))
            continue
        a["truncated"] = a["finish"] == "length"
        ok = answer_ok(a["content"], p["expect"])
        if ok is False and a["truncated"]:
            ok, a["undecided"] = None, True   # the expected words might have come after the cut
        a["ok"] = ok
        out["answers"].append(a)
    if n:
        step("answers", n, n)
    return out


# ---------------------------------------------------------------- statistics

def _group(per_text, idx):
    """Perplexity, KL and agreement over the texts whose index is in idx."""
    rows = [p for p in per_text if p.get("text") in idx]
    n = sum(p["n"] for p in rows)
    if not n:
        return None
    mean = sum(p["nll"] for p in rows) / n
    g = {"ppl": round(math.exp(mean), 4) if mean < 700 else None, "nll": round(mean, 6), "tokens": n,
         "texts": len(rows)}
    kn = sum(p.get("kl_n", 0) for p in rows)
    if kn:
        g["kl"] = round(sum(p["kl_sum"] for p in rows) / kn, 5)
        g["kl_bound"] = round(sum(p.get("kl_bound_sum", 0.0) for p in rows) / kn, 5)
        g["agree"] = round(sum(p["agree"] for p in rows) / kn, 5)
        g["cover"] = round(sum(p.get("cover_sum", 0.0) for p in rows) / kn, 5)
    return g


def _t90(df):
    """Two-sided 90% Student-t quantile; between table entries the next lower df (wider)."""
    if df > 120:
        return 1.645
    return T90[max(k for k in T90 if k <= df)] if df >= 3 else T90[3]


def _ratio_ci(num, den):
    """Ratio estimator sum(num)/sum(den) over blocks with its 90% interval (the usual linearised
    variance of a ratio of block sums, Student-t with k-1 degrees of freedom); None interval
    below MIN_BLOCKS blocks."""
    total = sum(den)
    if not total:
        return None, None, None
    r = sum(num) / total
    k = len(den)
    if k < MIN_BLOCKS:
        return r, None, None
    ss = sum((a - r * b) ** 2 for a, b in zip(num, den))
    se = math.sqrt(k / (k - 1) * ss) / total
    q = _t90(k - 1)
    return r, r - q * se, r + q * se


def _expm1_pct(x):
    return None if x is None or x > 700 else round(math.expm1(x) * 100, 3)


def _paired(orig_blocks, cand_blocks, idx):
    """Candidate minus original over the same blocks of positions: perplexity change (%) with a
    90% interval, and the intervals of KL and agreement. None when the blocks do not line up."""
    ob = [b for b in orig_blocks if b[0] in idx]
    cb = [b for b in cand_blocks if b[0] in idx]
    if not ob or len(ob) != len(cb) or any(o[0] != c[0] or o[2] != c[2] for o, c in zip(ob, cb)):
        return None
    n = [b[2] for b in cb]
    d, lo, hi = _ratio_ci([c[1] - o[1] for o, c in zip(ob, cb)], n)
    out = {"blocks": len(cb), "dppl": _expm1_pct(d), "dppl_lo": _expm1_pct(lo), "dppl_hi": _expm1_pct(hi)}
    out["clear"] = None if lo is None else (lo > 0 or hi < 0)   # the interval leaves out 0
    _, klo, khi = _ratio_ci([c[3] for c in cb], n)
    _, alo, ahi = _ratio_ci([c[4] for c in cb], n)
    out.update(kl_lo=None if klo is None else round(max(klo, 0.0), 5),
               kl_hi=None if khi is None else round(khi, 5),
               agree_lo=None if alo is None else round(max(alo, 0.0), 5),
               agree_hi=None if ahi is None else round(min(ahi, 1.0), 5))
    return out


def _worst(orig_per, cand_per, idx, texts, k=3):
    """The task texts whose perplexity grew most (a sub-task can collapse inside a fine average)."""
    if len(idx) < 2:
        return []
    o = {p["text"]: p for p in orig_per}
    rows = []
    for p in cand_per:
        ti = p.get("text")
        if ti not in idx or ti not in o or p["n"] < 32 or o[ti]["n"] != p["n"]:
            continue
        rows.append(((p["nll"] - o[ti]["nll"]) / p["n"], ti))
    rows.sort(reverse=True)
    return [{"text": ti, "dppl": _expm1_pct(d), "snippet": " ".join(texts[ti].split())[:90]}
            for d, ti in rows[:k] if d > 0]


# ---------------------------------------------------------------- cache of raw rows

def evalset_key(all_texts, prompts, max_tokens, engine):
    """Identity of an evaluation set: rows measured with the same key are comparable."""
    payload = json.dumps({"v": RUNS_VERSION, "texts": all_texts, "prompts": prompts, "max_tokens": max_tokens,
                          "engine": engine, "ppl_ctx": PPL_CTX, "server_ctx": SERVER_CTX,
                          "probe": [PROBE_CHARS, PROBE_PREDICT, PROBE_RUNS], "server": SERVER_FLAGS,
                          "kl": [routing_worker.KL_TOP, routing_worker.KL_SAMPLES, routing_worker.BLOCK_ROWS]},
                         ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _serve_stale(row):
    """True when the server stage of a stored row should be measured again: the server failed,
    a request stalled or broke off, or other programs used the CPU during the speed probe. The
    perplexity part of the row stays."""
    if row.get("error") or row.get("speed_retry") or any(a.get("retry") for a in row.get("answers") or []):
        return True
    return ((row.get("speed") or {}).get("busy_other") or 0) > BUSY_OTHER_LIMIT


# what the server stage writes into a row (dropped when only that stage runs again)
SERVE_KEYS = ("speed", "speed_error", "speed_retry", "answers", "memory", "error", "error_stage", "seconds")


def model_key(path, fingerprint):
    raw = os.path.normcase(os.path.abspath(path)) + "|" + ",".join(str(x) for x in fingerprint)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def runs_root():
    from . import remote
    return os.path.join(remote.CACHE_DIR, "eval-runs")


def _load_rows(d):
    from . import remote
    data = remote.read_json_cache(os.path.join(d, "rows.json"))
    if not isinstance(data, dict) or data.get("v") != RUNS_VERSION or not isinstance(data.get("rows"), dict):
        return {}
    return data["rows"]


def _save_rows(d, rows):
    from . import remote
    try:
        remote.write_json_atomic(os.path.join(d, "rows.json"), {"v": RUNS_VERSION, "rows": rows})
    except OSError:
        traceback.print_exc()   # the run still finishes; only the reuse is lost


_RUN_DIR = re.compile(r"[0-9a-f]{16}-[0-9a-f]{12}")


def run_dir_name(evalset, original_key):
    return f"{evalset[:16]}-{original_key[:12]}"


def _evict_runs(root, keep):
    """Keep the MAX_RUN_DIRS most recently used evaluation sets under root (each holds a
    reference file). Only folders named like ours are touched."""
    try:
        names = os.listdir(root)
    except OSError:
        return
    dirs = []
    for n in names:
        p = os.path.join(root, n)
        if not _RUN_DIR.fullmatch(n) or os.path.normcase(p) == os.path.normcase(keep) \
                or os.path.islink(p) or not os.path.isdir(p):
            continue
        try:
            dirs.append((os.path.getmtime(p), p))
        except OSError:
            pass
    dirs.sort(reverse=True)
    for _, p in dirs[max(MAX_RUN_DIRS - 1, 0):]:
        shutil.rmtree(p, ignore_errors=True)


def _fingerprint(m):
    fp = m.get("fingerprint")
    if fp is None:
        fp = list(gguf_reader.file_fingerprint(os.stat(m["path"])))
    return list(fp)


def _check_unchanged(m, fp):
    try:
        now = list(gguf_reader.file_fingerprint(os.stat(m["path"])))
    except OSError:
        raise RoutingError("The model file disappeared during evaluation") from None
    if now != list(fp):
        raise RoutingError("The model file changed during evaluation")


# ---------------------------------------------------------------- the run

def _finite(o):
    """JSON-safe copy: NaN and infinities become None (a broken model must not break the page)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    return o


def _public(row, orig, groups, texts, ram, fresh):
    """The shown record of one model from its raw row (and the original's raw row)."""
    rec = {k: row.get(k) for k in ("label", "path", "experts", "used", "size", "created", "kl_status",
                                   "speed", "speed_error", "answers", "memory", "seconds", "error",
                                   "error_stage", "refresh_error")}
    rec["reference"] = orig is None
    rec["cached"] = None if fresh else row.get("created")
    per = row.get("per_text")
    if per is not None:
        rec["groups"] = {name: _group(per, idx) for name, idx in groups.items()}
        if orig is not None and orig.get("per_text") is not None and row.get("kl_status") == "ok":
            rec["paired"] = {name: _paired(orig.get("blocks") or [], row.get("blocks") or [], idx)
                             for name, idx in groups.items()}
            rec["worst"] = _worst(orig["per_text"], per, groups["task"], texts)
    answers = row.get("answers") or []
    if answers:
        rec["passed"] = sum(1 for a in answers if a.get("ok") is True)
        rec["checked"] = sum(1 for a in answers if a.get("ok") is not None)
        rec["undecided"] = sum(1 for a in answers if a.get("undecided"))
        rec["failed_requests"] = sum(1 for a in answers if a.get("error"))
        tps = [a["gen_tps"] for a in answers if a.get("gen_tps") and (a.get("tokens") or 0) >= 16]
        rec["answer_tps"] = round(statistics.median(tps), 2) if tps else None
    mem = row.get("memory") or {}
    if ram and row.get("size") and isinstance(mem.get("private"), int):
        if isinstance(mem.get("mapped"), int):
            # private already holds the repacked weights, KV cache and buffers; the rest of the
            # weights are read from the mapped file
            rec["need"], rec["need_upper"] = mem["private"] + mem["mapped"], False
        else:
            rec["need"], rec["need_upper"] = row["size"] + mem["private"], True   # no breakdown: an upper bound
        rec["fits"] = rec["need"] <= ram
        if rec["need_upper"] and not rec["fits"]:
            rec["fits"] = None   # only the upper bound is over the memory: unknown
    return _finite(rec)


def run_eval(spec, progress=None, cancel=None, server_cmd=None, on_model=None, runs_dir=None):
    """spec: {"models": [{"path", "label", "fingerprint"?}...] (the original first), "texts",
    "control": {name: [texts]}, "seen": [task text indices also measured], "prompts",
    "max_tokens", "threads"?, "rerun"?}. on_model(record so far) after every model. runs_dir:
    the folder of the cached rows (default runs_root()). Returns the comparison record
    (RoutingError on failure)."""
    backend, engine = routing.find_backend()
    exe = server_cmd[0] if server_cmd else server_exe(backend)
    models, texts = spec["models"], spec["texts"]
    control = spec.get("control") or {}
    prompts, max_tokens = spec.get("prompts") or [], spec.get("max_tokens") or DEFAULT_MAX_TOKENS
    threads = spec.get("threads") or max(1, os.cpu_count() or 4)
    rerun = bool(spec.get("rerun"))

    all_texts = list(texts)
    groups = {"task": set(range(len(texts)))}
    seen = set(i for i in (spec.get("seen") or []) if 0 <= i < len(texts))
    if seen and len(seen) < len(texts):
        groups["task_new"] = groups["task"] - seen
        groups["task_seen"] = seen
    for name, ctexts in control.items():
        groups["control_" + name] = set(range(len(all_texts), len(all_texts) + len(ctexts)))
        all_texts.extend(ctexts)
    probe = probe_text(texts)
    ram = total_ram()
    out = {"engine": engine, "threads": threads, "ram": ram, "probe_chars": len(probe),
           "kl_top": routing_worker.KL_TOP, "kl_samples": routing_worker.KL_SAMPLES,
           "block_rows": routing_worker.BLOCK_ROWS,
           "groups": {name: len(idx) for name, idx in groups.items()},
           "overlap": {"seen": len(seen), "of": len(texts)}, "models": []}

    fps = [_fingerprint(m) for m in models]
    key = evalset_key(all_texts, prompts, max_tokens, engine)
    out["evalset"] = key
    root = runs_dir or runs_root()
    d = os.path.join(root, run_dir_name(key, model_key(models[0]["path"], fps[0])))
    try:
        os.makedirs(d, exist_ok=True)
        os.utime(d)
        temp_dir = False
    except OSError:
        d = tempfile.mkdtemp(prefix="moeatlas-eval-")   # no cache folder: nothing is reused
        temp_dir = True
    hold = None
    if temp_dir:
        try:   # an open file keeps the folder from being renamed (and so swept) by another instance
            hold = open(os.path.join(d, ".alive"), "w")
        except OSError:
            pass
    else:
        _evict_runs(root, d)
    try:
        return _run_models(spec, out, d, temp_dir, models, fps, groups, all_texts, probe, ram, backend, exe,
                           threads, prompts, max_tokens, rerun, progress, cancel, server_cmd, on_model)
    finally:
        if hold is not None:
            hold.close()
        if temp_dir:
            shutil.rmtree(d, ignore_errors=True)


def _run_models(spec, out, d, temp_dir, models, fps, groups, all_texts, probe, ram, backend, exe,
                threads, prompts, max_tokens, rerun, progress, cancel, server_cmd, on_model):
    ref_path = os.path.join(d, "reference.npz")
    stored = {} if temp_dir else _load_rows(d)
    cached = {} if rerun else stored
    mkeys = [("ref:" if i == 0 else "cand:") + model_key(m["path"], fp) for i, (m, fp) in enumerate(zip(models, fps))]

    def quality_ok(i):
        """The stored perplexity part of model i can be reused (a server failure keeps it)."""
        row = cached.get(mkeys[i])
        return (isinstance(row, dict) and row.get("fingerprint") == fps[i] and row.get("per_text") is not None
                and (not row.get("error") or row.get("error_stage") == "serve"))
    need_ppl = {i for i in range(len(models)) if not quality_ok(i)}
    if need_ppl - {0} and 0 not in need_ppl and not os.path.isfile(ref_path):
        need_ppl.add(0)   # the candidates need the original's reference again
    todo = [i for i in range(len(models)) if i in need_ppl or _serve_stale(cached[mkeys[i]])]
    rows = dict(stored)
    raw = [None] * len(models)

    # time estimate: rough before the first run, then the first run's measured phases
    est_ppl = EST_LOAD_S + sum(len(t) for t in all_texts) / EST_CHARS_PER_TOKEN / EST_PPL_TPS
    est_serve = 20.0 + ((PROBE_RUNS + 1) * (len(probe) / EST_CHARS_PER_TOKEN / EST_PPL_TPS + PROBE_PREDICT / EST_GEN_TPS)
                        if probe else 0.0) + len(prompts) * (min(max_tokens, 150) / EST_GEN_TPS + 2.0)
    est = {"ppl": est_ppl, "serve": est_serve}
    measured = set()   # phases whose estimate comes from a real run
    n_models = len(models)
    shown = [0.0]      # the bar never steps back when an estimate is corrected

    def cost(j):
        return est["serve"] + (est["ppl"] if j in need_ppl else 0.0)

    def report(pos, i, name, stage, done, total, phase, frac):
        """phase "ppl" or "serve", frac 0..1 within that phase."""
        if not progress:
            return
        frac = min(max(frac, 0.0), 1.0)
        ppl = est["ppl"] if i in need_ppl else 0.0
        in_model = ppl * frac if phase == "ppl" else ppl + est["serve"] * frac
        before = sum(cost(j) for j in todo[:pos])
        after = sum(cost(j) for j in todo[pos + 1:])
        whole = before + cost(i) + after
        shown[0] = max(shown[0], min((before + in_model) / max(whole, 1e-9), 1.0))
        progress({"model": i, "of": n_models, "label": name, "stage": stage, "done": done, "total": total,
                  "eta": max(int(cost(i) - in_model + after), 0)}, shown[0])

    def public_models():
        return [_public(r, None if j == 0 else raw[0], groups, all_texts, ram, r.get("_fresh", False))
                for j, r in enumerate(raw) if r is not None]

    def emit_partial():
        if on_model:
            on_model(_finite(dict(out, models=public_models())))

    for i, m in enumerate(models):
        if cancel is not None and cancel.is_set():
            raise EvalCancelled()
        name = m.get("label") or os.path.basename(m["path"])
        if i not in todo:
            row = dict(cached[mkeys[i]], label=name, path=m["path"])
            raw[i] = row
            emit_partial()
            continue
        pos = todo.index(i)
        serve_only = i not in need_ppl
        row = {"label": name, "path": m["path"], "fingerprint": fps[i], "_fresh": True,
               "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        if serve_only:
            # only the server stage runs again: the perplexity part comes from the stored row
            row = dict({k: v for k, v in cached[mkeys[i]].items() if k not in SERVE_KEYS}, **row)
        try:
            row.update({k: v for k, v in header_summary(m["path"]).items() if k in ("experts", "used", "size")})
        except Exception:   # only shown next to the results; the run reports a broken file itself
            pass
        t0 = time.time()
        stage, fallback = "ppl", False
        try:
            _check_unchanged(m, fps[i])

            def on_event(ev, pos=pos, i=i, name=name):
                p = ev.get("progress")
                if not isinstance(p, (int, float)):
                    return
                if ev.get("stage") == "load":
                    report(pos, i, name, "load", None, None, "ppl", 0.15 * p)
                elif ev.get("stage") == "run":
                    report(pos, i, name, "ppl", ev.get("tokens_done", 0), ev.get("tokens"), "ppl", 0.15 + 0.85 * p)
            if not serve_only:
                job = {"dll_dir": backend, "model": m["path"], "texts": all_texts, "routing": False, "ppl": True,
                       "n_ctx": PPL_CTX, "threads": threads}
                job["kl_save" if i == 0 else "kl_ref"] = ref_path
                r = routing.run_worker(job, cancel=cancel, report=on_event)
                row["per_text"] = r["ppl"]["per_text"]
                row["blocks"] = r["ppl"].get("blocks") or []
                row["kl_status"] = (r.get("kl") or {}).get("status")
            t_ppl = time.time() - t0
            # 2. server: speed + answers (a failure here keeps the quality numbers above)
            stage = "serve"
            _check_unchanged(m, fps[i])
            report(pos, i, name, "serve", None, None, "serve", 0.0)
            srv = LlamaServer(exe, m["path"], threads, cancel=cancel, cmd=server_cmd)
            start_share = 20.0 / max(est["serve"], 20.0)
            try:
                size_gb = (row.get("size") or 0) / 1e9
                srv.start(timeout=300 + 20 * size_gb,
                          progress=lambda s, pos=pos, i=i, name=name: report(
                              pos, i, name, "serve", None, None, "serve", min(s / 20.0, 1.0) * start_share))

                def step(stage, done, total, pos=pos, i=i, name=name):
                    if stage == "speed":
                        f = start_share + (1 - start_share) * 0.3 * done / max(total, 1) if prompts \
                            else start_share + (1 - start_share) * done / max(total, 1)
                    else:
                        f = start_share + (1 - start_share) * ((0.3 if probe else 0.0)
                                                               + (0.7 if probe else 1.0) * done / max(total, 1))
                    report(pos, i, name, stage, round(done, 2), total, "serve", f)
                row.update(serve_model(srv, prompts, max_tokens, probe, step))
                row["memory"] = srv.memory()
            finally:
                srv.stop()
            t_serve = time.time() - t0 - t_ppl
            # later models are the same size or smaller: an honest upper bound from here on
            if not serve_only and "ppl" not in measured:
                est["ppl"] = max(t_ppl, 1.0)
                measured.add("ppl")
            if "serve" not in measured:
                est["serve"] = max(t_serve, 1.0)
                measured.add("serve")
        except MeasureCancelled:
            raise EvalCancelled() from None
        except RoutingError as e:
            if serve_only and stage == "serve":
                # only the refresh of a stored row failed: show that row (it is tried again next
                # time); the candidates need nothing from the original's server stage
                row, fallback = dict(cached[mkeys[i]], label=name, path=m["path"], refresh_error=str(e)), True
            elif i == 0:
                raise RoutingError(f"Could not run the original model: {e}") from e
            else:
                row["error"], row["error_stage"] = str(e), stage
        except Exception as e:  # a broken candidate must not lose the results of the others
            if i == 0:
                raise
            traceback.print_exc()
            row["error"], row["error_stage"] = f"Unexpected error: {e.__class__.__name__}", stage
        if not fallback:
            row["seconds"] = round(time.time() - t0, 1)
        raw[i] = row
        # stored with its perplexity part also after a server failure; _serve_stale decides
        # whether the server stage runs again next time
        if not temp_dir and not fallback and (not row.get("error") or row.get("error_stage") == "serve"):
            rows[mkeys[i]] = _finite({k: v for k, v in row.items() if k != "_fresh"})
            _save_rows(d, rows)
        report(pos, i, name, "done", None, None, "serve", 1.0)
        emit_partial()

    out["models"] = public_models()
    return _finite(out)


# ---------------------------------------------------------------- last record per original

def cache_file(key):
    from . import remote
    return remote.cache_path("eval", key)


def save_cached(key, record):
    from . import remote
    remote.write_json_atomic(cache_file(key), dict(record, cache_version=CACHE_VERSION))


def load_cached(key, fingerprint):
    """The stored evaluation of a model, or None when missing or made on another file version
    (fingerprints compared in gguf_reader.as_fingerprint form, so nested split tuples and their
    JSON lists match)."""
    from . import remote
    d = remote.read_json_cache(cache_file(key))
    if not isinstance(d, dict) or d.get("cache_version") != CACHE_VERSION:
        return None
    stored = d.get("fingerprint")
    if (fingerprint is None or stored is None
            or gguf_reader.as_fingerprint(stored) != gguf_reader.as_fingerprint(fingerprint)):
        return None
    return d
