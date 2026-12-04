"""Check the expert-routing events a chat engine may add to its stream (docs/chat-expert-events.md).

RouteFilter is fed the "moeatlas" object of every streamed chunk of one answer and returns the
events to forward to the browser, rebuilt from the known keys only. Stdlib only.
"""

import math

FORMAT = "moeatlas-route/1"
MAX_EXPERTS = 1024
MAX_LAYERS = 512
MAX_LAYER_ID = 4095
MAX_TOP_K = 64
MAX_ROUTES = 32768          # route events per answer
MAX_SUMS = 64               # route_sum events per answer
MAX_PER_CHUNK = 64          # route objects in one chunk
MAX_TOKEN_CHARS = 64
MAX_SOURCE_CHARS = 100
MAX_SUM_TOKENS = 10 ** 9

NOTE_BAD = "Some expert-routing events were malformed and were left out."
NOTE_LIMIT = "This answer reported more expert-routing events than the panel keeps; the rest were left out."
NOTE_META = "The engine changed the expert layout in the middle of the answer; the expert panel stopped."


class RouteError(ValueError):
    """One routing event does not follow docs/chat-expert-events.md."""


def _int(x, lo, hi, what):
    if type(x) is not int or not lo <= x <= hi:
        raise RouteError(f"{what} must be an integer {lo}..{hi}.")
    return x


def _text(x, limit, what):
    if not isinstance(x, str):
        raise RouteError(f"{what} must be a string.")
    if len(x) > limit:
        raise RouteError(f"{what} is longer than {limit} characters.")
    return x


def check_meta(obj):
    """The normalized experts_meta dict, or RouteError."""
    if not isinstance(obj, dict):
        raise RouteError("experts_meta must be an object.")
    fmt = obj.get("format", FORMAT)
    if fmt != FORMAT:
        raise RouteError(f"Unknown routing format {str(fmt)[:40]!r}.")
    n = _int(obj.get("n_experts"), 1, MAX_EXPERTS, "n_experts")
    k = _int(obj.get("top_k"), 1, min(MAX_TOP_K, n), "top_k")
    layers = obj.get("layers")
    if not isinstance(layers, list) or not 1 <= len(layers) <= MAX_LAYERS:
        raise RouteError(f"layers must be a list of 1..{MAX_LAYERS} block indices.")
    prev = -1
    for b in layers:
        _int(b, 0, MAX_LAYER_ID, "A layer index")
        if b <= prev:
            raise RouteError("layers must be strictly ascending.")
        prev = b
    weights = obj.get("weights", False)
    if not isinstance(weights, bool):
        raise RouteError("weights must be true or false.")
    removed = {}
    raw = obj.get("removed")
    if raw is not None:
        if not isinstance(raw, dict) or len(raw) > len(layers):
            raise RouteError("removed must map reported layers to expert ids.")
        known = set(layers)
        for key, ids in raw.items():
            if not isinstance(key, str) or not key.isdigit() or len(key) > 4 or int(key) not in known:
                raise RouteError("removed names a layer that is not reported.")
            if not isinstance(ids, list) or len(ids) >= n:
                raise RouteError("removed must list fewer expert ids than the layer has.")
            seen = set()
            for x in ids:
                _int(x, 0, n - 1, "A removed expert id")
                if x in seen:
                    raise RouteError("removed lists an expert twice.")
                seen.add(x)
            if ids:
                removed[str(int(key))] = sorted(seen)
    source = obj.get("source")
    if source is not None:
        source = _text(source, MAX_SOURCE_CHARS, "source")
    return {"format": FORMAT, "n_experts": n, "top_k": k, "layers": list(layers), "weights": weights,
            "removed": removed, "source": source}


def _phase(x):
    if x not in ("gen", "prompt"):
        raise RouteError('phase must be "gen" or "prompt".')
    return x


def check_route(obj, meta):
    """The normalized route dict, or RouteError."""
    if not isinstance(obj, dict):
        raise RouteError("route must be an object.")
    n, k, nl = meta["n_experts"], meta["top_k"], len(meta["layers"])
    i = _int(obj.get("i"), 0, 2 ** 31 - 1, "i")
    phase = _phase(obj.get("phase"))
    e = obj.get("e")
    if not isinstance(e, list) or len(e) != nl:
        raise RouteError("e must have one list per reported layer.")
    ids = []
    for row in e:
        if not isinstance(row, list) or not 1 <= len(row) <= k:
            raise RouteError(f"Every e row must hold 1..{k} expert ids.")
        for x in row:
            _int(x, 0, n - 1, "An expert id")
        if len(set(row)) != len(row):
            raise RouteError("An e row lists an expert twice.")
        ids.append(list(row))
    out = {"i": i, "phase": phase}
    if "t" in obj and obj["t"] is not None:
        out["t"] = _text(obj["t"], MAX_TOKEN_CHARS, "t")
    out["e"] = ids
    w = obj.get("w")
    if w is not None and meta["weights"]:
        if not isinstance(w, list) or len(w) != nl:
            raise RouteError("w must have the shape of e.")
        rows = []
        for wr, er in zip(w, ids):
            if not isinstance(wr, list) or len(wr) != len(er):
                raise RouteError("w must have the shape of e.")
            row = []
            for x in wr:
                if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
                    raise RouteError("Gate weights must be finite and non-negative.")
                row.append(round(float(x), 4))
            rows.append(row)
        out["w"] = rows
    return out


def check_sum(obj, meta):
    """The normalized route_sum dict, or RouteError."""
    if not isinstance(obj, dict):
        raise RouteError("route_sum must be an object.")
    n, nl = meta["n_experts"], len(meta["layers"])
    phase = _phase(obj.get("phase"))
    tokens = _int(obj.get("tokens"), 1, MAX_SUM_TOKENS, "tokens")
    c = obj.get("c")
    if not isinstance(c, list) or len(c) != nl:
        raise RouteError("c must have one list per reported layer.")
    rows = []
    for row in c:
        if not isinstance(row, list) or len(row) > n:
            raise RouteError("Every c row must be a list of [expert, count] pairs.")
        seen = set()
        out_row = []
        for pair in row:
            if not isinstance(pair, list) or len(pair) != 2:
                raise RouteError("Every c entry must be an [expert, count] pair.")
            x = _int(pair[0], 0, n - 1, "An expert id")
            cnt = _int(pair[1], 1, tokens, "A count")
            if x in seen:
                raise RouteError("A c row lists an expert twice.")
            seen.add(x)
            out_row.append([x, cnt])
        rows.append(out_row)
    return {"phase": phase, "tokens": tokens, "c": rows}


class RouteFilter:
    """Routing state of one streamed answer."""

    def __init__(self, max_routes=MAX_ROUTES, max_sums=MAX_SUMS):
        self.max_routes = max_routes
        self.max_sums = max_sums
        self.meta = None
        self.stopped = False
        self.gen = 0
        self.prompt = 0
        self.routes = 0
        self.sums = 0
        self.dropped = 0
        self.last_gen = -1
        self._noted = set()

    def _drop(self, out, note, count=1):
        self.dropped += count
        if note not in self._noted:
            self._noted.add(note)
            out.append({"route_note": note})

    def feed(self, ext):
        """Events to forward for one chunk's "moeatlas" value (a list, maybe empty)."""
        out = []
        if self.stopped:
            self.dropped += 1
            return out
        if not isinstance(ext, dict):
            self._drop(out, NOTE_BAD)
            return out
        if "experts_meta" in ext:
            self._meta(ext["experts_meta"], out)
            if self.stopped:
                return out
        if "route_sum" in ext:
            self._sum(ext["route_sum"], out)
        if "route" in ext:
            items = ext["route"]
            if isinstance(items, dict):
                items = [items]
            if not isinstance(items, list) or len(items) > MAX_PER_CHUNK:
                self._drop(out, NOTE_BAD)
            else:
                for obj in items:
                    self._route(obj, out)
        return out

    def _meta(self, obj, out):
        try:
            meta = check_meta(obj)
        except RouteError:
            self._drop(out, NOTE_BAD)
            return
        if self.meta is None:
            self.meta = meta
            out.append({"experts_meta": meta})
        elif meta != self.meta:
            self.stopped = True
            self._drop(out, NOTE_META)

    def _route(self, obj, out):
        if self.meta is None:
            self._drop(out, NOTE_BAD)
            return
        if self.routes >= self.max_routes:
            self._drop(out, NOTE_LIMIT)
            return
        try:
            ev = check_route(obj, self.meta)
        except RouteError:
            self._drop(out, NOTE_BAD)
            return
        if ev["phase"] == "gen":
            if ev["i"] <= self.last_gen:
                self._drop(out, NOTE_BAD)
                return
            self.last_gen = ev["i"]
            self.gen += 1
        else:
            self.prompt += 1
        self.routes += 1
        out.append({"route": ev})

    def _sum(self, obj, out):
        if self.meta is None:
            self._drop(out, NOTE_BAD)
            return
        if self.sums >= self.max_sums:
            self._drop(out, NOTE_LIMIT)
            return
        try:
            ev = check_sum(obj, self.meta)
        except RouteError:
            self._drop(out, NOTE_BAD)
            return
        self.sums += 1
        if ev["phase"] == "gen":
            self.gen += ev["tokens"]
        else:
            self.prompt += ev["tokens"]
        out.append({"route_sum": ev})

    @property
    def reported(self):
        """True once the answer carried a valid experts_meta."""
        return self.meta is not None

    def summary(self):
        """The "experts" value of the done event: None when the engine reported no routing."""
        if self.meta is None and not self.dropped:
            return None
        return {"tokens": self.gen, "prompt_tokens": self.prompt, "dropped": self.dropped,
                "source": self.meta["source"] if self.meta else None}
