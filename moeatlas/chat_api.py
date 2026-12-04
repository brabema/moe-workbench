"""HTTP side of the chat: the /api/chat/* endpoints as functions that server.py's handler calls.

    GET  /api/chat/status  running chat servers, engine, local models, limits, memory
    POST /api/chat/start   {"path", "n_ctx"?, "threads"?} -> {"job"}; the job is polled with
                           /api/job like every other job (kind "chat")
    POST /api/chat/stop    {"path"} or {"all": true} -> {"ok": true, "stopped": n}
    POST /api/chat/send    {"path", "messages", "params"} -> application/x-ndjson, one JSON object
                           per line, flushed per line: {"status"}, {"progress"}, {"reasoning"},
                           {"delta"}, then {"done": stats} or {"error", "code"}
    GET  /api/chat/streamed/chats and /api/chat/streamed/chats/<id> list and read the local archive
    POST /api/chat/streamed/chats/import migrates a saved browser conversation

Wiring in server.py (see ChatAPI for the details):

    from moeatlas import chat_api
    CHAT = chat_api.ChatAPI(chat_api.ServerHost.from_module(sys.modules[__name__]))
    # Handler.do_GET / do_POST, before the other /api/ routes:
    if u.path.startswith("/api/chat/"):
        return CHAT.handle_get(self, u.path)      # or CHAT.handle_post(self, u.path)

Request guard: server.Handler.parse_request already refuses every request whose Host is not this
server, whose Origin is another site, and every POST that is not application/json (a cross-site
page cannot send JSON without a CORS preflight, which the server never approves). handle_post
runs handler._guard_ok() once more when the handler has it, so the chat endpoints stay guarded
even under a dispatcher that skips parse_request.
"""
import json
import os
import re
import select
import socket
import sqlite3
import threading
import time
import traceback
import uuid

from . import chat, sources
from .stream_chat_store import ChatStore

MAX_BODY = 1 << 16           # start / stop requests
MAX_SEND_BODY = 4 << 20      # a send carries the whole conversation (MAX_CHAT_CHARS characters)
STREAM_ARCHIVE = "/api/chat/streamed/chats"
_CHAT_ID = re.compile(r"[0-9a-f]{32}")
_ARCHIVE_IO = (OSError, sqlite3.Error)

_STATUS = {"invalid": 400, "not_loaded": 409, "loaded": 409, "limit": 409, "memory": 409, "busy": 409,
           "engine": 503}

_HEAVY = {"measure": "A routing measurement is running. Chat models can be loaded again when it has finished: "
                     "it needs the memory and every CPU core.",
          "eval": "A verification is running. Chat models can be loaded again when it has finished: "
                  "it needs the memory and every CPU core."}
_HEAVY_REASON = {"measure": "measurement", "eval": "verification"}   # chat.ChatManager stop reasons


class ServerHost:
    """The job table of server.py, so a chat load is polled with /api/job like any other job.

    jobs / lock / finish(job, result) / prune() / shutdown (an Event) / heavy() -> {"kind"} or
    None are server.JOBS, server.LOCK, server._finish, server._prune_jobs, server.SHUTDOWN and
    server._running_heavy. from_module() looks them up on every use, so the order of
    definitions in server.py does not matter (and tests can patch them)."""

    def __init__(self, jobs=None, lock=None, finish=None, prune=None, shutdown=None, heavy=None, module=None):
        self._module = module
        self._jobs, self._lock = jobs, lock
        self._finish_fn, self._prune_fn, self._shutdown, self._heavy_fn = finish, prune, shutdown, heavy

    @classmethod
    def from_module(cls, module):
        return cls(module=module)

    @classmethod
    def standalone(cls):
        """A private job table (tests, or a server without one)."""
        def finish(job, result):
            job.update(result)
        return cls(jobs={}, lock=threading.Lock(), finish=finish, prune=lambda: None,
                   shutdown=threading.Event(), heavy=lambda: None)

    def _get(self, name, own):
        if self._module is not None:
            return getattr(self._module, name)
        return own

    @property
    def jobs(self):
        return self._get("JOBS", self._jobs)

    @property
    def lock(self):
        return self._get("LOCK", self._lock)

    def heavy(self):
        """{"kind", "job"} of a running measurement / verification, or None."""
        if self._module is not None:
            fn = getattr(self._module, "_running_heavy", None)
        else:
            fn = self._heavy_fn
        if fn is None:
            return None
        with self.lock:
            return fn()

    def shutting_down(self):
        ev = self._get("SHUTDOWN", self._shutdown)
        return ev is not None and ev.is_set()

    def new_job(self, fields):
        job_id = uuid.uuid4().hex[:12]
        with self.lock:
            self.jobs[job_id] = dict(fields, id=job_id)
            self._get("_prune_jobs", self._prune_fn)()
        return job_id

    def update(self, job_id, **fields):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is not None and job.get("status") == "running":
                job.update(fields)

    def finish(self, job_id, result):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is not None:
                self._get("_finish", self._finish_fn)(job, result)

    def job(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            return dict(job) if job is not None else None


def status_code(err):
    return _STATUS.get(getattr(err, "code", None), 400)


def _error(err):
    out = {"error": str(err) or "Request failed"}
    code = getattr(err, "code", None)
    if code:
        out["code"] = code
    return out


def _valid_turn(turn):
    return (isinstance(turn, dict) and isinstance(turn.get("prompt"), str)
            and bool(turn["prompt"].strip()) and isinstance(turn.get("reply"), str))


class ChatAPI:
    """The chat endpoints. host: a ServerHost; manager: a chat.ChatManager (default: one per
    process); presets(): the local GGUF list (sources.local_presets); engine(): the runtime
    status (chat.engine_status); memory(): {"total", "available"} (chat.memory_info).

    The handler must provide send_json(obj, status), _read_json(limit) (None after it has sent
    an error) and _discard_body(), like server.Handler; _guard_ok() is used when present."""

    def __init__(self, host=None, manager=None, presets=None, engine=None, memory=None, archive=None):
        self.host = host or ServerHost.standalone()
        self.manager = manager or chat.default_manager()
        self._presets = presets or sources.local_presets
        self._engine = engine or chat.engine_status
        self._memory = memory or chat.memory_info
        self._archive = archive if archive is not None else ChatStore()
        self._lock = threading.Lock()
        self._stream_lock = threading.Lock()
        self._stream_cancel = None
        self._loading = {}       # model key -> id of its running load job

    # ---------------------------------------------------------------- dispatch
    def handle_get(self, handler, path):
        if path == "/api/chat/status":
            return handler.send_json(self.status())
        if path == "/api/chat/streamed":
            from . import stream_chat
            problem = stream_chat.runtime_problem()
            return handler.send_json({"ok": problem is None, "error": problem,
                                      "source": stream_chat.DEFAULT_SOURCE, "n_ctx": stream_chat.DEFAULT_CTX,
                                      "ctx_max": stream_chat.MAX_CTX, "tokens_max": chat.MAX_TOKENS_RANGE[1],
                                      "max_tokens": stream_chat.DEFAULT_TOKENS,
                                      "download_gib": stream_chat.DEFAULT_DOWNLOAD_GIB})
        if path == STREAM_ARCHIVE or path.startswith(STREAM_ARCHIVE + "/"):
            return self.read_archive(handler, path)
        return handler.send_json({"error": "Unknown endpoint"}, 404)

    def handle_post(self, handler, path):
        guard = getattr(handler, "_guard_ok", None)
        if guard is not None and not guard():
            handler._discard_body()
            return handler.send_json({"error": "Forbidden request"}, 403)
        streaming = path in ("/api/chat/send", "/api/chat/streamed")
        importing = path == STREAM_ARCHIVE + "/import"
        if not (streaming or importing) and path not in ("/api/chat/start", "/api/chat/stop"):
            handler._discard_body()
            return handler.send_json({"error": "Unknown endpoint"}, 404)
        body = handler._read_json(MAX_SEND_BODY if streaming or importing else MAX_BODY)
        if body is None:
            return None
        if path == "/api/chat/send":
            return self.send(handler, body)
        if path == "/api/chat/streamed":
            return self.send_streamed(handler, body)
        if importing:
            return self.import_archive(handler, body)
        code, obj = self.start(body) if path == "/api/chat/start" else self.stop(body)
        return handler.send_json(obj, code)

    def read_archive(self, handler, path):
        try:
            if path == STREAM_ARCHIVE:
                result = {"chats": self._archive.list_chats()}
            else:
                chat_id = path.removeprefix(STREAM_ARCHIVE + "/")
                saved = self._archive.get_chat(chat_id) if _CHAT_ID.fullmatch(chat_id) else None
                if saved is None:
                    return handler.send_json({"error": "Saved chat not found."}, 404)
                result = {"chat": saved}
        except _ARCHIVE_IO:
            traceback.print_exc()
            return handler.send_json({"error": "Could not read the local chat archive.", "code": "archive"}, 500)
        return handler.send_json(result)

    def import_archive(self, handler, body):
        from . import stream_chat

        chat_id, turns, attempt = body.get("id"), body.get("turns"), body.get("attempt")
        if not isinstance(chat_id, str) or not _CHAT_ID.fullmatch(chat_id):
            return handler.send_json({"error": "Invalid chat ID."}, 400)
        if not isinstance(turns, list) or not all(_valid_turn(turn) for turn in turns):
            return handler.send_json({"error": "Invalid saved messages."}, 400)
        if (attempt is not None and not _valid_turn(attempt)) or not (turns or attempt):
            return handler.send_json({"error": "Invalid saved prompt."}, 400)
        report, limits = body.get("report"), body.get("limits")
        if report is not None and not isinstance(report, dict):
            return handler.send_json({"error": "Invalid saved expert report."}, 400)
        if limits is not None and not isinstance(limits, dict):
            return handler.send_json({"error": "Invalid saved chat limits."}, 400)
        try:
            source = stream_chat.validate_source(body.get("source") or (attempt or {}).get("source"))
            # Validate the Unicode and JSON numbers before committing data served by send_json.
            json.dumps((turns, attempt, report, limits), ensure_ascii=False, allow_nan=False).encode("utf-8")
            saved = self._archive.import_chat(chat_id, source, turns, attempt, report, limits)
        except (ValueError, RecursionError) as error:
            return handler.send_json({"error": str(error)}, 400)
        except _ARCHIVE_IO:
            traceback.print_exc()
            return handler.send_json({"error": "Could not save the browser chat on this computer.", "code": "archive"}, 500)
        return handler.send_json({"chat": saved})

    # ---------------------------------------------------------------- status
    def models(self):
        """Local GGUFs as {"path", "label", "size", "parts", "note"?}; never raises."""
        try:
            presets = list(self._presets())
        except Exception:
            traceback.print_exc()
            return []
        out = []
        for p in presets:
            pid = p.get("id") if isinstance(p, dict) else None
            if not isinstance(pid, str) or not pid.startswith("file:"):
                continue
            item = {"path": pid[len("file:"):], "label": p.get("label") or os.path.basename(pid),
                    "size": p.get("size"), "parts": p.get("parts", 1)}
            note = p.get("note_en") or p.get("note")
            if note:
                item["note"] = note
            out.append(item)
        return out

    def _heavy(self):
        try:
            return self.host.heavy() or None
        except Exception:
            traceback.print_exc()
            return None

    def busy_message(self, heavy=None):
        heavy = heavy or self._heavy()
        if not heavy:
            return None
        return _HEAVY.get(heavy.get("kind"), "Another job needs the memory and the CPU right now. Try again when it has finished.")

    def status(self):
        try:
            engine = self._engine()
        except Exception:
            traceback.print_exc()
            engine = {"ok": False, "error": "The LM Studio runtime could not be checked."}
        with self._lock:
            loading = dict(self._loading)
        servers = self.manager.status()
        for s in servers:
            job = loading.get(chat.model_key(s["path"]))
            if job:
                s["job"] = job
        try:
            memory = self._memory()
        except Exception:
            memory = {"total": None, "available": None}
        return {"servers": servers, "events": self.manager.events(), "engine": engine, "models": self.models(),
                "busy": self.busy_message(), "memory": memory,
                "limits": {"max_servers": self.manager.max_servers, "ctx_default": chat.CHAT_CTX,
                           "ctx_choices": list(chat.CTX_CHOICES), "ctx_range": list(chat.CTX_RANGE),
                           "temperature": list(chat.TEMPERATURE_RANGE), "top_p": list(chat.TOP_P_RANGE),
                           "max_tokens": list(chat.MAX_TOKENS_RANGE), "max_chars": chat.MAX_CHAT_CHARS,
                           "max_messages": chat.MAX_MESSAGES, "idle_minutes": round(self.manager.idle_timeout / 60, 1)},
                "defaults": dict(chat.DEFAULT_PARAMS)}

    # ---------------------------------------------------------------- start / stop
    def start(self, body):
        """(HTTP status, JSON) for POST /api/chat/start."""
        try:
            path = chat.check_model_path(body.get("path"))
            n_ctx = chat.check_ctx(body.get("n_ctx"))
            threads = chat.check_threads(body.get("threads"))
        except ValueError as e:
            return 400, {"error": str(e), "code": "invalid"}
        if self.host.shutting_down():
            return 503, {"error": "The app is shutting down.", "code": "busy"}
        busy = self.busy_message()
        if busy:
            return 409, {"error": busy, "code": "busy"}
        key = chat.model_key(path)
        with self._lock:
            running = self._loading.get(key)
            if running:
                job = self.host.job(running)
                if job is not None and job.get("status") == "running":
                    return 200, {"job": running}
            try:
                entry = self.manager.reserve(path, n_ctx, threads)
            except chat.ChatError as e:
                return status_code(e), _error(e)
            # A measurement or verification that registered after the check above may already
            # have unloaded the chat models (before this entry existed): it must not get a
            # llama-server loading next to it. One that registers after this check finds the
            # entry and stops it itself.
            heavy = self._heavy()
            if heavy:
                self.manager.stop(path, reason=_HEAVY_REASON.get(heavy.get("kind")))
                return 409, {"error": self.busy_message(heavy), "code": "busy"}
            base = {"kind": "chat", "path": entry.path, "label": entry.label, "n_ctx": entry.n_ctx}
            if entry.state == "ready":
                job_id = self.host.new_job(dict(base, status="running", progress=1.0, message="Loaded"))
                self.host.finish(job_id, {"status": "done", "progress": 1, "message": "Already loaded",
                                          "result": entry.info(time.monotonic())})
                return 200, {"job": job_id, "ready": True}
            job_id = self.host.new_job(dict(base, status="running", progress=0.0,
                                            message=f"Starting llama-server for {entry.label}"))
            self._loading[key] = job_id
            try:
                threading.Thread(target=self._load, args=(entry, job_id), daemon=True,
                                 name=f"chat-load-{job_id}").start()
            except RuntimeError:
                self._loading.pop(key, None)
                self.manager.stop(path)
                self.host.finish(job_id, {"status": "error", "error": "Could not start a new job"})
        return 200, {"job": job_id}

    def _load(self, entry, job_id):
        expected = 8.0 + 6.0 * entry.size / 1e9     # seconds; only shapes the progress bar

        def progress(seconds):
            frac = min(0.95, seconds / expected)
            self.host.update(job_id, progress=round(frac, 3), message=f"Loading {entry.label} ({int(seconds)} s)")
        try:
            info = self.manager.load(entry, progress)
            result = {"status": "done", "progress": 1, "message": "Loaded", "result": info}
        except chat.ChatCancelled as e:
            result = {"status": "error", "error": str(e), "code": "cancelled"}
        except chat.ChatError as e:
            result = {"status": "error", "error": str(e), "code": e.code or "load"}
        except Exception as e:  # report to the page
            traceback.print_exc()
            result = {"status": "error", "error": f"Unexpected error while loading the model ({e.__class__.__name__})",
                      "code": "load"}
        with self._lock:
            if self._loading.get(entry.key) == job_id:
                del self._loading[entry.key]
        self.host.finish(job_id, result)

    def stop(self, body):
        """(HTTP status, JSON) for POST /api/chat/stop."""
        if body.get("all") is True:
            return 200, {"ok": True, "stopped": self.manager.stop_all()}
        try:
            key = chat.stop_key(body.get("path"))
        except ValueError as e:
            return 400, {"error": str(e), "code": "invalid"}
        return 200, {"ok": True, "stopped": 1 if self.manager.stop(key) else 0}

    # ---------------------------------------------------------------- send (streamed)
    def send(self, handler, body):
        """POST /api/chat/send: validation errors and "not loaded" come back as plain JSON
        (status 400 / 409); after that the answer streams as NDJSON. A closed browser tab or the
        Stop button (fetch abort) closes the connection: the relay stops and the upstream request
        is closed, so llama-server stops generating."""
        try:
            path = chat.check_model_path(body.get("path"))
            messages = chat.check_messages(body.get("messages"))
            params = chat.check_params(body.get("params"))
        except ValueError as e:
            return handler.send_json({"error": str(e), "code": "invalid"}, 400)
        entry = self.manager.get(path)
        if entry is None or entry.state != "ready":
            label = entry.label if entry is not None else chat.display_name(path)
            msg = f"{label} is still loading. Wait until it is ready." if entry is not None \
                else f"{label} is not loaded. Load it first."
            return handler.send_json({"error": msg, "code": "not_loaded"}, 409)
        return self._relay(handler, lambda emit, cancel: self.manager.send(path, messages, params, emit, cancel))

    def send_streamed(self, handler, body):
        from . import stream_chat

        try:
            chat_id = body.get("chat_id")
            if chat_id is not None and (not isinstance(chat_id, str) or not _CHAT_ID.fullmatch(chat_id)):
                raise ValueError("Invalid chat ID.")
            source, request, limit = stream_chat.validate_request(body)
        except ValueError as e:
            return handler.send_json({"error": str(e), "code": "invalid"}, 400)
        problem = stream_chat.runtime_problem()
        if problem:
            return handler.send_json({"error": problem, "code": "engine"}, 503)
        with self._lock:
            if self.host.shutting_down():
                return handler.send_json({"error": "The server is shutting down.", "code": "shutdown"}, 503)
            if not self._stream_lock.acquire(blocking=False):
                return handler.send_json({"error": "Another streamed generation is running.", "code": "busy"}, 409)
            self._stream_cancel = cancel = threading.Event()

        try:
            try:
                prompt = request["messages"][-1]
                saved = self._archive.get_chat(chat_id) if chat_id is not None else None
                if saved is not None:
                    request["messages"] = chat.check_messages([*_archived_context(saved), prompt])
                limits = {"n-ctx": request["n_ctx"], "max-tokens": request["max_tokens"], "download-gib": limit // stream_chat.GIB}
                turn_id = self._archive.start(chat_id or uuid.uuid4().hex, source, prompt["content"], limits)
            except ValueError as error:
                return handler.send_json({"error": str(error), "code": "invalid"}, 400)
            except _ARCHIVE_IO:
                traceback.print_exc()
                return handler.send_json({"error": "Could not save the prompt on this computer.", "code": "archive"}, 500)

            def generate(emit, cancel):
                return self._generate_archived(stream_chat.stream_chat, source, request, limit, turn_id, emit, cancel)

            return self._relay(handler, generate, cancel)
        finally:
            with self._lock:
                self._stream_cancel = None
                self._stream_lock.release()

    def _generate_archived(self, infer, source, request, limit, turn_id, emit, cancel):
        def persist(action, *args):
            try:
                action(turn_id, *args)
            except _ARCHIVE_IO:
                traceback.print_exc()
                raise chat.ChatError("Could not save the response on this computer.", "archive") from None

        def on_event(event):
            if event["event"] == "delta":
                persist(self._archive.add_delta, event["text"])
            elif event["event"] == "route":
                persist(self._archive.set_route, event["layer"], event["experts"])
            emit(event)

        try:
            result = infer(source, request, limit, on_event, cancel)
        except chat.ChatError:
            raise
        except (OSError, ValueError, RuntimeError) as error:
            if cancel.is_set():
                raise chat.ChatCancelled() from None
            raise chat.ChatError(str(error), "streamed") from None
        persist(self._archive.finish, result)
        return result

    def stop_streamed(self, timeout):
        """Cancel the streamed request and let the native process and mount close."""
        with self._lock:
            if self._stream_cancel is not None:
                self._stream_cancel.set()
        if self._stream_lock.acquire(timeout=timeout):
            self._stream_lock.release()

    def _relay(self, handler, run, cancel=None):
        handler.send_response(200)
        handler.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("X-Content-Type-Options", "nosniff")
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.close_connection = True
        if cancel is None:
            cancel = threading.Event()
        watch = ClientWatch(handler.connection, cancel)
        watch.start()

        def write(obj):
            data = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
            try:
                handler.wfile.write(data)
                handler.wfile.flush()
            except (OSError, ValueError):
                cancel.set()
                raise chat.ChatCancelled("The browser closed the connection.") from None

        def on_delta(obj):
            if cancel.is_set():
                raise chat.ChatCancelled("The browser closed the connection.")
            write(obj)
        try:
            stats = run(on_delta, cancel)
            write({"done": stats})
        except chat.ChatCancelled:
            pass                  # the browser is gone (or pressed Stop): nobody reads the rest
        except chat.ChatError as e:
            self._try_write(write, _error(e))
        except Exception as e:  # report to the page
            traceback.print_exc()
            self._try_write(write, {"error": f"Unexpected error ({e.__class__.__name__})", "code": "error"})
        finally:
            watch.stop()
        return None

    @staticmethod
    def _try_write(write, obj):
        try:
            write(obj)
        except chat.ChatCancelled:
            pass


def _archived_context(saved):
    for turn in saved["turns"]:
        if turn["status"] == "complete" and turn["reply"].strip():
            yield {"role": "user", "content": turn["prompt"]}
            yield {"role": "assistant", "content": turn["reply"]}


class ClientWatch(threading.Thread):
    """Sets cancel when the browser closes the connection (fetch aborted, tab closed), also while
    nothing is written (llama-server still reads the prompt). The request body has been read,
    so a readable socket means end of file."""

    def __init__(self, sock, cancel, interval=0.2):
        super().__init__(daemon=True, name="chat-client-watch")
        self.sock, self.cancel, self.interval = sock, cancel, interval
        self.done = threading.Event()

    def stop(self):
        self.done.set()

    def run(self):
        while not self.done.is_set() and not self.cancel.is_set():
            try:
                ready, _, _ = select.select([self.sock], [], [], self.interval)
            except (OSError, ValueError):
                self.cancel.set()
                return
            if not ready or self.done.is_set():
                continue
            try:
                data = self.sock.recv(1, socket.MSG_PEEK)
            except (BlockingIOError, InterruptedError, TimeoutError):
                continue
            except OSError:
                self.cancel.set()      # reset by the peer
                return
            if not data:
                self.cancel.set()      # orderly close
                return
            return                     # unexpected bytes: stop watching; a failed write still cancels
