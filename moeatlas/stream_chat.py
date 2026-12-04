"""Run chat inference against read-only, demand-paged Hugging Face GGUF shards."""

import argparse
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from . import chat, sources
from .streamed_fs import mount_weights
from .streamed_weights import RemoteWeights

DEFAULT_SOURCE = "hf-gguf:unsloth/GLM-5.3-GGUF/UD-IQ1_S"
DEFAULT_CTX = 1024
MAX_CTX = 8192
MAX_THREADS = 128
DEFAULT_TOKENS = 16
DEFAULT_DOWNLOAD_GIB = 32
CACHE_BYTES = 64 << 20
GIB = 1 << 30


class StreamChatError(RuntimeError):
    """The streamed model could not start or finish the request."""


def native_runtime():
    path = os.environ.get("MOEATLAS_STREAM_RUNTIME")
    if path:
        return Path(path).expanduser().resolve()
    return Path.home() / ".cache/moeatlas/stream-runtime/build/moeatlas-stream-chat"


def runtime_problem():
    if not sys.platform.startswith("linux"):
        return "Start MoE Atlas under Linux or WSL to use streamed GGUF files."
    runtime = native_runtime()
    if not runtime.is_file() or not os.access(runtime, os.X_OK):
        return "Build the streamed CPU runtime and set MOEATLAS_STREAM_RUNTIME to its executable."
    return None


def validate_source(source):
    """Return the canonical key for a streamed GGUF source."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Enter a Hugging Face GGUF model source.")
    source = sources.normalize(source)
    if not source.startswith("hf-gguf:"):
        raise ValueError("Streamed chat requires a Hugging Face GGUF file or variant.")
    return source


def validate_request(body):
    """Validate text and limits shared by the browser and the terminal."""
    source = validate_source(body.get("source", DEFAULT_SOURCE))
    messages = chat.check_messages(body.get("messages"))
    settings = body.get("params")
    params = chat.check_params(settings)
    if settings is None or settings.get("max_tokens") is None:
        params["max_tokens"] = DEFAULT_TOKENS
    ctx = body.get("n_ctx")
    n_ctx = chat.check_ctx(DEFAULT_CTX if ctx is None else ctx)
    if n_ctx > MAX_CTX:
        raise ValueError(f"Streamed chat supports at most {MAX_CTX} context tokens.")
    threads = chat.check_threads(body.get("threads"))
    if threads is not None and threads > MAX_THREADS:
        raise ValueError(f"Streamed chat supports at most {MAX_THREADS} threads.")
    gib = body.get("download_gib", DEFAULT_DOWNLOAD_GIB)
    if type(gib) is not int or gib <= 0:
        raise ValueError("The download limit must be a positive whole number of GiB.")
    native = {"messages": messages, "n_ctx": n_ctx, "max_tokens": params["max_tokens"],
              "temperature": params["temperature"], "top_p": params["top_p"], "reasoning": params["reasoning"]}
    if threads is not None:
        native["threads"] = threads
    return source, native, gib * GIB


def _read_events(runtime, file, request, on_event, cancel, transfer_stats):
    """Read native stdout as NDJSON while keeping diagnostic logs out of the protocol."""
    with tempfile.TemporaryFile() as logs, subprocess.Popen(
        [os.fspath(runtime), os.fspath(file)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=logs, text=True, encoding="utf-8", errors="replace",
    ) as process:
        finished = threading.Event()

        def watch_cancel():
            while not finished.is_set() and process.poll() is None:
                if cancel.wait(0.1):
                    _kill_process(process)
                    return

        watcher = None
        if cancel is not None:
            watcher = threading.Thread(target=watch_cancel, daemon=True)
            watcher.start()
        output = queue.SimpleQueue()

        def drain():
            try:
                for line in process.stdout:
                    output.put(line)
            finally:
                output.put(None)

        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        done = error = None
        reported_bytes = 0
        try:
            try:
                with process.stdin as stdin:
                    json.dump(request, stdin, ensure_ascii=False)
            except BrokenPipeError:
                pass
            while True:
                try:
                    line = output.get(timeout=1)
                except queue.Empty:
                    downloaded = transfer_stats()["bytes_downloaded"]
                    if downloaded > reported_bytes:
                        transfer = f"{downloaded / GIB:.2f} GiB" if downloaded >= GIB else f"{downloaded / (1 << 20):.1f} MiB"
                        on_event({"event": "status", "message": f"Reading required ranges · {transfer} transferred"})
                        reported_bytes = downloaded
                    continue
                if line is None:
                    break
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                kind = event.get("event")
                if kind == "done":
                    done = event
                elif kind == "error":
                    error = event.get("error") or event.get("message")
                elif kind in {"delta", "status", "route"}:
                    on_event(event)
            status = process.wait()
        finally:
            finished.set()
            _kill_process(process)
            reader.join()
            if watcher is not None:
                watcher.join()
        if cancel is not None and cancel.is_set():
            raise StreamChatError("Streamed generation stopped.")
        if status != 0 or done is None:
            logs.seek(0, os.SEEK_END)
            logs.seek(max(0, logs.tell() - 1500))
            detail = logs.read().decode("utf-8", "replace").strip().splitlines()
            raise StreamChatError(error or (detail[-1] if detail else f"The streamed CPU runtime stopped ({status})."))
        return done


def _kill_process(process):
    if process.poll() is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass


def stream_chat(source, request, limit, on_event, cancel=None):
    """Generate and return counts from the router in the same forward pass."""
    problem = runtime_problem()
    if problem:
        raise StreamChatError(problem)
    if cancel is not None and cancel.is_set():
        raise StreamChatError("Streamed generation stopped.")
    on_event({"event": "status", "message": "Resolving the model revision"})
    weights = RemoteWeights.from_source(source, cache_bytes=CACHE_BYTES, max_download_bytes=limit)
    if cancel is not None and cancel.is_set():
        raise StreamChatError("Streamed generation stopped.")
    on_event({"event": "status", "message": "Loading requested GGUF ranges"})
    with mount_weights(weights) as directory:
        result = _read_events(native_runtime(), directory / weights.first, request, on_event, cancel, weights.stats)
    return dict(result, transfer=weights.stats())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Chat with a Hugging Face GGUF through demand-paged CPU inference.")
    parser.add_argument("source", nargs="?", default=DEFAULT_SOURCE)
    parser.add_argument("--ctx", type=int, default=DEFAULT_CTX)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_TOKENS)
    parser.add_argument("--download-gib", type=int, default=DEFAULT_DOWNLOAD_GIB)
    parser.add_argument("--events", action="store_true", help="Read a request as JSON and write NDJSON events.")
    args = parser.parse_args(argv)

    def show(event):
        if args.events:
            print(json.dumps(event, ensure_ascii=False), flush=True)
        elif event["event"] == "delta":
            print(event.get("text", ""), end="", flush=True)
        elif event["event"] == "status":
            print(event["message"], file=sys.stderr, flush=True)

    try:
        if args.events:
            body = json.load(sys.stdin)
        else:
            prompt = input("You: ") if sys.stdin.isatty() else sys.stdin.read()
            body = {"source": args.source, "messages": [{"role": "user", "content": prompt}],
                    "n_ctx": args.ctx, "threads": args.threads, "download_gib": args.download_gib,
                    "params": {"max_tokens": args.max_tokens}}
        if not isinstance(body, dict):
            raise ValueError("Expected a JSON request object.")
        source, request, limit = validate_request(body)
        result = stream_chat(source, request, limit, show)
        if args.events:
            show(result)
        else:
            print()
            print(json.dumps({"layers": result["layers"], "transfer": result["transfer"]}, indent=2), file=sys.stderr)
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        if args.events:
            show({"event": "error", "error": str(error)})
        else:
            print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
