"""Expose pinned GGUF shards as read-only, demand-paged files on Linux."""

import errno
import importlib
import importlib.util
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path


class ProjectionError(RuntimeError):
    """The streamed GGUF files could not be mounted or read."""


class _WeightOperations:
    # fusepy expects a callable operations object and binds only the methods it provides.
    use_ns = True

    def __init__(self, source, ready):
        self.source = source
        self.files = dict(source.files)
        if not self.files or any(
            not isinstance(name, str) or name in {"", ".", ".."} or
            any(char in name for char in ("/", "\\", "\x00")) or
            type(size) is not int or size <= 0
            for name, size in self.files.items()
        ):
            raise ProjectionError("Invalid streamed GGUF file list.")
        self.ready = ready
        self.read_error = None

    def __call__(self, operation, *args):
        return getattr(self, operation)(*args)

    def init(self, path):
        self.ready.set()

    def _name(self, path):
        name = path[1:] if path.startswith("/") else ""
        if name not in self.files:
            raise OSError(errno.ENOENT, "Model file not found", path)
        return name

    def getattr(self, path, fh=None):
        uid, gid = os.getuid(), os.getgid()
        if path == "/":
            return {"st_mode": stat.S_IFDIR | 0o555, "st_nlink": 2, "st_uid": uid, "st_gid": gid}
        size = self.files[self._name(path)]
        return {"st_mode": stat.S_IFREG | 0o444, "st_nlink": 1, "st_size": size, "st_uid": uid, "st_gid": gid}

    def readdir(self, path, fh):
        if path != "/":
            self._name(path)
            raise OSError(errno.ENOTDIR, "Not a directory", path)
        return [".", "..", *self.files]

    def open(self, path, flags):
        self._name(path)
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_TRUNC):
            raise OSError(errno.EROFS, "Model files are read-only", path)
        return 0

    def read(self, path, size, offset, fh):
        name = self._name(path)
        if offset < 0 or size < 0:
            raise OSError(errno.EINVAL, "Invalid model file range", path)
        length = min(size, self.files[name] - offset)
        if length <= 0:
            return b""
        try:
            result = self.source.read(name, offset, length)
            if not isinstance(result, bytes) or len(result) != length:
                raise ProjectionError(f"Incomplete read for {name} at byte {offset}.")
            return result
        except Exception as exc:
            if self.read_error is None:
                self.read_error = exc
            raise OSError(errno.EIO, "Could not read the model range", path) from exc


def _bindings():
    if sys.platform != "linux" or not Path("/dev/fuse").exists():
        raise ProjectionError("The streamed GGUF mount requires Linux or WSL with /dev/fuse.")
    if not Path("/etc/mtab").exists() and os.geteuid() != 0:
        raise ProjectionError("This Linux runtime has no /etc/mtab. Launch the command with "
                              "unshare -Ur -m -- to use a private mount namespace.")
    helper = shutil.which("fusermount")
    if helper is None:
        raise ProjectionError("Install the fuse and python3-fusepy packages in the Linux runtime.")
    try:
        package = "fuse" if importlib.util.find_spec("fuse") else "fusepy"
        return importlib.import_module(package).FUSE, helper
    except (ImportError, OSError, AttributeError) as exc:
        raise ProjectionError("The streamed GGUF mount requires fusepy and libfuse 2.") from exc


def _unmount(root, helper):
    commands = [[helper, "-u"], [helper, "-uz"]]
    if os.geteuid() == 0 and (umount := shutil.which("umount")) is not None:
        commands.insert(0, [umount, "-l"])
    for command in commands:
        if not root.is_mount():
            return
        try:
            subprocess.run([*command, str(root)], capture_output=True, timeout=5, check=False)
        except subprocess.TimeoutExpired:
            continue
    if root.is_mount():
        raise ProjectionError(f"Could not unmount the streamed GGUF files at {root}.")


@contextmanager
def mount_weights(source, *, timeout=10):
    """Mount the source's named shards and yield the directory until the consumer exits.

    Run the mmap consumer in a child process inside the context so its page faults
    cannot hold the interpreter lock needed by the FUSE callbacks. The source
    supplies immutable ranges and handles download limits and authentication.
    """
    fuse, helper = _bindings()
    ready = threading.Event()
    operations = _WeightOperations(source, ready)
    mount_errors = []
    root = Path(tempfile.mkdtemp(prefix="moeatlas-weights-"))

    def serve():
        try:
            # Keep mmap available. The file contents only enter memory on reads.
            fuse(operations, str(root), foreground=True, ro=True, kernel_cache=True,
                 max_readahead=0, default_permissions=True, fsname="moeatlas-streamed-weights")
        except Exception as exc:
            mount_errors.append(exc)
        finally:
            ready.set()

    worker = threading.Thread(target=serve, name="moeatlas-weights", daemon=True)
    worker.start()
    try:
        if not ready.wait(timeout):
            raise ProjectionError("Timed out mounting the streamed GGUF files.")
        if mount_errors:
            raise ProjectionError(f"Could not mount the streamed GGUF files: {mount_errors[0]}") from mount_errors[0]
        if not root.is_mount():
            raise ProjectionError("The streamed GGUF filesystem stopped during setup.")
        try:
            yield root
        except Exception:
            if operations.read_error is not None:
                raise ProjectionError(str(operations.read_error)) from operations.read_error
            raise
        if operations.read_error is not None:
            raise ProjectionError(str(operations.read_error)) from operations.read_error
    finally:
        _unmount(root, helper)
        worker.join(timeout=5)
        # A normal directory removal cannot recurse into a mounted filesystem.
        root.rmdir()
