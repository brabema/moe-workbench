"""Helpers for child-process management and measurement file access."""
import os


def open_measurement_source(path):
    """Open a model for reading and hold it against writes and replacement on Windows."""
    if os.name != "nt":
        return open(path, "rb")

    import ctypes
    import msvcrt
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                               wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL

    def open_locked(filename, flags):
        # GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING
        handle = k32.CreateFileW(os.fsdecode(filename), 0x80000000, 0x1, None, 3, 0, None)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return msvcrt.open_osfhandle(handle, flags)
        except BaseException:
            k32.CloseHandle(handle)
            raise

    # open() owns the descriptor as soon as the opener returns it.
    return open(path, "rb", opener=open_locked)


class _KillJob:
    """Windows job object that kills its processes when the last handle closes, so a child
    never outlives this server (Ctrl+C, crash). No-op elsewhere."""

    def __init__(self, proc):
        self.handle = None
        if os.name != "nt":
            return
        try:
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
            k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            k32.CloseHandle.argtypes = [wintypes.HANDLE]

            class IoCounters(ctypes.Structure):
                _fields_ = [(n, ctypes.c_ulonglong) for n in ("r", "w", "o", "rb", "wb", "ob")]

            class Basic(ctypes.Structure):
                _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                            ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                            ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                            ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                            ("SchedulingClass", wintypes.DWORD)]

            class Extended(ctypes.Structure):
                _fields_ = [("Basic", Basic), ("Io", IoCounters), ("ProcessMemoryLimit", ctypes.c_size_t),
                            ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                            ("PeakJobMemoryUsed", ctypes.c_size_t)]
            job = k32.CreateJobObjectW(None, None)
            if not job:
                return
            info = Extended()
            info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)) or \
                    not k32.AssignProcessToJobObject(job, int(proc._handle)):
                k32.CloseHandle(job)
                return
            self.handle, self._k32 = job, k32
        except Exception:  # best effort: without it the child is still killed on cancel
            self.handle = None

    def close(self):
        if self.handle:
            self._k32.CloseHandle(self.handle)
            self.handle = None


def kill_on_close(proc):
    return _KillJob(proc)


def memory_stats(proc):
    """Peak memory of a running child (Windows), else None:
    resident  peak working set: every page the process touched, including the pages of a
              memory-mapped model file (capped by physical RAM, trimmed under pressure)
    private   peak private commit: what the process allocated itself (KV cache, compute
              buffers, repacked weights), without the mapped file"""
    if os.name != "nt" or proc.poll() is not None:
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
        return {"resident": int(c.PeakWorkingSetSize), "private": int(c.PeakPagefileUsage)}
    except Exception:
        return None


def total_ram():
    """Physical memory in bytes (Windows), else None."""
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
        return int(st.ullTotalPhys)
    except Exception:
        return None


def cpu_snapshot(proc=None):
    """CPU times in seconds for the contention check (Windows), else None: (system busy, system
    total over all logical CPUs, busy of proc, busy of this process)."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        ft = [wintypes.FILETIME() for _ in range(4)]

        def sec(f):
            return ((f.dwHighDateTime << 32) | f.dwLowDateTime) / 1e7
        idle, kern, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
        if not k32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
            return None
        total = sec(kern) + sec(user)          # kernel time includes the idle time
        busy = total - sec(idle)

        def proc_busy(handle):
            k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
            if not k32.GetProcessTimes(handle, *[ctypes.byref(f) for f in ft]):
                return None
            return sec(ft[2]) + sec(ft[3])
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        child = proc_busy(int(proc._handle)) if proc is not None and proc.poll() is None else 0.0
        own = proc_busy(k32.GetCurrentProcess())
        if child is None or own is None:
            return None
        return busy, total, child, own
    except Exception:
        return None


def other_cpu_share(a, b):
    """Share of all CPU capacity that other programs used between two cpu_snapshot()s (0..1),
    or None. A speed probe with a high share measured a shared CPU, not the model."""
    if not a or not b:
        return None
    total = b[1] - a[1]
    if total <= 0:
        return None
    other = (b[0] - a[0]) - (b[2] - a[2]) - (b[3] - a[3])
    return min(max(other / total, 0.0), 1.0)
