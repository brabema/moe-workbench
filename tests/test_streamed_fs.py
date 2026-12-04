import errno
import os
import stat
import sys
import threading
import unittest

from moeatlas.streamed_fs import ProjectionError, _WeightOperations


class _Source:
    files = {"model-00001-of-00002.gguf": 40 << 30, "model-00002-of-00002.gguf": 17}

    def __init__(self):
        self.calls = []

    def read(self, name, offset, length):
        self.calls.append((name, offset, length))
        return b"x" * length


class StreamedFileTests(unittest.TestCase):
    def setUp(self):
        self.source = _Source()
        self.operations = _WeightOperations(self.source, threading.Event())
        self.name = "model-00002-of-00002.gguf"
        self.file = "/" + self.name

    @unittest.skipUnless(sys.platform == "linux", "The projected filesystem targets Linux.")
    def test_virtual_size_requires_no_download(self):
        large = "/model-00001-of-00002.gguf"
        info = self.operations.getattr(large)
        self.assertEqual(info["st_size"], 40 << 30)
        self.assertTrue(stat.S_ISREG(info["st_mode"]))
        self.assertEqual(info["st_mode"] & 0o777, 0o444)
        self.assertEqual(self.source.calls, [])

    def test_read_clips_to_eof_and_passes_through_offsets(self):
        self.assertEqual(self.operations.open(self.file, os.O_RDONLY), 0)
        self.assertEqual(self.operations.read(self.file, 10, 15, 0), b"xx")
        self.assertEqual(self.operations.read(self.file, 1, 17, 0), b"")
        self.assertEqual(self.source.calls, [(self.name, 15, 2)])

    def test_writes_and_outside_paths_are_rejected(self):
        for path, flags, code in ((self.file, os.O_RDWR, errno.EROFS),
                                  ("/../" + self.name, os.O_RDONLY, errno.ENOENT)):
            with self.subTest(path=path, flags=flags):
                with self.assertRaises(OSError) as exc:
                    self.operations.open(path, flags)
                self.assertEqual(exc.exception.errno, code)
        self.assertEqual(self.source.calls, [])

    def test_invalid_filenames_and_short_reads_are_reported(self):
        self.source.files = {"../model.gguf": 32}
        with self.assertRaises(ProjectionError):
            _WeightOperations(self.source, threading.Event())
        self.source.read = lambda *args: b""
        with self.assertRaises(OSError) as exc:
            self.operations.read(self.file, 1, 0, 0)
        self.assertEqual(exc.exception.errno, errno.EIO)
        self.assertIsInstance(self.operations.read_error, ProjectionError)
