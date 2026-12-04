"""Offline tests for pinned GGUF manifests and on-demand weight blocks."""

import io
import threading
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from unittest import mock

from moeatlas import streamed_weights as sw


REVISION = "a" * 40
FIRST = "model-00001-of-00002.gguf"
SECOND = "model-00002-of-00002.gguf"
DATA = b"abcdefghijklmnop"
ORIGIN = f"https://huggingface.co/u/repo-GGUF/resolve/{REVISION}/model.gguf"
SIGNED = "https://us.aws.cdn.hf.co/object?Signature=first"
NEW_SIGNED = "https://us.aws.cdn.hf.co/object?Signature=renewed"


def manifest_file(name, size):
    return {"type": "file", "path": f"quant/{name}", "size": size}


class ManifestTests(unittest.TestCase):
    def test_pins_branch_and_orders_explicit_shard_set(self):
        tree_url = f"https://huggingface.co/api/models/u/repo-GGUF/tree/{REVISION}/quant"
        pages = [({"sha": REVISION}, "", 42),
                 ([manifest_file(SECOND, 17)], f'<{tree_url}?cursor=2>; rel="next"', 40),
                 ([manifest_file(FIRST, 16)], "", 40)]
        with mock.patch.object(sw, "_metadata", side_effect=pages) as metadata:
            weights = sw.RemoteWeights.from_source(f"hf-gguf:u/repo-GGUF@dev/quant/{SECOND}", cache_bytes=8,
                                                   max_download_bytes=4)
        self.assertIn("/revision/dev?", metadata.call_args_list[0].args[0])
        self.assertEqual([x.args[0] for x in metadata.call_args_list[1:]], [tree_url, tree_url + "?cursor=2"])
        self.assertEqual((weights.first, weights.revision), (FIRST, REVISION))
        self.assertEqual(dict(weights.files), {FIRST: 16, SECOND: 17})
        part = f"https://huggingface.co/u/repo-GGUF/resolve/{REVISION}/quant/{FIRST}"
        with mock.patch.object(sw, "_read_range", return_value=(b"GGUF", part)) as request:
            self.assertEqual(weights.read(FIRST, 0, 4), b"GGUF")
        request.assert_called_once_with(part, 0, 3, 16)

    def test_rejects_incomplete_split_and_ambiguous_quant(self):
        source = f"hf-gguf:u/repo-GGUF@{REVISION}/quant"
        for entries, error in (([manifest_file(FIRST, 16)], "Missing GGUF shard"),
                               ([manifest_file("a.gguf", 16), manifest_file("b.gguf", 16)], "exactly one")):
            with self.subTest(error=error), mock.patch.object(sw, "_metadata", return_value=(entries, "", 40)):
                with self.assertRaisesRegex(sw.StreamedWeightsError, error):
                    sw.RemoteWeights.from_source(source, cache_bytes=8, max_download_bytes=4)


class RangeTests(unittest.TestCase):
    def weights(self, cache=8, budget=32):
        return sw.RemoteWeights("u/repo-GGUF", REVISION, {"model.gguf": len(DATA)}, cache_bytes=cache,
                                max_download_bytes=budget, block_bytes=4)

    def test_crosses_blocks_clamps_at_eof_and_evicts_oldest(self):
        weights = self.weights()
        with mock.patch.object(sw, "_read_range",
                               side_effect=lambda url, first, last, size: (DATA[first:last + 1], url)) as fetch:
            self.assertEqual(weights.read("model.gguf", 2, 5), b"cdefg")
            self.assertEqual(weights.read("model.gguf", 0, 1), b"a")  # most recently used
            self.assertEqual(weights.read("model.gguf", 14, 100), b"op")
            self.assertEqual(weights.read("model.gguf", 16, 1), b"")
            self.assertEqual(weights.read("model.gguf", 0, 1), b"a")
            self.assertEqual(weights.read("model.gguf", 6, 1), b"g")  # second block was evicted
        self.assertEqual([call.args[1:3] for call in fetch.call_args_list], [(0, 3), (4, 7), (12, 15), (4, 7)])
        self.assertEqual(weights.stats()["cache_bytes"], 8)
        self.assertEqual(weights.stats()["bytes_downloaded"], 16)

    def test_download_limit_accounts_for_failed_read(self):
        weights = self.weights(budget=4)
        with mock.patch.object(sw, "_read_range", side_effect=sw.StreamedWeightsError("Cut short")) as fetch:
            with self.assertRaisesRegex(sw.StreamedWeightsError, "Cut short"):
                weights.read("model.gguf", 0, 1)
            with self.assertRaisesRegex(sw.StreamedWeightsError, "download limit"):
                weights.read("model.gguf", 4, 1)
        self.assertEqual(fetch.call_count, 1)
        self.assertEqual((weights.stats()["bytes_charged"], weights.stats()["bytes_downloaded"]), (4, 0))

    def test_concurrent_reads_share_one_request_with_cache_disabled(self):
        weights = self.weights(cache=0)
        fetching = threading.Event()
        joined = threading.Event()
        finish = threading.Event()

        class ObservedFuture(Future):
            def result(self, *args, **kwargs):
                joined.set()
                return super().result(*args, **kwargs)

        def delayed(*args):
            fetching.set()
            if not finish.wait(5):
                raise TimeoutError("The test did not release its pending fetch.")
            return DATA[:4], ORIGIN

        with mock.patch.object(sw, "Future", ObservedFuture), mock.patch.object(sw, "_read_range", side_effect=delayed), \
             ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(weights.read, "model.gguf", 0, 2)
            try:
                self.assertTrue(fetching.wait(5))
                second = pool.submit(weights.read, "model.gguf", 1, 2)
                self.assertTrue(joined.wait(5))
            finally:
                finish.set()
            self.assertEqual((first.result(), second.result()), (b"ab", b"bc"))
        self.assertEqual(weights.stats()["range_requests"], 1)
        self.assertEqual(weights.stats()["cache_bytes"], 0)

    def test_refuses_full_response_before_reading_any_body(self):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.status = 200
        with mock.patch.object(sw, "_open", return_value=response):
            with self.assertRaisesRegex(sw.StreamedWeightsError, "did not honor"):
                sw._read_range("https://huggingface.co/model", 0, 3, 16)
        response.read.assert_not_called()
        response.read1.assert_not_called()

    def test_signed_link_is_reused_and_refreshed_from_pinned_origin(self):
        weights = self.weights()
        responses = [(DATA[:4], SIGNED), sw._HubHTTPError(403), (DATA[4:8], NEW_SIGNED),
                     (DATA[8:12], NEW_SIGNED), sw._HubHTTPError(503)]
        with mock.patch.object(sw, "_read_range", side_effect=responses) as fetch:
            for position in (0, 4, 8):
                self.assertEqual(weights.read("model.gguf", position, 4), DATA[position:position + 4])
            with self.assertRaisesRegex(sw.StreamedWeightsError, "HTTP 503"):
                weights.read("model.gguf", 12, 4)
        self.assertEqual([call.args[0] for call in fetch.call_args_list],
                         [ORIGIN, SIGNED, ORIGIN, NEW_SIGNED, NEW_SIGNED])
        self.assertEqual(weights.stats()["bytes_charged"], 20)
        self.assertEqual(weights.stats()["bytes_downloaded"], 12)

    def test_signed_link_refresh_respects_the_remaining_budget(self):
        weights = self.weights(budget=8)
        with mock.patch.object(sw, "_read_range",
                               side_effect=[(DATA[:4], SIGNED), sw._HubHTTPError(410)]) as fetch:
            self.assertEqual(weights.read("model.gguf", 0, 4), DATA[:4])
            with self.assertRaisesRegex(sw.StreamedWeightsError, "download limit"):
                weights.read("model.gguf", 4, 4)
        self.assertEqual([call.args[0] for call in fetch.call_args_list], [ORIGIN, SIGNED])
        self.assertEqual(weights.stats()["bytes_charged"], 8)

    def test_other_redirects_cannot_replace_the_pinned_origin(self):
        for target in ("https://huggingface.co/u/repo-GGUF/resolve/main/model.gguf?download=true",
                       "https://us.aws.cdn.hf.co/object?download=true"):
            with self.subTest(target=target):
                weights = self.weights()
                with mock.patch.object(sw, "_read_range",
                                       side_effect=[(DATA[:4], target), (DATA[4:8], target)]) as fetch:
                    self.assertEqual(weights.read("model.gguf", 0, 8), DATA[:8])
                self.assertEqual([call.args[0] for call in fetch.call_args_list], [ORIGIN, ORIGIN])
