import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from moeatlas.stream_chat_store import ChatStore


class ChatStoreTests(unittest.TestCase):
    source = "hf-gguf:example/model/model.gguf"
    chat_id = "0" * 32

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "private" / "streamed-chats.sqlite3"
        self.store = ChatStore(self.path)

    def test_partial_and_complete_turns_survive_reopening_database(self):
        self.assertFalse(self.path.exists())
        limits = {"n-ctx": 512, "max-tokens": 4, "download-gib": 1}
        turn = self.store.start(self.chat_id, self.source, "First\n question.", limits)
        self.store.add_delta(turn, "Hé")
        self.store.add_delta(turn, "llo.")
        self.store.set_route(turn, 3, {"4": 1})
        self.store.set_route(turn, 3, {"4": 2})

        reopened = ChatStore(self.path)
        conversation = reopened.get_chat(self.chat_id)
        self.assertEqual(conversation["limits"], limits)
        self.assertEqual(conversation["title"], "First question.")
        self.assertEqual(conversation["turns"], [{
            "prompt": "First\n question.", "reply": "Héllo.", "status": "incomplete",
            "report": {"layers": {"3": {"experts": {"4": 2}}}},
        }])
        report = {"layers": {"3": {"experts": {"4": 2}}}, "completion_tokens": 2}
        reopened.finish(turn, report)
        self.assertEqual(ChatStore(self.path).get_chat(self.chat_id)["turns"][0]["report"], report)
        with self.assertRaises(ValueError):
            reopened.add_delta(turn, "Late")
        with self.assertRaises(ValueError):
            reopened.start(self.chat_id, "hf-gguf:example/different/model.gguf", "Another prompt.", {})
        self.assertEqual(len(reopened.get_chat(self.chat_id)["turns"]), 1)

    def test_import_retry_preserves_new_history(self):
        turns = [{"prompt": "First", "reply": "Answer one"}, {"prompt": "Second", "reply": "Answer two"}]
        attempt = {"source": self.source, "prompt": "Third", "reply": "Partial"}
        legacy_report = {"completion_tokens": 2}
        actual = self.store.import_chat(self.chat_id, self.source, turns, attempt, legacy_report, {})
        self.assertEqual([turn["status"] for turn in actual["turns"]], ["complete", "complete", "incomplete"])
        self.assertEqual([turn["report"] for turn in actual["turns"]], [None, legacy_report, None])
        self.assertEqual(actual["turns"][2]["reply"], "Partial")

        next_turn = self.store.start(self.chat_id, self.source, "Fourth", {"n-ctx": 1024})
        self.store.add_delta(next_turn, "New")
        self.store.finish(next_turn, {})
        retried = self.store.import_chat(self.chat_id, self.source, turns, attempt, legacy_report, {})
        self.assertEqual(retried["limits"], {"n-ctx": 1024})
        self.assertEqual([turn["prompt"] for turn in retried["turns"]], ["First", "Second", "Third", "Fourth"])
        self.assertEqual(retried["turns"][-1]["reply"], "New")

    def test_concurrent_writers_preserve_all_parts(self):
        turn = self.store.start(self.chat_id, self.source, "Concurrent", {})

        def append(index):
            ChatStore(self.path).add_delta(turn, f"{index},")

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(append, range(16)))
        reply = self.store.get_chat(self.chat_id)["turns"][0]["reply"]
        self.assertCountEqual(reply.rstrip(",").split(","), [str(index) for index in range(16)])
        self.assertEqual([entry["id"] for entry in self.store.list_chats()], [self.chat_id])

    def test_default_path_can_be_overridden_without_creating_a_database(self):
        with mock.patch.dict(os.environ, {"MOEATLAS_CHAT_DB": str(self.path)}):
            self.assertEqual(ChatStore().path, self.path)
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
