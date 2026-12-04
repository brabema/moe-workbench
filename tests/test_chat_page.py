"""Runs the chat page's fake-DOM tests (tests/js/chat_page.test.js: web/chat.js under node) as
part of the unittest suite. Skipped when node is not installed."""
import os
import shutil
import subprocess
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


class ChatPageTests(unittest.TestCase):
    def setUp(self):
        self.node = shutil.which("node")
        if not self.node:
            self.skipTest("node is not installed")

    def run_node(self, *args):
        return subprocess.run([self.node, *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=300)

    def test_page_scripts_parse(self):
        for name in ("chat.js", "app.js"):
            r = self.run_node("--check", os.path.join(ROOT, "web", name))
            self.assertEqual(r.returncode, 0, name + ": " + r.stderr)

    def test_chat_page(self):
        r = self.run_node(os.path.join(HERE, "js", "chat_page.test.js"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(" passed", r.stdout)


if __name__ == "__main__":
    unittest.main()
