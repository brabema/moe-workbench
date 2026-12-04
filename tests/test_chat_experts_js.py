"""Runs the node tests of web/chat-experts.js (tests/js/chat_experts.test.js) when node is installed."""

import os
import shutil
import subprocess
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class ChatExpertsJsTests(unittest.TestCase):
    def test_node_suite(self):
        r = subprocess.run(["node", os.path.join(HERE, "js", "chat_experts.test.js")], cwd=ROOT,
                           capture_output=True, text=True, encoding="utf-8", timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_scripts_parse(self):
        for name in ("chat-experts.js", "chat-experts-demo.js"):
            r = subprocess.run(["node", "--check", os.path.join(ROOT, "web", name)],
                               capture_output=True, text=True, encoding="utf-8", timeout=60)
            self.assertEqual(r.returncode, 0, name + ": " + r.stderr)


if __name__ == "__main__":
    unittest.main()
