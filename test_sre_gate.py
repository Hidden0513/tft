import contextlib
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import sre_gate as gate


class GateTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(gate, "BASE_DIR", self.root))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.git("init", "-q")
        self.git("config", "user.name", "Gate test")
        self.git("config", "user.email", "gate@example.invalid")
        self.git("config", "commit.gpgsign", "false")
        self.code = self.root / "tft_commander.py"
        self.code.write_text("x = 1\n", encoding="utf8")
        self.git("add", ".")
        self.git("commit", "-qm", "base")

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.root, capture_output=True,
                              text=True, encoding="utf8", check=True).stdout

    def test_core_and_large_file_can_be_verified(self):
        self.code.write_text("x = 2\n", encoding="utf8")
        (self.root / "test_core.py").write_text(
            "import unittest, tft_commander\n"
            "class TestCore(unittest.TestCase):\n"
            "    def test_value(self):\n"
            "        self.assertEqual(tft_commander.x, 2)\n",
            encoding="utf8",
        )
        with (self.root / "model.pt").open("wb") as f:
            f.truncate(51 * 1024**2)
        ok, detail = gate.run_checks()
        self.assertTrue(ok, detail)

    def test_failed_check_preserves_edits(self):
        self.code.write_text("x =\n", encoding="utf8")
        with patch("sys.argv", ["sre_gate.py", "verify", "--push"]):
            self.assertEqual(gate.main(), 1)
        self.assertEqual(self.code.read_text(), "x =\n")
        self.assertEqual(self.git("log", "-1", "--format=%s").strip(), "base")

    def test_weight_opt_in_and_literal_paths(self):
        self.assertTrue(gate.is_weight("models/unlocks/Taliyah.npy"))
        model = "commander_best.json"
        (self.root / model).write_text("{}", encoding="utf8")
        self.git("add", model)
        path = "棋子 [1].py"
        (self.root / path).write_text("x = 3\n", encoding="utf8")
        self.code.unlink()
        self.assertEqual(gate.do_commit_and_push("code", include_weights=False, do_push=False), 0)
        self.assertEqual(self.git("ls-tree", "-rz", "--name-only", "HEAD"), path + "\0")
        self.assertEqual(self.git("diff", "--cached", "--name-only").strip(), model)
        self.assertEqual(gate.do_commit_and_push("weights", include_weights=True, do_push=False), 0)
        self.assertEqual(gate.changed_files(), [])

    def test_weight_flags(self):
        for args, include in [(["verify", "--push"], False),
                              (["verify", "--push", "--include-weights"], True),
                              (["push-all"], True)]:
            with self.subTest(args=args), patch("sys.argv", ["sre_gate.py", *args]), \
                    patch.object(gate, "run_checks", return_value=(True, "ok")), \
                    patch.object(gate, "do_commit_and_push", return_value=0) as push:
                self.assertEqual(gate.main(), 0)
                self.assertEqual(push.call_args.kwargs["include_weights"], include)
