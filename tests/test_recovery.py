import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rsi.__main__ import bind_runner, effective_runner
from rsi.bridge import lost_terminal
from rsi.model import QWEN
from rsi.storage import read, write


class Recovery(unittest.TestCase):
    def test_terminal_recognition(self):
        cmd = "tmux send-keys -t terminus-2 -- 'echo ok'"
        result = SimpleNamespace(
            stdout="no server running on /tmp/tmux-0/default\n", stderr=None, return_code=1
        )
        self.assertTrue(lost_terminal(cmd, result))
        self.assertFalse(lost_terminal("echo anything", result))
        result.return_code = 0
        self.assertFalse(lost_terminal(cmd, result))
        result.return_code = 1
        result.stdout = "other failure"
        self.assertFalse(lost_terminal(cmd, result))

    def test_recovery_keeps_config_and_refuses_drift(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        pair = read(Path(__file__).resolve().parents[1] / "rsi/runner_upgrades.json")[0]
        self.enterContext(patch("rsi.__main__.build_id", return_value=pair["current"]))
        old = dict(
            method="meta", mode="real", runner=pair["previous"], executor_model=QWEN, repeats=1
        )
        new = old | dict(runner=pair["current"])
        write(root / "config.json", old)
        initial = (root / "config.json").read_bytes()
        for change in (dict(repeats=2), dict(runner="unknown"), dict(method="ahe")):
            with self.assertRaises(ValueError):
                bind_runner(root, new | change, True)
        with self.assertRaises(ValueError):
            bind_runner(root, new, False)
        write(root / "state.json", {})
        with self.assertRaises(ValueError):
            bind_runner(root, new, True)
        (root / "state.json").unlink()
        bind_runner(root, new, True)
        self.assertEqual((root / "config.json").read_bytes(), initial)
        write(root / "state.json", {})
        bind_runner(root, new, False)
        self.assertEqual(effective_runner(root, old), pair["current"])
        with self.assertRaises(ValueError):
            effective_runner(root, old | dict(repeats=2))
        with self.assertRaises(ValueError):
            bind_runner(root, old, True)
