import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rsi import demo
from rsi.credentials import KeyUnavailable, deepseek_key
from rsi.model import Client
from rsi.storage import Ledger


class Credentials(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"HOME": str(self.home)}, clear=True))
        self.file = self.home / ".config/token-efficiency-rsi/deepseek.env"
        self.file.parent.mkdir(parents=True)

    def test_precedence_and_isolation(self):
        source = self.home / "server.env"
        source.write_text("OTHER_VAR=do-not-export\nexport DEEPSEEK_API_KEY='fixture1' # key\n")
        self.file.symlink_to(source)
        self.assertEqual(deepseek_key(), "fixture1")
        self.assertNotIn("OTHER_VAR", os.environ)
        self.assertNotIn("DEEPSEEK_API_KEY", os.environ)
        override = self.home / "private.env"
        override.write_text('DEEPSEEK_API_KEY = "fixture2"\n')
        os.environ["RSI_DEEPSEEK_ENV_FILE"] = str(override)
        self.assertEqual(deepseek_key(), "fixture2")
        os.environ["DEEPSEEK_API_KEY"] = "fixture3"
        self.assertEqual(deepseek_key(), "fixture3")

    def test_invalid_file_without_evaluation_or_echo(self):
        with self.assertRaises(KeyUnavailable):
            deepseek_key()
        marker = self.home / "marker"
        for line in ["$(touch " + str(marker) + ")", "'unclosed", "$UNKNOWN", ""]:
            self.file.write_text("DEEPSEEK_API_KEY=" + line + "\n")
            with self.assertRaises(KeyUnavailable) as caught:
                deepseek_key()
            self.assertNotIn("unclosed", str(caught.exception))
            self.assertFalse(marker.exists())

    def test_offline_avoids_key_loading(self):
        with patch("rsi.model.deepseek_key", side_effect=AssertionError("unexpected key lookup")):
            Client(Ledger(":memory:"), demo.reply).call("test", "mock", [])
