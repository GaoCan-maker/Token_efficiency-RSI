import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rsi import demo
from rsi.__main__ import config, run_search
from rsi.credentials import KeyUnavailable, dashscope_key
from rsi.model import MODEL, QWEN, QWEN_URL, Client, qwen_response
from rsi.storage import Ledger


class QwenTests(unittest.TestCase):
    def test_mixed_baselines(self):
        for method in ("ahe", "meta"):
            cfg = config(
                SimpleNamespace(
                    method=method,
                    repeats=None,
                    rounds=2,
                    seed=42,
                    batch_size=8,
                    qwen_executor=True,
                    demo=True,
                )
            )
            self.assertEqual(cfg["repeats"], 1)
            self.assertEqual(cfg["task_parallelism"], 2)
            self.assertEqual(cfg["worker_memory_mib"], 2048)
            self.assertEqual(cfg["shared_memory_mib"], 24576)
            records = []

            def transport(key, body):
                records.append((key, body["model"]))
                return demo.reply(key, body)

            with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
                root = Path(d)
                run_search(root, cfg, transport)
                count = len(records)
                run_search(root, cfg, transport)
                self.assertEqual(count, len(records))
            self.assertEqual(sum(k.startswith("H0/toy-") for k, m in records), 10)
            self.assertTrue(any("/propose/" in k for k, m in records))
            for k, m in records:
                self.assertEqual(m, QWEN if "/toy-" in k and "/diagnose/" not in k else MODEL, k)

    def test_stream_and_meter(self):
        ledger = Ledger(":memory:")

        def chunk(delta, finish=None):
            return "data: " + json.dumps(dict(choices=[dict(delta=delta, finish_reason=finish)]))

        with (
            patch("rsi.model.dashscope_key", return_value="fixture"),
            patch("httpx.stream") as send,
        ):
            resp = send.return_value.__enter__.return_value
            resp.iter_lines.return_value = [
                chunk({"reasoning_content": "private"}),
                chunk({"content": "he"}),
                chunk({"content": "llo"}, "stop"),
                'data: {"choices":[],"usage":{"prompt_tokens":11,"completion_tokens":7,"prompt_tokens_details":{"cached_tokens":3},"completion_tokens_details":{"reasoning_tokens":5}}}',
                "data: [DONE]",
            ]
            result = Client(ledger, model=QWEN).call("key", "initial", [])
            self.assertEqual(send.call_args.args, ("POST", QWEN_URL))
            body = send.call_args.kwargs["json"]
            self.assertTrue(body["enable_thinking"] and body["stream_options"]["include_usage"])
            self.assertNotIn("reasoning_effort", body)
            self.assertNotIn("thinking", body)
            self.assertEqual(
                result["choices"][0]["message"], dict(content="hello", role="assistant")
            )
            self.assertEqual(ledger.total, 18)
            self.assertEqual(ledger.usage()["initial"]["cached"], 3)
            self.assertEqual(ledger.usage()["initial"]["reasoning"], 5)

    def test_interrupted_stream(self):
        with self.assertRaises(RuntimeError):
            qwen_response(['data: {"choices":[]}'])

    def test_keys_are_separate(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(os.environ, {"HOME": d, "DEEPSEEK_API_KEY": "other"}, clear=True),
        ):
            with self.assertRaises(KeyUnavailable):
                dashscope_key()
            f = Path(d) / ".config/token-efficiency-rsi/dashscope.env"
            f.parent.mkdir(parents=True)
            f.write_text("DASHSCOPE_API_KEY=fixture\n")
            self.assertEqual(dashscope_key(), "fixture")
