"""Offline checks for the read-only, serial proposal history."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from rsi import demo
from rsi.__main__ import run_search
from rsi.edits import request
from rsi.history import proposal_history
from rsi.storage import encode, read


class History(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.cfg = dict(
            method="ours", mode="demo", repeats=1, seed=42, batch_size=8, rounds=3, budget=None
        )

    def test_two_rejections_then_accepted_with_only_one_parent(self):
        observed = []

        def respond(key, body):
            if "/propose/0/0" in key:
                observed.append(json.loads(body["messages"][1]["content"]))
            return demo.reply(key, body)

        with patch("rsi.search.draw", side_effect=[["toy-00"], ["toy-01"], ["toy-05"]]):
            result = run_search(self.root, self.cfg, respond)
        self.assertEqual(result["usage"]["propose"]["calls"], 6)
        self.assertEqual(result["version"], "v0003")
        for i, prompt in enumerate(observed):
            self.assertEqual(prompt["parents"], ["H0"])
            self.assertEqual(len(prompt["summary"]["change_history"]), i)
        last = observed[-1]
        self.assertIn("history/v0001/diff.patch", last["index"])
        self.assertIn("history/v0002/outcomes.jsonl", last["index"])
        self.assertNotIn("v0001/code/control.py", last["index"])
        self.assertNotIn("v0002/trace/toy-01/0", last["index"])
        self.assertNotIn("toy-01", encode(last["summary"]["change_history"]))
        events = read(self.root / "state.json")["history"]
        summaries, view = proposal_history(self.root, events)
        self.assertEqual(summaries[0]["scope"], "sample")
        self.assertEqual(summaries[0]["files"], ["control.py"])
        self.assertEqual(summaries[0]["reason"], "Increase retries")
        self.assertEqual(summaries[0]["tested"], 1)
        self.assertNotIn("actual_gain", summaries[0])
        self.assertEqual(summaries[2]["parent"], "H0")
        self.assertEqual(summaries[2]["sampled"], 1)
        self.assertEqual(summaries[2]["tested"], 10)
        self.assertEqual(summaries[2]["improved"], 4)
        self.assertEqual(summaries[2]["actual_gain"], 4)
        self.assertEqual(len(view["history/v0001/outcomes.jsonl"].splitlines()), 1)
        page = request(view, dict(action="read", path="history/v0001/diff.patch"))
        self.assertIn("+    return 2", page["text"])
        hits = request(view, dict(action="grep", prefix="history/v0003/", query="toy-06"))
        self.assertEqual(len(hits), 1)
        self.assertEqual(json.loads(hits[0][2])["phase"], "complete")
        # A file already written for an interrupted step must not leak into its own prompt.
        partial, files = proposal_history(self.root, events[:2])
        self.assertEqual(partial, last["summary"]["change_history"])
        self.assertFalse(any("v0003" in name for name in files))

    def test_invalid_has_no_measurements_and_next_round_uses_accepted_parent(self):
        prompts = []

        def respond(key, body):
            if "/propose/0/0" in key:
                prompts.append(json.loads(body["messages"][1]["content"]))
            result = demo.reply(key, body)
            if key.startswith("v0002/propose/"):
                result["choices"][0]["message"]["content"] = "not JSON"
            return result

        with patch("rsi.search.draw", side_effect=[["toy-05"], []]):
            run_search(self.root, self.cfg | dict(repeats=2), respond)
        self.assertEqual(prompts[2]["parents"], ["v0001"])
        bad = prompts[2]["summary"]["change_history"][-1]
        self.assertEqual(bad["status"], "invalid_proposal")
        self.assertEqual(bad["scope"], "unverified")
        self.assertEqual(bad["parent"], "v0001")
        self.assertIn("error", bad)
        self.assertNotIn("estimated_gain", bad)
        self.assertFalse((self.root / "history/v0002/outcomes.json").exists())
        rejected = read(self.root / "history/v0003/summary.json")
        self.assertEqual(rejected["status"], "rejected")
        self.assertEqual(rejected["actual_gain"], 0)
        self.assertIsNone(rejected["estimated_gain"])
        self.assertEqual(rejected["scope"], "full")

    def test_no_history_for_other_policies(self):
        for method in ("meta", "ahe", "random", "no-stop", "full"):
            dest = self.root / method
            run_search(dest, self.cfg | dict(method=method, repeats=2, rounds=2))
            self.assertFalse((dest / "history").exists())
