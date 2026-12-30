"""Offline regressions for malformed proposals and partial prediction batches."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from rsi import demo
from rsi.__main__ import run_search
from rsi.model import Client, decode_object
from rsi.search import predict_batch, prediction_values
from rsi.storage import Ledger, encode, read


def reply(content):
    return dict(
        choices=[dict(message=dict(content=content))],
        usage=dict(prompt_tokens=20, completion_tokens=10),
    )


class StructuredReplies(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.ledger = Ledger(":memory:")
        self.addCleanup(self.ledger.db.close)
        self.cfg = dict(
            method="ours", mode="demo", repeats=1, seed=42, batch_size=8, rounds=1, budget=None
        )

    def test_unambiguous_object_only(self):
        self.assertEqual(decode_object('```json\n{"ok": true}\n```'), {"ok": True})
        for text in ('{"x":1} {"y":2}', '{"x":1,"x":2}', "[]", 'prefix {"x":1}', None):
            with self.assertRaises(ValueError):
                decode_object(text)

    def test_extra_action_wrapper_keeps_validation_and_retry_accounting(self):
        def respond(key, body):
            if key == "v0001/propose/0/0":
                return reply('{"action":"read"} {"action":"submit"}')
            if key == "v0001/propose/0/1":
                return reply(encode(dict(action=dict(action="read", path="../forbidden"))))
            result = demo.reply(key, body)
            if key == "v0001/propose/0/2":
                content = result["choices"][0]["message"]
                content["content"] = encode(dict(action=json.loads(content["content"])))
            return result

        with patch("rsi.search.draw", return_value=["toy-05"]):
            final = run_search(self.root, self.cfg, respond)
        self.assertEqual(final["version"], "v0001")
        self.assertEqual(final["usage"]["propose"]["calls"], 4)

    def test_invalid_proposal_still_rejected(self):
        def respond(key, body):
            if "/propose/" in key:
                return reply('{"action":{"action":"delete"}}')
            return demo.reply(key, body)

        result = run_search(self.root, self.cfg, respond)
        self.assertEqual(result["usage"]["propose"]["calls"], 3)
        self.assertNotIn("predict", result["usage"])
        self.assertEqual(read(self.root / "state.json")["history"][0]["status"], "invalid_proposal")

    def test_both_observed_prediction_layouts(self):
        pair = [0.08, 0.92]
        for obj in (
            {"success_count_pmf": {"a": {"exact_id": pair}}},
            {"a": {"success_count_pmf": {"exact_id": pair}}},
            {"a": {"success_count_pmf": pair}},
            {"a": pair},
        ):
            self.assertEqual(prediction_values(obj, ["a"], 1), {"a": pair})
        triple = [0.15, 0.35, 0.50]
        self.assertEqual(prediction_values({"a": triple}, ["a"], 2), {"a": triple})
        for bad in (triple, [0.1, 0.4], [False, 1], [1.5, -0.5], {"unexpected": pair}):
            self.assertEqual(prediction_values({"a": bad, "other": pair}, ["a"], 1), {})

    def test_partial_batch_retries_only_unresolved_and_replays_without_billing(self):
        seen = []

        def respond(key, body):
            tasks = json.loads(body["messages"][1]["content"])["tasks"]
            seen.append(list(tasks))
            self.assertIn(next(iter(tasks)), body["messages"][0]["content"])
            self.assertNotIn("exact_id", body["messages"][0]["content"])
            return reply(
                encode(
                    [
                        {"a": [1, 0], "b": [1, 1], "wrong": [0, 1]},
                        {"a": [0, 1], "c": [0.1, 0.9]},
                        {"success_count_pmf": {"b": [0, 1]}},
                    ][len(seen) - 1]
                )
            )

        batch = dict(a={}, b={}, c={})
        for _ in range(2):
            out = predict_batch(Client(self.ledger, respond), "v/predict/0", "", batch, 1)
            self.assertEqual(out, {"a": [1, 0], "b": [0, 1], "c": [0.1, 0.9]})
        self.assertEqual(seen, [["a", "b", "c"], ["b", "c"], ["b"]])
        self.assertEqual(self.ledger.total, 90)

    def test_fallback_keeps_candidate_and_budget(self):
        for missing in ({"toy-00", "toy-08"}, {f"toy-{i:02}" for i in range(10)}):

            def respond(key, body, missing=missing):
                result = demo.reply(key, body)
                if "/predict/" in key:
                    msg = result["choices"][0]["message"]
                    values = json.loads(msg["content"])["success_count_pmf"]
                    good = {i: q for i, q in values.items() if i not in missing}
                    msg["content"] = encode(good) if good else "invalid"
                return result

            dest = self.root / str(len(missing))
            with patch("rsi.search.draw", return_value=["toy-05"]):
                final = run_search(dest, self.cfg, respond)
            self.assertEqual(final["usage"]["predict"]["calls"], 6)
            event = read(dest / "state.json")["history"][0]
            self.assertEqual(event["status"], "accepted")
            self.assertEqual(event["prediction_status"], "prediction_failed")
            self.assertEqual(event["fallback_count"], len(missing))
            plan = read(dest / "plans/v0001.json")
            self.assertEqual(set(plan["prediction_failed"]), missing)
            self.assertAlmostEqual(plan["expected_sample_tokens"], 0.4 * sum(plan["cost"].values()))
            for task in missing:
                self.assertEqual(plan["pi"][task], 0.4)
                self.assertIsNone(plan["success_count_pmf"][task])
                self.assertIsNone(plan["change_probability"][task])

    def test_transport_failure_is_not_a_format_error(self):
        def timeout(key, body):
            raise TimeoutError

        with self.assertRaises(TimeoutError):
            predict_batch(Client(self.ledger, timeout), "v/predict/0", "", {"a": {}}, 1)
        self.assertEqual(self.ledger.pending(), ["v/predict/0/0"])
