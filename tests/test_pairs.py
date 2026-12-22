"""Two trials form a single sampling unit, including in the audit."""

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path
from unittest.mock import patch

from test_search import cfg

from rsi import demo
from rsi.__main__ import run_search
from rsi.audit import audit
from rsi.model import Client
from rsi.sampling import design, estimate, normalize_distribution, second_moment, weights
from rsi.search import prediction_input
from rsi.storage import Ledger, read, write


class PairMath(unittest.TestCase):
    def test_moment_takes_both_directions_into_account(self):
        self.assertEqual(second_moment(0, [0, 1, 0]), 0.25)
        self.assertEqual(second_moment(1, [1, 0, 0]), 1)
        # E[B-A] is zero, E[(B-A)^2] is positive.
        self.assertEqual(second_moment(0.5, [0.5, 0, 0.5]), 0.25)
        self.assertAlmostEqual(second_moment(0.5, [0.2, 0.5, 0.3]), 0.125)
        self.assertAlmostEqual(second_moment(1, [0.2, 0.5, 0.3]), 0.325)
        self.assertAlmostEqual(second_moment(0, [0.2, 0.5, 0.3]), 0.425)
        c = dict(small=100, big=100, double=200)
        m = dict(small=0.25, big=1, double=1)
        w = weights(c, m)
        self.assertAlmostEqual(w["big"] / w["small"], 2)
        self.assertAlmostEqual(w["big"] / w["double"], math.sqrt(2))
        pi = design(c, m)
        self.assertAlmostEqual(sum(pi[i] * c[i] for i in c), 160)

    def test_probability_validation(self):
        for bad in (
            [1, 0],
            [1, 0, 0, 0],
            [True, 0, 0],
            [-1, 1, 1],
            [0.5, 0.5, 0.5],
            [0, 0, float("nan")],
            [0, 0, 0],
            "invalid",
        ):
            with self.assertRaises(ValueError):
                normalize_distribution(bad)
        self.assertAlmostEqual(sum(normalize_distribution([0.3333] * 3)), 1)
        with self.assertRaises(ValueError):
            estimate({"t": 0.75}, {"t": 1}, {"t": 0.4})

    def test_expected_gain_over_all_samples(self):
        before = dict(a=0, b=0.5, c=1)
        after = dict(a=0.5, b=1, c=0.5)
        pi = dict(a=0.8, b=0.4, c=0.15)
        total = 0.0
        for flags in product([False, True], repeat=3):
            chosen = dict(zip(before, flags, strict=True))
            prob = math.prod(pi[i] if yes else 1 - pi[i] for i, yes in chosen.items())
            partial = {i: after[i] for i in before if chosen[i]}
            total += prob * estimate(before, partial, pi)
        self.assertAlmostEqual(total, 0.5)

    def test_parent_evidence_has_two_distinct_paths(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            trials = []
            for n in range(2):
                write(base / str(n) / "attempt-0/lines.json", {"control.py:fn": [13 + n]})
                trials.append(
                    dict(
                        reward=n,
                        trial="attempt-0/trial",
                        evidence=dict(goal="same", errors=[str(n)]),
                    )
                )
            x = prediction_input(base, trials, {"control.py": {13, 14}})
            self.assertEqual(x["parent_score"], 0.5)
            self.assertEqual(x["goal"], "same")
            self.assertEqual(
                [row["near_edit"]["control.py:fn"] for row in x["attempts"]], [[13], [14]]
            )
            self.assertEqual([row["errors"] for row in x["attempts"]], [["0"], ["1"]])


class PairedRun(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch("rsi.search.draw", lambda *_: ["toy-00"]))

    def paired(self, good):
        original = demo.Fixture.run

        def varying(obj, base, i, d, key, stage):
            t = original(obj, base, i, d, key, stage)
            is_initial = key.startswith("H0/")
            rep = int(key.split("/")[2])
            if i == "toy-00":
                r = (1 - rep) if is_initial else (1 if good else rep)
            else:
                r = int(not is_initial and not good and i == "toy-01" and rep == 1)
            return t | dict(reward=r)

        def checked(key, body):
            if "/predict/" in key:
                data = json.loads(body["messages"][1]["content"])
                for task, row in data["tasks"].items():
                    self.assertEqual([x["repeat"] for x in row["attempts"]], [0, 1])
                    if task == "toy-00":
                        self.assertEqual(row["parent_score"], 0.5)
                        self.assertEqual([x["reward"] for x in row["attempts"]], [1, 0])
            response = demo.reply(key, body)
            if key.startswith("H0/") and key.endswith("/1"):
                response["usage"]["prompt_tokens"] += 500
            return response

        self.enterContext(patch.object(demo.Fixture, "run", varying))
        return run_search(self.root / "search", cfg(rounds=1), checked)

    def test_half_point_triggers_completion_and_acceptance(self):
        result = self.paired(True)
        self.assertEqual(result["version"], "v0001")
        self.assertEqual(result["search_score"], 0.1)
        self.assertEqual(result["c0"], 50000)
        self.assertEqual(result["usage"]["sample"]["calls"], 2)
        self.assertEqual(result["usage"]["complete"]["calls"], 18)
        plan = read(self.root / "search/plans/v0001.json")
        self.assertEqual(plan["cost"]["toy-00"], 5000)
        self.assertAlmostEqual(plan["expected_sample_tokens"], 20000)
        self.assertEqual(plan["second_moment"]["toy-00"], 0.25)
        event = read(self.root / "search/state.json")["history"][0]
        self.assertAlmostEqual(event["gain_estimate"], 0.5 / plan["pi"]["toy-00"])
        self.assertEqual(event["candidate_score_sum"] - event["parent_score_sum"], 0.5)

    def test_audit_reuses_both_samples_and_finds_missed_half_point(self):
        result = self.paired(False)
        self.assertEqual(result["version"], "H0")
        self.assertEqual(result["search_score"], 0.05)
        self.assertNotIn("complete", result["usage"])
        client = Client(Ledger(":memory:", 1_000_000), demo.reply)
        out = audit(
            self.root / "search", self.root / "audit", cfg(rounds=1), client, demo.Fixture(client)
        )
        self.assertEqual(out["missed"], 1)
        self.assertEqual(out["details"][0]["actual_gain"], 0.5)
        self.assertEqual(out["details"][0]["estimate"], 0.0)
        self.assertEqual(out["details"][0]["extra_rollouts"], 18)
        self.assertEqual(client.ledger.usage()["audit"]["calls"], 18)
        self.assertFalse((self.root / "audit/results/v0001/toy-00").exists())

    def test_resume_between_repeats(self):
        def interrupted(obj, base, i, d, key, stage):
            if key == "v0001/toy-00/1":
                raise InterruptedError
            return original(obj, base, i, d, key, stage)

        original = demo.Fixture.run
        with patch.object(demo.Fixture, "run", interrupted), self.assertRaises(InterruptedError):
            run_search(self.root, cfg(rounds=1))
        first = self.root / "results/v0001/toy-00/0/receipt.json"
        self.assertTrue(first.exists())
        self.assertFalse((first.parent.parent / "1/receipt.json").exists())

        def no_rerun(key, body):
            self.assertNotEqual(key, "v0001/toy-00/0")
            return demo.reply(key, body)

        result = run_search(self.root, cfg(rounds=1), no_rerun)
        self.assertEqual(result["usage"]["sample"]["calls"], 2)
        self.assertEqual(result["usage"]["initial"]["calls"], 20)
