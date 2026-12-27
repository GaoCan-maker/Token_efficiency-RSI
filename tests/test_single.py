"""Single-run estimator, mixed providers, scheduling, resume and audit with local fixtures."""

import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rsi import demo
from rsi.__main__ import config, lock_file, run_search
from rsi.audit import audit
from rsi.model import MODEL, QWEN, Client
from rsi.parallel import HostPool
from rsi.sampling import normalize_distribution, second_moment, weights
from rsi.storage import Ledger, read


class SingleTrials(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.cfg = config(
            SimpleNamespace(method="ours", demo=True, rounds=1, repeats=None, batch_size=8, seed=42)
        )
        self.assertEqual(self.cfg["repeats"], 1)

    def test_change_probability(self):
        self.assertEqual(second_moment(0, [0.15, 0.85], 1), 0.85)
        self.assertEqual(second_moment(1, [0.15, 0.85], 1), 0.15)
        for invalid in ([0, 0, 1], [1, 1], [True, 0], [0, float("nan")]):
            with self.assertRaises(ValueError):
                normalize_distribution(invalid, 1)
        with self.assertRaises(ValueError):
            second_moment(0.5, [0.5, 0.5], 1)
        self.assertAlmostEqual(weights({"i": 100}, {"i": 0.64})["i"], 0.08)

    def test_each_phase_runs_in_pairs_without_duplicate_trials(self):
        records = {}
        barrier = threading.Barrier(2, timeout=5)

        def transport(key, body):
            if "/toy-" in key:
                self.assertEqual(body["model"], QWEN)
                self.assertTrue(body["enable_thinking"])
                self.assertTrue(key.endswith("/0"))
                barrier.wait()
            else:
                self.assertEqual(body["model"], MODEL)
                if "/predict/" in key:
                    tasks = json.loads(body["messages"][1]["content"])["tasks"]
                    self.assertTrue(all(len(t["attempts"]) == 1 for t in tasks.values()))
                    self.assertIn("ONE new run", body["messages"][0]["content"])
            self.assertNotIn(key, records)
            records[key] = body["model"]
            return demo.reply(key, body)

        with patch("rsi.search.draw", return_value=["toy-05", "toy-06"]):
            final = run_search(self.root, self.cfg, transport)
        self.assertEqual(final["version"], "v0001")
        self.assertEqual(final["c0"], 22500)
        self.assertEqual(final["search_score"], 0.9)
        self.assertEqual(
            [final["usage"][s]["calls"] for s in ("initial", "sample", "complete")], [10, 2, 8]
        )
        self.assertEqual(sum(m == QWEN for m in records.values()), 20)
        self.assertEqual(final["tokens"], sum(u["tokens"] for u in final["usage"].values()))
        plan = read(self.root / "plans/v0001.json")
        self.assertEqual(plan["repeats"], 1)
        self.assertAlmostEqual(plan["expected_sample_tokens"], 9000)
        self.assertEqual(plan["change_probability"]["toy-00"], 0.01)
        self.assertEqual(plan["change_probability"]["toy-05"], 0.95)
        self.assertEqual(plan["cost"]["toy-00"], 2250)
        event = read(self.root / "state.json")["history"][0]
        self.assertEqual(event["sampled_rollouts"], 2)
        self.assertEqual(run_search(self.root, self.cfg, lambda *_: self.fail("replayed")), final)

    def test_audit_only_missing(self):
        with patch("rsi.search.draw", return_value=["toy-00"]):
            run_search(self.root, self.cfg, demo.reply)
        client = Client(Ledger(":memory:", 100000), demo.reply, model=QWEN)
        self.addCleanup(client.ledger.db.close)
        report = audit(self.root, self.root / "audit", self.cfg, client, demo.Fixture(client))
        self.assertEqual(report["missed"], 1)
        self.assertEqual(report["details"][0]["extra_rollouts"], 9)
        self.assertEqual(client.ledger.usage()["audit"]["calls"], 9)

    def test_legacy_visibility_and_new_pool(self):
        top = self.root / ".tmp/rsi-docker"
        with patch("rsi.parallel.ROOT", top):
            pools = [HostPool(m) for m in ("meta", "ahe", "ours")]
            with lock_file(self.root / "runs/evolution/legacy"):
                _, lease = pools[2].reserve(dict(task=10240))
                with lease:
                    self.assertIsNone(pools[0].reserve(dict(task=15000)))
                    self.assertTrue(
                        any(p.read_text() == "10240" for p in (top / "task-slots").glob("meta-*"))
                    )
                    _, other = pools[1].reserve(dict(task=10240))
                    with other:
                        self.assertIsNone(pools[2].reserve(dict(task=6144)))
                        with pools[2].reserve(dict(task=4096))[1]:
                            self.assertIsNone(pools[0].reserve(dict(task=1)))
            for pool in pools:
                for _ in range(2):
                    self.enterContext(pool.reserve(dict(task=4096))[1])
                self.assertIsNone(pool.reserve(dict(task=4096)))
