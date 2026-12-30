import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from rsi import demo
from rsi.__main__ import main, run_search
from rsi.audit import audit
from rsi.edits import edits, request
from rsi.model import Client
from rsi.sampling import design, draw, estimate, improved, should_complete
from rsi.search import edit_context, overlap
from rsi.storage import BudgetStop, Ledger, read


def cfg(method="ours", **kw):
    return (
        dict(
            mode="demo",
            method=method,
            repeats=2,
            batch_size=8,
            budget=None,
            rounds=10,
            seed=42,
        )
        | kw
    )


class Sampling(unittest.TestCase):
    def test_design(self):
        c = {"a": 7, "b": 30, "c": 120, "d": 400}
        pi = design(c, {"a": 0.9, "b": 0.33, "c": 0.55, "d": 0.02})
        self.assertAlmostEqual(sum(c[k] * pi[k] for k in c), 0.4 * sum(c.values()), places=9)
        self.assertTrue(all(0.1 <= p <= 1 for p in pi.values()))
        self.assertEqual(pi["a"], 1)
        self.assertEqual(draw(pi, "42"), draw(dict(reversed(list(pi.items()))), "42"))

    def test_changed_lines(self):
        with tempfile.TemporaryDirectory() as d:
            old = demo.seed(Path(d) / "a")
            new = demo.seed(Path(d) / "b")
            (new / "control.py").write_text("def attempts():\n    return 2\n")
            hits = overlap(
                edit_context(old, new), {"control.py:attempts": [2], "other.py:entry": [2]}
            )
            self.assertEqual(hits, {"control.py:attempts": [2]})

    def test_bad_data(self):
        for q in [{}, {"i": 1.5}, {"i": float("nan")}, {"i": True}]:
            with self.assertRaises(ValueError):
                design({"i": 0}, q)

    def test_unbiased(self):
        before = {"a": 0, "b": 1}
        pi = {"a": 1, "b": 0.25}
        self.assertEqual(estimate(before, {"a": 1, "b": 0}, pi), -3)
        self.assertEqual(
            0.75 * estimate(before, {"a": 1}, pi) + 0.25 * estimate(before, {"a": 1, "b": 0}, pi), 0
        )
        self.assertTrue(should_complete(before, {}, pi))
        self.assertFalse(should_complete(before, {"a": 0}, pi))
        self.assertTrue(should_complete(before, {"a": 1}, pi))
        self.assertFalse(should_complete(before, {"a": 1, "b": 0}, pi))
        self.assertFalse(improved(before, {"a": 1, "b": 0}))
        self.assertFalse(improved(before, {"a": 1}))

    def test_boundaries(self):
        with self.assertRaises(ValueError):
            request({}, dict(action="read", path="../data"))
        with self.assertRaises(ValueError):
            edits({"x.py": "ok"}, [dict(file="../x", old="ok", new="x")], [])
        with self.assertRaises(SyntaxError):
            edits({"x.py": "ok"}, [dict(file="x.py", old="ok", new="if:")], [])
        with self.assertRaises(ValueError):
            edits({"x.txt": "{name}"}, [dict(file="x.txt", old="{name}", new="x")], [])
        with self.assertRaises(ValueError):
            edits({"x.txt": "a"}, [dict(file="x.txt", old="a", new="task-FIX")], ["task-FIX"])


class Search(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        log = redirect_stdout(io.StringIO())
        log.__enter__()
        self.addCleanup(log.__exit__, None, None, None)

    def test_ours_cost_exponent_affects_both_weights_and_probabilities(self):
        def varied_cost(key, body):
            reply = demo.reply(key, body)
            if key.startswith("H0/toy-06/"):
                reply["usage"]["prompt_tokens"] = 4450  # Twice the cost of toy-05.
            return reply

        for method, repeats, alpha in (("ours", 1, 0.1), ("ours", 2, 0.1), ("no-stop", 2, 0.5)):
            root = self.root / f"{method}-{repeats}"
            run_search(root, cfg(method, repeats=repeats, rounds=1), varied_cost)
            plan = read(root / "plans/v0001.json")
            if method == "ours":
                self.assertEqual(plan["cost_exponent"], 0.1)
            for task in ("toy-05", "toy-06"):
                self.assertTrue(0.1 < plan["pi"][task] < 1)  # Compare unclipped probabilities.
            for field in ("weight", "pi"):
                values = plan[field]
                self.assertAlmostEqual(values["toy-05"] / values["toy-06"], 2**alpha)
            self.assertAlmostEqual(plan["expected_sample_tokens"], 0.4 * sum(plan["cost"].values()))

    def test_accept_screen_stop_resume(self):
        out = run_search(self.root, cfg())
        self.assertEqual(out["reason"], "stagnation")
        self.assertEqual(out["version"], "v0001")
        self.assertEqual(out["c0"], 45000)
        self.assertEqual(
            out["usage"]["complete"]["calls"]
            + 2 * len(read(self.root / "plans/v0001.json")["sample"]),
            20,
        )
        state = read(self.root / "state.json")
        self.assertEqual(state["history"][1]["status"], "screened_out")
        self.assertGreaterEqual(out["tokens"] - state["accepted_at"], 2 * out["c0"])
        self.assertEqual(run_search(self.root, cfg(), lambda *_: self.fail("reissued")), out)
        with self.assertRaises(ValueError):
            run_search(self.root, cfg(seed=7))

    def test_post_search_budget_and_retry_accounting(self):
        with self.assertRaises(ValueError):
            run_search(self.root, cfg(budget=26000))
        with self.assertRaises(BudgetStop):
            Client(Ledger(":memory:", 500), demo.reply).call("post", "heldout", [])
        ledger = Ledger(":memory:", 10000)
        c = Client(ledger, demo.reply)
        a = c.call("a", "task", [])
        self.assertEqual(a, c.call("a", "task", []))
        self.assertEqual(ledger.total, 2250)
        self.assertEqual(ledger.usage()["task"]["cached"], 30)
        ledger.start("pending", "task", {})
        with self.assertRaises(RuntimeError):
            c.call("b", "task", [])

    def test_interrupted_trial(self):
        first = True

        def interrupted(k, body):
            nonlocal first
            if k.startswith("H0/toy-06") and first:
                first = False
                raise TimeoutError
            return demo.reply(k, body)

        with self.assertRaises(TimeoutError):
            run_search(self.root, cfg(), interrupted)
        with self.assertRaises(RuntimeError):
            run_search(self.root, cfg())
        db = Ledger(self.root / "ledger.sqlite")
        self.assertEqual(db.total, 12 * 2250)
        db.cancel_unbilled(db.pending()[0])
        out = run_search(self.root, cfg())
        self.assertEqual(out["usage"]["initial"]["calls"], 20)

    def test_ablations(self):
        for m in ["full", "random", "no-stop"]:
            r = run_search(self.root / m, cfg(m, rounds=3))
            self.assertEqual(r["rounds"], 3)
            self.assertEqual("predict" in r["usage"], m == "no-stop")
            if m == "full":
                self.assertEqual(r["usage"]["full"]["calls"], 60)

    def test_independent_audit(self):
        cfg_run = cfg()
        src = self.root / "search"
        final = run_search(src, cfg_run)
        dest = self.root / "audit"
        client = Client(Ledger(":memory:", 1_000_000), demo.reply)
        backend = demo.Fixture(client)
        result = audit(src, dest, cfg_run, client, backend)
        self.assertGreater(result["checked"], 0)
        self.assertEqual(result["missed"], 0)
        self.assertEqual(read(src / "final.json"), final)
        self.assertEqual(
            client.ledger.usage()["audit"]["calls"],
            2 * sum(r["extra_tasks"] for r in result["details"]),
        )
        self.assertEqual(audit(src, dest, cfg_run, client, backend), result)

    def test_dry_default(self):
        with (
            patch("sys.argv", ["rsi", "ours", "--run", "a"]),
            patch("rsi.__main__.run_search") as run,
        ):
            main()
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
