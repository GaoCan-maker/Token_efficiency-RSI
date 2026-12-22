import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from test_search import cfg

from rsi import demo
from rsi.__main__ import main, run_search
from rsi.baselines import attribute, frontier, rates, transition, validate_manifest
from rsi.storage import encode, read


def rows(**data):
    return {k: [dict(reward=r) for r in v] for k, v in data.items()}


class Baselines(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_flat_rate_and_ties(self):
        a = rates(rows(t=[1], u=[0, 1]))
        b = rates(rows(t=[0, 1], u=[1]))
        self.assertEqual(a[1], 2 / 3)
        f = frontier({"H0": a, "x": b})
        self.assertEqual(f["t"]["best_agent"], "H0")
        self.assertEqual(f["u"]["best_agent"], "x")
        self.assertEqual(f["_best"]["agent"], "H0")

    def test_meta_can_branch_from_h0(self):
        def scripted(key, body):
            data = json.loads(body["messages"][1]["content"]) if "/propose/" in key else None
            if data and key.startswith("v0003/"):
                self.assertEqual(data["parents"], ["H0", "v0001", "v0002"])
                self.assertIn("v0002/trace/toy-06/1", data["index"])
                self.assertIn("frontier_val.json", data["index"])
                # Drive the fake model to select its earliest rather than latest ancestor.
                data["parents"].reverse()
                body["messages"][1]["content"] = encode(data)
            return demo.reply(key, body)

        out = run_search(self.root, cfg("meta", rounds=3, repeats=2), scripted)
        s = read(self.root / "state.json")
        self.assertEqual(s["history"][-1]["parent"], "H0")
        self.assertEqual(s["history"][1]["status"], "archived")
        self.assertEqual(out["version"], "v0001")
        self.assertEqual(out["usage"]["full"]["calls"], 60)
        self.assertEqual(read(self.root / "frontier_val.json")["toy-07"]["best_agent"], "v0001")

    def test_ahe_loop(self):
        def checked(k, body):
            if "/propose/" in k:
                data = json.loads(body["messages"][1]["content"])
                self.assertEqual(len(data["parents"]), 1)
                if k.startswith("v0003"):
                    self.assertEqual(data["parents"], ["v0002"])
                    self.assertNotIn("H0/code/control.py", data["index"])
                    self.assertIn("analysis/v0001/change_manifest.json", data["index"])
                    self.assertIn(
                        "INEFFECTIVE", data["summary"]["previous_change_evaluation"]["summary"]
                    )
            return demo.reply(k, body)

        config = cfg("ahe", rounds=4, repeats=2)
        o = run_search(self.root, config, checked)
        self.assertEqual(o["usage"]["diagnose"]["calls"], 7)
        self.assertEqual(o["usage"]["full"]["calls"], 60)
        self.assertEqual(o["version"], "v0001")
        self.assertEqual(read(self.root / "state.json")["current"], "v0003")
        self.assertTrue(read(self.root / "analysis/v0003/change_manifest.json")["review"])
        self.assertEqual(run_search(self.root, config, lambda *_: self.fail("reissued")), o)

    def test_ahe_fixed_horizon_at_95_percent(self):
        original = demo.Fixture.run
        init = demo.Fixture.__init__

        def twenty(obj, client):
            init(obj, client)
            obj.tasks = [f"toy-{i:02}" for i in range(20)]

        def near_perfect(obj, base, i, *rest):
            return original(obj, base, i, *rest) | dict(reward=int(i != "toy-09"))

        with (
            patch.object(demo.Fixture, "run", near_perfect),
            patch.object(demo.Fixture, "__init__", twenty),
        ):
            o = run_search(self.root, cfg("ahe", rounds=3))
        self.assertEqual(o["reason"], "round_limit")
        self.assertEqual(o["rounds"], 3)
        self.assertEqual(o["candidate_rounds"], 2)
        self.assertEqual(o["search_score"], 0.95)
        self.assertEqual(o["usage"]["full"]["calls"], 80)

    def test_ahe_attribution(self):
        d = transition(
            rows(a=[0, 1], b=[0, 0], c=[1, 1], d=[1, 1]),
            rows(a=[1, 1], b=[1, 0], c=[1, 0], d=[0, 0]),
        )
        self.assertEqual(d["flipped"], ["a"])
        self.assertEqual(d["rollout_improved"], ["b"])
        self.assertEqual(d["regressed"], ["c", "d"])
        changes = [
            dict(id=str(n), description="", files=[], predicted_fixes=targets, risk_tasks=risks)
            for n, (targets, risks) in enumerate(
                [(["a"], []), (["a", "b"], []), (["b"], []), (["a"], ["d"]), (["b"], ["d"])]
            )
        ]
        report = attribute(dict(iteration=1, changes=changes), d)
        self.assertEqual(report["unattributed_regressions"], ["c"])
        self.assertEqual(
            [c["verdict"] for c in report["change_evaluations"]],
            ["EFFECTIVE", "PARTIALLY_EFFECTIVE", "INEFFECTIVE", "MIXED", "HARMFUL"],
        )

    def test_manifest(self):
        ch = dict(
            id="c1",
            evidence="e",
            cause="c",
            fix="f",
            edit_indices=[0],
            predicted_fixes=["a"],
            risk_tasks=["b"],
        )

        def check(change):
            validate_manifest(dict(edits=[{}], changes=[change]), {"a": 0.5, "b": 1})

        check(ch)
        for bad in [dict(predicted_fixes=["b"]), dict(risk_tasks=["x"]), dict(edit_indices=[0, 0])]:
            with self.assertRaises(ValueError):
                check(ch | bad)

    def test_preview(self):
        for name in ["meta", "ahe"]:
            with (
                patch("sys.argv", ["rsi", name, "--run", "dry"]),
                patch("rsi.__main__.run_search") as run,
            ):
                main()
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
