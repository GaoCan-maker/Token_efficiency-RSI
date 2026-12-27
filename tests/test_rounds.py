"""Experiment protocol checks. Even the CLI tests use a synthetic model and tasks."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from test_search import cfg

from rsi import demo
from rsi.__main__ import main, run_search
from rsi.model import Client
from rsi.storage import Ledger, read


class Protocol(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temp)
        self.enterContext(redirect_stdout(io.StringIO()))

    def cli(self, method, *flags):
        out = io.StringIO()
        args = ["rsi", method, "--run", "check-" + method, *flags]
        with patch("sys.argv", args), redirect_stdout(out), redirect_stderr(io.StringIO()):
            main()
        return json.loads(out.getvalue().splitlines()[-1])

    def test_preview_and_guards(self):
        for name, k, num in [("ours", 1, 10), ("meta", 2, 10), ("ahe", 2, 9)]:
            cfg_preview = self.cli(name)
            self.assertEqual(cfg_preview["mode"], "preview")
            self.assertEqual(cfg_preview["rounds"], 10)
            self.assertEqual(cfg_preview["max_candidates"], num)
            self.assertEqual(cfg_preview["initial_counts_as_round"], name == "ahe")
            self.assertEqual(cfg_preview["repeats"], k)
            self.assertEqual(cfg_preview["thinking"], "enabled")
            self.assertEqual(cfg_preview["reasoning_effort"], "high")
            self.assertEqual(cfg_preview["max_tokens"], 32768)
            self.assertIsNone(cfg_preview["budget"])
            with self.assertRaises(SystemExit):
                self.cli(name, "--budget", "12345")
            with self.assertRaises(SystemExit):
                self.cli(name, "--rounds", "11")
        self.assertEqual(self.cli("audit", "--budget", "987654")["budget"], 987654)
        self.assertEqual(self.cli("audit")["repeats"], 2)
        self.assertEqual(self.cli("ours", "--qwen-executor", "--repeats", "1"), self.cli("ours"))
        ours = self.cli("ours")
        self.assertEqual(ours["task_parallelism"], 2)
        self.assertEqual(ours["executor_model"], "qwen4-35b-a3b")
        self.assertEqual(ours["proposer_model"], "deepseek-flash")
        for name in ("random", "full", "no-stop", "audit"):
            self.assertEqual(self.cli(name)["repeats"], 2)
            with self.assertRaises(SystemExit):
                self.cli(name, "--repeats", "1")
        self.assertEqual(self.cli("assess", "--split", "deep113")["repeats"], 1)

    def test_dispatch_without_token_cap(self):
        # Stop at the CLI boundary: no network, dataset access or production run.
        with (
            patch.dict("os.environ", {"DEEPSEEK_API_KEY": "offline-fixture"}),
            patch("rsi.__main__.run_search", return_value={}) as search,
            patch("rsi.__main__.assess") as assessment,
            patch("rsi.__main__.run_audit") as audit,
        ):
            for method in ("ours", "meta", "ahe"):
                self.cli(method, "--execute")
                config = search.call_args.args[1]
                self.assertEqual(config["mode"], "real")
                self.assertEqual(config["rounds"], 10)
                self.assertIsNone(config["budget"])
            self.assertEqual(search.call_count, 3)
            with self.assertRaises(SystemExit):
                self.cli("audit", "--execute")
            with self.assertRaises(SystemExit):
                self.cli("assess", "--split", "terminal100", "--execute")
            assessment.assert_not_called()
            audit.assert_not_called()

    def test_requests_and_exact_rounds(self):
        stages = set()

        def checked(key, body):
            self.assertEqual(body["thinking"], {"type": "enabled"})
            self.assertEqual(body["reasoning_effort"], "high")
            self.assertEqual(body["max_tokens"], 32768)
            self.assertNotIn("tools", body)
            self.assertNotIn("reasoning_content", json.dumps(body["messages"]))
            response = demo.reply(key, body)
            response["choices"][0]["message"]["reasoning_content"] = "fixture"
            # Exceed the old demonstration cap even before reaching the first candidate.
            response["usage"]["prompt_tokens"] = 120_000
            return response

        original = demo.Fixture.run

        def improving(obj, base, i, d, key, stage):
            row = original(obj, base, i, d, key, stage)
            v = key.split("/")[0]
            num = 0 if v == "H0" else int(v[1:])
            row["reward"] = int(int(i.split("-")[1]) < num)
            return row

        for method, k, n in [("ours", 2, 10), ("meta", 2, 10), ("ahe", 2, 9)]:
            directory = self.root / method
            config = cfg(method, repeats=k)
            if method == "ours":
                with (
                    patch.object(demo.Fixture, "run", improving),
                    patch("rsi.search.draw", lambda pi, _: sorted(pi)),
                ):
                    final = run_search(directory, config, checked)
                self.assertEqual(final["version"], "v0010")
            else:
                final = run_search(directory, config, checked)
            state = read(directory / "state.json")
            self.assertEqual(final["reason"], "round_limit")
            self.assertEqual(final["rounds"], 10)
            self.assertEqual(final["candidate_rounds"], n)
            self.assertEqual(len(state["completed"]), n + 1)
            self.assertEqual([e["round"] for e in state["history"]], list(range(11 - n, 11)))
            self.assertEqual(final["usage"]["initial"]["calls"], 10 * k)
            stage = "sample" if method == "ours" else "full"
            self.assertEqual(final["usage"][stage]["calls"], n * 10 * k)
            stages.update(final["usage"])
            self.assertGreater(final["tokens"], 1_000_000)
            self.assertEqual(
                final["tokens"], sum((120_000 + 50) * v["calls"] for v in final["usage"].values())
            )
            for usage in final["usage"].values():
                self.assertEqual(usage["reasoning"], 20 * usage["calls"])
            if method == "ahe":
                self.assertEqual(
                    read(directory / "analysis/v0009/change_manifest.json")["evaluated_at"], 10
                )
                self.assertFalse((directory / "versions/v0010").exists())
        self.assertTrue({"initial", "sample", "full", "diagnose", "propose", "predict"} <= stages)

    def test_ahe_resume_after_first_candidate(self):
        original = demo.Fixture.run

        def interrupted(obj, base, i, d, key, stage):
            if key == "v0002/toy-03/0":
                raise InterruptedError()
            return original(obj, base, i, d, key, stage)

        conf = cfg("ahe", rounds=3, repeats=2)
        with patch.object(demo.Fixture, "run", interrupted), self.assertRaises(InterruptedError):
            run_search(self.root, conf)
        self.assertEqual(read(self.root / "state.json")["round"], 2)
        result = run_search(self.root, conf)
        self.assertEqual(result["rounds"], 3)
        self.assertEqual(result["candidate_rounds"], 2)
        self.assertEqual(result["usage"]["initial"]["calls"], 20)
        self.assertEqual(result["usage"]["full"]["calls"], 40)

    def test_ahe_round_one_and_missing_breakdown(self):
        result = run_search(self.root, cfg("ahe", rounds=1))
        self.assertEqual(result["candidate_rounds"], 0)
        self.assertEqual(set(result["usage"]), {"initial"})

        def reply(key, body):
            response = demo.reply(key, body)
            response["usage"].pop("completion_tokens_details")
            response["choices"][0]["message"]["reasoning_content"] = "fixture"
            return response

        ledger = Ledger(":memory:")
        c = Client(ledger, reply)
        for _ in range(2):
            r = c.call("call1", "heldout", [])
            self.assertNotIn("reasoning_content", r["choices"][0]["message"])
        self.assertIsNone(ledger.usage()["heldout"]["reasoning"])
        self.assertEqual(ledger.total, 2250)


if __name__ == "__main__":
    unittest.main()
