"""Scoring and staging failures use local fixtures and never call a provider."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from harbor.verifier.verifier import Verifier

from infra import grading
from infra.verifier import CachedVerifier, options
from rsi.search import Run
from rsi.storage import GradingError


class VerifierTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = self.base / "verifier"
        self.folder.mkdir()
        self.log = self.folder / "test-stdout.txt"
        self.report = self.folder / "ctrf.json"
        self.tests = self.base / "sample/tests"
        self.tests.mkdir(parents=True)
        script = self.tests / "test.sh"
        script.write_text("test")
        self.profile = {"script": grading.digest(script)}
        self.enterContext(patch("infra.verifier.manifest", return_value={"sample": self.profile}))
        self.stage = self.enterContext(patch("infra.verifier.stage", new_callable=AsyncMock))
        self.enterContext(patch("infra.verifier.asyncio.sleep", new_callable=AsyncMock))
        self.verify = self.enterContext(patch.object(Verifier, "verify", new_callable=AsyncMock))
        self.verify.return_value = SimpleNamespace(rewards={"reward": 0})
        self.obj = CachedVerifier(
            task=SimpleNamespace(paths=SimpleNamespace(tests_dir=self.tests)),
            environment=object(),
            trial_paths=SimpleNamespace(trial_dir=self.base, verifier_dir=self.folder),
        )

    def test_missing_or_corrupt_report_is_not_a_score(self):
        self.log.write_text("setup finished")
        for body in (None, "{}", '{"results":{"summary":{"tests":0}}}', "bad json"):
            if body is not None:
                self.report.write_text(body)
            self.assertTrue(grading.dependency_failure(self.base, expect_pytest=True))

    def test_nested_missing_tests(self):
        self.report.write_text('{"results":{"summary":{"tests":11}}}')
        self.log.write_text(
            "test session starts\nERROR: file or directory not found: /tmp/tmpabc/tests\nFAILED test_pyknotid_repository_tests"
        )
        self.assertIn("pyknotid", grading.dependency_failure(self.base, expect_pytest=True))
        self.log.write_text(
            "test session starts\nFAILED test_pyknotid_repository_tests AssertionError"
        )
        self.assertIsNone(grading.dependency_failure(self.base, expect_pytest=True))

    def test_cache_verification(self):
        with patch.object(grading, "CACHE", self.base):
            profiles = {"sample": dict(self.profile, wheels="a" * 64)}
            (self.base / ("a" * 64)).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "invalid verifier cache"):
                grading.check_cache(profiles, {"sample": {"path": str(self.tests.parent)}})

    def test_no_offline_flag_for_partial_set(self):
        self.assertNotIn("UV_OFFLINE", options({"python": "ok"}, "/tmp/x"))
        self.assertEqual(options({"python": "ok", "wheels": "ok"}, "/tmp/x")["UV_OFFLINE"], "1")
        self.assertNotIn("GIT_CONFIG_COUNT", options({"wheels": "ok"}, "/tmp/x"))

    async def test_only_bootstrap_retried(self):
        self.log.write_text(
            "error: Request failed after 3 retries\nCaused by: Failed to download https://github.com/astral-sh/python-build-standalone/releases/download/..."
        )
        failed = SimpleNamespace(rewards={"reward": 0})
        passed = SimpleNamespace(rewards={"reward": 1})
        self.verify.side_effect = [failed, passed]
        self.assertIs(await self.obj.verify(), passed)
        self.assertEqual(self.verify.await_count, 2)
        self.assertTrue((self.folder / "bootstrap-0.txt").is_file())
        self.stage.assert_awaited_once()

    async def test_valid_zero_kept(self):
        self.log.write_text("test session starts\nFAILED assertion")
        self.report.write_text(json.dumps({"results": {"summary": {"tests": 1, "failed": 1}}}))
        self.assertEqual((await self.obj.verify()).rewards["reward"], 0)
        self.verify.assert_awaited_once()
        self.assertIsNone(grading.dependency_failure(self.base, expect_pytest=True))

    async def test_bootstrap_retries_bounded(self):
        self.log.write_text("uvx: command not found")
        await self.obj.verify()
        self.assertEqual(self.verify.await_count, 3)
        self.assertTrue(grading.dependency_failure(self.base, expect_pytest=True))

    async def test_staging_failure_never_scores(self):
        self.stage.side_effect = RuntimeError("missing artifact")
        with self.assertRaisesRegex(RuntimeError, "missing artifact"):
            await self.obj.verify()
        self.assertEqual(self.stage.await_count, 3)
        self.verify.assert_not_awaited()


class DeferredTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.run_obj = Run.__new__(Run)
        self.run_obj.root = self.temp
        self.run_obj.cfg = {"repeats": 2}
        self.run_obj.tasks = ["a", "b", "c"]
        self.run_obj.versions = Mock()
        self.run_obj.executor = Mock(split="tb89")
        self.run_obj.ledger = Mock(exhausted=False)
        self.run_obj.ledger.pending.return_value = []
        self.enterContext(patch("builtins.print"))

    def evaluate(self):
        return self.run_obj.evaluate("H0", self.run_obj.tasks, "initial")

    def test_resume_reuses_good_receipts_without_selecting_partial_version(self):
        zero = {"reward": 0, "tokens": 5}
        execute = self.run_obj.executor.run
        execute.side_effect = [GradingError("timeout"), zero, zero, zero, zero]
        with self.assertRaisesRegex(GradingError, "before selection"):
            self.evaluate()
        self.assertEqual(execute.call_count, 5)
        self.assertFalse((self.temp / "results/H0/a/0/receipt.json").exists())
        self.assertTrue((self.temp / "results/H0/c/1/receipt.json").is_file())
        execute.side_effect = [zero, zero]
        self.assertEqual(self.evaluate(), {i: [zero, zero] for i in self.run_obj.tasks})
        self.assertEqual(execute.call_count, 7)

    def test_two_different_tasks_in_a_row_pause(self):
        execute = self.run_obj.executor.run
        execute.side_effect = GradingError("missing")
        with self.assertRaisesRegex(GradingError, "Successive"):
            self.evaluate()
        self.assertEqual(execute.call_count, 2)

    def test_no_continuation_after_unconfirmed_charge(self):
        self.run_obj.ledger.pending.return_value = ["unknown"]
        self.run_obj.executor.run.side_effect = GradingError("missing")
        with self.assertRaisesRegex(GradingError, "missing"):
            self.evaluate()
        self.run_obj.executor.run.assert_called_once()
