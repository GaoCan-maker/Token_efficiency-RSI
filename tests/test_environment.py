"""Retry infrastructure failures only before any agent request or score."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from rsi.benchmark import Benchmark, EnvironmentSetupError, Job, _trial
from rsi.storage import tree


class Startup(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.task = self.folder / "task"
        self.task.mkdir()
        (self.task / "instruction.md").write_text("synthetic")
        self.driver = Benchmark.__new__(Benchmark)
        self.driver.client = Mock()
        self.driver.client.ledger.pending.return_value = []
        self.driver.env = {}
        self.driver.verifier = {}
        self.driver.retry = False
        self.driver.tasks = {"task": dict(path=self.task, sha256=tree(self.task))}
        self.enterContext(
            patch("rsi.benchmark.shutil.disk_usage", return_value=SimpleNamespace(free=200 * 2**30))
        )
        self.pause = self.enterContext(patch("rsi.benchmark.time.sleep"))
        self.enterContext(patch("builtins.print"))

    def execute(self):
        return self.driver.run(self.task, "task", self.folder, "H0/task/0", "initial")

    def test_new_attempts_preserve_errors_then_keep_valid_zero(self):
        async def attempt(job, *args):
            if job.key != "H0/task/0/2":
                raise EnvironmentSetupError("startup timeout")
            job.calls = 1
            job.inputs, job.outputs = 15, 3
            job.record("decision", observation="test", answer="done")
            return 0, job.dir / "synthetic"

        with patch("rsi.benchmark.run_trial", attempt):
            row = self.execute()
        self.assertEqual(row["reward"], 0)
        self.assertEqual(row["tokens"], 18)
        self.assertEqual(row["trial"], "attempt-2/synthetic")
        self.assertEqual(self.pause.call_count, 2)
        self.assertEqual(len(list(self.folder.glob("attempt-*/setup-error.txt"))), 2)

    def test_bounded_and_manual_resume_required_after_exhaustion(self):
        with patch(
            "rsi.benchmark.run_trial", side_effect=EnvironmentSetupError("unavailable")
        ) as run:
            with self.assertRaises(EnvironmentSetupError):
                self.execute()
            with self.assertRaisesRegex(RuntimeError, "retry-invalid"):
                self.execute()
            self.assertEqual(run.call_count, 3)

    def test_no_retry_for_paid_or_unconfirmed_calls_or_non_setup_errors(self):
        for n, (calls, pending, err) in enumerate(
            [
                (1, [], EnvironmentSetupError("already paid")),
                (0, ["unknown"], EnvironmentSetupError("pending")),
                (0, [], RuntimeError("unscored verifier")),
            ]
        ):
            self.driver.client.ledger.pending.return_value = pending

            async def attempt(job, *args):
                job.calls = calls
                raise err

            with (
                patch("rsi.benchmark.run_trial", side_effect=attempt) as run,
                self.assertRaises(type(err)),
            ):
                out = self.folder / str(n)
                out.mkdir()
                self.driver.run(self.task, "task", out, "key", "initial")
            self.assertEqual(run.call_count, 1)
        self.pause.assert_not_called()


class HarborBoundary(unittest.IsolatedAsyncioTestCase):
    async def test_prepare_before_timed_start_and_surface_real_exception(self):
        from infra.runtime import TerminalDocker

        events = []

        async def prepare():
            events.append("prepare")

        async def run():
            events.append("start")
            return SimpleNamespace(
                reward_valid=False,
                exception_info=SimpleNamespace(
                    exception_type="EnvironmentStartTimeoutError", exception_message="timeout"
                ),
                environment_setup=object(),
                agent_execution=None,
                verifier_result=None,
            )

        env = Mock(spec=TerminalDocker)
        env.prepare_image = AsyncMock(side_effect=prepare)
        trial = SimpleNamespace(agent_environment=env, run=run)
        with (
            tempfile.TemporaryDirectory() as d,
            patch("harbor.trial.trial.Trial.create", return_value=trial),
        ):
            job = Job(Mock(), "key", "stage", Path(d), Path(d))
            with self.assertRaisesRegex(EnvironmentSetupError, "EnvironmentStartTimeoutError"):
                await _trial(job, Path(d), {}, {}, "synthetic")
        self.assertEqual(events, ["prepare", "start"])
