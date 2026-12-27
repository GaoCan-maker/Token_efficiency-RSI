"""Scoring and staging failures use local fixtures and never call a provider."""

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from harbor.verifier.verifier import Verifier

from infra import grading, pack_grader
from infra.verifier import PREPARE, CachedVerifier, options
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
        self.ready = SimpleNamespace(return_code=0, stderr="", stdout="")
        self.missing = SimpleNamespace(
            return_code=126,
            stderr='OCI runtime exec failed: exec failed: unable to start container process: chdir to cwd ("/app") set in config.json failed: no such file or directory',
            stdout="",
        )
        self.execute = AsyncMock(return_value=self.ready)
        self.obj = CachedVerifier(
            task=SimpleNamespace(paths=SimpleNamespace(tests_dir=self.tests)),
            environment=SimpleNamespace(exec=self.execute),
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
        full = {"python": "ok", "wheels": "ok", "installer": "ok"}
        self.assertEqual(options(full, "/tmp/x")["UV_OFFLINE"], "1")
        self.assertNotIn("GIT_CONFIG_COUNT", options({"wheels": "ok"}, "/tmp/x"))

    def test_contended_dpkg_uses_private_tools_and_checks_them(self):
        (self.base / "apt").mkdir()
        (self.base / "apt/curl.deb").touch()
        (self.base / "install.sh").write_text("fixture")
        subprocess.run(["bash", "-c", PREPARE, "prepare", str(self.base)], check=True)
        tools = self.base / "tools"
        tools.mkdir()
        for name, cmd in {
            "apt-get": "exit 100",
            "dpkg-deb": 'mkdir -p "$3/usr/bin" && cp "$HE_STAGE/tools/curl" "$HE_STAGE/tools/ffmpeg" "$3/usr/bin/"',
            "curl": "exit 0",
            "ffmpeg": 'test "$FF_OK" = yes',
        }.items():
            tool = tools / name
            tool.write_text("#!/bin/sh\n" + cmd + "\n")
            tool.chmod(0o755)
        env = (
            os.environ
            | options({"installer": "ok", "apt": "ok"}, str(self.base))
            | dict(PATH=f"{tools}:/usr/bin:/bin")
        )
        for good in ("yes", "no"):
            result = subprocess.run(
                ["bash", "-c", "apt-get install -y curl ffmpeg libsm6 libxext6; command -v ffmpeg"],
                env=env | dict(FF_OK=good),
                capture_output=True,
                text=True,
            )
            self.assertIn("private packages", result.stderr)
            if good == "yes":
                self.assertEqual(result.returncode, 0)
                self.assertIn("/unpacked/usr/bin/ffmpeg", result.stdout)
            else:
                self.assertEqual(result.returncode, 100)
                self.assertEqual(result.stdout, "")

    def test_nested_project_sync_does_not_inherit_tool_index(self):
        env = options({"python": "ok", "wheels": "ok"}, "/tmp/stage")
        self.assertNotIn("UV_OFFLINE", env)
        self.assertNotIn("UV_NO_INDEX", env)
        self.assertEqual(env["BASH_ENV"], "/tmp/stage/cache.bash")

    def test_only_designated_git_url_redirected(self):
        for name, remote in (
            ("fasttext", "facebookresearch/fastText.git"),
            ("ocaml", "sadiqj/ocaml/"),
        ):
            env = options({name: "ok"}, "/tmp/check")
            self.assertEqual(env["GIT_CONFIG_COUNT"], "1")
            self.assertEqual(env["GIT_CONFIG_VALUE_0"], "https://github.com/" + remote)
            self.assertEqual(env["GIT_CONFIG_KEY_0"], "url./tmp/check/repo.git.insteadOf")

    def test_fixture_cache_for_pytest_only(self):
        (self.base / "regression.zip").write_bytes(b"fixture")
        subprocess.run(["bash", "-c", PREPARE, "prepare", str(self.base)], check=True)
        env = os.environ | options({"regression": "ok"}, str(self.base))
        tool = self.base / "pytest"
        tool.write_text(
            "import urllib.request as u\n"
            "url='https://github.com/davidwagner/html-sanitizer-testbed/archive/refs/heads/master.zip'\n"
            "assert u._opener is not None\n"
            "assert u.urlopen(url).read()==b'fixture'\n"
            "assert u.urlopen('data:,other').read()==b'other'\n"
        )
        subprocess.run([sys.executable, str(tool)], env=env, check=True)
        subprocess.run(
            [sys.executable, "-c", "import urllib.request as u;assert u._opener is None"],
            env=env,
            check=True,
        )
        self.assertNotIn("PYTHONPATH", options({"installer": "ok"}, "/tmp/check"))

    def test_stage_before_grader_installs_git(self):
        (self.base / "repo.git").mkdir()
        binary = self.base / "bin"
        binary.mkdir()
        (binary / "mkdir").symlink_to(shutil.which("mkdir"))
        subprocess.run(
            ["/bin/bash", "-c", PREPARE, "stage", str(self.base)],
            env={**os.environ, "PATH": str(binary)},
            check=True,
        )
        self.assertTrue((self.base / "repo.git/refs").is_dir())

    def test_private_wheels_do_not_silently_fall_back_to_network(self):
        (self.base / "packages/tasks/demo").mkdir(parents=True)
        with patch(
            "infra.pack_grader.subprocess.run",
            return_value=SimpleNamespace(returncode=1, stderr="missing"),
        ):
            with self.assertRaisesRegex(ValueError, "Unresolved private wheels"):
                pack_grader.wheels(self.base, "uv pip install pytest==8.4.1", "3.12", "demo")

    def test_unrecognized_sam_revision_rejected(self):
        with self.assertRaisesRegex(ValueError, "MobileSAM source changed"):
            pack_grader.wheels(self.base, "uvx -w pytest==8.4.1", "3.11", "sam-cell-seg")

    def test_incomplete_wheel_archive_rejected(self):
        (self.base / "packages/tasks/demo").mkdir(parents=True)
        resolution = SimpleNamespace(returncode=0, stdout="torch==2.7.1+cpu\n")
        with patch("infra.pack_grader.subprocess.run", return_value=resolution):
            with self.assertRaisesRegex(ValueError, "Missing resolved wheels"):
                pack_grader.wheels(self.base, "uvx -w torch==2.7.1", "3.13", "demo")

    async def test_missing_workdir_before_staging(self):
        self.execute.side_effect = [self.missing, self.ready, self.ready]
        self.assertEqual((await self.obj.verify()).rewards["reward"], 0)
        repair = self.execute.await_args_list[1].kwargs
        self.assertEqual(repair["cwd"], "/")
        self.assertIn("test ! -L /app", repair["command"])
        self.assertIn("/bin/mkdir -m 0755 -- /app", repair["command"])
        self.assertNotIn("cwd", self.execute.await_args_list[2].kwargs)
        self.assertTrue((self.folder / "workdir-recovery.txt").is_file())
        self.stage.assert_awaited_once()
        self.verify.assert_awaited_once()

    async def test_no_cache_also_checks_workdir(self):
        self.obj.pinned_profile = {}
        self.execute.side_effect = [self.missing, self.ready, self.ready]
        await self.obj.verify()
        self.assertEqual(self.execute.await_count, 3)
        self.stage.assert_not_awaited()
        self.verify.assert_awaited_once()

    async def test_unrelated_error_cannot_trigger_restore(self):
        self.execute.return_value = SimpleNamespace(
            return_code=126, stderr=self.missing.stderr.replace("/app", "/other"), stdout=""
        )
        with self.assertRaisesRegex(RuntimeError, "workdir probe failed"):
            await self.obj.verify()
        self.assertTrue(all(a.kwargs["command"] == ":" for a in self.execute.await_args_list))
        self.stage.assert_not_awaited()
        self.verify.assert_not_awaited()

    async def test_unsafe_or_failed_repair_never_scores(self):
        self.obj.pinned_profile = {}
        for sequence in ([self.missing, self.missing], [self.missing, self.ready, self.missing]):
            self.execute.side_effect = sequence
            with self.assertRaisesRegex(RuntimeError, "workdir /app"):
                await self.obj.verify()
        self.verify.assert_not_awaited()
        self.assertFalse((self.folder / "workdir-recovery.txt").exists())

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

    async def test_cancelled_verifier_saves_bounded_partial_log_without_reward(self):
        self.verify.side_effect = asyncio.CancelledError()
        self.execute.side_effect = [
            self.ready,
            SimpleNamespace(stdout="a" * 9000 + "pytest", stderr=""),
        ]
        with self.assertRaises(asyncio.CancelledError):
            await self.obj.verify()
        partial = (self.folder / "interrupted.txt").read_text()
        self.assertTrue(partial.endswith("pytest"))
        self.assertEqual(len(partial), 8192)
        self.assertFalse((self.folder / "reward.txt").exists())
        self.verify.assert_awaited_once()

    async def test_cancelled_verifier_missing_output_does_not_mask_cancellation(self):
        self.verify.side_effect = asyncio.CancelledError()
        self.execute.side_effect = [self.ready, RuntimeError("unavailable")]
        with self.assertRaises(asyncio.CancelledError):
            await self.obj.verify()
        self.verify.assert_awaited_once()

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
