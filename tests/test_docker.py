"""Offline tests of the shared build and per-trial cleanup boundaries."""

import asyncio
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from infra import cleanup, images


class Cleanup(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(cleanup, "ROOT", self.root))

    def test_exception_cleans_trial_not_sibling(self):
        self.remove = self.enterContext(patch.object(cleanup, "_remove"))
        with cleanup.trial_resources() as other:
            with self.assertRaises(TimeoutError):
                with cleanup.trial_resources() as trial:
                    self.assertTrue(other.is_dir())
                    cleanup.register_project(trial.name + "__env")
                    cleanup.register_project(trial.name + "__verifier__main")
                    (trial / "temporary").write_text("scratch")
                    raise TimeoutError()
            self.assertFalse(trial.exists())
            self.assertTrue(other.is_dir())
            self.assertEqual(self.remove.call_count, 7)
            for call in self.remove.call_args_list:
                self.assertIn(trial.name, call.args[1])
                self.assertNotIn(other.name, call.args[1])

    def test_reap_retries_only_owned_abandoned_jobs(self):
        self.remove = self.enterContext(patch.object(cleanup, "_remove"))
        self.enterContext(patch("sys.stderr"))
        self.remove.side_effect = subprocess.TimeoutExpired(["docker"], 1)
        with cleanup.trial_resources() as trial:
            with self.assertRaises(ValueError):
                cleanup.register_project("someone_else")
        self.assertTrue(trial.exists())
        unrelated = trial.parent / ("he-" + "f" * 24)
        unrelated.mkdir()
        self.remove.side_effect = None
        cleanup.reap_abandoned()
        self.assertFalse(trial.exists())
        self.assertTrue(unrelated.exists())

    def test_select_by_exact_label(self):
        label = cleanup.OWNER + "=he-test"
        with patch.object(cleanup, "_docker", side_effect=[["abcd"], []]) as docker:
            cleanup._remove("container", label)
        self.assertIn("label=" + label, docker.call_args_list[0].args)
        self.assertEqual(
            docker.call_args_list[1].args, ("container", "rm", "--force", "--volumes", "--", "abcd")
        )


class Images(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(images, "ROOT", self.root))
        self.context = self.root / "environment"
        self.context.mkdir()
        self.dockerfile = self.context / "Dockerfile"
        self.dockerfile.write_text("FROM local")
        self.bases = {"local": "base-id"}
        self.enterContext(patch.object(images, "base_refs", return_value=self.bases))

    def test_cache_key_changes_with_inputs(self):
        def key():
            return images.build_key(self.context, self.bases)

        old = key()
        self.assertEqual(old, key())
        self.bases["local"] = "new-id"
        self.assertNotEqual(old, key())
        old = key()
        self.dockerfile.write_text("FROM local\nWORKDIR /test")
        self.assertNotEqual(old, key())
        entry = self.context / "entry"
        entry.write_text("exit 0")
        old = key()
        entry.chmod(0o755)
        self.assertNotEqual(old, key())

    async def test_three_callers_one_build(self):
        self.enterContext(patch("sys.stdout"))
        builds = []

        async def fake(*args, **kwargs):
            if args[:2] == ("image", "ls"):
                return "found" if builds else ""
            if args[0] == "build":
                await asyncio.sleep(0.05)
                builds.append(args)
                return ""
            if args[-1] == "local":
                return "base-id"
            return "sha256:" + "a" * 64 + " " + images.build_key(self.context, self.bases)

        with patch.object(images, "_docker", fake):
            results = await asyncio.gather(*(images.shared_image(self.context) for _ in range(3)))
        self.assertEqual(len(builds), 1)
        self.assertEqual(len(set(results)), 1)

    async def test_refuse_unowned_tag(self):
        with patch.object(images, "_docker", side_effect=["found", "other image"]) as run:
            with self.assertRaises(RuntimeError):
                await images.shared_image(self.context)
            self.assertEqual(run.call_count, 2)
