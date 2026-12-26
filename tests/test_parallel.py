import asyncio
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from rsi import demo
from rsi.model import Client
from rsi.parallel import HostPool, dispatch, interruptible, task_memory
from rsi.search import Run
from rsi.storage import GradingError, Ledger


def reply():
    return dict(
        choices=[],
        usage=dict(
            prompt_tokens=11,
            completion_tokens=8,
            prompt_tokens_details=dict(cached_tokens=3),
            completion_tokens_details=dict(reasoning_tokens=6),
        ),
    )


class ParallelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_shared_slots_and_backfill(self):
        meta, ahe = [HostPool(m, self.root) for m in ("meta", "ahe")]

        def take(pool, choices):
            selected, slot = pool.reserve({k: v * 1024 for k, v in choices.items()})
            self.addCleanup(slot.close)
            return selected, slot

        _, big = take(meta, dict(a=10))
        take(ahe, dict(b=10))
        self.assertIsNone(ahe.reserve(dict(c=6144)))
        self.assertEqual(take(meta, dict(c=6, d=4))[0], "d")
        self.assertIsNone(ahe.reserve(dict(e=1)))
        big.close()
        take(ahe, dict(c=6))
        self.assertIsNone(HostPool("ahe", self.root).reserve(dict(f=1024)))
        take(meta, dict(e=4))
        self.assertIsNone(meta.reserve(dict(f=1024)))

    def test_crash_releases_slot(self):
        pool = HostPool("ahe", self.root)
        code = """import os,sys
from rsi.parallel import HostPool
_,slot=HostPool("meta",sys.argv[1]).reserve(dict(t=24576))
print('held',flush=True)
input()
os._exit(0)
"""
        with subprocess.Popen(
            [sys.executable, "-c", code, str(self.root)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as p:
            try:
                self.assertEqual(p.stdout.readline().strip(), "held")
                self.assertIsNone(pool.reserve(dict(other=1)))
            finally:
                p.communicate("\n", timeout=10)
        _, slot = pool.reserve(dict(other=24576))
        slot.close()

    def test_task_charge(self):
        for size in (2048, 4096, 8192, 23000, 0):
            (self.root / "task.toml").write_text(f"[environment]\nmemory_mb={size}\n")
            if size in (23000, 0):
                with self.assertRaises(ValueError):
                    task_memory(self.root)
            else:
                self.assertEqual(task_memory(self.root), size + 2048)

    def test_overlapping_transactions_and_replay(self):
        barrier = threading.Barrier(2, timeout=5)
        ledger = Ledger(self.root / "usage.sqlite")
        self.addCleanup(ledger.db.close)

        def real(key, body):
            barrier.wait()
            self.assertFalse(ledger.pending())
            return reply()

        client = Client(ledger, real)

        def worker(name):
            for n in range(50):
                client.call(f"{name}/{n}", "initial", [])

        with ThreadPoolExecutor(2) as pool:
            list(pool.map(worker, ("a", "b")))
        client.transport = lambda *_: self.fail("replayed a paid call")
        worker("a")
        worker("b")
        self.assertEqual(
            ledger.usage()["initial"],
            dict(calls=100, input=1100, output=800, cached=300, reasoning=600, tokens=1900),
        )
        self.assertEqual(ledger.total, 1900)
        self.assertFalse(ledger.pending())

    def test_timeout_does_not_lose_sibling(self):
        gate = threading.Barrier(2, timeout=5)
        release = threading.Event()
        db = self.root / "usage.sqlite"
        ledger = Ledger(db)
        self.addCleanup(ledger.db.close)

        def transport(key, body):
            gate.wait()
            if key == "uncertain":
                raise TimeoutError()
            self.assertTrue(release.wait(5))
            return reply()

        client = Client(ledger, transport)
        with ThreadPoolExecutor(2) as pool:
            ok = pool.submit(client.call, "ok", "full", [])
            try:
                with self.assertRaises(TimeoutError):
                    client.call("uncertain", "full", [])
                self.assertEqual(ledger.pending(), ["uncertain"])
                with self.assertRaises(RuntimeError):
                    client.call("ok", "full", [])
            finally:
                release.set()
            ok.result()
        reopened = Ledger(db)
        self.addCleanup(reopened.db.close)
        self.assertEqual(reopened.total, 19)
        self.assertEqual(reopened.pending(), ["uncertain"])
        with self.assertRaisesRegex(RuntimeError, "Unconfirmed"):
            Client(reopened, transport).call("new", "full", [])

    def test_partial_grading_resume(self):
        ledger = Ledger(self.root / "usage.sqlite")
        self.addCleanup(ledger.db.close)
        client = Client(ledger, demo.reply)
        backend = demo.Fixture(client)
        backend.split = "tb89"
        run = Run(
            self.root,
            dict(method="meta", mode="demo", task_parallelism=2, repeats=1),
            client,
            backend,
            demo.seed(self.root / "seed"),
        )
        tasks = run.tasks[:4]
        original = backend.run

        def fail_once(base, i, *args):
            if i == tasks[1]:
                raise GradingError("deliberate")
            return original(base, i, *args)

        with patch.object(backend, "run", side_effect=fail_once), self.assertRaises(GradingError):
            run.evaluate("H0", tasks, "initial")
        self.assertEqual(ledger.usage()["initial"]["calls"], 3)
        with patch.object(backend, "run", wraps=original) as retry:
            rows = run.evaluate("H0", tasks[::-1], "initial")
            self.assertEqual(list(rows), tasks)
            self.assertEqual(retry.call_count, 1)
            self.assertEqual(retry.call_args.args[1], tasks[1])
        self.assertEqual(ledger.usage()["initial"]["calls"], 4)

    def test_interrupt_releases_leases(self):
        pool = HostPool("meta", self.root)
        started = threading.Event()
        cleaned = threading.Event()

        async def pause():
            started.set()
            try:
                await asyncio.sleep(4)
            finally:
                cleaned.set()

        def execute(i):
            if i == "a":
                return asyncio.run(interruptible(pause()))
            self.assertTrue(started.wait(2))
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            dispatch(pool, dict(a=4096, b=4096), execute, lambda *_: None)
        self.assertTrue(cleaned.is_set())
        _, slot = pool.reserve(dict(a=24576))
        slot.close()
