"""Offline Docker integration test. Run from the prepared workspace with tests/ on PYTHONPATH."""

import multiprocessing as mp
import tempfile
from pathlib import Path

from smoke import fixture_reply

from infra import runtime
from rsi.benchmark import Benchmark
from rsi.model import QWEN, Client
from rsi.search import Run
from rsi.storage import Ledger, tree


class SmokeDocker(runtime.TerminalDocker):
    @property
    def _docker_compose_paths(self):
        return [*super()._docker_compose_paths, Path(runtime.__file__).with_name("offline.yaml")]


class Fixtures(Benchmark):
    def __init__(self, client):
        src = Path(__file__).resolve().parent / "fixtures/he-local-shared"
        self.tasks = {i: {"path": str(src), "sha256": tree(src)} for i in ("toy-a", "toy-b")}
        self.env = {"import_path": "parallel_smoke:SmokeDocker"}
        self.verifier = {}
        self.client, self.split, self.retry = client, "synthetic", False


def exercise(method, root, barrier):
    root.mkdir()
    ledger = Ledger(root / "ledger.sqlite")

    def respond(key, body):
        assert body["model"] == QWEN and body["enable_thinking"]
        if key.endswith("/call0"):
            barrier.wait(timeout=40)
        return fixture_reply(body["model"])

    client = Client(ledger, respond, model=QWEN)
    cfg = dict(method=method, task_parallelism=2, repeats=1, mode="real")
    run = Run(root, cfg, client, Fixtures(client), Path("harnesses/H0/agent_impl"))
    rows = run.evaluate("H0", run.tasks, "initial")
    assert len(rows) == 2 and all(t[0]["reward"] == 1 for t in rows.values())
    total = sum(t[0]["tokens"] for t in rows.values())
    assert ledger.total == total > 0 and not ledger.pending()
    assert rows == run.evaluate("H0", run.tasks, "initial")
    assert ledger.total == total
    print("PASS", method, ledger.usage(), flush=True)
    ledger.db.close()


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(4)
    Path("smoke").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="parallel-", dir="smoke") as tmp:
        jobs = [
            ctx.Process(target=exercise, args=(m, Path(tmp) / m, barrier)) for m in ("meta", "ahe")
        ]
        for job in jobs:
            job.start()
        for job in jobs:
            job.join()
        assert all(job.exitcode == 0 for job in jobs)
