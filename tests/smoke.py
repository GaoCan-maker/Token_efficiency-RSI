"""Two purpose-built fixtures. No API access and no benchmark tasks."""

import asyncio
import tempfile
from pathlib import Path

from infra.staging import offline_copy
from rsi.benchmark import Job, run_trial
from rsi.bridge import validate
from rsi.edits import Versions
from rsi.model import Client
from rsi.storage import Ledger, encode


def local(key, req):
    assert req["model"] == "deepseek-flash"
    assert req["thinking"] == {"type": "enabled"} and req["reasoning_effort"] == "high"
    content = encode(
        dict(
            analysis="local",
            plan="write",
            commands=[dict(keystrokes="echo HE_OK >/tmp/he-ready\n", duration=0.2)],
            task_complete=True,
        )
    )
    return dict(
        id="smoke",
        model="deepseek-flash",
        object="chat.completion",
        choices=[
            dict(index=0, message=dict(role="assistant", content=content), finish_reason="stop")
        ],
        usage=dict(
            prompt_tokens=42, completion_tokens=20, prompt_cache_hit_tokens=14, total_tokens=62
        ),
    )


def run(kind):
    source = Path(__file__).resolve().parent / "fixtures" / ("he-local-" + kind)
    assert source.is_dir()
    base = Path("harnesses/H0/agent_impl")
    if kind == "separate":
        source = offline_copy(source, Path(".tmp").resolve())
        env = {"import_path": "infra.runtime:OfflineDocker"}
    else:
        env = {"type": "docker", "force_build": True}
    dest = Path(tempfile.mkdtemp(prefix="isolated-", dir="smoke"))
    print("Fixture", kind, dest, flush=True)
    ledger = Ledger(dest / "bill.sqlite", 1000000)
    job = Job(Client(ledger, local), "test", "mock", base, dest)
    reward, trial = asyncio.run(run_trial(job, source, env, {}))
    assert reward == 1 and job.calls >= 1 and ledger.total == job.calls * 62 and job.paths
    assert (trial / "agent/trajectory.json").exists()
    print("PASS", kind, ledger.usage(), len(job.paths), "code paths")


if __name__ == "__main__":
    Path("smoke").mkdir(exist_ok=True)
    Path(".tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="smoke") as d:
        v = Versions(Path(d))
        v.store("H0", Path("harnesses/H0/agent_impl"), {})
        validate(v.path("H0"))
        print("PASS isolated H0 import")
    run("shared")
    run("separate")
