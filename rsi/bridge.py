"""Trusted Harbor adapter. Never import proposed Python into the controller process."""

import asyncio
import json
import os
import subprocess
import sys
import sysconfig
import uuid
from contextvars import ContextVar
from pathlib import Path

from harbor.agents.base import BaseAgent

from infra.cleanup import trial_resources, worker_label
from infra.runtime import ensure_tmux

from .model import InvalidAction
from .storage import encode, read, write

ACTIVE = ContextVar("active_trial")


def command(name, source):
    python = Path(sys.base_prefix).resolve()
    deps = Path(sysconfig.get_paths()["purelib"]).resolve()
    script = Path(__file__).resolve().parents[1] / "infra/worker.py"
    image = read(Path("locks/base-images.json"))["python:3.13-slim-bookworm"]["id"]
    return [
        "docker",
        "run",
        "--rm",
        "--label",
        worker_label(),
        "--pull=never",
        "--name",
        name,
        "-i",
        "--network",
        "none",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--cap-drop",
        "ALL",
        "--read-only",
        "--security-opt",
        "no-new-privileges",
        "--pids-limit",
        "128",
        "--memory",
        "2g",
        "--cpus",
        "1",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,size=384m",
        "--workdir",
        "/tmp",
        "-v",
        f"{python}:/python:ro",
        "-v",
        f"{deps}:/deps:ro",
        "-v",
        f"{source.resolve()}:/candidate/agent_impl:ro",
        "-v",
        f"{script}:/worker.py:ro",
        "-e",
        "PYTHONPATH=/deps:/candidate",
        "-e",
        "LITELLM_LOCAL_MODEL_COST_MAP=True",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "HOME=/tmp",
        image,
        "/python/bin/python3.12",
        "-u",
        "/worker.py",
    ]


def validate(source):
    """Exercise import and constructor without providing a task, network or API."""
    name = "rsi-validate-" + uuid.uuid4().hex[:16]
    dest = source.parent / "preflight.log"
    with trial_resources(), dest.open("wb") as log:
        try:
            result = subprocess.run(
                command(name, source) + ["--validate"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=log,
                timeout=90,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=20)
            raise InvalidAction("candidate import timed out") from exc
    if result.returncode in (125, 126, 127, 137):
        raise RuntimeError(f"Check Docker before retrying: {dest}")
    if result.returncode or result.stdout.strip() != b'{"op": "valid"}':
        raise InvalidAction(f"candidate failed the isolated import check, see {dest.name}")


def messages(raw):
    clean = []
    for m in raw:
        if m["role"] not in ("user", "assistant", "system") or not isinstance(m["content"], str):
            raise ValueError("Only plain text messages supported")
        clean.append(dict(role=m["role"], content=m["content"]))
    if not clean:
        raise ValueError("empty messages")
    return clean


class IsolatedTerminus(BaseAgent):
    @staticmethod
    def name():
        return "terminus-2"

    def version(self):
        return "0.25.0-isolated"

    async def setup(self, environment):
        await ensure_tmux(environment)

    async def run(self, instruction, environment, context):
        job = ACTIVE.get()
        name = "rsi-worker-" + uuid.uuid4().hex[:16]
        with (job.dir / "worker.log").open("wb") as err:
            process = await asyncio.create_subprocess_exec(
                *command(name, job.source),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=err,
                limit=24_000_000,
            )

            async def send(payload):
                process.stdin.write((encode(payload) + "\n").encode())
                await process.stdin.drain()

            try:
                await send(dict(default_user=environment.default_user, task=instruction))
                n = 0
                while True:
                    line = await process.stdout.readline()
                    if not line:
                        raise RuntimeError("Worker failed. Inspect worker.log")
                    msg = json.loads(line)
                    op = msg["op"]
                    if op == "done":
                        job.paths = msg["paths"]
                        write(job.dir / "lines.json", job.paths)
                        break
                    if op == "trajectory":
                        file = "trajectory.json" if n == 0 else f"trajectory.cont-{n}.json"
                        write(self.logs_dir / file, msg["value"])
                        n += 1
                        continue
                    if op == "exec":
                        cmd = msg["command"]
                        if not isinstance(cmd, str) or len(cmd) > 200000:
                            raise ValueError("invalid tool call")
                        timeout = msg["timeout"]
                        if timeout is not None:
                            timeout = max(1, min(1200, int(timeout)))
                        result = await environment.exec(
                            command=cmd, timeout_sec=timeout, user=environment.default_user
                        )
                        value = result.model_dump()
                        job.record("shell", command=cmd, **value)
                    elif op == "model":
                        data = messages(msg["messages"])
                        # Single trusted transport. Never forward authorization or a URL from the worker.
                        value = await job.infer(data)
                        context.n_input_tokens = job.inputs
                        context.n_output_tokens = job.outputs
                        context.n_cache_tokens = job.cached
                    else:
                        raise ValueError("unknown worker operation")
                    await send(dict(value=value))
            except Exception as exc:
                job.error = exc
                raise
            finally:
                process.stdin.close()
                if process.returncode is None:
                    try:
                        await asyncio.wait_for(process.wait(), 2)
                    except TimeoutError:
                        child = await asyncio.create_subprocess_exec(
                            "docker",
                            "rm",
                            "-f",
                            name,
                            stdout=asyncio.subprocess.DEVNULL,
                            stderr=asyncio.subprocess.DEVNULL,
                        )
                        await child.wait()
                        await process.wait()
