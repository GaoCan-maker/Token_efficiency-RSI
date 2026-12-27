"""Trusted Harbor adapter. Never import proposed Python into the controller process."""

import asyncio
import json
import os
import re
import select
import subprocess
import sys
import sysconfig
import time
import uuid
from contextvars import ContextVar
from pathlib import Path

from harbor.agents.base import BaseAgent

from infra.cleanup import trial_resources, worker_label
from infra.runtime import ensure_tmux

from .benchmark import RETRY_DELAYS, EnvironmentSetupError
from .model import MODEL, InvalidAction
from .parallel import WORKER_MIB
from .storage import encode, read, write

ACTIVE = ContextVar("active_trial")


def lost_terminal(cmd, result):
    """Match tmux's own failed send, never arbitrary shell output."""
    if not cmd.startswith("tmux send-keys -t terminus-2 -- ") or result.return_code != 1:
        return False
    error = (result.stderr or result.stdout or "").strip()
    return bool(
        re.fullmatch(
            r"no server running on /tmp/tmux-\d+/default|can't find pane: terminus-2|can't find session: terminus-2",
            error,
        )
    )


def command(name, source, model=MODEL):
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
        f"{WORKER_MIB}m",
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
        "--model",
        model,
    ]


def _validate_once(source, log, model=MODEL):
    """Keep Docker startup and shutdown delays out of the import verdict."""
    name = "rsi-validate-" + uuid.uuid4().hex[:16]
    with (
        trial_resources(),
        subprocess.Popen(
            command(name, source, model) + ["--validate"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=log,
            bufsize=0,
        ) as proc,
    ):
        try:
            if not select.select([proc.stdout], [], [], 180)[0] or proc.stdout.read(1) != b"!":
                raise EnvironmentSetupError("Validation worker did not start")
            try:
                output, _ = proc.communicate(timeout=90)
            except subprocess.TimeoutExpired as exc:
                if (exc.stdout or b"").strip() == b'{"op": "valid"}':
                    raise EnvironmentSetupError("Validation container teardown timed out") from exc
                raise InvalidAction("candidate import timed out") from exc
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
                # trial_resources() owns the container even if its Docker CLI died.
    if proc.returncode in (125, 126, 127, 137):
        raise EnvironmentSetupError(f"Validation container exited with {proc.returncode}")
    if proc.returncode or output.strip() != b'{"op": "valid"}':
        raise InvalidAction("candidate failed the isolated import check, see preflight.log")


def validate(source, model=MODEL):
    """Exercise import and constructor without providing a task, network or API."""
    with (source.parent / "preflight.log").open("ab", buffering=0) as log:
        for n in range(len(RETRY_DELAYS) + 1):
            try:
                return _validate_once(source, log, model)
            except EnvironmentSetupError as exc:
                log.write(f"\n{exc}\n".encode())
                if n == len(RETRY_DELAYS):
                    raise
                time.sleep(RETRY_DELAYS[n])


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
                *command(name, job.source, job.model),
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
                closed = False
                while True:
                    line = await process.stdout.readline()
                    if not line:
                        if closed and job.calls:
                            # The task container survives the terminal. Let Harbor grade
                            # its actual files without giving the model an extra attempt.
                            job.errors.append("tmux session ended during task execution")
                            job.record("terminal_closed", reason=job.errors[-1])
                            write(job.dir / "lines.json", job.paths)
                            break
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
                        closed = lost_terminal(cmd, result)
                        job.record("shell", command=cmd, **value)
                    elif op == "model":
                        closed = False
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
