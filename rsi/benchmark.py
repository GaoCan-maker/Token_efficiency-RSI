"""One execution backend for search and frozen evaluation. Tasks are resolved only by split lock."""

import asyncio
import re
import shutil
import time
from pathlib import Path

from infra.cleanup import reap_abandoned, trial_resources
from infra.grading import (
    check_cache,
    dependency_failure,
    manifest,
    terminal_config,
    terminal_pool_config,
)
from infra.staging import offline_copy

from .model import MODEL, QWEN
from .parallel import interruptible, task_memory
from .storage import GradingError, encode, read, tree


class EnvironmentSetupError(RuntimeError):
    """A retryable failure before any agent execution or grading."""


RETRY_DELAYS = (5, 15)


def locked_tasks(split):
    from hashlib import sha256

    n = {"tb89": 89, "terminal100": 100, "deep113": 113}[split]
    p = Path("manifests") / (split + ".json")
    if sha256(p.read_bytes()).hexdigest() != read("locks/splits.json")[split]:
        raise ValueError("manifest changed")
    manifest = read(p)
    rows = {r["id"]: r for r in manifest["tasks"]}
    if manifest["split"] != split or len(rows) != n or len(manifest["tasks"]) != n:
        raise ValueError("incorrect task manifest")
    for name, r in rows.items():
        d = Path(r["path"])
        if d.name != name or tree(d) != r["sha256"]:
            raise ValueError(f"task changed: {name}")
    return rows


def text(s, n):
    if not s:
        return ""
    return s if len(s) <= n else s[: n // 2] + " ... " + s[-n // 2 :]


class Job:
    def __init__(self, client, key, stage, source, directory):
        self.client, self.key, self.stage = client, key, stage
        self.model = QWEN if getattr(client, "model", None) == QWEN else MODEL
        self.source, self.dir = source, directory
        self.inputs = self.outputs = self.cached = self.calls = 0
        self.error = None
        self.paths = {}
        self.actions = []
        self.decisions = []
        self.errors = []

    def record(self, kind, **data):
        with (self.dir / "trace.jsonl").open("a", encoding="utf8") as f:
            f.write(encode(dict(kind=kind, **data)) + "\n")
        if kind == "shell":
            self.actions.append(text(data["command"], 160))
            if data["return_code"]:
                self.errors.append(text(data["stderr"] or data["stdout"], 240))
        if kind == "decision":
            self.decisions.append(text(data["answer"], 420))
            if re.search("error|failed|exception|timeout", data["observation"], re.I):
                self.errors.append(text(data["observation"], 360))

    async def infer(self, history):
        key = f"{self.key}/call{self.calls}"
        # Complete accounting even if Harbor cancels the task while an HTTP response is in flight.
        pending = asyncio.create_task(asyncio.to_thread(self.client.call, key, self.stage, history))
        interrupted = False
        try:
            reply = await asyncio.shield(pending)
        except asyncio.CancelledError:
            interrupted = True
            reply = await pending
        u = reply["usage"]
        self.inputs += u["prompt_tokens"]
        self.outputs += u["completion_tokens"]
        self.cached += (
            u.get(
                "prompt_cache_hit_tokens",
                (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            )
            or 0
        )
        self.calls += 1
        self.record(
            "decision",
            observation=history[-1]["content"],
            answer=reply["choices"][0]["message"].get("content", ""),
            usage=u,
        )
        if interrupted:
            raise asyncio.CancelledError
        return reply

    def evidence(self, goal):
        paths = [k for k in self.paths if not k.endswith(":<module>")]
        return dict(
            goal=text(goal, 550),
            calls=self.calls,
            tools=self.decisions[-3:] or self.actions[-4:],
            errors=self.errors[-3:],
            paths=paths[-45:],
        )


async def run_trial(job, source, env, v):
    with trial_resources() as folder:
        if env.get("import_path") == "infra.runtime:OfflineDocker":
            source = offline_copy(source, folder)
        return await _trial(job, source, env, v, folder.name)


async def _trial(job, source, env, v, name):
    from harbor.models.trial.config import TrialConfig
    from harbor.trial.trial import Trial

    from infra.runtime import TerminalDocker

    from .bridge import ACTIVE

    tc = TrialConfig(
        task={"path": source},
        trial_name=name,
        trials_dir=job.dir.resolve(),
        agent={"import_path": "rsi.bridge:IsolatedTerminus", "model_name": "openai/" + job.model},
        environment=env,
        verifier=v,
    )
    token = ACTIVE.set(job)
    try:
        t = await Trial.create(tc)
        if isinstance(t.agent_environment, TerminalDocker):
            try:
                await t.agent_environment.prepare_image()
            except (OSError, RuntimeError) as exc:
                raise EnvironmentSetupError(f"Image preparation failed: {exc}") from exc
        result = await t.run()
        if job.error is not None:
            raise job.error
        trial = job.dir / tc.trial_name
        if not result.reward_valid:
            error = result.exception_info
            if (
                error is not None
                and result.environment_setup is not None
                and result.agent_execution is None
                and result.verifier_result is None
            ):
                raise EnvironmentSetupError(
                    f"{error.exception_type}: {error.exception_message[:500]} ({trial})"
                )
            reason = error.exception_type if error else "missing verifier result"
            trial_log = trial / "trial.log"
            if trial_log.is_file() and "Verifier execution timed out" in trial_log.read_text(
                errors="replace"
            ):
                reason = "VerifierTimeoutError"
            raise GradingError(f"Unscored trial ({reason}): {trial}")
        reward = result.verifier_result.rewards.get("reward")
        if reward not in (0, 1):
            raise GradingError(f"nonbinary or missing reward: {trial}")
        script = source / "tests/test.sh"
        expected = (
            v.get("import_path") == "infra.verifier:CachedVerifier"
            and script.is_file()
            and "--ctrf /logs/verifier/ctrf.json" in script.read_text(errors="replace")
        )
        if not reward or expected:
            reason = dependency_failure(trial, expect_pytest=expected)
            if reason:
                raise GradingError(f"Invalid verifier ({reason}): {trial}")
        return int(reward), trial
    finally:
        ACTIVE.reset(token)


class Benchmark:
    def reservation(self, task):
        return task_memory(self.tasks[task]["path"])

    def validate(self, base):
        from .bridge import validate

        validate(base, model=getattr(self.client, "model", MODEL))

    def __init__(self, client, split="tb89", retry=False):
        reap_abandoned()
        self.client, self.split, self.retry = client, split, retry
        self.tasks = locked_tasks(split)
        if split == "deep113":
            self.env, self.verifier = {"import_path": "infra.runtime:OfflineDocker"}, {}
        elif split == "tb89":
            self.env, self.verifier = terminal_config()
            self.grader_cache = manifest()
            check_cache(self.grader_cache, self.tasks)
        else:
            self.env, self.verifier = terminal_pool_config()

    def run(self, base, i, d, key, stage):
        if shutil.disk_usage(".").free < 75 * 2**30:
            raise RuntimeError("low disk space")
        src = Path(self.tasks[i]["path"]).resolve()
        if tree(src) != self.tasks[i]["sha256"]:
            raise ValueError("changed task")
        verifier = self.verifier
        if verifier.get("import_path") == "infra.verifier:CachedVerifier":
            # Freeze the profile selected at startup, even if someone repacks the cache.
            verifier = verifier | {"kwargs": {"pinned_profile": self.grader_cache.get(i, {})}}
        attempt = len(list(d.glob("attempt-*")))
        if attempt and not self.retry:
            raise RuntimeError(f"Inspect interrupted trial {d} before using --retry-invalid")
        for n in range(len(RETRY_DELAYS) + 1):
            index = attempt + n
            dest = d / f"attempt-{index}"
            dest.mkdir()
            print(f"[{stage}] {key}, attempt {index + 1}", flush=True)
            job = Job(self.client, f"{key}/{index}", stage, base, dest)
            try:
                reward, trial = asyncio.run(interruptible(run_trial(job, src, self.env, verifier)))
                break
            except GradingError as exc:
                (dest / "verifier-error.txt").write_text(str(exc), encoding="utf8")
                raise
            except EnvironmentSetupError as exc:
                (dest / "setup-error.txt").write_text(str(exc), encoding="utf8")
                if job.calls or self.client.ledger.pending() or n == len(RETRY_DELAYS):
                    raise
                delay = RETRY_DELAYS[n]
                print(f"[environment] {exc}. Retrying in {delay}s", flush=True)
                time.sleep(delay)
        if job.calls == 0:
            raise RuntimeError("no measured model usage")
        shutil.copyfile(dest / "trace.jsonl", d / "trace.jsonl")
        verifier = trial / "verifier/test-stdout.txt"
        feedback = text(verifier.read_text(errors="replace"), 1800) if verifier.exists() else ""
        return dict(
            reward=reward,
            tokens=job.inputs + job.outputs,
            input=job.inputs,
            output=job.outputs,
            cached=job.cached,
            trial=str(trial.relative_to(d)),
            feedback=feedback,
            evidence=job.evidence((src / "instruction.md").read_text()),
        )
