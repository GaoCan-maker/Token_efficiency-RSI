"""Serial evolution and the interface shared by all the search policies."""

import difflib
from pathlib import Path

from .edits import Versions, files, propose
from .history import GUIDANCE, proposal_history, save_round
from .model import JSON_ATTEMPTS, InvalidAction, decode_object, json_messages
from .parallel import SLOTS, HostPool, dispatch
from .sampling import (
    OURS_COST_EXPONENT,
    SEARCH_REPEATS,
    TARGET_COST_FRACTION,
    design,
    draw,
    estimate,
    improved,
    normalize_distribution,
    second_moment,
    should_complete,
    weights,
)
from .storage import BudgetStop, GradingError, encode, read, slug, tree, write

MAX_ROUNDS = 10

PREDICT_SINGLE = """Predict the outcome of ONE new run of the edited harness per task.
You receive the parent run's binary reward, its trace summary and the code diff.
The two probabilities in order are failure and success for the candidate, not the parent.
Both must be in [0,1] and sum to one. Consider improvements, regressions and run-to-run
variation even if the edit appears unrelated. near_edit lists previously executed Python
lines touched by or adjacent to each edit. No overlap is inconclusive, especially for new
paths, templates and initialization. Do not solve the tasks or recommend edits."""

PREDICT = """For each task, predict how many of the edited harness's TWO new runs will succeed.
You receive both observed parent attempts, their mean score, and the code diff. Consider
the task goal, executed lines, commands, errors and trial-to-trial variation. Even an
unaffected task may change score by chance. Allow both improvements and regressions.
In order, the three probabilities are for exactly zero, one, and two successes out of two
new attempts. Each number must be in [0,1] and the three probabilities must sum to one.
Predict the count directly. Do not assume the two outcomes are independent.
Use only the given observations and diff. Do not solve tasks or recommend edits.
near_edit lists previously executed Python lines touched by or adjacent to each edit.
No overlap is inconclusive, especially for new paths, templates, and initialization."""


def prediction_values(obj, ids, repeats):
    """Extract valid, explicitly keyed predictions, never infer IDs by order."""
    values = obj.get("success_count_pmf", obj)
    if not isinstance(values, dict):
        return {}
    valid = {}
    for task in ids:
        value = values.get(task)
        # Observed replies wrap either the whole map or each individual array.
        if isinstance(value, dict) and set(value) == {"success_count_pmf"}:
            value = value["success_count_pmf"]
        if isinstance(value, dict) and set(value) == {"exact_id"}:
            value = value["exact_id"]
        try:
            valid[task] = normalize_distribution(value, repeats)
        except ValueError:
            continue
    return valid


def predict_batch(client, key, diff, batch, repeats):
    pending = dict(batch)
    valid = {}
    prompt = PREDICT_SINGLE if repeats == 1 else PREDICT
    example = [0.30, 0.70] if repeats == 1 else [0.15, 0.35, 0.50]
    for attempt in range(JSON_ATTEMPTS):
        sample = encode({"success_count_pmf": {next(iter(pending)): example}})
        instruction = (
            prompt + "\nReturn one success_count_pmf object keyed by every supplied task ID. "
            "Each ID maps directly to an array, with no extra wrappers. "
            f"Example for the first ID (illustrative probabilities only): {sample}"
        )
        if attempt:
            instruction += "\nOnly unresolved tasks are included. Correct the format for these IDs."
        messages = json_messages(instruction, dict(diff=diff, tasks=pending))
        # Transport failures and unconfirmed usage must propagate, never become fallbacks.
        response = client.call(f"{key}/{attempt}", "predict", messages, structured=True)
        try:
            obj = decode_object(response["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        recovered = prediction_values(obj, pending, repeats)
        valid.update(recovered)
        for task in recovered:
            del pending[task]
        if not pending:
            break
    return {task: valid.get(task) for task in batch}


def edit_context(parent, candidate):
    """Parent coordinates: one neighboring line on each side also covers pure insertions."""
    old, new = files(parent), files(candidate)
    context = {}
    for path, source in old.items():
        if not path.endswith(".py") or new[path] == source:
            continue
        a, b = source.splitlines(), new[path].splitlines()
        matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
        lines = set()
        for op, i, j, _, _ in matcher.get_opcodes():
            if op != "equal":
                lines.update(range(max(1, i), min(len(a), j + 1) + 1))
        context[Path(path).name] = lines
    return context


def overlap(context, lines):
    result = {}
    for path, numbers in lines.items():
        hits = context.get(path.split(":")[0], set()).intersection(numbers)
        if hits:
            result[path] = sorted(hits)[:12]
    return result


def scores(rows):
    return {i: sum(t["reward"] for t in trials) / len(trials) for i, trials in rows.items()}


def cost(rows):
    return sum(t["tokens"] for ts in rows.values() for t in ts)


def prediction_input(base, trials, context, repeats=SEARCH_REPEATS):
    """Keep each trace aligned to its parent line coverage."""
    if len(trials) != repeats or any(t["reward"] not in (0, 1) for t in trials):
        raise ValueError("parent attempts do not match the prediction protocol")
    attempts = []
    for rep, t in enumerate(trials):
        evidence = dict(t["evidence"])
        evidence.pop("goal", None)
        hits = {}
        if context and "trial" in t:
            where = base / str(rep) / Path(t["trial"]).parent / "lines.json"
            if where.is_file():
                hits = overlap(context, read(where))
        attempts.append(evidence | dict(repeat=rep, reward=t["reward"], near_edit=hits))
    return dict(
        goal=trials[0]["evidence"].get("goal", ""),
        parent_score=sum(t["reward"] for t in trials) / repeats,
        attempts=attempts,
    )


def brief(rows):
    return {
        i: dict(rewards=[t["reward"] for t in trials], tokens=sum(t["tokens"] for t in trials))
        for i, trials in rows.items()
    }


class Run:
    stop_reason = "stagnation"
    count_initial = False

    def __init__(self, directory, config, client, executor, seed):
        self.root = directory
        self.cfg = config
        self.client = client
        self.ledger = client.ledger
        self.executor = executor
        self.tasks = sorted(executor.tasks)
        if not self.tasks:
            raise ValueError("empty search set")
        self.versions = Versions(directory / "versions")
        self.versions.store("H0", seed, {"parent": None})
        self.initial = dict(
            current="H0", best="H0", round=0, accepted_at=0, history=[], completed=[]
        )
        self.state = (
            read(self.root / "state.json")
            if (self.root / "state.json").exists()
            else self.initial.copy()
        )

    def evaluate(self, version, tasks, stage):
        """One immutable receipt per version, task and repeat, including across resumes."""
        base = self.versions.path(version)
        if not set(tasks) <= set(self.tasks) or len(tasks) != len(set(tasks)):
            raise ValueError("invalid task selection")
        rows = {}
        deferred = {}
        consecutive = 0

        def execute(i):
            trials = []
            fresh = False
            for rep in range(self.cfg["repeats"]):
                d = self.root / "results" / version / slug(i) / str(rep)
                d.mkdir(parents=True, exist_ok=True)
                p = d / "receipt.json"
                if not p.exists():
                    if self.ledger.exhausted:
                        raise BudgetStop
                    key = f"{version}/{i}/{rep}"
                    try:
                        t = self.executor.run(base, i, d, key, stage)
                    except GradingError as exc:
                        if getattr(self.executor, "split", None) != "tb89" or self.ledger.pending():
                            raise
                        # Save all other valid receipts, but never rank incomplete results.
                        write(d / "unscored.json", dict(key=key, error=str(exc)))
                        print(f"[unscored] {key}: {exc}", flush=True)
                        return trials, fresh, (key, exc)
                    if t["reward"] not in (0, 1) or t["tokens"] < 0:
                        raise ValueError("invalid measurement")
                    write(p, t, locked=True)
                    if (d / "unscored.json").exists():
                        write(d / "unscored.json", read(d / "unscored.json") | {"resolved": True})
                    fresh = True
                trials.append(read(p))
            return trials, fresh, None

        def collect(i, result):
            nonlocal consecutive
            trials, fresh, failure = result
            if fresh:
                consecutive = 0
            if failure:
                key, exc = failure
                deferred[key] = str(exc)
                consecutive += 1
                if consecutive >= 2:
                    raise GradingError(f"Successive grading failures: {list(deferred)}") from exc
            rows[i] = trials

        if self.cfg.get("task_parallelism") == SLOTS and stage in (
            "initial",
            "full",
            "sample",
            "complete",
        ):
            demo = self.cfg["mode"] == "demo"
            pool = HostPool(self.cfg["method"], self.root / ".slots" if demo else None)
            weights = {}
            for i in sorted(tasks):
                folder = self.root / "results" / version / slug(i)
                if all(
                    (folder / str(r) / "receipt.json").is_file() for r in range(self.cfg["repeats"])
                ):
                    collect(i, execute(i))
                else:
                    weights[i] = 4096 if demo else self.executor.reservation(i)
            dispatch(pool, weights, execute, collect)
        else:
            for i in sorted(tasks):
                collect(i, execute(i))
        if deferred:
            raise GradingError(
                f"Scoring paused before selection. Inspect unscored attempts: {list(deferred)}"
            )
        return {i: rows[i] for i in sorted(tasks)}

    def measured(self, v):
        result = {}
        for i in self.tasks:
            ps = [
                self.root / "results" / v / i / str(n) / "receipt.json"
                for n in range(self.cfg["repeats"])
            ]
            if not all(p.is_file() for p in ps):
                raise RuntimeError(f"{v} is not fully verified")
            result[i] = [read(p) for p in ps]
        return result

    def workspace(self, versions):
        view = {}
        parents = {}
        for v in versions:
            src = files(self.versions.path(v))
            parents[v] = src
            view.update({v + "/code/" + p: s for p, s in src.items()})
            rows = self.measured(v)
            view[v + "/results.json"] = encode(brief(rows))
            for i, trials in rows.items():
                for n, t in enumerate(trials):
                    view[f"{v}/trace/{i}/{n}"] = (
                        self.root / "results" / v / i / str(n) / "trace.jsonl"
                    )
            view[v + "/changes.json"] = encode(read(self.versions.root / v / "version.json"))
        return view, parents

    def candidate(self, label, versions, summary, extra="", validate=None, more=None):
        view, parents = self.workspace(versions)
        view.update(more or {})
        obj, updated, diff = propose(
            self.client, label, view, parents, summary, self.tasks, extra, validate
        )
        parent = obj["parent"]
        metadata = {"parent": parent, "proposal": obj, "diff": diff}
        self.versions.store(label, self.versions.path(parent), metadata, updated)
        if hasattr(self.executor, "validate"):
            self.executor.validate(self.versions.path(label))
        return metadata

    def predict(self, label, before, diff):
        out = {}
        repeats = self.cfg["repeats"]
        parent = self.state["current"]
        context = edit_context(self.versions.path(parent), self.versions.path(label))
        for start in range(0, len(self.tasks), self.cfg["batch_size"]):
            ids = self.tasks[start : start + self.cfg["batch_size"]]

            batch = {
                i: prediction_input(self.root / "results" / parent / i, before[i], context, repeats)
                for i in ids
            }
            out.update(predict_batch(self.client, f"{label}/predict/{start}", diff, batch, repeats))
        return out

    def checkpoint(self, state):
        write(self.root / "state.json", state)
        self.state = state

    def finish(self, reason):
        s = self.state
        if not s["completed"]:
            raise RuntimeError("No fully measured H0.")
        best = s["best"]
        path = self.versions.path(best)
        frozen = Versions(self.root / "frozen")
        frozen.store(best, path, {"selected": best, "method": self.cfg["method"]})
        final = dict(
            version=best,
            sha256=tree(path),
            reason=reason,
            rounds=s["round"],
            round_limit=self.cfg["rounds"],
            initial_counts_as_round=self.count_initial,
            candidate_rounds=len(s["history"]),
            repeats=self.cfg["repeats"],
            search_score=sum(scores(self.measured(best)).values()) / len(self.tasks),
            tokens=self.ledger.total,
            usage=self.ledger.usage(),
            c0=s["c0"],
        )
        write(self.root / "final.json", final, locked=True)
        return final

    def start(self):
        if self.ledger.limit is not None:
            raise ValueError("search uses a round limit, not a token limit")
        if not 1 <= self.cfg["rounds"] <= MAX_ROUNDS:
            raise ValueError(f"expected 1..{MAX_ROUNDS} rounds")
        if (self.root / "final.json").exists():
            return read(self.root / "final.json")
        if self.ledger.pending():
            raise RuntimeError(f"Check unconfirmed charges: {self.ledger.pending()}")
        try:
            if not self.state["completed"]:
                if hasattr(self.executor, "validate"):
                    self.executor.validate(self.versions.path("H0"))
                rows = self.evaluate("H0", self.tasks, "initial")
                if cost(rows) <= 0:
                    raise RuntimeError("no measured initial cost")
                self.checkpoint(
                    self.state
                    | dict(
                        completed=["H0"],
                        round=int(self.count_initial),
                        c0=cost(rows),
                        accepted_at=self.ledger.total,
                    )
                )
            while self.state["round"] < self.cfg["rounds"]:
                if self.should_stop():
                    return self.finish(self.stop_reason)
                num = self.state["round"] + 1
                # AHE evaluates H0 in round one. Candidate numbering always starts at v0001.
                v = f"v{num - int(self.count_initial):04}"
                try:
                    event = self.step(v)
                except InvalidAction as e:
                    event = dict(version=v, status="invalid_proposal", reason=str(e))
                s = self.state.copy()
                s.update(round=num)
                for name in ("best", "current", "accepted_at"):
                    if name in event:
                        s[name] = event[name]
                s["completed"] = s["completed"] + event.get("completed", [])
                event.update(tokens_to_date=self.ledger.total, round=num)
                s["history"] = s["history"] + [event]
                self.checkpoint(s)
                print(encode(event), flush=True)
                if self.should_stop():
                    return self.finish(self.stop_reason)
            return self.finish("round_limit")
        finally:
            write(
                self.root / "usage.json",
                dict(
                    total=self.ledger.total,
                    by_stage=self.ledger.usage(),
                    pending=self.ledger.pending(),
                ),
            )

    def should_stop(self):
        return False


class Serial(Run):
    def checkpoint(self, state):
        if self.cfg["method"] == "ours" and state["history"]:
            save_round(self.root, state["history"][-1], self.state["current"])
        super().checkpoint(state)

    def should_stop(self):
        s = self.state
        return (
            self.cfg["method"] not in ("full", "no-stop")
            and self.ledger.total - s["accepted_at"] >= 2 * s["c0"]
        )

    def step(self, v):
        s = self.state
        current = s["current"]
        prior = self.measured(current)
        old = scores(prior)
        method = self.cfg["method"]
        summary = dict(results=brief(prior))
        instruction = (
            "Start only from the current official parent. Return a single coherent version."
        )
        view = {}
        if method == "ours":
            summary["change_history"], view = proposal_history(self.root, s["history"])
            instruction += GUIDANCE
        else:
            previous = s["history"][-1] if s["history"] else {}
            summary["previous_rejection"] = (
                None if previous.get("status") == "accepted" else previous
            )
        meta = self.candidate(v, [current], summary, instruction, more=view)
        repeats = self.cfg["repeats"]
        info = dict(
            version=v,
            parent=current,
            reason=meta["proposal"]["reason"],
            parent_score_sum=sum(old.values()),
            parent_pass_rate=sum(old.values()) / len(old),
        )
        if method == "full":
            after = self.evaluate(v, self.tasks, "full")
        else:
            c = {i: sum(t["tokens"] for t in prior[i]) for i in self.tasks}
            pmf = moments = w = None
            failed = []
            if method == "random":
                pi = dict.fromkeys(self.tasks, TARGET_COST_FRACTION)
            else:
                pmf = self.predict(v, prior, meta["diff"])
                failed = [i for i in self.tasks if pmf[i] is None]
                known = {i: c[i] for i in self.tasks if pmf[i] is not None}
                moments = {i: second_moment(old[i], pmf[i], repeats) for i in known}
                alpha = OURS_COST_EXPONENT if method == "ours" else 0.5
                w = weights(known, moments, alpha=alpha) if known else {}
                pi = design(known, moments, alpha=alpha) if known else {}
                # Allocate the same cost fraction to the missing subset. This preserves
                # the total expected budget without inventing model probabilities.
                for i in failed:
                    pi[i] = TARGET_COST_FRACTION
                    moments[i] = w[i] = None
                if failed:
                    info.update(prediction_status="prediction_failed", fallback_count=len(failed))
                    print(f"[prediction_failed] {v}: fallback for {len(failed)} tasks", flush=True)
            sample = draw(pi, f"{self.cfg['seed']}:{v}")
            plan = dict(
                parent=current,
                repeats=repeats,
                parent_scores=old,
                cost=c,
                success_count_pmf=pmf,
                second_moment=moments,
                weight=w,
                pi=pi,
                sample=sample,
                expected_sample_tokens=sum(c[i] * pi[i] for i in self.tasks),
            )
            if method == "ours":
                plan["cost_exponent"] = OURS_COST_EXPONENT
            if repeats == 1:
                plan["change_probability"] = moments
            if failed:
                plan["prediction_failed"] = failed
                plan["fallback_probability"] = TARGET_COST_FRACTION
            write(self.root / "plans" / f"{v}.json", plan, locked=True)
            after = self.evaluate(v, sample, "sample")
            partial = scores(after)
            g = estimate(old, partial, pi)
            info.update(
                sampled=len(sample),
                sampled_rollouts=len(sample) * repeats,
                gain_estimate=g,
                pass_rate_gain_estimate=g / len(old),
                improved_tasks=sum(partial[i] > old[i] for i in sample),
                regressed=sum(partial[i] < old[i] for i in sample),
            )
            if should_complete(old, partial, pi):
                after.update(self.evaluate(v, sorted(old.keys() - partial.keys()), "complete"))
            elif len(sample) < len(old):
                return info | dict(status="screened_out")
        actual = scores(after)
        info.update(
            candidate_score_sum=sum(actual.values()),
            candidate_pass_rate=sum(actual.values()) / len(actual),
            completed=[v],
        )
        if improved(old, actual):
            return info | dict(status="accepted", best=v, current=v, accepted_at=self.ledger.total)
        return info | dict(status="rejected")
