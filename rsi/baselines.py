"""Meta-Harness (TB2) and AHE search policies for the common Terminus-2 backend."""

import json
from statistics import mean

from .edits import valid_text
from .model import InvalidAction
from .search import Run, brief, scores
from .storage import encode, read, write

META = """Act as the Meta-Harness proposer. The archive contains all fully evaluated agents.
Inspect frontier_val.json, historical designs, pass rates and relevant traces via read or grep.
Choose ANY archived parent. You can borrow mechanisms from several versions. Submit one candidate
as edits relative to a single named parent. Test one focused general hypothesis per round.
Consider regressions and previous attempts. Optimize the mean success rate across tasks."""

DEBUG = """Diagnose a Terminus-2 task failure using evidence from the supplied attempts.
Contrast successful and failed attempts when both exist. Distinguish timeouts and tool failures
from faulty planning or stopping. Name a specific attempt and cite an observed step or error.
Return {"summary":"one sentence","evidence":"...", "cause":"...", "fix":"..."}.
If uncertain, say so. Recommend a general change to the agent. Do not solve the task."""

EVOLVE = """You are the AHE Evolve Agent. Work on the latest version. Diagnose shared failure
causes using the per-task overview, diagnostic files, previous change evaluations and relevant code.
Inspect analysis/history.json to distinguish stable problems from noisy flips. Review each prior
verdict and decide which changes to keep, refine or undo. Make any reversions explicitly in edits.
A simultaneous improvement does not establish causality. Propose one bundle of grounded changes.
On submit also include "changes":[{"id":"c1","edit_indices":[0],"evidence":"...",
"cause":"...","fix":"...","predicted_fixes":["failing_task"],"risk_tasks":["passing_task"]}].
Assign every zero-based edit index once. Include at least one target per change. Use exact task IDs.
A target failed at least once, a risk previously passed every attempt. Risks can be empty.
Include "review" explaining the decision on each previous change when there is a previous report."""


def rates(rows):
    count = sum(len(ts) for ts in rows.values())
    total = sum(t["reward"] for ts in rows.values() for t in ts)
    return scores(rows), total / count


def frontier(archive):
    """Keep the earliest winner on ties. The task-wise winners do not form a runnable agent."""
    out = {}
    for name, (per_task, avg) in archive.items():
        for task, rate in per_task.items():
            if task not in out or rate > out[task]["pass_rate"]:
                out[task] = dict(best_agent=name, pass_rate=rate)
        if "_best" not in out or avg > out["_best"]["avg_pass_rate"]:
            out["_best"] = dict(agent=name, avg_pass_rate=avg)
    return out


class MetaHarness(Run):
    def step(self, v):
        names = self.state["completed"]
        archive = {name: rates(self.measured(name)) for name in names}
        bests = frontier(archive)
        log = dict(
            versions={k: avg for k, (_, avg) in archive.items()},
            history=self.state["history"],
        )
        write(self.root / "frontier_val.json", bests)
        write(self.root / "evolution_summary.json", log)
        summary = dict(winners=bests, scores=log["versions"], recent=log["history"][-3:])
        meta = self.candidate(
            v,
            names,
            summary,
            META,
            more={"frontier_val.json": encode(bests), "evolution_summary.json": encode(log)},
        )
        rows = self.evaluate(v, self.tasks, "full")
        archive[v] = rates(rows)
        bests = frontier(archive)
        best = bests["_best"]["agent"]
        event = dict(
            version=v,
            parent=meta["parent"],
            best=best,
            current=best,
            score=archive[v][1],
            completed=[v],
            reason=meta["proposal"]["reason"],
            status="new_best" if best == v else "archived",
        )
        write(self.root / "frontier_val.json", bests)
        write(
            self.root / "evolution_summary.json",
            dict(versions=log["versions"] | {v: event["score"]}, history=log["history"] + [event]),
        )
        return event


def transition(before, after):
    """For attribution AHE calls a task passing only when all repeats passed."""
    if before.keys() != after.keys():
        raise ValueError("AHE needs two complete evaluations")
    old, new = scores(before), scores(after)
    out = {
        k: []
        for k in (
            "flipped",
            "regressed",
            "stable_pass",
            "stable_fail",
            "rollout_improved",
            "rollout_regressed",
            "rollout_unchanged",
        )
    }
    for task in sorted(old):
        a, b = old[task], new[task]
        if a == b == 1:
            out["stable_pass"].append(task)
        elif a == 1:
            out["regressed"].append(task)
        elif b == 1:
            out["flipped"].append(task)
        else:
            out["stable_fail"].append(task)
            if len(before[task]) > 1:
                key = "improved" if b > a else "regressed" if b < a else "unchanged"
                out["rollout_" + key].append(task)
    return out


def attribute(manifest, diff):
    fixed, lost = set(diff["flipped"]), set(diff["regressed"])
    unexplained = lost.copy()
    reports = []
    for ch in manifest["changes"]:
        predicted, risks = ch["predicted_fixes"], ch["risk_tasks"]
        hits = [i for i in predicted if i in fixed]
        setbacks = [i for i in risks if i in lost]
        unexplained.difference_update(predicted, risks)
        if setbacks:
            verdict = "MIXED" if hits else "HARMFUL"
        elif hits:
            verdict = "EFFECTIVE" if len(hits) == len(predicted) else "PARTIALLY_EFFECTIVE"
        else:
            verdict = "INEFFECTIVE"
        reports.append(
            dict(
                change_id=ch["id"],
                description=ch["description"],
                files=ch["files"],
                predicted_fixes=predicted,
                actually_fixed=hits,
                still_failed=[i for i in predicted if i not in fixed],
                predicted_risks=risks,
                risk_realized=setbacks,
                hit_rate=f"{len(hits)}/{len(predicted)}",
                verdict=verdict,
            )
        )
    return dict(
        evaluating_iteration=manifest["iteration"],
        change_evaluations=reports,
        unattributed_regressions=sorted(unexplained),
        summary=", ".join(f"{r['change_id']}: {r['verdict']}" for r in reports),
    )


def validate_manifest(obj, scores_by_task, review_required=False):
    if review_required:
        valid_text(obj["review"], 3000)
    changes = obj["changes"]
    if not isinstance(changes, list) or not changes:
        raise ValueError("supply a nonempty list of changes")
    seen = set()
    covered = []
    for c in changes:
        label = valid_text(c["id"], 80)
        if label in seen:
            raise ValueError("change IDs must be unique")
        seen.add(label)
        for key in ("cause", "evidence", "fix"):
            valid_text(c[key], 1500)
        indices = c["edit_indices"]
        if not isinstance(indices, list) or not indices or any(type(i) is not int for i in indices):
            raise ValueError("each change needs integer edit indices")
        covered.extend(indices)
        for key, passed in (("predicted_fixes", False), ("risk_tasks", True)):
            ids = c[key]
            if not isinstance(ids, list) or (not passed and not ids) or len(ids) != len(set(ids)):
                raise ValueError("invalid task list " + key)
            if any(i not in scores_by_task or (scores_by_task[i] == 1) != passed for i in ids):
                raise ValueError("invalid task prediction " + key)
    if sorted(covered) != list(range(len(obj["edits"]))):
        raise ValueError("assign each edit index to exactly one change")


def trace_digest(path):
    """Pass bounded, numbered excerpts to the diagnostic model. Full traces remain searchable."""
    decisions = []
    with path.open(encoding="utf8") as stream:
        for line_no, line in enumerate(stream, 1):
            event = json.loads(line)
            if event.get("kind") == "shell":
                continue
            decisions.append(
                dict(
                    line=line_no,
                    observation=event.get("observation", "")[-800:],
                    action=(event.get("answer") or "")[:800],
                )
            )
    if len(decisions) <= 8:
        return decisions
    return [decisions[i] for i in (0, len(decisions) // 3, 2 * len(decisions) // 3)] + decisions[
        -5:
    ]


class AHE(Run):
    # AHE Algorithm 1 rolls out H_(t-1) at iteration t, starting with H0.
    # The TB2 experiment has a fixed horizon, independent of the configurable repo target.
    count_initial = True

    def diagnose(self, current, rows):
        overview, view = {}, {}
        folder = self.root / "analysis" / current

        def parse(obj):
            return {
                k: valid_text(obj[k], 360 if k == "summary" else 1800)
                for k in ("summary", "evidence", "cause", "fix")
            }

        for i, trials in rows.items():
            if all(t["reward"] for t in trials):
                overview[i] = "passed all attempts"
                continue
            detail = folder / "details" / f"{i}.json"
            attempts = []
            for n, t in enumerate(trials):
                trace = self.root / "results" / current / i / str(n) / "trace.jsonl"
                attempts.append(
                    dict(
                        attempt=n,
                        reward=t["reward"],
                        evidence=t["evidence"],
                        feedback=t.get("feedback", ""),
                        steps=trace_digest(trace),
                    )
                )
            try:
                diagnostic = self.client.json(
                    f"{current}/diagnose/{i}",
                    "diagnose",
                    DEBUG,
                    dict(version=current, task=i, attempts=attempts),
                    parse,
                )
            except InvalidAction:
                diagnostic = {
                    "summary": "Diagnosis unavailable. Inspect original traces.",
                    "invalid": True,
                }
            write(detail, diagnostic, locked=True)
            overview[i] = diagnostic["summary"]
            view[f"analysis/details/{i}.json"] = detail
        write(folder / "overview.json", overview, locked=True)
        return overview, view

    def step(self, v):
        s = self.state
        current = s["current"]
        before = self.measured(current)
        old = scores(before)
        overview, view = self.diagnose(current, before)
        history = {name: scores(self.measured(name)) for name in s["completed"]}
        view["analysis/history.json"] = encode(history)
        previous = None
        for name in s["completed"][1:]:
            for file in ("change_manifest", "change_evaluation", "diff"):
                p = self.root / "analysis" / name / (file + ".json")
                view[f"analysis/{name}/{file}.json"] = p
            previous = read(self.root / "analysis" / name / "change_evaluation.json")
        summary = dict(
            results=brief(before),
            diagnosis=overview,
            previous_change_evaluation=previous,
            recent_rounds=s["history"][-3:],
        )
        meta = self.candidate(
            v,
            [current],
            summary,
            EVOLVE,
            validate=lambda obj, parent: validate_manifest(obj, old, previous is not None),
            more=view,
        )
        proposal = meta["proposal"]
        changes = []
        for ch in proposal["changes"]:
            files = sorted({proposal["edits"][i]["file"] for i in ch["edit_indices"]})
            changes.append(ch | dict(files=files, description=ch["fix"]))
        folder = self.root / "analysis" / v
        # Record predictions before observing the new rollouts.
        manifest = dict(
            iteration=s["round"],
            evaluated_at=s["round"] + 1,
            parent=current,
            version=v,
            changes=changes,
            review=proposal.get("review", ""),
        )
        write(folder / "change_manifest.json", manifest, locked=True)
        after = self.evaluate(v, self.tasks, "full")
        diff = transition(before, after)
        report = attribute(manifest, diff)
        write(folder / "diff.json", diff, locked=True)
        write(folder / "change_evaluation.json", report, locked=True)
        score = mean(scores(after).values())
        best = v if score > mean(history[s["best"]].values()) else s["best"]
        return dict(
            version=v,
            parent=current,
            current=v,
            best=best,
            completed=[v],
            score=score,
            status="new_best" if v == best else "evaluated",
            reason=proposal["reason"],
            attribution=report["summary"],
        )
