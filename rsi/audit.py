"""Post-search false rejection analysis. Never feed audit observations back to a search."""

from .edits import Versions
from .search import Run, scores
from .storage import fingerprint, read, slug, write


def audit(root, dest, cfg, client, backend):
    """Reuse sampled receipts verbatim and evaluate only their missing complement."""
    if cfg["method"] not in ("ours", "no-stop", "random") or cfg["repeats"] != 1:
        raise ValueError("audit requires a screening policy")
    state = read(root / "state.json")
    final = read(root / "final.json")
    if state["best"] != final["version"] or state["round"] != final["rounds"]:
        raise ValueError("search has not been frozen")
    original = Versions(root / "versions")
    driver = Run(dest, cfg, client, backend, original.path("H0"))
    tasks = set(driver.tasks)
    records = []
    for event in state["history"]:
        if event["status"] != "screened_out":
            continue
        v, parent = slug(event["version"]), slug(event["parent"])
        plan = read(root / "plans" / (v + ".json"))
        sample = set(plan["sample"])
        if len(sample) != event["sampled"] or not sample < tasks or not sample:
            raise ValueError("screened candidate has inconsistent sample")

        def original_scores(version, ids):
            return {
                i: read(root / "results" / version / slug(i) / "0/receipt.json")["reward"]
                for i in sorted(ids)
            }

        old = original_scores(parent, tasks)
        new = original_scores(v, sample)
        if sum(old.values()) != event["old_correct"]:
            raise ValueError("incorrect parent results")
        write(
            dest / "inputs" / (v + ".json"),
            dict(parent=parent, scores=old, sampled=new, plan_hash=fingerprint(plan)),
            locked=True,
        )
        driver.versions.store(v, original.path(v), dict(source=v, parent=parent))
        new.update(scores(driver.evaluate(v, sorted(tasks - sample), "audit")))
        gain = sum(new.values()) - sum(old.values())
        record = dict(
            version=v,
            parent=parent,
            extra_tasks=len(tasks - sample),
            parent_passed=sum(old.values()),
            candidate_passed=sum(new.values()),
            estimate=event["gain_estimate"],
            actual_gain=gain,
            missed=gain > 0,
        )
        write(dest / "reports" / (v + ".json"), record, locked=True)
        records.append(record)
    missed = sum(r["missed"] for r in records)
    result = dict(
        checked=len(records),
        missed=missed,
        missed_fraction=missed / len(records) if records else None,
        tokens=client.ledger.total,
        details=records,
    )
    write(dest / "audit.json", result, locked=True)
    return result
