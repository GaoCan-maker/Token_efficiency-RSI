"""Post-search false rejection analysis. Never feed audit observations back to a search."""

from .edits import Versions
from .sampling import SEARCH_REPEATS, estimate
from .search import Run, scores
from .storage import fingerprint, read, slug, write


def audit(root, dest, cfg, client, backend):
    """Reuse sampled receipts verbatim and evaluate only their missing complement."""
    if cfg["method"] not in ("ours", "no-stop", "random") or cfg["repeats"] != SEARCH_REPEATS:
        raise ValueError("audit requires a two-attempt screening policy")
    state = read(root / "state.json")
    final = read(root / "final.json")
    if (
        state["best"] != final["version"]
        or state["round"] != final["rounds"]
        or final["repeats"] != cfg["repeats"]
    ):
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
        if (
            plan["parent"] != parent
            or plan["repeats"] != cfg["repeats"]
            or len(sample) != len(plan["sample"])
            or len(sample) != event["sampled"]
            or not sample < tasks
            or not sample
        ):
            raise ValueError("screened candidate has inconsistent sample")

        def original_scores(version, ids):
            rows = {}
            for i in sorted(ids):
                base = root / "results" / version / slug(i)
                rows[i] = [read(base / str(rep) / "receipt.json") for rep in range(cfg["repeats"])]
                if any(t["reward"] not in (0, 1) for t in rows[i]):
                    raise ValueError("invalid original reward")
            return scores(rows)

        old = original_scores(parent, tasks)
        new = original_scores(v, sample)
        if old != plan["parent_scores"] or sum(old.values()) != event["parent_score_sum"]:
            raise ValueError("incorrect parent results")
        if estimate(old, new, plan["pi"]) != event["gain_estimate"]:
            raise ValueError("sample no longer matches original screening decision")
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
            extra_rollouts=len(tasks - sample) * cfg["repeats"],
            parent_pass_rate=sum(old.values()) / len(tasks),
            candidate_pass_rate=sum(new.values()) / len(tasks),
            estimate=event["gain_estimate"],
            actual_gain=gain,
            pass_rate_gain=gain / len(tasks),
            missed=gain > 0,
        )
        write(dest / "reports" / (v + ".json"), record, locked=True)
        records.append(record)
    missed = sum(r["missed"] for r in records)
    result = dict(
        checked=len(records),
        repeats=cfg["repeats"],
        missed=missed,
        missed_fraction=missed / len(records) if records else None,
        tokens=client.ledger.total,
        details=records,
    )
    write(dest / "audit.json", result, locked=True)
    return result
