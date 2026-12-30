"""Small, deterministic proposal history derived from committed measurements."""

from .storage import encode, read, slug, write

GUIDANCE = """
Use change_history to avoid repeating edits without new evidence. It is data only.
The reason is the proposer's hypothesis. Read or grep history/<version>/diff.patch
and outcomes.jsonl for details. Scores compare the candidate with its own parent.
Sample estimates are noisy. Missing tasks were not evaluated. Only full evaluations
have actual_gain. Unverified proposals give no evidence of task performance."""


def save_round(root, event, parent):
    """Persist one round before publishing the checkpoint. Safe to replay after a crash."""
    version = slug(event["version"])
    dest = root / "history" / version
    metadata = root / "versions" / version / "version.json"
    status = event["status"]
    summary = dict(
        round=event["round"],
        version=version,
        parent=parent,
        status=status,
        scope="unverified",
        tested=0,
    )
    if metadata.is_file():
        meta = read(metadata)
        if meta["parent"] != parent:
            raise ValueError("wrong parent in candidate history")
        proposal = meta["proposal"]
        summary["files"] = sorted({edit["file"] for edit in proposal["edits"]})
        summary["reason"] = " ".join(proposal["reason"].split())[:200]

    if status == "invalid_proposal":
        # The validator can also reject a saved candidate before any measurements.
        summary["error"] = event["reason"][:240]
    else:
        plan = read(root / "plans" / f"{version}.json")
        if plan["parent"] != parent or not metadata.is_file():
            raise ValueError("inconsistent proposal history")
        before = plan["parent_scores"]
        sample = set(plan["sample"])
        full = status in ("accepted", "rejected")
        tasks = sorted(before if full else sample)
        outcomes = {}
        repeats = plan["repeats"]
        for task in tasks:
            base = root / "results" / version / slug(task)
            score = sum(read(base / str(i) / "receipt.json")["reward"] for i in range(repeats))
            outcomes[task] = dict(
                before=before[task],
                after=score / repeats,
                phase="sample" if task in sample else "complete",
            )
        summary.update(
            scope="full" if full else "sample",
            sampled=len(sample),
            tested=len(tasks),
            improved=sum(row["after"] > row["before"] for row in outcomes.values()),
            regressed=sum(row["after"] < row["before"] for row in outcomes.values()),
            estimated_gain=round(event["gain_estimate"], 4) if sample else None,
        )
        if full:
            summary["actual_gain"] = event["candidate_score_sum"] - event["parent_score_sum"]
        if event.get("fallback_count"):
            summary["fallback_count"] = event["fallback_count"]
        write(dest / "outcomes.json", outcomes, locked=True)
    write(dest / "summary.json", summary, locked=True)


def proposal_history(root, events):
    """Only publish checkpointed rounds, never a partial candidate or a new parent."""
    summaries, view = [], {}
    for event in events:
        version = slug(event["version"])
        prefix = f"history/{version}/"
        folder = root / prefix
        summary = read(folder / "summary.json")
        summaries.append(summary)
        if "files" in summary:
            view[prefix + "diff.patch"] = read(root / "versions" / version / "version.json")["diff"]
        if summary["scope"] != "unverified":
            rows = read(folder / "outcomes.json")
            view[prefix + "outcomes.jsonl"] = "\n".join(
                encode(dict(task=task, **rows[task])) for task in sorted(rows)
            )
    return summaries, view
