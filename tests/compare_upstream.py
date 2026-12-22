"""Optional parity test on pinned upstream *pure functions* and synthetic outcomes only.

Run from the prepared experiment root. No upstream drivers, models or tasks are started.
"""

import ast
import hashlib
import itertools
import json
import tempfile
from pathlib import Path

from rsi.baselines import attribute, frontier, rates, transition


def helpers(rel, digest, names, **extra):
    path = Path("references") / rel
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"{path} is not the exact audited revision")
    ns = dict(json=json, **extra)
    nodes = [f for f in ast.parse(raw).body if isinstance(f, ast.FunctionDef) and f.name in names]
    if len(nodes) != len(names):
        raise ValueError("missing reference function")
    exec(compile(ast.Module(nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns


def check():
    ahe = helpers(
        "agentic-harness-engineering/evolve.py",
        "41ea6604b59b8e99b30c2bb9cdd7c7a538ec6ae768f887ee13c8602725fcc849",
        ["evaluate_changes", "compute_iteration_diff"],
    )
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "frontier.json"
        meta = helpers(
            "meta-harness/reference_examples/terminal_bench_2/meta_harness.py",
            "14803828e6b577358b8093dd6a8d9733bcba81438f143ef7ecd5c11e9a5eb426",
            ["compute_pass_rates", "update_frontier"],
            FRONTIER_VAL=out,
        )
        archive = {}

        def trial(vals):
            rewards = {k: [int(v >= 1), int(v == 2)] for k, v in zip("abc", vals, strict=True)}
            status = {k: "pass" if all(r) else "fail" for k, r in rewards.items()}
            counts = {k: dict(n_pass=sum(r), total=2) for k, r in rewards.items()}
            rows = {k: [dict(reward=v) for v in r] for k, r in rewards.items()}
            return rewards, status, counts, rows

        choices = list(itertools.product(range(3), repeat=3))
        for i, c in enumerate(choices):
            raw, old, old_counts, before = trial(c)
            archive[str(i)] = rates(before)
            assert meta["compute_pass_rates"](raw) == archive[str(i)]
            meta["update_frontier"]({str(i): archive[str(i)]})
            assert frontier(archive) == json.loads(out.read_text())
            for nxt in choices:
                _, new, new_counts, after = trial(nxt)
                delta = transition(before, after)
                ref = ahe["compute_iteration_diff"](new, old, new_counts, old_counts)
                assert all(y == ref[k] for k, y in delta.items())
                manifest = dict(
                    iteration=i,
                    changes=[
                        dict(
                            id="a",
                            description="test",
                            files=["x.py"],
                            predicted_fixes=["a", "b"],
                            risk_tasks=["c"],
                        )
                    ],
                )
                assert attribute(manifest, delta) == ahe["evaluate_changes"](manifest, ref, new)
    print("PASS Meta-Harness rates/frontier (27 versions), AHE transitions/verdicts (729 pairs)")


if __name__ == "__main__":
    check()
