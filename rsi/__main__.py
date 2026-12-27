"""Preview by default. Evolution is round-limited. Only post-search jobs use a token cap."""

import argparse
import fcntl
import os
from pathlib import Path

from . import demo
from .baselines import AHE, MetaHarness
from .credentials import KeyUnavailable
from .model import (
    MAX_COMPLETION_TOKENS,
    MODEL,
    QWEN,
    QWEN_URL,
    REASONING_EFFORT,
    THINKING,
    URL,
    Client,
)
from .parallel import POOL_MIB, SLOTS, WORKER_MIB
from .sampling import SEARCH_REPEATS
from .search import MAX_ROUNDS, Run, Serial, brief, scores
from .storage import Ledger, encode, fingerprint, read, slug, tree, write

METHODS = {
    "ours": Serial,
    "meta": MetaHarness,
    "ahe": AHE,
    "full": Serial,
    "random": Serial,
    "no-stop": Serial,
}


def search_settings(method, rounds, repeats):
    if type(rounds) is not int or not 1 <= rounds <= MAX_ROUNDS:
        raise ValueError(f"expected 1..{MAX_ROUNDS} rounds")
    if type(repeats) is not int or repeats not in (1, 2):
        raise ValueError("repeats must be 1 or 2")
    if method in ("random", "full", "no-stop") and repeats != SEARCH_REPEATS:
        raise ValueError("legacy ablations use two attempts per selected task")
    initial = METHODS[method].count_initial
    return dict(
        method=method,
        rounds=rounds,
        initial_counts_as_round=initial,
        max_candidates=rounds - int(initial),
        repeats=repeats,
        budget=None,
        model=MODEL,
        endpoint=URL,
        max_tokens=MAX_COMPLETION_TOKENS,
        thinking=THINKING,
        reasoning_effort=REASONING_EFFORT,
    )


def config(args):
    mixed = args.method == "ours" or getattr(args, "qwen_executor", False)
    repeats = args.repeats or (1 if mixed else SEARCH_REPEATS)
    if not 1 <= args.batch_size <= 32:
        raise ValueError("batch size must be in 1..32")
    cfg = search_settings(args.method, args.rounds, repeats) | dict(
        seed=args.seed,
        batch_size=args.batch_size,
        mode="demo" if args.demo else "real",
    )
    if mixed:
        cfg.update(
            task_parallelism=SLOTS,
            shared_memory_mib=POOL_MIB,
            worker_memory_mib=WORKER_MIB,
            executor_model=QWEN,
            executor_endpoint=QWEN_URL,
            executor_thinking=True,
            proposer_model=MODEL,
        )
    return cfg


def executor_client(cfg, client, transport=None):
    if "executor_model" not in cfg:
        return client
    if (cfg["executor_model"], cfg["executor_endpoint"]) != (QWEN, QWEN_URL):
        raise ValueError("unexpected task provider")
    return Client(client.ledger, transport, model=QWEN)


def lock_file(root):
    root.mkdir(parents=True, exist_ok=True)
    f = (root / "run.lock").open("a")
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return f


def build_id():
    code = Path(__file__).resolve().parents[1]
    return fingerprint(
        {
            str(p.relative_to(code)): p.read_text(encoding="utf8")
            for name in ["rsi", "infra"]
            for p in sorted((code / name).iterdir())
            if p.suffix in (".py", ".yaml")
        }
    )


def bind_runner(root, cfg, retry):
    """Allow only reviewed pairs. Keep the original config immutable and record the transition."""
    path = root / "config.json"
    marker = root / "runner-upgrade.json"
    previous = read(path) if path.exists() else cfg
    if previous == cfg:
        if marker.exists():
            raise ValueError("refusing to downgrade a migrated run")
        write(path, cfg, locked=True)
        return
    old = previous.get("runner")
    current = effective_runner(root, previous)
    pair = dict(previous=current, current=cfg["runner"])
    allowed = read(Path(__file__).with_name("runner_upgrades.json"))
    if not (
        previous == (cfg | {"runner": old})
        and cfg["mode"] == "real"
        and cfg["method"] in ("meta", "ahe")
        and cfg.get("executor_model") == QWEN
    ):
        raise ValueError("incompatible runner or search configuration")
    if current == cfg["runner"]:
        return
    # Existing baseline checkpoints retain the original H0 migration record.
    if (pair | {"scope": "baseline"}) in allowed:
        write(root / "baseline-upgrade.json", pair | {"config": fingerprint(previous)}, locked=True)
        return
    if pair not in allowed or marker.exists():
        raise ValueError("unreviewed runner upgrade")
    if not marker.exists() and (
        not retry or (root / "state.json").exists() or (root / "final.json").exists()
    ):
        raise ValueError("runner upgrade requires an explicit retry on incomplete H0")
    write(marker, pair | {"config": fingerprint(previous)}, locked=True)


def effective_runner(root, cfg):
    runner = cfg["runner"]
    for name, scope in (
        ("runner-upgrade.json", {}),
        ("baseline-upgrade.json", {"scope": "baseline"}),
    ):
        marker = root / name
        if not marker.exists():
            continue
        entry = read(marker)
        pair = dict(previous=runner, current=entry["current"])
        if (
            cfg["method"] not in ("meta", "ahe")
            or (pair | scope) not in read(Path(__file__).with_name("runner_upgrades.json"))
            or entry != (pair | {"config": fingerprint(cfg)})
        ):
            raise ValueError("runner upgrade record mismatch")
        runner = pair["current"]
    return runner


def run_search(root, cfg, transport=None, retry=False):
    if cfg.get("budget") is not None:
        raise ValueError("search uses --rounds. Token budgets apply only to assess and audit")
    cfg = cfg | search_settings(cfg["method"], cfg["rounds"], cfg.get("repeats", SEARCH_REPEATS))
    with lock_file(root):
        ledger = Ledger(root / "ledger.sqlite")
        if cfg["mode"] == "demo":
            client = Client(ledger, transport or demo.reply)
            backend = demo.Fixture(executor_client(cfg, client, transport or demo.reply))
            seed = demo.seed(root / "toy-seed")
            split = fingerprint(backend.tasks)
        else:
            from .benchmark import Benchmark

            client = Client(ledger, transport)
            backend = Benchmark(executor_client(cfg, client, transport), "tb89", retry)
            cfg = cfg | {"grader_cache": fingerprint(backend.grader_cache)}
            seed = Path("harnesses/H0/agent_impl")
            if tree(seed) != read("locks/seed.json")["sha256"]:
                raise ValueError("H0 drift")
            split = read("locks/splits.json")["tb89"]
        cfg = cfg | dict(search_hash=split, seed_hash=tree(seed), runner=build_id())
        bind_runner(root, cfg, retry)
        if cfg.get("task_parallelism") == SLOTS and cfg["mode"] == "real":
            (root / "three-way-pool").touch()
        return METHODS[cfg["method"]](root, cfg, client, backend, seed).start()


def assess(root, args):
    from .benchmark import Benchmark

    final = read(root / "final.json")
    cfg = read(root / "config.json")
    runner = effective_runner(root, cfg)
    compatibility = dict(previous=runner, current=build_id(), scope="baseline")
    if cfg["mode"] != "real" or (
        runner != build_id()
        and not (
            cfg["method"] in ("meta", "ahe")
            and compatibility in read(Path(__file__).with_name("runner_upgrades.json"))
        )
    ):
        raise ValueError("not a matching production run")
    v = final["version"]
    source = root / "frozen" / slug(v) / "agent_impl"
    if tree(source) != final["sha256"]:
        raise ValueError("frozen version changed")
    dest = Path("runs/evaluation") / slug(args.run) / args.split
    executor = cfg.get("executor_model", MODEL)
    with lock_file(dest):
        write(
            dest / "input.json",
            dict(
                sha256=tree(source),
                split=read("locks/splits.json")[args.split],
                repeats=1,
                budget=args.budget,
                runner=build_id(),
                model=executor,
                max_tokens=MAX_COMPLETION_TOKENS,
                thinking=THINKING,
                reasoning_effort=None if executor == QWEN else REASONING_EFFORT,
            ),
            locked=True,
        )
        ledger = Ledger(dest / "ledger.sqlite", args.budget)
        client = Client(ledger, model=executor)
        backend = Benchmark(client, args.split, args.retry_invalid)
        evaluation = Run(dest, cfg | dict(repeats=1), client, backend, source)
        try:
            rows = evaluation.evaluate("H0", evaluation.tasks, "heldout")
            out = dict(
                version=v,
                sha256=tree(source),
                tasks=brief(rows),
                score=sum(scores(rows).values()) / len(rows),
                tokens=ledger.total,
            )
            write(dest / "evaluation.json", out)
            return out
        finally:
            write(
                dest / "usage.json",
                dict(total=ledger.total, by_stage=ledger.usage(), pending=ledger.pending()),
            )


def run_audit(root, args):
    from .audit import audit
    from .benchmark import Benchmark

    cfg = read(root / "config.json")
    final = read(root / "final.json")
    if cfg["mode"] != "real" or cfg["runner"] != build_id():
        raise ValueError("not a matching production run")
    if cfg["search_hash"] != read("locks/splits.json")["tb89"]:
        raise ValueError("search tasks changed")
    if tree(root / "frozen" / slug(final["version"]) / "agent_impl") != final["sha256"]:
        raise ValueError("frozen version changed")
    dest = Path("runs/audit") / slug(args.run)
    executor = cfg.get("executor_model", MODEL)
    with lock_file(dest):
        write(
            dest / "input.json",
            dict(
                final_hash=fingerprint(final),
                config_hash=fingerprint(cfg),
                state_hash=fingerprint(read(root / "state.json")),
                repeats=cfg["repeats"],
                model=executor,
                max_tokens=MAX_COMPLETION_TOKENS,
                budget=args.budget,
                thinking=THINKING,
                reasoning_effort=None if executor == QWEN else REASONING_EFFORT,
            ),
            locked=True,
        )
        ledger = Ledger(dest / "ledger.sqlite", args.budget)
        client = Client(ledger, model=executor)
        try:
            backend = Benchmark(client, "tb89", args.retry_invalid)
            return audit(root, dest, cfg, client, backend)
        finally:
            write(
                dest / "usage.json",
                dict(total=ledger.total, by_stage=ledger.usage(), pending=ledger.pending()),
            )


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=[*METHODS, "assess", "audit"])
    p.add_argument("--run", type=slug, required=True)
    p.add_argument(
        "--rounds",
        type=int,
        default=MAX_ROUNDS,
        choices=range(1, MAX_ROUNDS + 1),
        help="Evolution rounds (default 10). AHE counts the initial evaluation as round 1.",
    )
    p.add_argument(
        "--budget", type=int, help="Only for assess/audit: total input plus output tokens"
    )
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--qwen-executor",
        action="store_true",
        help="Qwen4 execution with DeepSeek proposing, enabled by default for ours",
    )
    p.add_argument(
        "--repeats",
        type=int,
        choices=[1, 2],
        help="Runs per selected task. Qwen4 defaults to one.",
    )
    p.add_argument("--split", choices=["terminal100", "deep113"])
    p.add_argument("--retry-invalid", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--demo", action="store_true")
    group.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if args.qwen_executor and args.method not in ("meta", "ahe", "ours"):
        p.error("--qwen-executor is for ours/meta/ahe. Evaluation inherits the frozen model.")
    test = args.method == "assess"
    if test != bool(args.split) or (args.method in ("audit", "assess") and args.demo):
        p.error("only assess requires --split. Audit and assess accept frozen real runs only")
    if test and args.repeats == 2:
        p.error("held-out evaluation uses one trial per task")
    if args.repeats == 1 and args.method in ("audit", "random", "full", "no-stop"):
        p.error("audit inherits the search protocol and legacy ablations use two trials")
    search = args.method in METHODS
    if search and args.budget is not None:
        p.error("evolution uses --rounds. --budget is only accepted for assess and audit")
    if not search and (
        (args.execute and args.budget is None) or (args.budget is not None and args.budget <= 0)
    ):
        p.error("assess and audit require a positive --budget for execution")
    root = Path("runs/demo" if args.demo else "runs/evolution") / args.run
    cfg = (
        config(args)
        if search
        else dict(
            method=args.method,
            model=MODEL,
            max_tokens=MAX_COMPLETION_TOKENS,
            thinking=THINKING,
            reasoning_effort=REASONING_EFFORT,
            repeats=1 if test else SEARCH_REPEATS,
            budget=args.budget,
        )
    )
    if not (args.execute or args.demo):
        print(encode(cfg | dict(mode="preview", run=str(root), split=args.split or "tb89")))
        return
    try:
        if test:
            result = assess(root, args)
        elif args.method == "audit":
            result = run_audit(root, args)
        else:
            result = run_search(root, cfg, retry=args.retry_invalid)
    except KeyUnavailable as exc:
        p.error(str(exc))
    print(encode({k: v for k, v in result.items() if k != "tasks"}))


if __name__ == "__main__":
    main()
