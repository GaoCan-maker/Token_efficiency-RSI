"""Plan by default. Real execution requires --execute, a budget and a server credential."""

import argparse
import fcntl
import os
from pathlib import Path

from . import demo
from .baselines import AHE, MetaHarness
from .model import MODEL, URL, Client
from .search import Run, Serial, brief, scores
from .storage import Ledger, encode, fingerprint, read, slug, tree, write

METHODS = {
    "ours": Serial,
    "meta": MetaHarness,
    "ahe": AHE,
    "full": Serial,
    "random": Serial,
    "no-stop": Serial,
}


def config(args):
    repeats = args.repeats or (2 if args.method in ("ahe", "meta") else 1)
    if args.method in ("ours", "no-stop", "full", "random") and repeats != 1:
        raise ValueError("Serial policies require one execution per task")
    if min(args.rounds, args.batch_size, repeats, args.budget) > 0 and 1 <= args.batch_size <= 32:
        return dict(
            method=args.method,
            rounds=args.rounds,
            repeats=repeats,
            seed=args.seed,
            batch_size=args.batch_size,
            budget=args.budget,
            model=MODEL,
            endpoint=URL,
            thinking="disabled",
            mode="demo" if args.demo else "real",
        )
    raise ValueError("Invalid settings")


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


def run_search(root, cfg, transport=None, retry=False):
    with lock_file(root):
        ledger = Ledger(root / "ledger.sqlite", cfg["budget"])
        if cfg["mode"] == "demo":
            client = Client(ledger, transport or demo.reply)
            backend = demo.Fixture(client)
            seed = demo.seed(root / "toy-seed")
            split = fingerprint(backend.tasks)
        else:
            from .benchmark import Benchmark

            client = Client(ledger, transport)
            backend = Benchmark(client, "tb89", retry)
            seed = Path("harnesses/H0/agent_impl")
            if tree(seed) != read("locks/seed.json")["sha256"]:
                raise ValueError("H0 drift")
            split = read("locks/splits.json")["tb89"]
        cfg = cfg | dict(search_hash=split, seed_hash=tree(seed), runner=build_id())
        write(root / "config.json", cfg, locked=True)
        return METHODS[cfg["method"]](root, cfg, client, backend, seed).start()


def assess(root, args):
    from .benchmark import Benchmark

    final = read(root / "final.json")
    cfg = read(root / "config.json")
    if cfg["mode"] != "real" or cfg["runner"] != build_id():
        raise ValueError("not a matching production run")
    v = final["version"]
    source = root / "frozen" / slug(v) / "agent_impl"
    if tree(source) != final["sha256"]:
        raise ValueError("frozen version changed")
    dest = Path("runs/evaluation") / slug(args.run) / args.split
    with lock_file(dest):
        write(
            dest / "input.json",
            dict(
                sha256=tree(source),
                split=read("locks/splits.json")[args.split],
                budget=args.budget,
                runner=build_id(),
                model=MODEL,
            ),
            locked=True,
        )
        ledger = Ledger(dest / "ledger.sqlite", args.budget)
        client = Client(ledger)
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
    with lock_file(dest):
        write(
            dest / "input.json",
            dict(
                final_hash=fingerprint(final),
                config_hash=fingerprint(cfg),
                state_hash=fingerprint(read(root / "state.json")),
                budget=args.budget,
            ),
            locked=True,
        )
        ledger = Ledger(dest / "ledger.sqlite", args.budget)
        client = Client(ledger)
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
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--budget", type=int, help="Total input (including cache) plus output tokens")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repeats", type=int, choices=[1, 2])
    p.add_argument("--split", choices=["terminal100", "deep113"])
    p.add_argument("--retry-invalid", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--demo", action="store_true")
    group.add_argument("--execute", action="store_true")
    args = p.parse_args()
    test = args.method == "assess"
    if test != bool(args.split) or (args.method in ("audit", "assess") and args.demo):
        p.error("only assess requires --split. Audit and assess accept frozen real runs only")
    if args.method in ("assess", "audit") and args.repeats == 2:
        p.error("evaluation and audit use one trial per task")
    if args.execute and (not args.budget or args.budget <= 0):
        p.error("set --budget explicitly")
    if args.budget is None:
        args.budget = 1000000 if args.demo else 1
    root = Path("runs/demo" if args.demo else "runs/evolution") / args.run
    cfg = config(args)
    if not (args.execute or args.demo):
        print(
            encode(
                dict(
                    mode="preview",
                    method=args.method,
                    model=MODEL,
                    thinking="disabled",
                    run=str(root),
                    split=args.split or "tb89",
                    repeats=cfg["repeats"],
                    budget=args.budget if args.budget != 1 else None,
                )
            )
        )
        return
    if args.execute and not os.environ.get("DEEPSEEK_API_KEY"):
        p.error("DEEPSEEK_API_KEY not set")
    if test:
        result = assess(root, args)
    elif args.method == "audit":
        result = run_audit(root, args)
    else:
        result = run_search(root, cfg, retry=args.retry_invalid)
    print(encode({k: v for k, v in result.items() if k != "tasks"}))


if __name__ == "__main__":
    main()
