"""Drive one entire real Docker/Harbor/Terminus-2 loop per policy using one synthetic task.

Only local model responses. No benchmark data is loaded. Run from the prepared server root.
"""

import json
import tempfile
from pathlib import Path

from infra.grading import terminal_config
from rsi import demo
from rsi.__main__ import METHODS
from rsi.benchmark import Benchmark
from rsi.model import Client
from rsi.storage import Ledger, encode, read, tree

TEMPLATE = "templates/terminus-json-plain.txt"
MARKER = "Check the result before finishing."
TASK = "he-local-shared"


class ToyDocker(Benchmark):
    def __init__(self, client):
        self.client = client
        self.split = "synthetic"
        self.retry = False
        path = Path(__file__).resolve().parent / "fixtures" / TASK
        assert path.is_dir()
        self.tasks = {TASK: dict(path=str(path), sha256=tree(path))}
        self.env, self.verifier = terminal_config()


def respond(key, body):
    assert body["model"] == "deepseek-flash" and body["thinking"] == {"type": "enabled"}
    assert body["reasoning_effort"] == "high"
    usage = dict(
        prompt_tokens=42,
        completion_tokens=20,
        prompt_cache_hit_tokens=14,
        completion_tokens_details=dict(reasoning_tokens=8),
        total_tokens=62,
    )
    if "response_format" in body:
        if "/propose/" not in key:
            simulated = demo.reply(key, body)
            simulated["usage"] = usage
            return simulated
        data = json.loads(body["messages"][1]["content"])
        if not data["reads"]:
            obj = dict(action="read", path="H0/code/" + TEMPLATE)
        else:
            old = data["reads"][0]["result"]["text"].splitlines()[0]
            obj = dict(
                action="submit",
                parent="H0",
                reason="remind agent to check",
                edits=[dict(file=TEMPLATE, old=old, new=old + " " + MARKER)],
            )
            if "diagnosis" in data["summary"]:
                obj["changes"] = [
                    dict(
                        id="check",
                        edit_indices=[0],
                        evidence="bad output",
                        cause="no check",
                        fix="remind",
                        predicted_fixes=[TASK],
                        risk_tasks=[],
                    )
                ]
    else:
        # The fixture's success depends on the template actually used by Terminus-2.
        label = "HE_OK" if MARKER in encode(body["messages"]) else "HE_MISS"
        obj = dict(
            analysis="local",
            plan="write",
            commands=[dict(keystrokes=f"echo {label} >/tmp/he-ready\n", duration=0.2)],
            task_complete=True,
        )
    return dict(
        id="offline",
        model=body["model"],
        object="chat.completion",
        choices=[
            dict(
                index=0,
                message=dict(role="assistant", content=encode(obj), reasoning_content="fixture"),
                finish_reason="stop",
            )
        ],
        usage=usage,
    )


def run(method):
    dest = Path(tempfile.mkdtemp(prefix="loop-" + method + "-", dir="smoke"))
    print("Testing", method, dest, flush=True)
    cfg = dict(method=method, repeats=2, rounds=2 if method == "ahe" else 1, batch_size=8, seed=42)
    ledger = Ledger(dest / "bill.sqlite")
    client = Client(ledger, respond)
    seed = Path("harnesses/H0/agent_impl")
    assert tree(seed) == read("locks/seed.json")["sha256"]
    driver = METHODS[method](dest, cfg, client, ToyDocker(client), seed)
    final = driver.start()
    assert final["version"] == "v0001" and final["search_score"] == 1, final
    assert [t["reward"] for t in driver.measured("H0")[TASK]] == [0, 0]
    assert [t["reward"] for t in driver.measured("v0001")[TASK]] == [1, 1]
    if method == "ours":
        plan = read(dest / "plans/v0001.json")
        assert plan["cost"][TASK] == final["c0"] == final["usage"]["initial"]["tokens"]
        assert plan["second_moment"][TASK] == 0.95
    assert final["tokens"] == 62 * sum(v["calls"] for v in final["usage"].values())
    assert all(v["reasoning"] == 8 * v["calls"] for v in final["usage"].values())
    assert final["rounds"] == cfg["rounds"] and final["candidate_rounds"] == 1
    assert tree(seed) == read("locks/seed.json")["sha256"]
    assert final["sha256"] == tree(dest / "frozen/v0001/agent_impl")
    assert not ledger.pending()
    print("PASS", method, final["usage"], flush=True)


if __name__ == "__main__":
    Path("smoke").mkdir(exist_ok=True)
    for method in ["ours", "meta", "ahe"]:
        run(method)
