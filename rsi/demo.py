"""Deterministic offline toy environment. No URLs, no benchmark inputs, no real model."""

from .storage import encode


def seed(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "control.py").write_text("def attempts():\n    return 1\n")
    return path


class Fixture:
    def __init__(self, client):
        self.tasks = [f"toy-{i:02}" for i in range(10)]
        self.client = client

    def run(self, base, i, d, key, stage):
        source = (base / "control.py").read_text()
        good = "return 1\n" not in source
        reward = int(i < "toy-05" or (good and i < "toy-09"))
        response = self.client.call(key, stage, [dict(role="user", content=i + source)])
        u = response["usage"]
        t = dict(
            reward=reward,
            tokens=u["prompt_tokens"] + u["completion_tokens"],
            evidence=dict(
                goal="retry toy operation",
                paths=["control.py:attempts"],
                tools=["check"],
                errors=[] if reward else ["temporary failure"],
            ),
        )
        (d / "trace.jsonl").write_text(encode(t))
        return t


def reply(key, body):
    obj = {"ok": True}
    n = 2200
    if "response_format" in body:
        n = 280
        data = __import__("json").loads(body["messages"][1]["content"])
        if "/predict/" in key:
            obj = {
                "success_count_pmf": {
                    i: ([0.05, 0.95] if not v["parent_score"] else [0.01, 0.99])
                    if len(v["attempts"]) == 1
                    else ([0.05, 0, 0.95] if not v["parent_score"] else [0.01, 0, 0.99])
                    for i, v in data["tasks"].items()
                }
            }
        elif "/diagnose/" in key:
            obj = {
                "summary": "temporary failure",
                "cause": "insufficient attempts",
                "evidence": "check",
                "fix": "retry",
            }
        elif "/propose/" in key:
            parent = data["parents"][-1]
            if not data["reads"]:
                obj = {"action": "read", "path": parent + "/code/control.py"}
            else:
                old = data["reads"][0]["result"]["text"]
                num = int(key.split("/")[0].split("-")[0][1:])
                obj = dict(
                    action="submit",
                    parent=parent,
                    reason="Increase retries",
                    edits=[
                        dict(
                            file="control.py",
                            old=old,
                            new=f"def attempts():\n    return {num + 1}\n",
                        )
                    ],
                )
                if "diagnosis" in data["summary"]:
                    obj["review"] = (
                        "Refine the previous retry limit after checking the reported failure."
                    )
                    obj["changes"] = [
                        dict(
                            id="retry",
                            edit_indices=[0],
                            evidence="trace shows failure",
                            cause="too few retries",
                            fix="raise limit",
                            predicted_fixes=["toy-09"],
                            risk_tasks=["toy-00"],
                        )
                    ]
    return {
        "model": "offline-fixture",
        "id": key,
        "usage": dict(
            prompt_tokens=n,
            completion_tokens=50,
            prompt_cache_hit_tokens=30,
            completion_tokens_details=dict(reasoning_tokens=20),
        ),
        "choices": [{"message": {"role": "assistant", "content": encode(obj)}}],
    }
