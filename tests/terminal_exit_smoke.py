"""Offline integration check. Closing a shell never supplies a reward by itself."""

import json
import tempfile
from pathlib import Path

from parallel_smoke import Fixtures
from smoke import fixture_reply

from rsi.model import QWEN, Client
from rsi.storage import Ledger, encode


def run(target):
    def transport(key, body):
        reply = fixture_reply(body["model"])
        cmds = ["echo HE_OK > /tmp/he-ready\n"] if target else []
        cmds += ["exit\n", "echo should-not-run\n"]
        reply["choices"][0]["message"]["content"] = encode(
            dict(
                analysis="local",
                plan="exit",
                commands=[dict(keystrokes=k, duration=0.3) for k in cmds],
                task_complete=False,
            )
        )
        return reply

    with tempfile.TemporaryDirectory(dir="smoke") as folder:
        d = Path(folder)
        ledger = Ledger(d / "ledger.sqlite")
        backend = Fixtures(Client(ledger, transport, model=QWEN))
        result = backend.run(Path("harnesses/H0/agent_impl"), "toy-a", d, "fixture", "initial")
        events = [json.loads(line)["kind"] for line in (d / "trace.jsonl").read_text().splitlines()]
        assert "terminal_closed" in events, events[-8:]
        assert result["reward"] == target and result["tokens"] == ledger.total == 62
        print("PASS real verifier after tmux exit", target)
        ledger.db.close()


if __name__ == "__main__":
    Path("smoke").mkdir(exist_ok=True)
    for target in (0, 1):
        run(target)
