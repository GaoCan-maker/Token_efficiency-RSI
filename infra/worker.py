"""Runs inside a disposable container. No network, API keys, Docker socket or datasets."""

import asyncio
import json
import os
import sys
from pathlib import Path

channel = sys.stdout
sys.stdout = sys.stderr
os.environ["OPENAI_API_KEY"] = "unused-local-transport"


def wire(data):
    channel.write(json.dumps(data, default=str, ensure_ascii=False) + "\n")
    channel.flush()


def rpc(data):
    wire(data)
    response = json.loads(sys.stdin.readline())
    return response["value"]


class Environment:
    default_user = None
    session_id = "task"

    async def is_dir(self, path):
        import shlex

        return (await self.exec("test -d " + shlex.quote(str(path)))).return_code == 0

    async def exec(self, command, timeout_sec=None, **_):
        from harbor.environments.base import ExecResult

        return ExecResult(**rpc(dict(op="exec", command=command, timeout=timeout_sec)))


async def complete(**kwargs):
    from litellm import ModelResponse

    messages = [m if isinstance(m, dict) else m.model_dump() for m in kwargs["messages"]]
    data = rpc(dict(op="model", messages=messages))
    return ModelResponse(**data)


def monitor():
    hits = {}
    mon = sys.monitoring
    mon.use_tool_id(3, "harness-lines")

    def line(code, n):
        if code.co_filename.startswith("/candidate/agent_impl/"):
            hits.setdefault(code.co_filename.split("/")[-1] + ":" + code.co_name, set()).add(n)

    mon.register_callback(3, mon.events.LINE, line)
    mon.set_events(3, mon.events.LINE)
    return hits


async def run():
    import litellm

    litellm.acompletion = complete
    if "--validate" in sys.argv:
        # The host starts the candidate timer only once Docker and Litellm are ready.
        channel.write("!")
        channel.flush()
    from agent_impl import Terminus2
    from harbor.models.agent.context import AgentContext

    logs = Path("/tmp/records")
    logs.mkdir()
    agent = Terminus2(
        logs_dir=logs,
        model_name="openai/" + sys.argv[sys.argv.index("--model") + 1],
        base_url="http://127.0.0.1:1/v1",
        record_terminal_session=False,
    )
    if "--validate" in sys.argv:
        import inspect

        inspect.signature(agent.setup).bind(object())
        inspect.signature(agent.run).bind(
            instruction="check", environment=object(), context=AgentContext()
        )
        if not all(inspect.iscoroutinefunction(fn) for fn in (agent.setup, agent.run)):
            raise TypeError("expected async setup and run")
        wire(dict(op="valid"))
        return
    init = json.loads(sys.stdin.readline())
    env = Environment()
    env.default_user = init["default_user"]
    hits = monitor()
    await agent.setup(env)
    await agent.run(instruction=init["task"], environment=env, context=AgentContext())
    sys.monitoring.set_events(3, 0)
    for file in sorted(logs.glob("trajectory*.json")):
        if file.stat().st_size < 12_000_000:
            wire(dict(op="trajectory", value=json.loads(file.read_text())))
    wire(dict(op="done", paths={k: sorted(v) for k, v in hits.items()}))


if __name__ == "__main__":
    asyncio.run(run())
