"""Shared unmodified grader and system integration. The candidate supplies only agent_impl/."""

import json
from pathlib import Path

from harbor.environments.docker.docker import DockerEnvironment
from harbor.models.task.config import NetworkMode

ROOT = Path.cwd()


async def ensure_tmux(environment):
    ready = await environment.exec(command="tmux -V", user="root")
    if ready.return_code:
        # No apt or internet access needed, including in air-gapped DeepSWE tasks.
        await environment.upload_file(
            ROOT / "locks/tmux-linux-amd64.tar.gz", "/tmp/harness-tmux.tar.gz"
        )
        r = await environment.exec(
            user="root",
            command="""set -eu
mkdir -p /opt/harness-tmux /usr/local/bin
tar xzf /tmp/harness-tmux.tar.gz -C /opt/harness-tmux
cat >/usr/local/bin/tmux <<'SH'
#!/bin/sh
T=/opt/harness-tmux
export TERMINFO_DIRS="$T/ti:/usr/share/terminfo:/lib/terminfo"
exec "$T/lib/ld-linux-x86-64.so.2" --library-path "$T/lib" "$T/bin/tmux" "$@"
SH
chmod 755 /usr/local/bin/tmux
tmux -V""",
        )
        if r.return_code:
            raise RuntimeError("offline tmux preparation failed: " + str(r.stdout)[:500])


class OfflineDocker(DockerEnvironment):
    """Fixed no-network for all DeepSWE phases, including the fresh verifier."""

    @staticmethod
    def _requires_egress_control(**kwargs):
        # This provider uses Docker's 'none' network driver in place of dynamic filtering.
        return False

    @property
    def capabilities(self):
        return super().capabilities.model_copy(
            update={"disable_internet": True, "dynamic_network_policy": False}
        )

    @property
    def _docker_compose_paths(self):
        return [*super()._docker_compose_paths, Path(__file__).with_name("offline.yaml")]

    async def _apply_network_policy(self, network_policy):
        if network_policy.network_mode != NetworkMode.NO_NETWORK:
            raise RuntimeError("offline containers must stay offline")

    async def _run_docker_compose_command(self, command, *args, **kwargs):
        if command and command[0] in {"up", "build"}:
            cfg = await super()._run_docker_compose_command(
                ["config", "--format", "json"], check=True, timeout_sec=45
            )
            svc = json.loads(cfg.stdout)["services"]
            if (
                set(svc) != {"main"}
                or svc["main"].get("network_mode") != "none"
                or svc["main"].get("privileged")
            ):
                raise RuntimeError("invalid offline layout")
        res = await super()._run_docker_compose_command(command, *args, **kwargs)
        if command and command[0] == "up":
            inspect = await super()._run_docker_compose_command(
                ["ps", "--format", "json"], check=True, timeout_sec=30
            )
            if '"none"' not in inspect.stdout:
                raise RuntimeError("Docker network check failed")
        return res
